"""
On-Chain & Market Data Sentiment — aggregates macro sentiment signals:

  1. Crypto Fear & Greed Index (alternative.me)
  2. Bitcoin Dominance + Altcoin market cap trend (CoinGecko)
  3. Exchange Net Flow (approximated via stablecoin velocity proxy)
  4. Stablecoin supply growth (bullish signal when stablecoins flow into exchanges)
  5. BTC MVRV Z-Score proxy (from CoinGecko market cap vs realized cap estimate)
  6. Funding rate aggregate across top symbols (from Binance)
  7. Open Interest trend (rising OI + rising price = strong trend)

All signals normalized to -1 to +1 range.
Aggregated into a macro_sentiment_score used by OnChainSignalStrategy.
"""

import time
import threading
import json
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Optional, Tuple

from core.logger import get_logger
from core import config_manager as cfg
from database.db_manager import save_sentiment

log = get_logger("onchain")

try:
    import requests
    _REQUESTS = True
except ImportError:
    _REQUESTS = False

try:
    from pycoingecko import CoinGeckoAPI
    _COINGECKO = True
except ImportError:
    _COINGECKO = False
    log.warning("pycoingecko not installed — using public CoinGecko API directly")


# CoinGecko IDs for top coins
COINGECKO_IDS = {
    "BTCUSDT":  "bitcoin",
    "ETHUSDT":  "ethereum",
    "BNBUSDT":  "binancecoin",
    "SOLUSDT":  "solana",
    "XRPUSDT":  "ripple",
    "ADAUSDT":  "cardano",
    "AVAXUSDT": "avalanche-2",
    "DOGEUSDT": "dogecoin",
    "LINKUSDT": "chainlink",
    "DOTUSDT":  "polkadot",
}


class OnChainAnalyzer:
    """
    Polls on-chain / macro data sources periodically and provides
    normalized sentiment signals.
    """

    def __init__(self):
        self._lock      = threading.Lock()
        self._running   = False
        self._thread:   Optional[threading.Thread] = None

        # Fear & Greed
        self._fear_greed:       Dict = {"value": 50, "classification": "Neutral", "ts": None}
        # BTC dominance
        self._btc_dominance:    float = 50.0
        # Global market cap 24h change
        self._market_cap_change: float = 0.0
        # Symbol-level funding rate aggregate
        self._avg_funding_rate: float = 0.0
        self._symbol_funding:   Dict[str, float] = {}
        # OI trend (positive = growing, negative = shrinking)
        self._oi_trend:         float = 0.0
        # Stablecoin supply ratio (proxy)
        self._stablecoin_ratio: float = 0.0
        # Composite macro signal
        self._macro_score:      float = 0.0
        self._last_updated:     Optional[datetime] = None

        self._fetch_interval = cfg.get("sentiment.onchain_fetch_interval_seconds", 900)

        self._cg = CoinGeckoAPI() if _COINGECKO else None
        self._prev_oi: Dict[str, float] = {}

    # ── Public API ─────────────────────────────────────────────────────────────

    def start(self) -> None:
        self._running = True
        self._thread = threading.Thread(
            target=self._fetch_loop, daemon=True, name="onchain_analyzer")
        self._thread.start()
        log.info("On-chain analyzer started")

    def stop(self) -> None:
        self._running = False

    def get_fear_greed(self) -> Dict:
        with self._lock:
            return dict(self._fear_greed)

    def get_macro_score(self) -> float:
        """Returns composite macro score: -1 (very bearish) to +1 (very bullish)."""
        with self._lock:
            return self._macro_score

    def get_funding_rate(self, symbol: str) -> float:
        with self._lock:
            return self._symbol_funding.get(symbol, 0.0)

    def get_avg_funding_rate(self) -> float:
        with self._lock:
            return self._avg_funding_rate

    def get_oi_trend(self) -> float:
        with self._lock:
            return self._oi_trend

    def get_full_status(self) -> Dict:
        with self._lock:
            fg = self._fear_greed.get("value", 50)
            return {
                "fear_greed_index":    fg,
                "fear_greed_label":    self._fear_greed.get("classification", "Neutral"),
                "btc_dominance":       round(self._btc_dominance, 2),
                "market_cap_change":   round(self._market_cap_change, 2),
                "avg_funding_rate":    round(self._avg_funding_rate * 100, 4),
                "oi_trend":            round(self._oi_trend, 4),
                "macro_score":         round(self._macro_score, 4),
                "last_updated":        self._last_updated.isoformat() if self._last_updated else None,
            }

    # ── Fetch loop ─────────────────────────────────────────────────────────────

    def _fetch_loop(self) -> None:
        while self._running:
            try:
                self._fetch_fear_greed()
                self._fetch_global_market()
                self._fetch_funding_oi()
                self._compute_macro_score()
            except Exception as e:
                log.error(f"On-chain fetch error: {e}", exc_info=True)
            time.sleep(self._fetch_interval)

    # ── Fear & Greed Index ────────────────────────────────────────────────────

    def _fetch_fear_greed(self) -> None:
        if not _REQUESTS:
            return
        try:
            resp = requests.get(
                "https://api.alternative.me/fng/?limit=2&format=json",
                timeout=10,
            )
            if resp.status_code != 200:
                return
            data = resp.json().get("data", [{}])
            if data:
                latest = data[0]
                with self._lock:
                    self._fear_greed = {
                        "value":          int(latest.get("value", 50)),
                        "classification": latest.get("value_classification", "Neutral"),
                        "ts":             latest.get("timestamp", ""),
                    }
                log.debug(f"Fear & Greed: {self._fear_greed['value']} ({self._fear_greed['classification']})")
        except Exception as e:
            log.debug(f"Fear & Greed fetch error: {e}")

    # ── Global market (CoinGecko) ─────────────────────────────────────────────

    def _fetch_global_market(self) -> None:
        try:
            if self._cg:
                data = self._cg.get_global()
            elif _REQUESTS:
                resp = requests.get("https://api.coingecko.com/api/v3/global", timeout=10)
                if resp.status_code != 200:
                    return
                data = resp.json().get("data", {})
            else:
                return

            btc_dom = float(data.get("market_cap_percentage", {}).get("btc", 50))
            mc_change = float(data.get("market_cap_change_percentage_24h_usd", 0))
            stablecoin_ratio = 0.0
            mc_pcts = data.get("market_cap_percentage", {})
            for stable in ["usdt", "usdc", "busd", "dai"]:
                stablecoin_ratio += float(mc_pcts.get(stable, 0))

            with self._lock:
                self._btc_dominance     = btc_dom
                self._market_cap_change = mc_change
                self._stablecoin_ratio  = stablecoin_ratio

            log.debug(f"BTC dom: {btc_dom:.1f}%, MC change: {mc_change:.2f}%, "
                      f"Stablecoin ratio: {stablecoin_ratio:.1f}%")

        except Exception as e:
            log.debug(f"CoinGecko global fetch error: {e}")

    # ── Funding rate + OI from Binance ────────────────────────────────────────

    def _fetch_funding_oi(self) -> None:
        if not _REQUESTS:
            return
        try:
            # Funding rates
            resp = requests.get(
                "https://fapi.binance.com/fapi/v1/premiumIndex",
                timeout=10,
            )
            if resp.status_code == 200:
                funding_data = resp.json()
                rates = {}
                for item in funding_data:
                    sym = item.get("symbol", "")
                    if sym.endswith("USDT"):
                        rates[sym] = float(item.get("lastFundingRate", 0))

                avg_rate = float(sum(rates.values()) / len(rates)) if rates else 0.0
                with self._lock:
                    self._symbol_funding   = rates
                    self._avg_funding_rate = avg_rate

        except Exception as e:
            log.debug(f"Funding rate fetch error: {e}")

        try:
            # Open Interest
            top_symbols = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT",
                           "ADAUSDT", "AVAXUSDT", "DOGEUSDT", "LINKUSDT"]
            oi_change_sum = 0.0
            oi_count = 0
            for sym in top_symbols:
                try:
                    resp = requests.get(
                        f"https://fapi.binance.com/fapi/v1/openInterest?symbol={sym}",
                        timeout=5,
                    )
                    if resp.status_code == 200:
                        oi = float(resp.json().get("openInterest", 0))
                        prev = self._prev_oi.get(sym, oi)
                        if prev > 0:
                            oi_change = (oi - prev) / prev
                            oi_change_sum += oi_change
                            oi_count += 1
                        self._prev_oi[sym] = oi
                except Exception:
                    pass

            oi_trend = oi_change_sum / oi_count if oi_count > 0 else 0.0
            with self._lock:
                self._oi_trend = oi_trend

        except Exception as e:
            log.debug(f"OI fetch error: {e}")

    # ── Composite macro score ─────────────────────────────────────────────────

    def _compute_macro_score(self) -> None:
        """
        Combine all signals into a single macro score.
        Positive = bullish macro environment.
        Negative = bearish macro environment.
        """
        import numpy as np

        with self._lock:
            fg_value      = self._fear_greed.get("value", 50)
            btc_dom       = self._btc_dominance
            mc_change     = self._market_cap_change
            avg_funding   = self._avg_funding_rate
            oi_trend      = self._oi_trend
            stable_ratio  = self._stablecoin_ratio

        signals = []

        # 1. Fear & Greed: extreme fear = contrarian buy, extreme greed = contrarian sell
        #    For trend-following: high = bull, low = bear
        fg_score = (fg_value - 50) / 50.0   # -1 to +1
        signals.append(("fear_greed", fg_score, 0.25))

        # 2. Market cap 24h change: positive = bullish
        mc_score = float(np.tanh(mc_change / 5))  # normalize large moves
        signals.append(("market_cap", mc_score, 0.20))

        # 3. BTC dominance: falling BTC dominance = alt season (bullish for alts)
        #    Rising BTC dom = risk-off (bearish for alts)
        #    Neutral around 50%
        btc_dom_score = -(btc_dom - 50) / 50.0 * 0.5   # slight bearish for high BTC dom
        signals.append(("btc_dom", btc_dom_score, 0.10))

        # 4. Funding rate: very positive = crowded long = risky (bearish signal)
        #    very negative = crowded short = contrarian bullish
        #    Typical range: -0.001 to +0.001 per 8h
        fr_score = -float(np.tanh(avg_funding * 2000))  # high positive funding → bearish signal
        signals.append(("funding", fr_score, 0.20))

        # 5. OI trend: growing OI with positive mc_change = strong bull trend
        if mc_change > 0:
            oi_score = min(1.0, oi_trend * 20)
        else:
            oi_score = max(-1.0, oi_trend * 20)
        signals.append(("oi", oi_score, 0.15))

        # 6. Stablecoin ratio: high stablecoin % = dry powder waiting to buy (bullish)
        #    typical range 5-15% of market cap
        stable_score = float(np.tanh((stable_ratio - 10) / 5))
        signals.append(("stablecoin", stable_score, 0.10))

        # Weighted sum
        total_weight = sum(w for _, _, w in signals)
        macro = sum(s * w for _, s, w in signals) / total_weight if total_weight > 0 else 0.0
        macro = float(max(-1.0, min(1.0, macro)))

        with self._lock:
            self._macro_score   = macro
            self._last_updated  = datetime.now(timezone.utc)

        log.debug(f"Macro score: {macro:.3f} | FG={fg_value} dom={btc_dom:.1f}% "
                  f"mc_chg={mc_change:.1f}% fr={avg_funding:.4f}")

        # Save to DB
        try:
            save_sentiment(
                source="onchain",
                symbol=None,
                score=macro,
                details={
                    "fear_greed": fg_value,
                    "btc_dominance": btc_dom,
                    "market_cap_change": mc_change,
                    "avg_funding_rate": avg_funding,
                    "oi_trend": oi_trend,
                    "signals": {n: s for n, s, _ in signals},
                },
            )
        except Exception:
            pass

    # ── Interpretation helpers ─────────────────────────────────────────────────

    def is_extreme_fear(self) -> bool:
        with self._lock:
            return self._fear_greed.get("value", 50) <= 20

    def is_extreme_greed(self) -> bool:
        with self._lock:
            return self._fear_greed.get("value", 50) >= 80

    def is_bullish_macro(self, threshold: float = 0.2) -> bool:
        return self._macro_score >= threshold

    def is_bearish_macro(self, threshold: float = -0.2) -> bool:
        return self._macro_score <= threshold

    def get_sentiment_for_strategy(self) -> Dict:
        """
        Returns a standardized dict for OnChainSignalStrategy consumption.
        """
        with self._lock:
            fg = self._fear_greed.get("value", 50)
            return {
                "macro_score":       self._macro_score,
                "fear_greed":        fg,
                "fear_greed_label":  self._fear_greed.get("classification", "Neutral"),
                "is_extreme_fear":   fg <= 20,
                "is_extreme_greed":  fg >= 80,
                "is_bull_macro":     self._macro_score >= 0.2,
                "is_bear_macro":     self._macro_score <= -0.2,
                "avg_funding":       self._avg_funding_rate,
                "oi_trend":          self._oi_trend,
                "btc_dominance":     self._btc_dominance,
                "market_cap_change": self._market_cap_change,
            }


# Module-level singleton
_onchain_instance: Optional[OnChainAnalyzer] = None
_onchain_lock = threading.Lock()


def get_onchain_analyzer() -> OnChainAnalyzer:
    global _onchain_instance
    with _onchain_lock:
        if _onchain_instance is None:
            _onchain_instance = OnChainAnalyzer()
    return _onchain_instance
