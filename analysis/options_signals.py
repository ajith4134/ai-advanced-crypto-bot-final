"""
Options Market Signals — Deribit Integration
==============================================
Options markets carry information that spot/futures markets don't:
  - Options traders are sophisticated — they pay for protection and speculation
  - Implied Volatility (IV) is the market's FORECAST of future vol
  - GEX (Gamma Exposure) forces market makers to hedge in predictable ways
  - Skew reveals whether smart money is positioned for crashes or rallies

Key signals:

1. PUT/CALL RATIO (PCR)
   High PCR (>1.5): more puts than calls → bearish sentiment
   Low PCR (<0.5):  more calls than puts → bullish sentiment
   Extreme PCR (>2.0 or <0.3): contrarian signal (crowded positioning)

2. IMPLIED VOLATILITY (IV) vs REALIZED VOLATILITY (RV)
   IV > RV: options are expensive → vol sellers win → fade big moves
   IV < RV: options are cheap → vol buyers win → expect breakout
   IV percentile rank: where is current IV vs last year? (0=cheap, 100=expensive)

3. IV SKEW (25-delta risk reversal)
   25δ put IV - 25δ call IV = skew
   Negative skew: puts more expensive → market fears crash
   Positive skew: calls more expensive → market fears squeeze
   Crypto typically has negative skew (fear of crashes is structurally priced)

4. GAMMA EXPOSURE (GEX)
   GEX = ∑ (open_interest × gamma × spot_price²)  [by strike]
   Positive GEX: market makers are long gamma → they BUY dips, SELL rallies
                 → dampens volatility → mean reversion regime
   Negative GEX: market makers are short gamma → they SELL dips, BUY rallies
                 → amplifies volatility → trending regime, DANGEROUS

5. MAX PAIN
   The strike price where the most options expire worthless
   Price gravitates toward max pain near expiry (pin risk)

Uses Deribit public API (no auth needed for market data).
"""
import numpy as np
import pandas as pd
import threading
import time
import json
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Optional, Tuple
from pathlib import Path
from collections import defaultdict

from core.logger import get_logger
from core import config_manager as cfg

log = get_logger("options_signals")

try:
    import requests
    _REQUESTS = True
except ImportError:
    _REQUESTS = False

try:
    from scipy.stats import norm
    from scipy.optimize import brentq
    _SCIPY = True
except ImportError:
    _SCIPY = False

_CACHE_DIR = Path("storage/options_cache")
_CACHE_DIR.mkdir(parents=True, exist_ok=True)

DERIBIT_BASE = "https://www.deribit.com/api/v2"


# ── Black-Scholes utilities ───────────────────────────────────────────────────

def bs_call_price(S: float, K: float, T: float, r: float, sigma: float) -> float:
    """Black-Scholes call option price."""
    if not _SCIPY or T <= 0 or sigma <= 0:
        return max(0.0, S - K)
    d1 = (np.log(S/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)
    return float(S * norm.cdf(d1) - K * np.exp(-r*T) * norm.cdf(d2))


def bs_put_price(S: float, K: float, T: float, r: float, sigma: float) -> float:
    """Black-Scholes put option price."""
    if not _SCIPY or T <= 0 or sigma <= 0:
        return max(0.0, K - S)
    d1 = (np.log(S/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)
    return float(K * np.exp(-r*T) * norm.cdf(-d2) - S * norm.cdf(-d1))


def bs_gamma(S: float, K: float, T: float, r: float, sigma: float) -> float:
    """Black-Scholes gamma (∂²V/∂S²)."""
    if not _SCIPY or T <= 0 or sigma <= 0:
        return 0.0
    d1 = (np.log(S/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    return float(norm.pdf(d1) / (S * sigma * np.sqrt(T)))


def bs_delta_call(S: float, K: float, T: float, r: float, sigma: float) -> float:
    """Black-Scholes delta for call."""
    if not _SCIPY or T <= 0 or sigma <= 0:
        return 0.5
    d1 = (np.log(S/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    return float(norm.cdf(d1))


def implied_vol(market_price: float, S: float, K: float, T: float,
                r: float, option_type: str = "call",
                tol: float = 1e-6, max_iter: int = 100) -> Optional[float]:
    """
    Compute implied volatility via Brent's method.
    Returns None if no solution found.
    """
    if not _SCIPY or T <= 0 or market_price <= 0:
        return None

    price_fn = bs_call_price if option_type == "call" else bs_put_price

    def objective(sigma):
        return price_fn(S, K, T, r, sigma) - market_price

    try:
        # Check bounds
        low_val  = objective(1e-6)
        high_val = objective(5.0)
        if low_val * high_val > 0:
            return None
        return float(brentq(objective, 1e-6, 5.0, xtol=tol, maxiter=max_iter))
    except Exception:
        return None


# ── Deribit API Client ────────────────────────────────────────────────────────

class DeribitClient:
    """
    Fetches options market data from Deribit public API.
    No authentication required for market data.
    """

    def __init__(self, cache_ttl: float = 300.0):
        self._cache:    Dict[str, Tuple[float, any]] = {}
        self._cache_ttl = cache_ttl
        self._lock      = threading.Lock()

    def _get(self, method: str, params: Dict = None) -> Optional[Dict]:
        """Make a GET request to Deribit API."""
        if not _REQUESTS:
            return None

        cache_key = f"{method}_{json.dumps(params or {}, sort_keys=True)}"
        with self._lock:
            if cache_key in self._cache:
                ts, data = self._cache[cache_key]
                if time.time() - ts < self._cache_ttl:
                    return data

        try:
            url    = f"{DERIBIT_BASE}/public/{method}"
            resp   = requests.get(url, params=params, timeout=8)
            if resp.status_code == 200:
                data = resp.json().get("result")
                with self._lock:
                    self._cache[cache_key] = (time.time(), data)
                return data
        except Exception as e:
            log.debug(f"Deribit API error ({method}): {e}")
        return None

    def get_instruments(self, currency: str = "BTC",
                         kind: str = "option") -> List[Dict]:
        """Get all active options instruments."""
        result = self._get("get_instruments", {
            "currency": currency,
            "kind":     kind,
            "expired":  False,
        })
        return result or []

    def get_book_summary(self, currency: str = "BTC") -> List[Dict]:
        """Get summary for all options (IV, OI, volume, etc.)."""
        result = self._get("get_book_summary_by_currency", {
            "currency": currency,
            "kind":     "option",
        })
        return result or []

    def get_index_price(self, index_name: str = "btc_usd") -> float:
        """Get current index price."""
        result = self._get("get_index_price", {"index_name": index_name})
        if result:
            return float(result.get("index_price", 0))
        return 0.0

    def get_ticker(self, instrument_name: str) -> Optional[Dict]:
        """Get detailed ticker for a specific option."""
        return self._get("ticker", {"instrument_name": instrument_name})

    def get_volatility_index(self, currency: str = "BTC") -> Optional[Dict]:
        """Get Deribit Volatility Index (DVOL) — similar to VIX for crypto."""
        return self._get("get_volatility_index_data", {
            "currency":    currency,
            "start_timestamp": int((datetime.now() - timedelta(hours=24)).timestamp() * 1000),
            "end_timestamp":   int(datetime.now().timestamp() * 1000),
            "resolution": "3600",
        })


# ── IV Surface Builder ────────────────────────────────────────────────────────

class IVSurface:
    """
    Builds the implied volatility surface from Deribit options data.
    IV surface: IV as function of (strike, expiry).
    """

    def __init__(self):
        self._surface: Dict[str, Dict[float, float]] = {}  # expiry → {strike: iv}
        self._spot    = 0.0
        self._updated = None

    def build(self, instruments: List[Dict], book_summaries: List[Dict],
               spot: float) -> None:
        """Build IV surface from instrument data."""
        self._spot = spot
        summary_by_name = {s["instrument_name"]: s for s in book_summaries
                           if s.get("instrument_name")}

        self._surface = defaultdict(dict)

        for inst in instruments:
            name    = inst.get("instrument_name", "")
            expiry  = inst.get("expiration_timestamp", 0)
            strike  = float(inst.get("strike", 0))
            opt_type = inst.get("option_type", "call")

            if not name or strike <= 0 or expiry <= 0:
                continue

            summary = summary_by_name.get(name, {})
            iv      = summary.get("mark_iv")

            if iv is not None and iv > 0:
                expiry_dt = datetime.fromtimestamp(expiry / 1000, tz=timezone.utc)
                expiry_key = expiry_dt.strftime("%Y-%m-%d")
                key = (expiry_key, opt_type)
                self._surface[key][strike] = float(iv) / 100   # convert % to decimal

        self._updated = datetime.now(timezone.utc)

    def get_atm_iv(self, expiry_key: str, option_type: str = "call") -> Optional[float]:
        """Get ATM implied vol for a given expiry."""
        surface = self._surface.get((expiry_key, option_type), {})
        if not surface or self._spot <= 0:
            return None
        # Find strike closest to spot
        closest = min(surface.keys(), key=lambda k: abs(k - self._spot))
        return surface.get(closest)

    def get_25delta_iv(self, expiry_key: str,
                        option_type: str = "put") -> Optional[float]:
        """
        Get IV at roughly 25-delta strike.
        For puts: strike below spot, for calls: strike above spot.
        Approximate: 25-delta strike ≈ spot * exp(-0.5 * sigma * T)
        """
        surface = self._surface.get((expiry_key, option_type), {})
        if not surface or self._spot <= 0:
            return None

        strikes = sorted(surface.keys())
        if option_type == "put":
            # 25-delta put ≈ 90% of spot (rough approximation)
            target = self._spot * 0.90
        else:
            target = self._spot * 1.10

        closest = min(strikes, key=lambda k: abs(k - target))
        return surface.get(closest)

    def get_skew(self, expiry_key: str) -> Optional[float]:
        """
        25-delta risk reversal: put_iv_25d - call_iv_25d
        Negative = puts more expensive = crash protection demanded = bearish bias
        """
        put_25d  = self.get_25delta_iv(expiry_key, "put")
        call_25d = self.get_25delta_iv(expiry_key, "call")
        if put_25d is None or call_25d is None:
            return None
        return float(put_25d - call_25d)

    def get_term_structure(self) -> Dict[str, float]:
        """ATM IV by expiry (term structure)."""
        result = {}
        for (expiry, opt_type), strikes in self._surface.items():
            if opt_type != "call":
                continue
            atm_iv = self.get_atm_iv(expiry, "call")
            if atm_iv is not None:
                result[expiry] = atm_iv
        return dict(sorted(result.items()))


# ── Options Signal Generator ──────────────────────────────────────────────────

class OptionsSignalGenerator:
    """
    Computes all options-derived signals from Deribit data.
    Runs as a background thread, caches results for consumption by strategies.
    """

    def __init__(self, currency: str = "BTC", update_interval: float = 600.0):
        self._currency   = currency
        self._interval   = update_interval
        self._client     = DeribitClient(cache_ttl=300.0)
        self._iv_surface = IVSurface()
        self._signals:   Dict = {}
        self._running    = False
        self._thread:    Optional[threading.Thread] = None
        self._lock       = threading.Lock()

    def start(self) -> None:
        self._running = True
        self._thread  = threading.Thread(
            target=self._update_loop, daemon=True, name="options-signals")
        self._thread.start()
        log.info(f"Options signal generator started ({self._currency})")

    def stop(self) -> None:
        self._running = False

    def _update_loop(self) -> None:
        while self._running:
            try:
                self._update_signals()
            except Exception as e:
                log.debug(f"Options update error: {e}")
            time.sleep(self._interval)

    def _update_signals(self) -> None:
        """Fetch all options data and compute signals."""
        currency    = self._currency
        index_name  = f"{currency.lower()}_usd"

        spot        = self._client.get_index_price(index_name)
        instruments = self._client.get_instruments(currency)
        book        = self._client.get_book_summary(currency)

        if not instruments or not book or spot <= 0:
            log.debug(f"Options data unavailable for {currency}")
            return

        # Build IV surface
        self._iv_surface.build(instruments, book, spot)

        # ── Put/Call Ratio ─────────────────────────────────────────────────
        put_oi    = sum(b.get("open_interest", 0) for b in book
                        if "P" in b.get("instrument_name", ""))
        call_oi   = sum(b.get("open_interest", 0) for b in book
                        if "C" in b.get("instrument_name", ""))
        put_vol   = sum(b.get("volume", 0) for b in book
                        if "P" in b.get("instrument_name", ""))
        call_vol  = sum(b.get("volume", 0) for b in book
                        if "C" in b.get("instrument_name", ""))

        pcr_oi  = put_oi / max(call_oi, 1)
        pcr_vol = put_vol / max(call_vol, 1)

        # ── ATM IV ────────────────────────────────────────────────────────
        term_structure = self._iv_surface.get_term_structure()
        near_expiry    = sorted(term_structure.keys())[0] if term_structure else None
        atm_iv         = term_structure.get(near_expiry, 0.7)

        # ── IV Skew ───────────────────────────────────────────────────────
        skew = self._iv_surface.get_skew(near_expiry) if near_expiry else None

        # ── GEX (Gamma Exposure) ──────────────────────────────────────────
        gex = self._compute_gex(instruments, book, spot)

        # ── Max Pain ──────────────────────────────────────────────────────
        max_pain = self._compute_max_pain(instruments, book, spot)

        # ── Signal interpretation ─────────────────────────────────────────
        # Bullish conditions:
        #   - PCR > 1.5 (contrarian: too many puts = crowded short)
        #   - GEX > 0 (market makers buy dips)
        #   - Skew becoming less negative (fear receding)
        # Bearish conditions:
        #   - PCR < 0.5 (crowded long)
        #   - GEX < 0 (market makers sell dips = amplify crash)
        #   - Skew very negative (crash protection expensive)

        bias_score = 0.0   # positive = bullish, negative = bearish

        # PCR signal (contrarian)
        if pcr_oi > 1.5:
            bias_score += 0.3    # extreme puts = crowded short = contrarian buy
        elif pcr_oi < 0.5:
            bias_score -= 0.3    # extreme calls = crowded long = contrarian sell
        elif pcr_oi > 1.0:
            bias_score += 0.1
        else:
            bias_score -= 0.1

        # GEX signal
        if gex > 0:
            bias_score += 0.2    # positive GEX = MMs buy dips = mean reversion
        elif gex < 0:
            bias_score -= 0.3    # negative GEX = dangerous, amplifies moves

        # Skew signal
        if skew is not None:
            if skew > 0:
                bias_score -= 0.2  # positive skew = calls expensive = sentiment too bullish
            elif skew < -0.10:
                bias_score += 0.1  # very negative skew = extreme fear, often bottom

        # IV level signal
        # Classify IV as low/medium/high vs historical
        iv_signal = 0.0
        if atm_iv < 0.50:
            iv_signal = -0.1  # low IV = complacency = often precedes drops
        elif atm_iv > 1.20:
            iv_signal = 0.2   # very high IV = fear = often at bottoms
        bias_score += iv_signal

        with self._lock:
            self._signals = {
                "currency":        currency,
                "spot":            spot,
                "pcr_oi":          float(pcr_oi),
                "pcr_volume":      float(pcr_vol),
                "atm_iv":          float(atm_iv),
                "atm_iv_pct":      float(atm_iv * 100),
                "skew":            float(skew) if skew is not None else None,
                "skew_pct":        float(skew * 100) if skew is not None else None,
                "gex":             float(gex),
                "gex_sign":        "positive" if gex > 0 else "negative",
                "max_pain":        float(max_pain) if max_pain else None,
                "bias_score":      float(np.clip(bias_score, -1, 1)),
                "bias":            "bullish" if bias_score > 0.2 else
                                   "bearish" if bias_score < -0.2 else "neutral",
                "term_structure":  term_structure,
                "put_oi":          float(put_oi),
                "call_oi":         float(call_oi),
                "n_instruments":   len(instruments),
                "updated":         datetime.now(timezone.utc).isoformat(),
                "interpretation":  self._interpret(bias_score, pcr_oi, gex, skew, atm_iv),
            }

        log.info(f"Options signals updated: {currency} "
                 f"PCR={pcr_oi:.2f} IV={atm_iv*100:.1f}% "
                 f"GEX={'POS' if gex > 0 else 'NEG'} bias={bias_score:+.2f}")

    def _compute_gex(self, instruments: List[Dict],
                      book: List[Dict], spot: float) -> float:
        """
        Compute Gamma Exposure (GEX).
        GEX = ∑ OI_i × Gamma_i × Spot² × contract_size × sign
        sign: +1 for calls (dealers long gamma), -1 for puts (dealers short gamma)
        """
        if spot <= 0:
            return 0.0

        gex_total = 0.0
        book_by_name = {b.get("instrument_name"): b for b in book}

        for inst in instruments:
            name    = inst.get("instrument_name", "")
            strike  = float(inst.get("strike", 0))
            opt_type = inst.get("option_type", "call")
            expiry  = inst.get("expiration_timestamp", 0)

            if strike <= 0 or expiry <= 0:
                continue

            T = max(0, (expiry / 1000 - time.time())) / (365 * 86400)
            if T <= 0:
                continue

            bk = book_by_name.get(name, {})
            oi = float(bk.get("open_interest", 0))
            iv = float(bk.get("mark_iv", 70)) / 100

            if oi <= 0 or iv <= 0:
                continue

            gamma = bs_gamma(spot, strike, T, r=0.0, sigma=iv)
            sign  = 1 if opt_type == "call" else -1
            gex_total += sign * oi * gamma * spot**2 * 0.01  # normalize

        return float(gex_total)

    def _compute_max_pain(self, instruments: List[Dict],
                           book: List[Dict], spot: float) -> Optional[float]:
        """
        Max pain: strike where total option payout at expiry is minimized.
        Market makers benefit most when price expires at max pain.
        """
        if not instruments:
            return None

        book_by_name = {b.get("instrument_name"): b for b in book}

        # Group by expiry, use nearest
        expiries = sorted(set(i.get("expiration_timestamp", 0)
                              for i in instruments if i.get("expiration_timestamp")))
        if not expiries:
            return None
        near_expiry = expiries[0]

        near_insts = [i for i in instruments
                      if i.get("expiration_timestamp") == near_expiry]

        strikes = sorted(set(float(i.get("strike", 0)) for i in near_insts
                             if i.get("strike")))
        if not strikes:
            return None

        # For each candidate strike, compute total payout
        pain = {}
        for test_strike in strikes:
            total_payout = 0.0
            for inst in near_insts:
                strike   = float(inst.get("strike", 0))
                opt_type = inst.get("option_type", "call")
                bk       = book_by_name.get(inst.get("instrument_name", ""), {})
                oi       = float(bk.get("open_interest", 0))

                if opt_type == "call" and test_strike < strike:
                    total_payout += oi * (test_strike - strike)   # calls in the money
                elif opt_type == "put" and test_strike > strike:
                    total_payout += oi * (strike - test_strike)   # puts in the money

            pain[test_strike] = total_payout

        if not pain:
            return None

        # Max pain = strike with MINIMUM total payout to option holders
        return float(min(pain, key=pain.get))

    def _interpret(self, bias: float, pcr: float, gex: float,
                   skew: Optional[float], iv: float) -> str:
        parts = []
        if pcr > 1.5:
            parts.append(f"PCR={pcr:.2f} (extreme puts → contrarian bullish)")
        elif pcr < 0.5:
            parts.append(f"PCR={pcr:.2f} (extreme calls → contrarian bearish)")
        else:
            parts.append(f"PCR={pcr:.2f} (neutral)")

        parts.append(f"GEX={'positive (MMs buy dips)' if gex > 0 else 'negative (MMs amplify moves)'}")

        if skew is not None:
            parts.append(f"Skew={skew*100:.1f}% ({'crash fear' if skew < -0.05 else 'rally fear' if skew > 0.05 else 'neutral'})")

        parts.append(f"ATM IV={iv*100:.0f}% ({'cheap' if iv < 0.5 else 'expensive' if iv > 1.0 else 'normal'})")
        return " | ".join(parts)

    # ── Public API ──────────────────────────────────────────────────────────

    def get_signals(self) -> Dict:
        with self._lock:
            return dict(self._signals)

    def get_bias_score(self) -> float:
        """Returns bias score from -1 (bearish) to +1 (bullish)."""
        return self.get_signals().get("bias_score", 0.0)

    def get_gex(self) -> float:
        return self.get_signals().get("gex", 0.0)

    def get_iv(self) -> float:
        return self.get_signals().get("atm_iv", 0.7)

    def get_pcr(self) -> float:
        return self.get_signals().get("pcr_oi", 1.0)

    def get_status(self) -> Dict:
        s = self.get_signals()
        return {
            "currency":    self._currency,
            "running":     self._running,
            "last_update": s.get("updated"),
            "bias":        s.get("bias", "neutral"),
            "iv_pct":      s.get("atm_iv_pct", 0),
            "pcr":         s.get("pcr_oi", 1.0),
            "gex_sign":    s.get("gex_sign", "unknown"),
        }


# ── ETH Options (secondary signal) ───────────────────────────────────────────

class MultiCurrencyOptionsMonitor:
    """
    Monitors options for BTC and ETH.
    ETH options often lead BTC in terms of risk-off signals.
    """

    def __init__(self):
        self._btc = OptionsSignalGenerator("BTC", update_interval=600)
        self._eth = OptionsSignalGenerator("ETH", update_interval=600)

    def start(self) -> None:
        self._btc.start()
        time.sleep(30)   # stagger to avoid rate limits
        self._eth.start()
        log.info("Multi-currency options monitor started (BTC + ETH)")

    def stop(self) -> None:
        self._btc.stop()
        self._eth.stop()

    def get_combined_bias(self) -> Dict:
        """
        Combine BTC and ETH options signals.
        ETH leading BTC is particularly informative.
        """
        btc = self._btc.get_signals()
        eth = self._eth.get_signals()

        btc_bias = float(btc.get("bias_score", 0.0))
        eth_bias = float(eth.get("bias_score", 0.0))

        # Weighted average: BTC has more weight (more liquid options)
        combined = 0.6 * btc_bias + 0.4 * eth_bias

        # ETH leading signal: if ETH and BTC diverge, ETH is usually right
        eth_leading = (abs(eth_bias) > abs(btc_bias) + 0.1 and
                       np.sign(eth_bias) != np.sign(btc_bias))

        return {
            "btc_bias":       btc_bias,
            "eth_bias":       eth_bias,
            "combined_bias":  float(combined),
            "eth_leading":    eth_leading,
            "overall_bias":   "bullish" if combined > 0.2 else
                              "bearish" if combined < -0.2 else "neutral",
            "btc_iv":         btc.get("atm_iv_pct", 0),
            "eth_iv":         eth.get("atm_iv_pct", 0),
            "btc_pcr":        btc.get("pcr_oi", 1.0),
            "btc_gex_sign":   btc.get("gex_sign", "unknown"),
            "btc_skew":       btc.get("skew_pct"),
            "btc_max_pain":   btc.get("max_pain"),
        }

    def get_btc(self) -> OptionsSignalGenerator:
        return self._btc

    def get_eth(self) -> OptionsSignalGenerator:
        return self._eth


# ── Module singleton ──────────────────────────────────────────────────────────

_options_monitor: Optional[MultiCurrencyOptionsMonitor] = None
_opt_lock = threading.Lock()


def get_options_monitor() -> MultiCurrencyOptionsMonitor:
    global _options_monitor
    with _opt_lock:
        if _options_monitor is None:
            _options_monitor = MultiCurrencyOptionsMonitor()
    return _options_monitor
