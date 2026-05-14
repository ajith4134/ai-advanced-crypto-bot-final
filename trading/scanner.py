"""
Symbol Scanner — continuously scans all Binance USDT-M Futures symbols
and ranks them by composite score to identify the best trading opportunities.

Scoring components:
  1. Trend strength (ADX score)
  2. Volatility opportunity (ATR percentile)
  3. Volume confirmation (relative volume)
  4. Momentum score (RSI position, ROC)
  5. AI confidence (if models loaded)
  6. Sentiment score
  7. Order book imbalance
  8. Funding rate favorability
  9. Pattern detection bonus
  10. Historical performance of this symbol
"""
import time
import threading
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed, TimeoutError

from data.binance_client import get_futures_symbols, get_klines
from data.market_data import (get_ohlcv, get_multi_timeframe, get_futures_extras,
                               get_orderbook_features, get_ticker_stats, calculate_atr)
from analysis.indicators import compute_all
from analysis.signal_processor import enrich_dataframe, get_hmm
from analysis.patterns import get_all_patterns
from core.logger import get_logger
from core import config_manager as cfg

log = get_logger("scanner")


class SymbolScore:
    """Composite score for one symbol at one scan cycle."""

    def __init__(self, symbol: str):
        self.symbol        = symbol
        self.total_score   = 0.0
        self.components    = {}
        self.regime        = "unknown"
        self.trend_dir     = 0        # 1=up, -1=down, 0=neutral
        self.adx           = 0.0
        self.atr_pct       = 0.0
        self.rel_volume    = 1.0
        self.rsi           = 50.0
        self.funding_rate  = 0.0
        self.ob_imbalance  = 0.0
        self.volume_24h    = 0.0
        self.change_24h    = 0.0
        self.patterns_found = []
        self.df: Optional[pd.DataFrame] = None
        self.mtf_data: Optional[Dict] = None
        self.extras: Optional[Dict] = None
        self.scan_ts: float = 0.0   # unix timestamp when this score was computed

    def __repr__(self):
        return (f"SymbolScore({self.symbol}: score={self.total_score:.2f} "
                f"regime={self.regime} dir={self.trend_dir})")


class SymbolScanner:
    """
    Scans all available futures symbols, computes composite scores,
    and returns a ranked list for the trading engine to act on.
    """

    # Major liquid coins that always produce reliable technical signals.
    # Limited to 2 (BTC + ETH) — previously 4 caused BTC-correlated cluster.
    _GUARANTEED_SYMBOLS: List[str] = ["BTCUSDT", "ETHUSDT"]

    # Sector map: symbol → sector label.
    # Used to diversify the top-N list across uncorrelated market segments.
    # Symbols not listed fall into "other" and compete freely.
    _SECTOR_MAP: Dict[str, str] = {
        # Layer-1 blockchains
        "BTCUSDT": "l1", "ETHUSDT": "l1", "SOLUSDT": "l1", "BNBUSDT": "l1",
        "AVAXUSDT": "l1", "DOTUSDT": "l1", "ATOMUSDT": "l1", "NEARUSDT": "l1",
        "APTUSDT": "l1", "SUIUSDT": "l1", "SEIUSDT": "l1", "TONUSDT": "l1",
        "ALGOUSDT": "l1", "EGLDUSDT": "l1", "FTMUSDT": "l1", "ONEUSDT": "l1",
        # DeFi / DEX
        "UNIUSDT": "defi", "AAVEUSDT": "defi", "COMPUSDT": "defi",
        "MKRUSDT": "defi", "CRVUSDT": "defi", "SNXUSDT": "defi",
        "SUSHIUSDT": "defi", "BALUSDT": "defi", "YFIUSDT": "defi",
        "DYDXUSDT": "defi", "GMXUSDT": "defi", "INJUSDT": "defi",
        "JUPUSDT": "defi", "RNDRUSDT": "defi",
        # Layer-2 / Scaling
        "MATICUSDT": "l2", "ARBUSDT": "l2", "OPUSDT": "l2",
        "STRKUSDT": "l2", "ZKUSDT": "l2", "SCROLLUSDT": "l2",
        "IMXUSDT": "l2", "METISUSDT": "l2", "MANTAUSDT": "l2",
        # Oracle / Infrastructure
        "LINKUSDT": "infra", "BANDUSDT": "infra", "APIUSDT": "infra",
        "FILUSDT": "infra", "ARUSDT": "infra", "STORJUSDT": "infra",
        "GRTUSDT": "infra", "OCEANUSDT": "infra", "FETUSDT": "infra",
        # Gaming / Metaverse
        "AXSUSDT": "gaming", "SANDUSDT": "gaming", "MANAUSDT": "gaming",
        "GALAUSDT": "gaming", "ILVUSDT": "gaming", "GMTUSDT": "gaming",
        "CFXUSDT": "gaming", "BEAMUSDT": "gaming", "RONUSDT": "gaming",
        # AI / Data tokens
        "FETUSDT": "ai", "AGIXUSDT": "ai", "OCEANUSDT": "ai",
        "WORLDCOINUSDT": "ai", "TAOUSUSDT": "ai", "AIUSDT": "ai",
        # Large-cap alts (high liquidity, reliable signals)
        "XRPUSDT": "largecap", "ADAUSDT": "largecap", "LTCUSDT": "largecap",
        "TRXUSDT": "largecap", "ETCUSDT": "largecap", "BCHUSDT": "largecap",
        "XLMUSDT": "largecap", "VETUSDT": "largecap", "EOSUSDT": "largecap",
        # Meme / High-beta
        "DOGEUSDT": "meme", "SHIBUSDT": "meme", "PEPEUSDT": "meme",
        "FLOKIUSDT": "meme", "BONKUSDT": "meme", "WIFUSDT": "meme",
        "BOMEUSDT": "meme", "MEMEUSDT": "meme",
    }

    # Target slots per sector when building diversified top-N list.
    # Total guaranteed ≤ sum of all sector caps; remainder filled by score rank.
    _SECTOR_SLOTS: Dict[str, int] = {
        "l1":       5,
        "defi":     4,
        "l2":       3,
        "largecap": 3,
        "infra":    2,
        "gaming":   2,
        "ai":       2,
        "meme":     2,
        "other":    7,   # everything else competes for these slots
    }

    def __init__(self):
        self._lock          = threading.Lock()
        self._all_symbols:  List[str] = []
        self._ranked:       List[SymbolScore] = []
        self._last_scan:    float = 0.0
        self._scan_interval = cfg.get("scanner.scan_interval_seconds", 120)
        self._top_n         = cfg.get("scanner.top_n_symbols", 30)
        self._min_volume    = cfg.get("scanner.min_volume_usdt_24h", 5_000_000)
        self._blacklist     = set(cfg.get("scanner.blacklist", []))
        # On Linux servers (4+ vCPU) use 16 workers — IO-bound scoring handles threads well.
        # Default was 6 to prevent CPU spikes on Windows with its heavier context switching.
        self._max_workers   = cfg.get("scanner.max_workers", 16)
        self._running       = False
        self._scan_thread:  Optional[threading.Thread] = None
        self._symbol_history: Dict[str, List[float]] = {}  # recent per-trade PnL
        self._bulk_ticker_cache: Dict[str, Dict] = {}      # pre-fetched all tickers

        # Seed symbol_history + blacklist from DB so past session data is used
        self._seed_from_db()

    def _seed_from_db(self) -> None:
        """Load historical symbol performance from DB to seed blacklist on startup."""
        try:
            from database.db_manager import get_closed_trades
            trades = get_closed_trades(mode="paper", limit=2000)
            from collections import defaultdict
            per_sym: dict = defaultdict(list)
            for t in trades:
                sym = t.get("symbol")
                pnl = t.get("pnl_pct")
                if sym and pnl is not None:
                    per_sym[sym].append(float(pnl))
            for sym, hist in per_sym.items():
                self._symbol_history[sym] = hist[-50:]
                # Raised threshold from 8→20 trades and 30%→25% WR.
                # 8 trades during a market crash is not enough evidence —
                # the crash WR contaminates the blacklist with good coins.
                if len(hist) >= 20:
                    wr = sum(1 for p in hist if p > 0) / len(hist)
                    if wr < 0.25:
                        self._blacklist.add(sym)
                        log.info(f"[seed] Auto-blacklisted {sym}: "
                                 f"{len(hist)} trades WR={wr*100:.1f}%")
        except Exception as e:
            log.debug(f"Scanner DB seed error: {e}")

    # ── Control ────────────────────────────────────────────────────────────────

    def start(self) -> None:
        self._running = True
        self._scan_thread = threading.Thread(target=self._scan_loop,
                                              daemon=True, name="scanner")
        self._scan_thread.start()
        log.info("Symbol scanner started")

    def stop(self) -> None:
        self._running = False
        log.info("Symbol scanner stopped")

    def get_top_symbols(self, n: Optional[int] = None) -> List[SymbolScore]:
        """
        Return top-n symbols using sector-balanced selection.

        Algorithm:
          1. Always include guaranteed symbols (BTC, ETH) — most liquid anchors.
          2. From remaining ranked symbols, pick top-K per sector per _SECTOR_SLOTS.
          3. Fill any remaining slots with globally highest-scoring symbols not yet picked.

        This prevents the previous behaviour where all 30 slots could be filled
        with BTC-correlated L1s during a bull run, giving zero diversification.
        """
        with self._lock:
            ranked = self._ranked.copy()
        n = n or self._top_n

        selected: List[SymbolScore] = []
        selected_syms: set = set()

        # Step 1: guaranteed anchors
        for s in ranked:
            if s.symbol in self._GUARANTEED_SYMBOLS:
                selected.append(s)
                selected_syms.add(s.symbol)

        # Step 2: sector-balanced fill
        sector_counts: Dict[str, int] = {k: 0 for k in self._SECTOR_SLOTS}
        for s in ranked:
            if s.symbol in selected_syms:
                continue
            if len(selected) >= n:
                break
            sector = self._SECTOR_MAP.get(s.symbol, "other")
            cap    = self._SECTOR_SLOTS.get(sector, self._SECTOR_SLOTS["other"])
            if sector_counts.get(sector, 0) < cap:
                selected.append(s)
                selected_syms.add(s.symbol)
                sector_counts[sector] = sector_counts.get(sector, 0) + 1

        # Step 3: fill any remaining slots with highest-scoring symbols (no sector constraint)
        if len(selected) < n:
            for s in ranked:
                if s.symbol not in selected_syms:
                    selected.append(s)
                    selected_syms.add(s.symbol)
                    if len(selected) >= n:
                        break

        return selected[:n]

    def get_symbol_score(self, symbol: str) -> Optional[SymbolScore]:
        with self._lock:
            for s in self._ranked:
                if s.symbol == symbol:
                    return s
        return None

    def force_scan(self) -> List[SymbolScore]:
        """Force an immediate scan and return results."""
        return self._run_scan()

    # ── Scan loop ──────────────────────────────────────────────────────────────

    def _scan_loop(self) -> None:
        while self._running:
            try:
                self._run_scan()
                time.sleep(self._scan_interval)
            except Exception as e:
                log.error(f"Scanner error: {e}")
                time.sleep(10)

    def _run_scan(self) -> List[SymbolScore]:
        start_t = time.time()

        # Refresh symbol list every 5 minutes
        if not self._all_symbols or (time.time() - self._last_scan > 300):
            try:
                self._all_symbols = self._get_tradeable_symbols()
                log.info(f"Scanner: {len(self._all_symbols)} symbols loaded")
            except Exception as e:
                log.error(f"Symbol list refresh failed: {e}")

        if not self._all_symbols:
            return []

        # Pre-fetch ALL tickers in ONE API call (weight=40 vs 558×1)
        self._bulk_ticker_cache = self._fetch_bulk_tickers()

        scores = []
        with ThreadPoolExecutor(max_workers=self._max_workers) as executor:
            futures = {executor.submit(self._score_symbol, sym): sym
                       for sym in self._all_symbols}
            for future in as_completed(futures, timeout=300):
                sym = futures[future]
                try:
                    score = future.result(timeout=20)
                    if score is not None and score.volume_24h >= self._min_volume:
                        scores.append(score)
                except TimeoutError:
                    log.debug(f"Timeout scoring {sym}")
                except Exception as e:
                    log.debug(f"Score error {sym}: {e}")

        # Sort by total score descending
        scores.sort(key=lambda s: s.total_score, reverse=True)

        with self._lock:
            self._ranked = scores
            self._last_scan = time.time()

        elapsed = time.time() - start_t
        log.info(f"Scan complete: {len(scores)} symbols scored in {elapsed:.1f}s. "
                 f"Top: {[s.symbol for s in scores[:5]]}")

        # Keep tick database and cross-exchange aggregator tracking the freshest top symbols
        top_syms = [s.symbol for s in scores[:10]]
        try:
            from data.tick_database import get_tick_subscriber
            get_tick_subscriber().update_symbols(top_syms)
        except Exception:
            pass
        try:
            from data.cross_exchange_orderbook import get_cross_exchange_aggregator
            get_cross_exchange_aggregator().update_symbols(top_syms)
        except Exception:
            pass

        return scores

    # ── Single symbol scoring ──────────────────────────────────────────────────

    def _score_symbol(self, symbol: str) -> Optional[SymbolScore]:
        score = SymbolScore(symbol)

        try:
            # Fetch primary timeframe data — catches invalid/delisted symbols
            df_raw = get_ohlcv(symbol, "15m", limit=200, futures=True)
            if df_raw is None or len(df_raw) < 50:
                return None
            # Sanity check: price must be > 0 and volume must be reasonable
            if float(df_raw["close"].iloc[-1]) <= 0:
                return None
            if float(df_raw["volume"].iloc[-5:].mean()) <= 0:
                return None

            df = compute_all(df_raw)
            df = enrich_dataframe(df)
            score.df = df

            last = df.iloc[-1]

            # Basic filters
            close = float(last["close"])
            if close <= 0:
                return None

        except Exception as e:
            log.debug(f"Data fetch error {symbol}: {e}")
            return None

        try:
            # ── 24h ticker stats — use pre-fetched bulk cache (no extra API call) ──
            ticker = self._bulk_ticker_cache.get(symbol, {})
            if not ticker:
                ticker = get_ticker_stats(symbol, futures=True)
            score.volume_24h = float(ticker.get("quote_volume_24h", 0))
            score.change_24h = float(ticker.get("price_change_pct", 0))
        except Exception:
            pass

        # ── Trend score (ADX) ────────────────────────────────────────────────
        adx = float(last.get("adx", 0) or 0)
        score.adx = adx
        trend_score = min(1.0, adx / 50.0)

        ema9  = float(last.get("ema_9", close) or close)
        ema21 = float(last.get("ema_21", close) or close)
        ema50 = float(last.get("ema_50", close) or close)
        if ema9 > ema21 > ema50:
            score.trend_dir = 1
        elif ema9 < ema21 < ema50:
            score.trend_dir = -1

        # ── Volatility score (ATR percentile) ─────────────────────────────────
        atr = float(last.get("atr_14", 0) or 0)
        atr_pct = atr / close if close > 0 else 0
        score.atr_pct = atr_pct
        # Sweet spot recalibrated from 1.5% → 0.8% ATR.
        # Old 1.5% peak penalised BTC/ETH (0.5-0.8% ATR) which have the most
        # reliable technical signals. 0.8% peak includes major coins naturally.
        volatility_score = 1.0 - abs(atr_pct - 0.008) / 0.008
        volatility_score = max(0.1, min(1.0, volatility_score))

        # ── Volume score ───────────────────────────────────────────────────────
        rel_vol = float(last.get("rel_volume", 1.0) or 1.0)
        score.rel_volume = rel_vol
        volume_score = min(1.0, (rel_vol - 1.0) / 2.0) if rel_vol > 1 else 0.0

        # ── Momentum score ─────────────────────────────────────────────────────
        rsi = float(last.get("rsi_14", 50) or 50)
        score.rsi = rsi
        roc10 = float(last.get("roc_10", 0) or 0)
        # Prefer RSI in actionable zones (not stuck at 50)
        rsi_score = abs(rsi - 50) / 50.0 * 0.5 + abs(roc10) / 10.0 * 0.5
        rsi_score = min(1.0, rsi_score)

        # ── Regime score ───────────────────────────────────────────────────────
        regime = "unknown"
        regime_score = 0.3
        hmm = get_hmm()
        if hmm.is_trained:
            try:
                regime, regime_conf = hmm.predict(df)
                score.regime = regime
                if regime in ("bull", "bear"):
                    regime_score = 0.8 * regime_conf
                elif regime == "high_volatility":
                    regime_score = 0.6 * regime_conf
                elif regime == "ranging":
                    regime_score = 0.5 * regime_conf
            except Exception:
                pass
        score.regime = regime

        # ── Order book + futures extras (fetched per-trade in paper_trader, skipped here for speed) ──
        ob_score     = 0.0
        extras_score = 0.0

        # ── VPIN + Hawkes score ────────────────────────────────────────────────
        vpin_score = 0.0
        try:
            from analysis.vpin import get_vpin_generator
            vg = get_vpin_generator()
            vr = vg.analyze(symbol, df)
            vpin_score = vr["signal_strength"] * 0.6
            if vr.get("is_cascade"):
                vpin_score = min(0.9, vpin_score + 0.2)
        except Exception:
            pass

        # ── Liquidation Cascade score ──────────────────────────────────────
        cascade_score_val = 0.0
        try:
            from analysis.liquidation_cascade import get_cascade_detector
            cd     = get_cascade_detector()
            cr     = cd.get_cascade_features(symbol, df)
            cascade_score_val = (cr.get("cascade_accel_score", 0) * 0.5 +
                                  cr.get("cascade_oi_risk", 0) * 0.5)
        except Exception:
            pass

        # ── Entropy score ──────────────────────────────────────────────────
        entropy_score = 0.0
        try:
            from analysis.entropy_features import get_entropy_signal_gen
            eg = get_entropy_signal_gen()
            ea = eg.analyze(df)
            # Low entropy = high predictability = high score
            entropy_score = float(1.0 - ea.get("pe", 0.8))
            if ea.get("regime") == "emerging_trend":
                entropy_score = min(1.0, entropy_score * 1.4)
        except Exception:
            pass

        # ── Lévy jump score (cache-only — no fitting in scanner hot path) ───
        levy_score = 0.0
        try:
            from analysis.levy_processes import get_levy_model
            lm = get_levy_model()
            with lm._lock:
                la = lm._cache.get(symbol, {})
            if la.get("fitted"):
                if la.get("is_jump"):
                    levy_score = min(0.8, la.get("jump_z_score", 0) / 10.0)
                levy_score = max(levy_score, la.get("jump_var_frac", 0) * 0.4)
        except Exception:
            pass

        # ── Pattern bonus ──────────────────────────────────────────────────────
        pattern_score = 0.0
        try:
            pats = get_all_patterns(df.tail(30))
            cs   = pats.get("candlestick", {})
            chart = pats.get("chart", [])
            harmonic = pats.get("harmonic", [])
            all_pats = list(cs.keys()) + [p["name"] for p in chart + harmonic]
            score.patterns_found = all_pats
            if all_pats:
                pattern_score = min(0.8, len(all_pats) * 0.15)
        except Exception:
            pass

        # ── MTF alignment bonus (disabled in scanner for speed — used in paper_trader) ──
        mtf_score = 0.0

        # ── Symbol Bandit score (Thompson Sampling — learned win-rate prior) ──
        # Replaces the previously-computed-but-unused hist_score.
        # sample_score() draws from Beta(wins+1, losses+1): uncertain symbols
        # get a chance via wide distribution; proven symbols rank consistently.
        bandit_score = 0.5   # neutral default
        try:
            from trading.symbol_bandit import get_symbol_bandit
            bandit_score = get_symbol_bandit().sample_score(symbol)
        except Exception:
            pass

        # ── Composite score (weighted sum) ─────────────────────────────────────
        weights = {
            "trend":      0.18,
            "volatility": 0.09,
            "volume":     0.13,
            "momentum":   0.09,
            "regime":     0.14,
            "orderbook":  0.09,
            "extras":     0.07,
            "pattern":    0.06,
            "mtf":        0.05,
            "vpin":       0.07,   # VPIN + Hawkes informed trading signal
            "levy":       0.02,   # Lévy jump activity
            "entropy":    0.03,   # Entropy-based predictability
            "bandit":     0.08,   # Thompson Sampling — learned symbol win-rate prior
        }

        composite = (
            weights["trend"]      * trend_score +
            weights["volatility"] * volatility_score +
            weights["volume"]     * volume_score +
            weights["momentum"]   * rsi_score +
            weights["regime"]     * regime_score +
            weights["orderbook"]  * ob_score +
            weights["extras"]     * extras_score +
            weights["pattern"]    * pattern_score +
            weights["mtf"]        * mtf_score +
            weights["vpin"]       * vpin_score +
            weights["levy"]       * levy_score +
            weights["entropy"]    * entropy_score +
            weights["bandit"]     * bandit_score
        ) * 100  # scale to 0-100

        score.total_score  = float(composite)
        score.scan_ts      = time.time()
        score.components = {
            "trend":      trend_score,
            "volatility": volatility_score,
            "volume":     volume_score,
            "momentum":   rsi_score,
            "regime":     regime_score,
            "orderbook":  ob_score,
            "extras":     extras_score,
            "pattern":    pattern_score,
            "mtf":        mtf_score,
            "vpin":       vpin_score,
            "levy":       levy_score,
            "entropy":    entropy_score,
            "bandit":     bandit_score,
        }

        return score

    def update_symbol_performance(self, symbol: str, pnl_pct: float) -> None:
        """
        Record trade outcome. Auto-blacklists symbols with persistent poor performance
        and auto-boosts consistently profitable symbols' scanner scores.
        Criteria: 8+ trades AND win_rate < 30% → auto-blacklist for this session.
        """
        with self._lock:
            hist = self._symbol_history.setdefault(symbol, [])
            hist.append(pnl_pct)
            if len(hist) > 50:
                hist.pop(0)

            # Auto-blacklist threshold raised from 8→20 trades and 30%→25% WR.
            # Crash-period trades give false negatives — need more evidence.
            if len(hist) >= 20:
                wins = sum(1 for p in hist if p > 0)
                wr   = wins / len(hist)
                if wr < 0.25 and symbol not in self._blacklist:
                    self._blacklist.add(symbol)
                    log.warning(
                        f"AUTO-BLACKLISTED {symbol}: {len(hist)} trades, "
                        f"WR={wr*100:.1f}% — removed from scanning this session")
                # Auto-unblacklist if it has recovered (rare but possible after regime change)
                elif wr >= 0.60 and symbol in self._blacklist:
                    self._blacklist.discard(symbol)
                    log.info(f"AUTO-UNBLACKLISTED {symbol}: WR recovered to {wr*100:.1f}%")

    def _fetch_bulk_tickers(self) -> Dict[str, Dict]:
        """
        Fetch ALL futures tickers in ONE API call (weight=40 total).
        Returns dict: symbol → {quote_volume_24h, price_change_pct, last_price, ...}
        This replaces N individual ticker calls (weight=N) with a single bulk call.
        """
        try:
            from data.binance_client import get_client
            raw = get_client().futures_ticker()  # returns list of all symbols
            result = {}
            for t in raw:
                sym = t.get("symbol", "")
                if sym:
                    result[sym] = {
                        "quote_volume_24h": float(t.get("quoteVolume", 0)),
                        "volume_24h":       float(t.get("volume", 0)),
                        "price_change_pct": float(t.get("priceChangePercent", 0)),
                        "last_price":       float(t.get("lastPrice", 0)),
                        "high_24h":         float(t.get("highPrice", 0)),
                        "low_24h":          float(t.get("lowPrice", 0)),
                    }
            log.debug(f"Bulk ticker fetch: {len(result)} symbols (1 API call)")
            return result
        except Exception as e:
            log.debug(f"Bulk ticker fetch failed: {e} — falling back to per-symbol")
            return {}

    def _get_tradeable_symbols(self) -> List[str]:
        all_syms = get_futures_symbols()
        filtered = [
            s for s in all_syms
            if s not in self._blacklist
            and s.endswith("USDT")
            and "USDC" not in s
        ]
        return filtered
