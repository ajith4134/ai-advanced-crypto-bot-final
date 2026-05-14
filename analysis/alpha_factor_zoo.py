"""
Alpha Factor Zoo — ML-Driven Cross-Sectional Factor Selection
=============================================================
Based on: Xiu (2023) NBER "Taming the Factor Zoo"
          ScienceDirect (2024) "Exploring the Factor Zoo with ML Portfolio"
          Stefan Jansen ML4T — 100+ documented alpha factors

WHAT IS THE FACTOR ZOO?
────────────────────────
In traditional finance, "alpha factors" are characteristics that predict
future returns ACROSS ASSETS (cross-sectional, not just for one asset).

Examples: momentum (past winners keep winning), mean reversion (overbought
coins bounce), liquidity premium (illiquid assets earn more), volatility
(low-vol assets outperform), quality (profitable projects > loss-makers).

The "zoo" refers to the 450+ such factors documented in academic literature —
so many that cherry-picking is easy, but most are noise.

ML SOLUTION — Dynamic Factor Weighting:
The bot computes 20 canonical factors across all scanned symbols, then uses
an XGBoost classifier (already in the ensemble) to learn WHICH FACTORS predict
next-bar returns best IN THE CURRENT REGIME. Factor weights shift as market
conditions change.

Results from published research:
  - ML factor selection: +2.14% monthly alpha vs. static factor indices
  - Momentum timing: +10.6% annualized during favorable regimes
  - Factor zoo (ML-weighted): 2.74% monthly alpha, 36-year backtest

FACTORS COMPUTED (20 factors, 5 categories)
──────────────────────────────────────────────
Momentum factors:
  1. mom_1d   : 1-day return (very short term, reversion signal)
  2. mom_5d   : 5-day return (short momentum)
  3. mom_20d  : 20-day return (medium momentum)
  4. mom_60d  : 60-day return (trend following signal)

Mean Reversion:
  5. zscore_20  : price Z-score vs 20-bar mean (standard deviation units)
  6. rsi_14     : RSI — overbought/oversold
  7. bb_pct     : Bollinger Band %B position
  8. dist_from_52w_high : distance from 52-week high (reversion target)

Volatility / Risk:
  9. vol_20d     : 20-day realised volatility (lower = better in crypto regimes)
  10. vol_ratio   : vol now / vol 20 bars ago (vol expansion signal)
  11. atr_pct     : ATR as % of price (position sizing signal)
  12. high_low_pct: 20-day high-low range normalised

Liquidity:
  13. volume_sma_ratio : volume / 20-day average (high = more liquid now)
  14. amihud_est       : simplified Amihud illiquidity ratio
  15. turnover_pct     : volume × price / market_cap_proxy (relative)

Quality / Trend:
  16. adx            : ADX trend strength
  17. trend_slope    : linear regression slope over 20 bars
  18. ema_cross      : fast/slow EMA crossover score
  19. macd_norm      : MACD histogram normalised by ATR
  20. obv_slope      : OBV trend direction (accumulation/distribution)

DATA FLOW
──────────
Source  : OHLCV bars (each symbol scanned)
Output  : 20 factor scores → ml/features.py feature vector
          + cross_sectional_rank: how this symbol ranks vs. others today
ML layer: XGBoost (already in ensemble) learns factor weights from closed trades
          → factor importance feeds into scanner symbol ranking
"""
import numpy as np
import pandas as pd
from typing import Dict, Optional, List
from pathlib import Path
import threading
import time

from core.logger import get_logger

log = get_logger("alpha_factor_zoo")

_cache: Dict[str, Dict] = {}
_cache_ts: Dict[str, float] = {}
_CACHE_TTL = 300.0   # 5 minutes
_lock = threading.Lock()

# Cross-sectional ranking storage: {factor_name: {symbol: value}}
_cross_sectional: Dict[str, Dict[str, float]] = {}
_cs_lock = threading.Lock()


# ─────────────────────────────────────────────────────────────────────────────
# FACTOR COMPUTATION
# ─────────────────────────────────────────────────────────────────────────────

def compute_factors(symbol: str, df: pd.DataFrame) -> Dict[str, float]:
    """
    Compute all 20 alpha factors for a single symbol from its OHLCV DataFrame.

    Returns dict of factor_name → float value, all normalised to roughly [-1, 1].
    Safe fallback: returns zeros if df is too short.
    """
    now = time.monotonic()
    with _lock:
        if (symbol in _cache and
                now - _cache_ts.get(symbol, 0) < _CACHE_TTL):
            return dict(_cache[symbol])

    if df is None or len(df) < 20:
        return _zeros()

    try:
        close  = df["close"].values.astype(float)
        high   = df["high"].values.astype(float)
        low    = df["low"].values.astype(float)
        volume = df["volume"].values.astype(float)
        opens  = df["open"].values.astype(float) if "open" in df.columns else close
        n = len(close)

        factors: Dict[str, float] = {}

        # ── MOMENTUM ─────────────────────────────────────────────────────────
        def _safe_ret(lag):
            return float((close[-1] / close[max(0, n-1-lag)] - 1)) if n > lag else 0.0

        factors["mom_1d"]  = _safe_ret(1)
        factors["mom_5d"]  = _safe_ret(5)
        factors["mom_20d"] = _safe_ret(20)
        factors["mom_60d"] = _safe_ret(min(60, n-1))

        # ── MEAN REVERSION ────────────────────────────────────────────────────
        w20 = min(20, n)
        mean20  = close[-w20:].mean()
        std20   = close[-w20:].std() + 1e-10
        factors["zscore_20"] = float(np.clip((close[-1] - mean20) / std20, -3, 3))

        # RSI (14)
        delta    = np.diff(close[-16:])
        gain     = np.maximum(delta, 0).mean()
        loss     = np.maximum(-delta, 0).mean() + 1e-10
        factors["rsi_14"] = float((gain / (gain + loss)) * 2 - 1)   # -1..+1

        # Bollinger %B
        ub = mean20 + 2 * std20
        lb = mean20 - 2 * std20
        factors["bb_pct"] = float(np.clip((close[-1] - lb) / (ub - lb + 1e-10) * 2 - 1,
                                           -1.5, 1.5))

        # Distance from 52-week high
        w52 = min(252, n)
        high_52w = close[-w52:].max()
        factors["dist_from_52w_high"] = float(close[-1] / high_52w - 1)

        # ── VOLATILITY ────────────────────────────────────────────────────────
        ret20  = np.diff(np.log(close[-22:] + 1e-10))
        vol20  = float(ret20.std()) if len(ret20) > 1 else 0.0
        factors["vol_20d"] = float(np.clip(-vol20 * 10, -1.0, 1.0))  # neg: low vol is bullish

        # Vol ratio: recent vol / lagged vol
        ret5   = np.diff(np.log(close[-7:] + 1e-10))
        vol5   = float(ret5.std()) if len(ret5) > 1 else vol20
        factors["vol_ratio"] = float(np.clip((vol5 / (vol20 + 1e-10)) - 1, -2, 2))

        # ATR%
        tr = np.maximum(high[-15:] - low[-15:],
             np.maximum(np.abs(high[-15:] - np.roll(close[-15:], 1)),
                        np.abs(low[-15:]  - np.roll(close[-15:], 1))))
        atr = float(tr[1:].mean())
        factors["atr_pct"] = float(np.clip(atr / (close[-1] + 1e-10) * 10, 0, 1))

        # High-low % range
        hl_range = float((high[-w20:].max() - low[-w20:].min()) / (close[-1] + 1e-10))
        factors["high_low_pct"] = float(np.clip(hl_range, 0, 1))

        # ── LIQUIDITY ─────────────────────────────────────────────────────────
        vol_sma    = volume[-w20:].mean() + 1e-10
        factors["volume_sma_ratio"] = float(np.clip(volume[-1] / vol_sma - 1, -1, 3))

        # Simplified Amihud
        ret_abs    = np.abs(np.diff(np.log(close[-w20:] + 1e-10)))
        dollar_vol = (volume[-w20-1:-1] * close[-w20-1:-1]) + 1e-10
        amihud     = float(np.mean(ret_abs / dollar_vol[:len(ret_abs)]))
        factors["amihud_est"] = float(np.clip(-amihud * 1e6, -1, 1))  # neg: illiquid is bad

        # Turnover proxy: volume × close / 20d avg volume × close
        turnover = float(volume[-1] * close[-1] / (vol_sma * close[-w20:].mean() + 1e-10))
        factors["turnover_pct"] = float(np.clip(turnover - 1, -1, 3))

        # ── QUALITY / TREND ───────────────────────────────────────────────────
        # ADX (simplified)
        adx_col = df.get("adx", df.get("adx_14")) if hasattr(df, "get") else None
        if adx_col is not None and len(adx_col) > 0:
            factors["adx"] = float(np.clip(float(adx_col.iloc[-1]) / 50 - 1, -1, 1))
        else:
            # Estimate from HL range: high ADX = strong trend
            dm_up   = np.maximum(np.diff(high[-15:]),  0)
            dm_down = np.maximum(-np.diff(low[-15:]), 0)
            factors["adx"] = float(np.clip(
                (dm_up.mean() - dm_down.mean()) / (atr + 1e-10), -1, 1))

        # Trend slope (linear regression over 20 bars, normalised)
        x_reg  = np.arange(w20)
        poly   = np.polyfit(x_reg, close[-w20:], deg=1)
        slope  = float(poly[0] / (close[-w20:].mean() + 1e-10))
        factors["trend_slope"] = float(np.clip(slope * 100, -1, 1))

        # EMA cross score
        ema_fast = pd.Series(close[-w20:]).ewm(span=5, adjust=False).mean().iloc[-1]
        ema_slow = pd.Series(close[-w20:]).ewm(span=15, adjust=False).mean().iloc[-1]
        factors["ema_cross"] = float(np.clip((ema_fast - ema_slow) / (close[-1] + 1e-10) * 50,
                                              -1, 1))

        # MACD norm
        exp12  = pd.Series(close[-30:]).ewm(span=12, adjust=False).mean()
        exp26  = pd.Series(close[-30:]).ewm(span=26, adjust=False).mean()
        macd_h = float((exp12 - exp26).iloc[-1] / (atr + 1e-10))
        factors["macd_norm"] = float(np.clip(macd_h, -2, 2))

        # OBV slope
        obv = np.cumsum(np.where(np.diff(close[-22:]) > 0,
                                  volume[-21:],
                                  -volume[-21:]))
        if len(obv) > 5:
            obv_poly = np.polyfit(np.arange(len(obv)), obv, deg=1)
            factors["obv_slope"] = float(np.clip(obv_poly[0] / (np.abs(obv).mean() + 1e-10),
                                                   -1, 1))
        else:
            factors["obv_slope"] = 0.0

        # Replace NaN/inf
        result = {k: float(0.0 if (np.isnan(v) or np.isinf(v)) else v)
                  for k, v in factors.items()}

        with _lock:
            _cache[symbol]    = result
            _cache_ts[symbol] = now

        # Update cross-sectional registry for ranking
        with _cs_lock:
            for fname, fval in result.items():
                if fname not in _cross_sectional:
                    _cross_sectional[fname] = {}
                _cross_sectional[fname][symbol] = fval

        return result

    except Exception as _e:
        log.debug(f"[alpha_factors] {symbol}: {_e}")
        return _zeros()


def get_cross_sectional_rank(symbol: str) -> float:
    """
    Returns cross-sectional composite rank of this symbol vs all others
    computed in the last 5 minutes.

    Rank = average percentile across all factors.
    Returns float in [-1, 1]: +1 = top-ranked, -1 = bottom-ranked.
    """
    try:
        with _cs_lock:
            if not _cross_sectional:
                return 0.0
            ranks = []
            for fname, sym_vals in _cross_sectional.items():
                if symbol not in sym_vals or len(sym_vals) < 3:
                    continue
                vals  = sorted(sym_vals.values())
                sval  = sym_vals[symbol]
                rank  = (vals.index(min(vals, key=lambda v: abs(v - sval))) /
                         max(1, len(vals) - 1))
                ranks.append(rank * 2 - 1)   # rescale to [-1, 1]
            return float(np.mean(ranks)) if ranks else 0.0
    except Exception:
        return 0.0


def _zeros() -> Dict[str, float]:
    return {k: 0.0 for k in [
        "mom_1d", "mom_5d", "mom_20d", "mom_60d",
        "zscore_20", "rsi_14", "bb_pct", "dist_from_52w_high",
        "vol_20d", "vol_ratio", "atr_pct", "high_low_pct",
        "volume_sma_ratio", "amihud_est", "turnover_pct",
        "adx", "trend_slope", "ema_cross", "macd_norm", "obv_slope",
    ]}


def get_alpha_factors(symbol: str, df: pd.DataFrame) -> Dict[str, float]:
    """Module-level shortcut for ml/features.py."""
    return compute_factors(symbol, df)
