"""
Market Microstructure Signals
================================
Three classical institutional-grade liquidity and order flow signals.

1. LEE-READY TRADE CLASSIFICATION (Lee & Ready, 1991)
   ─────────────────────────────────────────────────
   Classifies each trade as BUY-initiated or SELL-initiated.
   Combines two rules:
     • Quote Rule  : trade at bid = SELL, trade at ask = BUY
     • Tick Rule   : price up from prev tick = BUY, price down = SELL
   Lee-Ready applies quote rule first; tick rule for midpoint trades.

   Output: signed_volume per bar (positive = net buying, negative = net selling)
   → feeds Order Flow Imbalance (OFI) as a feature

2. KYLE'S LAMBDA — price impact coefficient (Kyle, 1985)
   ─────────────────────────────────────────────────────
   Measures information asymmetry:  λ = ΔPrice / ΔOrderFlow
   Estimated via OLS regression of price changes on signed order flow.
   High λ = every dollar of net buying pushes price up a lot = informed traders active.

   Practical formula over rolling window:
     Δprice_t = λ · net_orderflow_t + ε_t
     λ = Cov(Δprice, orderflow) / Var(orderflow)

3. AMIHUD ILLIQUIDITY (Amihud, 2002)
   ────────────────────────────────
   ILLIQ_t = |R_t| / V_t   (absolute daily return / dollar volume)
   Rolling 20-bar average.
   High ILLIQ = large price swings per dollar of volume = illiquid asset.

   Asset pricing implication: illiquid assets earn a return premium.
   For crypto: skip or reduce position size in illiquid altcoins.

All three signals are computed per-symbol on OHLCV + inferred tick data.
They feed into build_feature_vector() in ml/features.py as 5 new dimensions:
    kyle_lambda, amihud_illiquidity, lee_ready_ofi, bid_ask_proxy, illiquidity_signal

Also feeds into risk_manager.calculate_position_size() via the illiquidity_signal:
    position is scaled DOWN when ILLIQ is high (thin market = higher slippage).
"""
import numpy as np
import pandas as pd
from typing import Dict, Optional
from pathlib import Path
import threading

from core.logger import get_logger

log = get_logger("microstructure")

# ── Caching ───────────────────────────────────────────────────────────────────
_cache: Dict[str, Dict] = {}
_cache_ts: Dict[str, float] = {}
_cache_ttl = 300.0   # 5 minutes: microstructure changes fast
_lock = threading.Lock()


# ─────────────────────────────────────────────────────────────────────────────
# 1. LEE-READY TRADE CLASSIFICATION
# ─────────────────────────────────────────────────────────────────────────────

def lee_ready_classify(df: pd.DataFrame) -> pd.Series:
    """
    Classify each OHLCV bar as net BUY (+1) or net SELL (-1).

    Without tick-level bid/ask data we approximate using:
      • Quote rule  : close vs. VWAP (proxy for midpoint)
      • Tick rule   : close vs. prior close

    Returns: pd.Series of float (positive = net buying pressure, negative = selling)
    Each value is the signed fraction: range [−1, +1]
    """
    closes = df["close"].values.astype(float)
    opens  = df["open"].values.astype(float)
    highs  = df["high"].values.astype(float)
    lows   = df["low"].values.astype(float)

    # Midpoint proxy = (high + low) / 2
    mid    = (highs + lows) / 2.0

    n = len(closes)
    classification = np.zeros(n, dtype=float)

    for i in range(1, n):
        c = closes[i]
        m = mid[i]
        c_prev = closes[i - 1]

        # Quote rule: compare close to midpoint
        if c > m + 1e-10:
            classification[i] = 1.0     # BUY — traded above mid
        elif c < m - 1e-10:
            classification[i] = -1.0    # SELL — traded below mid
        else:
            # Tick rule for midpoint trades
            if c > c_prev:
                classification[i] = 1.0
            elif c < c_prev:
                classification[i] = -1.0
            else:
                classification[i] = classification[i - 1]  # reverse tick

    # Scale by relative range to get fractional intensity
    bar_range = np.where(highs - lows > 0, highs - lows, 1e-10)
    intensity = np.abs(closes - mid) / (bar_range / 2 + 1e-10)
    intensity = np.clip(intensity, 0.0, 1.0)

    return pd.Series(classification * intensity, index=df.index)


def compute_ofi(df: pd.DataFrame, window: int = 20) -> pd.Series:
    """
    Order Flow Imbalance: rolling sum of Lee-Ready classified signed volume.
    Positive OFI = net buying pressure over last `window` bars.
    Normalised by total volume so it's comparable across coins.
    """
    signed_vol  = lee_ready_classify(df) * df["volume"].values
    rolling_buy  = signed_vol.clip(lower=0).rolling(window).sum()
    rolling_sell = signed_vol.clip(upper=0).abs().rolling(window).sum()
    total_vol    = (rolling_buy + rolling_sell).replace(0, np.nan)
    ofi          = (rolling_buy - rolling_sell) / total_vol
    return ofi.fillna(0.0)


# ─────────────────────────────────────────────────────────────────────────────
# 2. KYLE'S LAMBDA
# ─────────────────────────────────────────────────────────────────────────────

def compute_kyle_lambda(df: pd.DataFrame, window: int = 30) -> pd.Series:
    """
    Rolling Kyle's Lambda: price impact per unit of net order flow.

    λ = Cov(Δprice, net_orderflow) / Var(net_orderflow)

    High λ → each unit of buying moves price significantly → informed traders present.
    Low  λ → large volumes have small price impact → liquid, noise-dominated market.

    Returns: pd.Series of float, same index as df.
    Positive values only (absolute impact coefficient).
    """
    closes     = df["close"].values.astype(float)
    volumes    = df["volume"].values.astype(float)

    # Signed order flow = Lee-Ready fraction × volume
    signed_vol = lee_ready_classify(df).values * volumes

    # Price change per bar
    delta_p    = np.diff(closes, prepend=closes[0])

    lambdas    = np.zeros(len(df), dtype=float)

    for i in range(window, len(df)):
        dp  = delta_p[i - window:i]
        sv  = signed_vol[i - window:i]

        var_sv = np.var(sv)
        if var_sv < 1e-20:
            lambdas[i] = 0.0
            continue

        cov    = np.cov(dp, sv)[0, 1]
        lambdas[i] = max(0.0, cov / var_sv)

    return pd.Series(lambdas, index=df.index)


# ─────────────────────────────────────────────────────────────────────────────
# 3. AMIHUD ILLIQUIDITY
# ─────────────────────────────────────────────────────────────────────────────

def compute_amihud(df: pd.DataFrame, window: int = 20) -> pd.Series:
    """
    Amihud Illiquidity Ratio:  ILLIQ = |return| / dollar_volume

    Rolling `window`-bar average scaled to be comparable across assets.
    Higher value = less liquid = larger price move per dollar traded.

    Returns: pd.Series, normalised to [0, 1] via tanh(ILLIQ * 1e4).
    0 = perfectly liquid,  1 = extremely illiquid.
    """
    closes  = df["close"].values.astype(float)
    volumes = df["volume"].values.astype(float)

    # Dollar volume = close × volume
    dollar_vol = closes * volumes
    dollar_vol = np.where(dollar_vol < 1e-10, np.nan, dollar_vol)

    # Return per bar
    returns = np.abs(np.diff(closes, prepend=closes[0]) / (closes + 1e-10))

    raw_illiq  = returns / dollar_vol

    # Rolling mean (fill NaN with 0)
    illiq_series = pd.Series(raw_illiq).rolling(window, min_periods=1).mean().fillna(0)

    # Normalise: tanh compression maps [0, ∞) → [0, 1)
    normalised = np.tanh(illiq_series.values * 1e6)
    return pd.Series(normalised, index=df.index)


# ─────────────────────────────────────────────────────────────────────────────
# 4. BID-ASK SPREAD PROXY (Roll's measure)
# ─────────────────────────────────────────────────────────────────────────────

def compute_roll_spread(df: pd.DataFrame, window: int = 20) -> pd.Series:
    """
    Roll (1984) bid-ask spread estimator from transaction prices only.

    spread = 2 * sqrt( max(0, −Cov(Δp_t, Δp_{t-1})) )

    Negative serial covariance in returns indicates bid-ask bounce.
    Returns normalised spread as % of price.
    """
    closes = df["close"].values.astype(float)
    dp     = np.diff(closes, prepend=closes[0])
    dp_lag = np.roll(dp, 1)
    dp_lag[0] = 0.0

    spreads = np.zeros(len(df), dtype=float)

    for i in range(window, len(df)):
        cov = np.cov(dp[i - window:i], dp_lag[i - window:i])[0, 1]
        if cov < 0:
            spreads[i] = 2.0 * np.sqrt(-cov) / (closes[i] + 1e-10)
        else:
            spreads[i] = 0.0

    return pd.Series(spreads, index=df.index)


# ─────────────────────────────────────────────────────────────────────────────
# 5. UNIFIED INTERFACE: compute all signals for one symbol
# ─────────────────────────────────────────────────────────────────────────────

def compute_microstructure_features(symbol: str,
                                     df: pd.DataFrame) -> Dict[str, float]:
    """
    Compute all five microstructure signals for the latest bar.

    Returns dict with keys:
        kyle_lambda        : price impact per unit order flow (higher = more informed trading)
        amihud_illiquidity : illiquidity ratio normalised [0,1]
        lee_ready_ofi      : order flow imbalance [-1, +1] (positive = net buying)
        bid_ask_proxy      : Roll bid-ask spread proxy as % of price
        illiquidity_signal : combined signal for position-size scaling (0=trade freely, 1=avoid)

    All values are floats from the last bar of df.
    Safe to call every bar — uses a 5-minute cache per symbol.
    """
    import time as _t
    now = _t.monotonic()

    with _lock:
        if (symbol in _cache and
                now - _cache_ts.get(symbol, 0) < _cache_ttl):
            return dict(_cache[symbol])

    try:
        if df is None or len(df) < 30:
            return _zeros()

        kyle   = compute_kyle_lambda(df)
        amihud = compute_amihud(df)
        ofi    = compute_ofi(df)
        roll   = compute_roll_spread(df)

        kl_val  = float(kyle.iloc[-1])
        ah_val  = float(amihud.iloc[-1])
        ofi_val = float(ofi.iloc[-1])
        rs_val  = float(roll.iloc[-1])

        # Normalise Kyle lambda: use tanh so extreme values don't dominate
        # Typical crypto Kyle lambda ~ 1e-6 to 1e-4; scale × 1e5 before tanh
        kl_norm = float(np.tanh(kl_val * 1e5))

        # Combined illiquidity signal: weighted average of Amihud + Roll spread
        illiq_signal = float(0.7 * ah_val + 0.3 * min(rs_val * 100, 1.0))

        result = {
            "kyle_lambda":         kl_norm,
            "amihud_illiquidity":  ah_val,
            "lee_ready_ofi":       float(np.clip(ofi_val, -1.0, 1.0)),
            "bid_ask_proxy":       float(np.clip(rs_val * 100, 0.0, 1.0)),
            "illiquidity_signal":  float(np.clip(illiq_signal, 0.0, 1.0)),
        }

        with _lock:
            _cache[symbol]    = result
            _cache_ts[symbol] = now

        return result

    except Exception as _e:
        log.debug(f"[microstructure] {symbol}: {_e}")
        return _zeros()


def _zeros() -> Dict[str, float]:
    return {
        "kyle_lambda":         0.0,
        "amihud_illiquidity":  0.0,
        "lee_ready_ofi":       0.0,
        "bid_ask_proxy":       0.0,
        "illiquidity_signal":  0.0,
    }


# ── Singleton for convenience ─────────────────────────────────────────────────

def get_microstructure_features(symbol: str,
                                  df: pd.DataFrame) -> Dict[str, float]:
    """Module-level shortcut used by ml/features.py and risk_manager.py."""
    return compute_microstructure_features(symbol, df)
