"""
Volatility Regime Forecaster

Predicts the probability of transitioning to high_volatility regime in the
next 4 hours. This is forward-looking — it gives the bot early warning to
reduce position sizes BEFORE volatility spikes, not after.

Inputs (all already computed elsewhere in the bot):
  - GARCH conditional volatility forecast (from analysis/advanced_math.py)
  - ATR percentile over 30 days (VIX proxy for crypto)
  - Funding rate acceleration (dFunding/dt from data/market_data.py)
  - Open interest velocity (dOI/dt from data/market_data.py)
  - Current regime (from HMM)

Output:
  - vol_spike_probability ∈ [0, 1]

Thresholds (exactly as specified):
  > 0.65: reduce position size by 30% (×0.70), widen SL
  > 0.85: block new entries for 30 minutes

Implementation: logistic regression combining the input signals with
weights calibrated from the typical patterns that precede vol spikes
(rising OI velocity + accelerating funding + ATR at high percentile).
"""
import time
import threading
from typing import Dict, Optional

import numpy as np

from core.logger import get_logger

log = get_logger("analysis.vol_forecaster")

# ── Per-symbol cache ──────────────────────────────────────────────────────────
_cache: Dict[str, Dict] = {}   # symbol → {vol_spike_prob, ts, blocked_until}
_lock  = threading.Lock()
_CACHE_TTL = 60   # recompute at most every 60s per symbol


class VolatilityRegimeForecaster:
    """
    Logistic-regression-style combination of vol-predicting signals.
    Coefficients hand-calibrated from typical crypto vol-spike patterns.
    """

    # Signal weights (logistic regression coefficients, pre-calibrated)
    # Positive weight = this signal being high increases P(vol spike)
    _W_GARCH_RATIO     =  3.0   # GARCH forecast / historical avg > 1.5 → big weight
    _W_ATR_PCT         =  2.5   # ATR at high 30-day percentile
    _W_FUNDING_ACCEL   =  4.0   # accelerating funding → crowded longs unwinding
    _W_OI_VEL_FALLING  =  2.0   # falling OI = position unwinding = vol ahead
    _W_REGIME_RANGING  =  1.5   # ranging often precedes vol breakout
    _INTERCEPT         = -3.5   # bias keeps baseline prob low (no false alarms)

    def compute(
        self,
        symbol:         str,
        df:             "pd.DataFrame",
        current_regime: str   = "unknown",
        funding_accel:  float = 0.0,
        oi_velocity:    float = 0.0,
        oi_level:       float = 1.0,
    ) -> Dict:
        """
        Compute vol_spike_probability for `symbol`.
        `df` must have at least 30 rows with 'close' column.
        """
        import pandas as pd

        if df is None or len(df) < 30:
            return {"vol_spike_probability": 0.0, "blocked": False,
                    "reason": "insufficient_data"}

        close = df["close"].values
        rets  = np.diff(np.log(np.maximum(close, 1e-9)))

        # ── Signal 1: GARCH ratio ─────────────────────────────────────────────
        garch_ratio = 1.0
        try:
            from analysis.advanced_math import GARCHVolatility
            gv = GARCHVolatility(model_type="garch", dist="normal")
            gv.fit(rets)
            fc = gv.forecast_volatility(horizon=1)
            current_cond_vol = float(fc[0]) if len(fc) > 0 else float(np.std(rets))
            hist_vol = float(np.std(rets[-30:])) or 0.001
            garch_ratio = current_cond_vol / hist_vol
        except Exception:
            garch_ratio = float(np.std(rets[-5:])) / (float(np.std(rets[-30:])) or 0.001)

        # ── Signal 2: ATR percentile (VIX proxy) ──────────────────────────────
        atr_pct_signal = 0.0
        try:
            if "high" in df.columns and "low" in df.columns:
                tr = (df["high"].values - df["low"].values)
            else:
                tr = np.abs(np.diff(close, prepend=close[0]))
            current_tr = float(np.mean(tr[-5:]))
            hist_tr    = tr[-30:]
            pctile     = float(np.mean(hist_tr <= current_tr))   # 0–1 percentile
            atr_pct_signal = pctile   # 1.0 = ATR at 30-day high
        except Exception:
            pass

        # ── Signal 3: Funding acceleration ────────────────────────────────────
        # High positive acceleration → crowded longs building → mean-reversion vol
        funding_signal = float(np.clip(abs(funding_accel) / 0.0005, 0.0, 2.0))

        # ── Signal 4: OI velocity falling (position unwinding) ────────────────
        oi_vel_norm = oi_velocity / max(abs(oi_level), 1.0)
        oi_fall_signal = float(np.clip(-oi_vel_norm * 100, 0.0, 2.0))  # only negative

        # ── Signal 5: Ranging regime often precedes breakout ──────────────────
        regime_signal = 1.0 if current_regime == "ranging" else 0.0

        # ── Logistic combination ──────────────────────────────────────────────
        z = (self._INTERCEPT
             + self._W_GARCH_RATIO   * (garch_ratio - 1.0)
             + self._W_ATR_PCT       * atr_pct_signal
             + self._W_FUNDING_ACCEL * funding_signal
             + self._W_OI_VEL_FALLING * oi_fall_signal
             + self._W_REGIME_RANGING * regime_signal)

        prob = float(1.0 / (1.0 + np.exp(-z)))   # sigmoid

        log.debug(
            f"[VolForecaster] {symbol} P(vol_spike)={prob:.2f} "
            f"garch_ratio={garch_ratio:.2f} atr_pctl={atr_pct_signal:.2f} "
            f"funding_sig={funding_signal:.2f} oi_fall={oi_fall_signal:.2f}"
        )
        return {
            "vol_spike_probability": round(prob, 3),
            "garch_ratio":           round(garch_ratio, 3),
            "atr_pct_signal":        round(atr_pct_signal, 3),
        }


_forecaster: Optional[VolatilityRegimeForecaster] = None
_fore_lock   = threading.Lock()


def get_vol_forecaster() -> VolatilityRegimeForecaster:
    global _forecaster
    if _forecaster is None:
        with _fore_lock:
            if _forecaster is None:
                _forecaster = VolatilityRegimeForecaster()
    return _forecaster


def get_vol_spike_probability(
    symbol:         str,
    df:             "pd.DataFrame",
    current_regime: str   = "unknown",
    funding_accel:  float = 0.0,
    oi_velocity:    float = 0.0,
    oi_level:       float = 1.0,
) -> Dict:
    """
    Cached wrapper — recomputes at most every 60s per symbol.
    Returns dict with vol_spike_probability + thresholds applied.
    """
    now = time.time()
    with _lock:
        cached = _cache.get(symbol)
        if cached and (now - cached.get("ts", 0)) < _CACHE_TTL:
            return cached

    result = get_vol_forecaster().compute(
        symbol=symbol, df=df, current_regime=current_regime,
        funding_accel=funding_accel, oi_velocity=oi_velocity, oi_level=oi_level,
    )
    prob = result["vol_spike_probability"]

    # Apply thresholds as specified
    if prob > 0.85:
        result["action"]       = "block_entries"
        result["size_mult"]    = 0.0
        result["blocked_until"] = now + 1800   # 30 min block
        log.warning(f"[VolForecaster] {symbol} P={prob:.2f} > 0.85 → "
                    f"BLOCK new entries for 30 min")
    elif prob > 0.65:
        result["action"]    = "reduce_size"
        result["size_mult"] = 0.70   # reduce by 30%
        result["blocked_until"] = 0
        log.info(f"[VolForecaster] {symbol} P={prob:.2f} > 0.65 → "
                 f"size ×0.70, widen SL")
    else:
        result["action"]       = "normal"
        result["size_mult"]    = 1.0
        result["blocked_until"] = 0

    result["ts"] = now
    with _lock:
        _cache[symbol] = result

    return result
