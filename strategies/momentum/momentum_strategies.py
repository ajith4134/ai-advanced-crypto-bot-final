"""
Momentum strategies:
  - Rate of Change (ROC)
  - Dual Momentum
  - Cross-Asset Relative Strength
  - MFI Divergence
  - OBV Divergence
  - Price Momentum Factor
  - Volume Momentum
  - CVD Divergence
  - MFI + Volume Surge
"""
import numpy as np
import pandas as pd
from typing import Optional

from strategies.base_strategy import BaseStrategy, TradeSignal


class ROCMomentumStrategy(BaseStrategy):
    """Rate of Change momentum with trend confirmation."""
    name = "roc_momentum"
    min_bars = 25
    applicable_regimes = ["bull", "bear", "high_volatility"]

    def __init__(self, roc_threshold: float = 3.0, adx_min: float = 20.0):
        self.roc_threshold = roc_threshold
        self.adx_min = adx_min

    def generate_signal(self, df, symbol, regime) -> Optional[TradeSignal]:
        if "roc_10" not in df.columns:
            return None
        roc10 = self._last(df, "roc_10", 0)
        roc20 = self._last(df, "roc_20", 0)
        close = self._last(df, "close")
        adx   = self._last(df, "adx", 0)
        vol   = self._last(df, "rel_volume", 1.0)

        if adx < self.adx_min or vol < 1.0:
            return None

        if roc10 > self.roc_threshold and roc20 > 0:
            strength = min(0.85, roc10 / (roc10 + 5) * 0.7 + vol * 0.1)
            return TradeSignal(1, strength, self.name, close,
                               self._atr_stop(df, 1, close),
                               self._atr_target(df, 1, close, 3.0))
        if roc10 < -self.roc_threshold and roc20 < 0:
            strength = min(0.85, abs(roc10) / (abs(roc10) + 5) * 0.7 + vol * 0.1)
            return TradeSignal(-1, strength, self.name, close,
                               self._atr_stop(df, -1, close),
                               self._atr_target(df, -1, close, 3.0))
        return None


class DualMomentumStrategy(BaseStrategy):
    """Absolute + relative momentum. Enters when both are positive."""
    name = "dual_momentum"
    min_bars = 100

    def generate_signal(self, df, symbol, regime) -> Optional[TradeSignal]:
        close = self._last(df, "close")
        c = df["close"].values

        if len(c) < 60:
            return None

        # Absolute momentum: returns over last 60 and 20 bars
        ret_60 = (c[-1] - c[-60]) / c[-60]
        ret_20 = (c[-1] - c[-20]) / c[-20]
        ret_5  = (c[-1] - c[-5]) / c[-5]

        # Long: require strong sustained bull momentum
        if ret_60 > 0.05 and ret_20 > 0.02 and ret_5 > 0:
            strength = min(0.85, abs(ret_60) * 3)
            return TradeSignal(1, strength, self.name, close,
                               self._atr_stop(df, 1, close),
                               self._atr_target(df, 1, close, 3.0))
        # Short: lower threshold — crypto downside is faster and doesn't need
        # as deep a setup. Old -5%/60-bar threshold almost never fired in
        # recovering markets. -2%/60-bar with negative 20-bar and 5-bar confirms.
        if ret_60 < -0.02 and ret_20 < -0.01 and ret_5 < 0:
            strength = min(0.85, abs(ret_60) * 3)
            return TradeSignal(-1, strength, self.name, close,
                               self._atr_stop(df, -1, close),
                               self._atr_target(df, -1, close, 3.0))
        return None


class MFIDivergenceStrategy(BaseStrategy):
    """MFI divergence from price — price makes new extreme, MFI doesn't."""
    name = "mfi_divergence"
    min_bars = 30
    applicable_regimes = ["ranging", "bull", "bear"]

    def generate_signal(self, df, symbol, regime) -> Optional[TradeSignal]:
        if "mfi_14" not in df.columns or len(df) < 20:
            return None
        close = df["close"].values
        mfi   = df["mfi_14"].values

        # Bullish divergence: price lower low, MFI higher low
        recent_low_price = np.argmin(close[-20:])
        prev_low_price   = np.argmin(close[-40:-20]) if len(close) >= 40 else 0
        recent_low_mfi   = np.argmin(mfi[-20:])

        if (close[-20 + recent_low_price] < close[-40 + prev_low_price] and
                mfi[-20 + recent_low_price] > mfi[-40 + prev_low_price] and
                self._last(df, "rsi_14", 50) < 45):
            return TradeSignal(1, 0.7, self.name, float(close[-1]),
                               self._atr_stop(df, 1, float(close[-1])),
                               self._atr_target(df, 1, float(close[-1])))

        # Bearish divergence: price higher high, MFI lower high
        recent_hi_price = np.argmax(close[-20:])
        prev_hi_price   = np.argmax(close[-40:-20]) if len(close) >= 40 else 0
        if (close[-20 + recent_hi_price] > close[-40 + prev_hi_price] and
                mfi[-20 + recent_hi_price] < mfi[-40 + prev_hi_price] and
                self._last(df, "rsi_14", 50) > 55):
            return TradeSignal(-1, 0.7, self.name, float(close[-1]),
                               self._atr_stop(df, -1, float(close[-1])),
                               self._atr_target(df, -1, float(close[-1])))
        return None


class OBVDivergenceStrategy(BaseStrategy):
    """OBV divergence — volume not confirming price moves."""
    name = "obv_divergence"
    min_bars = 30

    def generate_signal(self, df, symbol, regime) -> Optional[TradeSignal]:
        if "obv" not in df.columns or len(df) < 20:
            return None
        close = df["close"].values
        obv   = df["obv"].values
        curr_close = float(close[-1])

        price_trend = np.polyfit(range(10), close[-10:], 1)[0]
        obv_trend   = np.polyfit(range(10), obv[-10:], 1)[0]

        # Bullish divergence: price falling, OBV rising
        if price_trend < -0.001 and obv_trend > 0:
            strength = min(0.7, abs(price_trend) * 100)
            return TradeSignal(1, strength, self.name, curr_close,
                               self._atr_stop(df, 1, curr_close),
                               self._atr_target(df, 1, curr_close))
        # Bearish divergence: price rising, OBV falling
        if price_trend > 0.001 and obv_trend < 0:
            strength = min(0.7, abs(price_trend) * 100)
            return TradeSignal(-1, strength, self.name, curr_close,
                               self._atr_stop(df, -1, curr_close),
                               self._atr_target(df, -1, curr_close))
        return None


class CVDMomentumStrategy(BaseStrategy):
    """CVD (Cumulative Volume Delta) divergence signal."""
    name = "cvd_momentum"
    min_bars = 20

    def generate_signal(self, df, symbol, regime) -> Optional[TradeSignal]:
        if "cvd" not in df.columns or len(df) < 15:
            return None
        close = df["close"].values
        cvd   = df["cvd"].values
        curr  = float(close[-1])

        price_slope = np.polyfit(range(10), close[-10:], 1)[0]
        cvd_slope   = np.polyfit(range(10), cvd[-10:], 1)[0]
        cvd_acc     = cvd[-1] - cvd[-5] if len(cvd) >= 5 else 0

        if cvd_slope > 0 and cvd_acc > 0 and price_slope > 0:
            return TradeSignal(1, 0.65, self.name, curr,
                               self._atr_stop(df, 1, curr),
                               self._atr_target(df, 1, curr))
        if cvd_slope < 0 and cvd_acc < 0 and price_slope < 0:
            return TradeSignal(-1, 0.65, self.name, curr,
                               self._atr_stop(df, -1, curr),
                               self._atr_target(df, -1, curr))
        return None


class VolumeSurgeStrategy(BaseStrategy):
    """Abnormal volume surge confirming direction."""
    name = "volume_surge"
    min_bars = 25
    applicable_regimes = ["bull", "bear", "high_volatility"]

    def __init__(self, surge_multiplier: float = 3.0):
        self.surge_mult = surge_multiplier

    def generate_signal(self, df, symbol, regime) -> Optional[TradeSignal]:
        rel_vol = self._last(df, "rel_volume", 1.0)
        if rel_vol < self.surge_mult:
            return None

        close      = self._last(df, "close")
        is_bullish = self._last(df, "is_bullish", 0)
        body_ratio = self._last(df, "body_to_range", 0.5)

        if body_ratio < 0.4:
            return None

        if is_bullish:
            strength = min(0.9, rel_vol / (rel_vol + 5) * 0.8)
            return TradeSignal(1, strength, self.name, close,
                               self._atr_stop(df, 1, close),
                               self._atr_target(df, 1, close, 2.0))
        else:
            strength = min(0.9, rel_vol / (rel_vol + 5) * 0.8)
            return TradeSignal(-1, strength, self.name, close,
                               self._atr_stop(df, -1, close),
                               self._atr_target(df, -1, close, 2.0))
