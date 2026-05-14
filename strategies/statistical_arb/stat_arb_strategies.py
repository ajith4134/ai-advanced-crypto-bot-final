"""
Statistical arbitrage and mathematical strategies:
  - Kalman Filter Pairs Spread Reversion
  - Fourier Cycle Trading
  - Wavelet Trend Following
  - Z-Score Cointegration
  - Fractal/Hurst Exponent Strategy
  - Causal Granger Signal
"""
import numpy as np
import pandas as pd
from typing import Optional

from strategies.base_strategy import BaseStrategy, TradeSignal
from analysis.signal_processor import PriceKalmanFilter, detect_dominant_cycles


class KalmanTrendStrategy(BaseStrategy):
    """Kalman filter velocity as trend signal."""
    name = "kalman_trend"
    min_bars = 30

    def __init__(self, velocity_threshold: float = 0.02):
        self.velocity_threshold = velocity_threshold

    def generate_signal(self, df, symbol, regime) -> Optional[TradeSignal]:
        if "kalman_velocity" not in df.columns:
            return None
        vel   = self._last(df, "kalman_velocity", 0)
        close = self._last(df, "close")
        adx   = self._last(df, "adx", 0)

        if abs(vel) < self.velocity_threshold:
            return None

        if vel > self.velocity_threshold and adx > 20:
            strength = min(0.8, abs(vel) * 20)
            return TradeSignal(1, strength, self.name, close,
                               self._atr_stop(df, 1, close),
                               self._atr_target(df, 1, close))
        if vel < -self.velocity_threshold and adx > 20:
            strength = min(0.8, abs(vel) * 20)
            return TradeSignal(-1, strength, self.name, close,
                               self._atr_stop(df, -1, close),
                               self._atr_target(df, -1, close))
        return None


class WaveletTrendStrategy(BaseStrategy):
    """Wavelet-denoised price trend direction."""
    name = "wavelet_trend"
    min_bars = 64

    def generate_signal(self, df, symbol, regime) -> Optional[TradeSignal]:
        if "wavelet_trend" not in df.columns:
            return None
        close   = self._last(df, "close")
        wt      = self._last(df, "wavelet_trend", close)
        wt_prev = self._prev(df, "wavelet_trend", 5, wt)
        wt_slope = (wt - wt_prev) / (abs(wt_prev) + 1e-10)
        adx  = self._last(df, "adx", 0)
        rsi  = self._last(df, "rsi_14", 50)

        if abs(wt_slope) < 0.001:
            return None

        if wt_slope > 0.005 and close > wt and adx > 20:
            return TradeSignal(1, min(0.75, wt_slope * 50), self.name, close,
                               self._atr_stop(df, 1, close),
                               self._atr_target(df, 1, close))
        if wt_slope < -0.005 and close < wt and adx > 20:
            return TradeSignal(-1, min(0.75, abs(wt_slope) * 50), self.name, close,
                               self._atr_stop(df, -1, close),
                               self._atr_target(df, -1, close))
        return None


class FourierCycleStrategy(BaseStrategy):
    """Trade dominant Fourier cycle turning points."""
    name = "fourier_cycle"
    min_bars = 64

    def generate_signal(self, df, symbol, regime) -> Optional[TradeSignal]:
        if "cycle_1_period" not in df.columns:
            return None
        close = float(df["close"].iloc[-1])
        c_arr = df["close"].values.astype(float)

        cycles = detect_dominant_cycles(c_arr, top_n=2)
        if not cycles:
            return None

        dominant_period = cycles[0]["period_bars"]
        if dominant_period < 5:
            return None

        phase = cycles[0]["phase_rad"]
        # Phase near -pi/2 → cycle trough → buy signal
        # Phase near pi/2  → cycle peak  → sell signal
        import math
        if abs(phase + math.pi / 2) < 0.5:
            return TradeSignal(1, 0.6, self.name, close,
                               self._atr_stop(df, 1, close),
                               self._atr_target(df, 1, close))
        if abs(phase - math.pi / 2) < 0.5:
            return TradeSignal(-1, 0.6, self.name, close,
                               self._atr_stop(df, -1, close),
                               self._atr_target(df, -1, close))
        return None


class HurstExponentStrategy(BaseStrategy):
    """
    Hurst exponent: H > 0.6 = trending (follow trend), H < 0.4 = mean-reverting.
    Adapts strategy type based on measured H.
    """
    name = "hurst_adaptive"
    min_bars = 100

    def _hurst(self, series: np.ndarray, max_lag: int = 20) -> float:
        """Compute Hurst exponent via R/S analysis."""
        lags = range(2, max_lag)
        tau = [np.std(np.subtract(series[lag:], series[:-lag]))
               for lag in lags]
        if len(tau) < 2 or np.std(tau) == 0:
            return 0.5
        try:
            poly = np.polyfit(np.log(list(lags)), np.log(tau), 1)
            return poly[0]
        except Exception:
            return 0.5

    def generate_signal(self, df, symbol, regime) -> Optional[TradeSignal]:
        c = df["close"].values.astype(float)
        h = self._hurst(c[-100:])
        close = float(c[-1])
        adx   = self._last(df, "adx", 0)
        rsi   = self._last(df, "rsi_14", 50)

        if h > 0.60:
            # Trending market — follow momentum
            ret_10 = self._last(df, "ret_10", 0)
            if ret_10 > 0.01 and adx > 20:
                return TradeSignal(1, min(0.75, h), self.name, close,
                                   self._atr_stop(df, 1, close),
                                   self._atr_target(df, 1, close),
                                   metadata={"hurst": h, "mode": "trend"})
            if ret_10 < -0.01 and adx > 20:
                return TradeSignal(-1, min(0.75, h), self.name, close,
                                   self._atr_stop(df, -1, close),
                                   self._atr_target(df, -1, close),
                                   metadata={"hurst": h, "mode": "trend"})

        if h < 0.40:
            # Mean-reverting market — fade extremes
            if rsi < 30:
                return TradeSignal(1, min(0.70, 1 - h * 2), self.name, close,
                                   self._atr_stop(df, 1, close),
                                   self._atr_target(df, 1, close, 1.5),
                                   metadata={"hurst": h, "mode": "reversion"})
            if rsi > 70:
                return TradeSignal(-1, min(0.70, 1 - h * 2), self.name, close,
                                   self._atr_stop(df, -1, close),
                                   self._atr_target(df, -1, close, 1.5),
                                   metadata={"hurst": h, "mode": "reversion"})
        return None
