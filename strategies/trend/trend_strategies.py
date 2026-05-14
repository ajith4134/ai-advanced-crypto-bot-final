"""
All trend-following strategies:
  - EMA Cross (9/21, 21/50, 50/200)
  - Triple EMA Alignment
  - MACD Trend
  - Ichimoku Cloud
  - SuperTrend
  - ADX + DI
  - Parabolic SAR
  - Donchian Breakout
  - Turtle Trading
  - VWAP Trend
  - Linear Regression Slope
"""
import numpy as np
import pandas as pd
from typing import Optional

from strategies.base_strategy import BaseStrategy, TradeSignal


# ── Native indicator helpers (no pandas-ta dependency) ────────────────────────

def _native_ichimoku(h: np.ndarray, l: np.ndarray):
    """Returns (tenkan, kijun, span_a, span_b) as pd.Series."""
    H = pd.Series(h)
    L = pd.Series(l)
    tenkan = (H.rolling(9).max()  + L.rolling(9).min())  / 2
    kijun  = (H.rolling(26).max() + L.rolling(26).min()) / 2
    span_a = ((tenkan + kijun) / 2).shift(26)
    span_b = ((H.rolling(52).max() + L.rolling(52).min()) / 2).shift(26)
    return tenkan, kijun, span_a, span_b


def _native_supertrend(h: np.ndarray, l: np.ndarray, c: np.ndarray,
                       length: int = 10, multiplier: float = 3.0):
    """Returns (supertrend_values, direction_array) where direction 1=up, -1=down."""
    try:
        import talib
        atr = talib.ATR(h, l, c, length)
    except Exception:
        tr = np.maximum(h - l, np.maximum(
            np.abs(h - np.roll(c, 1)), np.abs(l - np.roll(c, 1))))
        atr = pd.Series(tr).ewm(span=length, adjust=False).mean().values

    hl2  = (h + l) / 2.0
    basic_upper = hl2 + multiplier * atr
    basic_lower = hl2 - multiplier * atr

    n = len(c)
    final_upper = basic_upper.copy()
    final_lower = basic_lower.copy()
    st = np.full(n, np.nan)
    direction = np.zeros(n)

    for i in range(1, n):
        if np.isnan(atr[i]):
            continue
        final_upper[i] = (basic_upper[i]
                          if basic_upper[i] < final_upper[i - 1] or c[i - 1] > final_upper[i - 1]
                          else final_upper[i - 1])
        final_lower[i] = (basic_lower[i]
                          if basic_lower[i] > final_lower[i - 1] or c[i - 1] < final_lower[i - 1]
                          else final_lower[i - 1])
        if np.isnan(st[i - 1]):
            st[i] = final_upper[i]
        elif st[i - 1] == final_upper[i - 1]:
            st[i] = final_lower[i] if c[i] > final_upper[i] else final_upper[i]
        else:
            st[i] = final_upper[i] if c[i] < final_lower[i] else final_lower[i]
        direction[i] = 1 if c[i] > st[i] else -1

    return st, direction


class EMACrossStrategy(BaseStrategy):
    """Fast EMA crosses above/below slow EMA with ADX confirmation."""
    name = "ema_cross"
    min_bars = 55
    applicable_regimes = ["bull", "bear", "unknown"]

    def __init__(self, fast: int = 9, slow: int = 21, adx_min: float = 20.0):
        self.fast = fast
        self.slow = slow
        self.adx_min = adx_min
        self.fast_col = f"ema_{fast}"
        self.slow_col = f"ema_{slow}"

    def generate_signal(self, df, symbol, regime) -> Optional[TradeSignal]:
        if not all(c in df.columns for c in [self.fast_col, self.slow_col]):
            return None
        adx = self._last(df, "adx", 0)
        if adx < self.adx_min:
            return None
        close = self._last(df, "close")
        fast_v = self._last(df, self.fast_col)
        slow_v = self._last(df, self.slow_col)

        if self._crosses_above(df, self.fast_col, self.slow_col):
            sl = self._atr_stop(df, 1, close)
            tp = self._atr_target(df, 1, close)
            strength = min(1.0, (adx - self.adx_min) / 30.0 + 0.3)
            return TradeSignal(1, strength, self.name, close, sl, tp,
                               metadata={"fast": fast_v, "slow": slow_v, "adx": adx})

        if self._crosses_below(df, self.fast_col, self.slow_col):
            sl = self._atr_stop(df, -1, close)
            tp = self._atr_target(df, -1, close)
            strength = min(1.0, (adx - self.adx_min) / 30.0 + 0.3)
            return TradeSignal(-1, strength, self.name, close, sl, tp,
                               metadata={"fast": fast_v, "slow": slow_v, "adx": adx})
        return None


class TripleEMAStrategy(BaseStrategy):
    """All three EMAs aligned in same direction + price confirmation."""
    name = "triple_ema"
    min_bars = 210
    applicable_regimes = ["bull", "bear"]

    def generate_signal(self, df, symbol, regime) -> Optional[TradeSignal]:
        if not all(c in df.columns for c in ["ema_9", "ema_21", "ema_50"]):
            return None
        e9  = self._last(df, "ema_9")
        e21 = self._last(df, "ema_21")
        e50 = self._last(df, "ema_50")
        close = self._last(df, "close")
        adx   = self._last(df, "adx", 0)

        if e9 > e21 > e50 > 0 and close > e9 and adx > 25:
            strength = min(1.0, 0.5 + (adx - 25) / 50)
            return TradeSignal(1, strength, self.name, close,
                               self._atr_stop(df, 1, close),
                               self._atr_target(df, 1, close))
        if e9 < e21 < e50 and close < e9 and adx > 25:
            strength = min(1.0, 0.5 + (adx - 25) / 50)
            return TradeSignal(-1, strength, self.name, close,
                               self._atr_stop(df, -1, close),
                               self._atr_target(df, -1, close))
        return None


class MACDTrendStrategy(BaseStrategy):
    """
    MACD histogram cross with trend filter.
    76.9% win rate on 13 trades — but fires rarely because it requires
    EXACT crossover bar. Fixed: also fires on strong histogram momentum.
    """
    name = "macd_trend"
    min_bars = 40   # reduced from 60 — fires sooner on new listings

    def generate_signal(self, df, symbol, regime) -> Optional[TradeSignal]:
        if "macd_hist" not in df.columns:
            return None
        hist      = self._last(df, "macd_hist")
        prev_hist = self._prev(df, "macd_hist")
        close     = self._last(df, "close")
        # Use ema_21 (closest to 20 that's computed by indicators.py)
        ema21     = self._last(df, "ema_21", close)
        ema50     = self._last(df, "ema_50", close)

        # Signal 1: Classic MACD cross (negative → positive)
        if hist > 0 and prev_hist <= 0 and close > ema21:
            strength = min(1.0, abs(hist) / (abs(hist) + 0.0001) * 0.85)
            return TradeSignal(1, strength, self.name, close,
                               self._atr_stop(df, 1, close),
                               self._atr_target(df, 1, close))
        if hist < 0 and prev_hist >= 0 and close < ema21:
            strength = min(1.0, abs(hist) / (abs(hist) + 0.0001) * 0.85)
            return TradeSignal(-1, strength, self.name, close,
                               self._atr_stop(df, -1, close),
                               self._atr_target(df, -1, close))

        # Signal 2: MACD momentum continuation — histogram growing strongly
        # Fires when: histogram is positive AND accelerating AND price above EMA50
        # This captures the "middle of a trend" entries missed by the crossover-only approach
        try:
            prev2_hist = float(df["macd_hist"].iloc[-3])
            # Histogram growing (acceleration)
            if (hist > 0 and prev_hist > 0 and hist > prev_hist * 1.3
                    and hist > prev2_hist and close > ema50):
                strength = min(0.75, abs(hist) / (abs(hist) + 0.0001) * 0.7)
                return TradeSignal(1, strength, self.name, close,
                                   self._atr_stop(df, 1, close),
                                   self._atr_target(df, 1, close))
            if (hist < 0 and prev_hist < 0 and hist < prev_hist * 1.3
                    and hist < prev2_hist and close < ema50):
                strength = min(0.75, abs(hist) / (abs(hist) + 0.0001) * 0.7)
                return TradeSignal(-1, strength, self.name, close,
                                   self._atr_stop(df, -1, close),
                                   self._atr_target(df, -1, close))
        except Exception:
            pass

        return None


class IchimokuStrategy(BaseStrategy):
    """Ichimoku Kumo breakout + TK cross."""
    name = "ichimoku"
    min_bars = 100

    def generate_signal(self, df, symbol, regime) -> Optional[TradeSignal]:
        close = self._last(df, "close")
        # Compute ichimoku inline if not pre-computed (avoids blocking compute_all)
        span_a = self._last(df, "ichi_isa_9", 0)
        span_b = self._last(df, "ichi_isb_26", 0)
        tenkan = self._last(df, "ichi_its_9", 0)
        kijun  = self._last(df, "ichi_ikg_26", 0)
        if not any([span_a, span_b, tenkan, kijun]):
            try:
                h_arr = df["high"].values.astype(float)
                l_arr = df["low"].values.astype(float)
                ten, kij, spa, spb = _native_ichimoku(h_arr, l_arr)
                df = df.copy()
                df["ichi_its_9"]  = ten.values
                df["ichi_ikg_26"] = kij.values
                df["ichi_isa_9"]  = spa.values
                df["ichi_isb_26"] = spb.values
                span_a = self._last(df, "ichi_isa_9", 0)
                span_b = self._last(df, "ichi_isb_26", 0)
                tenkan = self._last(df, "ichi_its_9", 0)
                kijun  = self._last(df, "ichi_ikg_26", 0)
            except Exception:
                pass

        if not any([span_a, span_b, tenkan, kijun]):
            return None

        cloud_top = max(span_a, span_b) if (span_a and span_b) else 0
        cloud_bot = min(span_a, span_b) if (span_a and span_b) else 0

        if (close > cloud_top > 0 and tenkan > kijun > 0 and
                self._crosses_above(df, "ichi_its_9", "ichi_ikg_26")):
            return TradeSignal(1, 0.8, self.name, close,
                               self._atr_stop(df, 1, close),
                               self._atr_target(df, 1, close))

        if (close < cloud_bot and cloud_bot > 0 and tenkan < kijun and
                self._crosses_below(df, "ichi_its_9", "ichi_ikg_26")):
            return TradeSignal(-1, 0.8, self.name, close,
                               self._atr_stop(df, -1, close),
                               self._atr_target(df, -1, close))
        return None


class SuperTrendStrategy(BaseStrategy):
    """SuperTrend direction change signal."""
    name = "supertrend"
    min_bars = 30

    def generate_signal(self, df, symbol, regime) -> Optional[TradeSignal]:
        close = self._last(df, "close")
        st_cols = [c for c in df.columns if "supertrend" in c.lower() and "d_" in c.lower()]
        if not st_cols:
            try:
                h_arr = df["high"].values.astype(float)
                l_arr = df["low"].values.astype(float)
                c_arr = df["close"].values.astype(float)
                _, direction = _native_supertrend(h_arr, l_arr, c_arr,
                                                  length=10, multiplier=3.0)
                df = df.copy()
                df["supertrend_d_10_3.0"] = direction
                st_cols = ["supertrend_d_10_3.0"]
            except Exception:
                pass
        if not st_cols:
            return None
        direction_col = st_cols[0]
        curr_dir = self._last(df, direction_col, 0)
        prev_dir = self._prev(df, direction_col, 1, 0)

        if curr_dir == 1 and prev_dir == -1:
            return TradeSignal(1, 0.75, self.name, close,
                               self._atr_stop(df, 1, close),
                               self._atr_target(df, 1, close))
        if curr_dir == -1 and prev_dir == 1:
            return TradeSignal(-1, 0.75, self.name, close,
                               self._atr_stop(df, -1, close),
                               self._atr_target(df, -1, close))
        return None


class ADXTrendStrategy(BaseStrategy):
    """ADX trend strength + DI cross."""
    name = "adx_di"
    min_bars = 30

    def generate_signal(self, df, symbol, regime) -> Optional[TradeSignal]:
        if not all(c in df.columns for c in ["adx", "di_plus", "di_minus"]):
            return None
        adx   = self._last(df, "adx", 0)
        close = self._last(df, "close")
        if adx < 25:
            return None

        if self._crosses_above(df, "di_plus", "di_minus"):
            strength = min(1.0, adx / 50.0)
            return TradeSignal(1, strength, self.name, close,
                               self._atr_stop(df, 1, close, 2.0),
                               self._atr_target(df, 1, close, 4.0))
        if self._crosses_below(df, "di_plus", "di_minus"):
            strength = min(1.0, adx / 50.0)
            return TradeSignal(-1, strength, self.name, close,
                               self._atr_stop(df, -1, close, 2.0),
                               self._atr_target(df, -1, close, 4.0))
        return None


class ParabolicSARStrategy(BaseStrategy):
    """Parabolic SAR flip signal."""
    name = "parabolic_sar"
    min_bars = 20

    def generate_signal(self, df, symbol, regime) -> Optional[TradeSignal]:
        if "sar" not in df.columns:
            return None
        close = self._last(df, "close")
        sar   = self._last(df, "sar", 0)
        prev_close = self._prev(df, "close")
        prev_sar   = self._prev(df, "sar", 1, 0)
        if sar == 0 or prev_sar == 0:
            return None

        if prev_close < prev_sar and close > sar:  # SAR flipped below
            return TradeSignal(1, 0.65, self.name, close,
                               sar, self._atr_target(df, 1, close))
        if prev_close > prev_sar and close < sar:  # SAR flipped above
            return TradeSignal(-1, 0.65, self.name, close,
                               sar, self._atr_target(df, -1, close))
        return None


class DonchianBreakoutStrategy(BaseStrategy):
    """Price breaks above/below Donchian channel."""
    name = "donchian_breakout"
    min_bars = 30

    def generate_signal(self, df, symbol, regime) -> Optional[TradeSignal]:
        if "dc_upper" not in df.columns:
            return None
        close = self._last(df, "close")
        prev_close = self._prev(df, "close")
        dc_upper = self._last(df, "dc_upper", 0)
        dc_lower = self._last(df, "dc_lower", float("inf"))
        if dc_upper == 0:
            return None

        rel_vol = self._last(df, "rel_volume", 1.0)
        if rel_vol < 1.2:
            return None

        if close > dc_upper and prev_close <= dc_upper:
            return TradeSignal(1, min(0.9, rel_vol * 0.3), self.name, close,
                               self._atr_stop(df, 1, close),
                               close + (dc_upper - dc_lower))
        if close < dc_lower and prev_close >= dc_lower:
            return TradeSignal(-1, min(0.9, rel_vol * 0.3), self.name, close,
                               self._atr_stop(df, -1, close),
                               close - (dc_upper - dc_lower))
        return None


class VWAPTrendStrategy(BaseStrategy):
    """Price relationship to VWAP with volume confirmation."""
    name = "vwap_trend"
    min_bars = 20
    applicable_regimes = ["bull", "bear", "ranging"]

    def generate_signal(self, df, symbol, regime) -> Optional[TradeSignal]:
        if "vwap" not in df.columns:
            return None
        close = self._last(df, "close")
        vwap  = self._last(df, "vwap", 0)
        if vwap == 0:
            return None

        prev_close = self._prev(df, "close")
        prev_vwap  = self._prev(df, "vwap", 1, vwap)
        rel_vol = self._last(df, "rel_volume", 1.0)
        adx     = self._last(df, "adx", 0)

        if prev_close <= prev_vwap and close > vwap and rel_vol > 1.5 and adx > 20:
            strength = min(0.85, rel_vol * 0.2 + (adx - 20) / 100)
            return TradeSignal(1, strength, self.name, close,
                               vwap, self._atr_target(df, 1, close))
        if prev_close >= prev_vwap and close < vwap and rel_vol > 1.5 and adx > 20:
            strength = min(0.85, rel_vol * 0.2 + (adx - 20) / 100)
            return TradeSignal(-1, strength, self.name, close,
                               vwap, self._atr_target(df, -1, close))
        return None


class LinearRegressionTrendStrategy(BaseStrategy):
    """Linear regression slope direction + price above/below."""
    name = "linreg_trend"
    min_bars = 30

    def generate_signal(self, df, symbol, regime) -> Optional[TradeSignal]:
        if "linreg_slope" not in df.columns:
            return None
        close = self._last(df, "close")
        slope = self._last(df, "linreg_slope", 0)
        angle = self._last(df, "linreg_angle", 0)
        adx   = self._last(df, "adx", 0)

        if abs(angle) < 15 or adx < 20:
            return None

        if slope > 0 and angle > 15:
            strength = min(0.8, abs(angle) / 90.0 * 0.8)
            return TradeSignal(1, strength, self.name, close,
                               self._atr_stop(df, 1, close),
                               self._atr_target(df, 1, close))
        if slope < 0 and angle < -15:
            strength = min(0.8, abs(angle) / 90.0 * 0.8)
            return TradeSignal(-1, strength, self.name, close,
                               self._atr_stop(df, -1, close),
                               self._atr_target(df, -1, close))
        return None
