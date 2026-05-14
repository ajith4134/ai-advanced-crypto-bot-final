"""
Breakout strategies:
  - ATR Volatility Breakout
  - Range Breakout (consolidation)
  - Support/Resistance Breakout
  - Bollinger Squeeze Breakout
  - TTM Squeeze Breakout
  - Opening Range Breakout
  - Volume-Confirmed Breakout
  - Chandelier Exit Breakout
"""
import numpy as np
import pandas as pd
from typing import Optional

from strategies.base_strategy import BaseStrategy, TradeSignal


class ATRVolatilityBreakout(BaseStrategy):
    """Price moves more than N*ATR in one bar — momentum breakout."""
    name = "atr_breakout"
    min_bars = 20
    applicable_regimes = ["bull", "bear", "high_volatility"]

    def __init__(self, atr_mult: float = 2.0):
        self.atr_mult = atr_mult

    def generate_signal(self, df, symbol, regime) -> Optional[TradeSignal]:
        if "atr_14" not in df.columns:
            return None
        atr   = self._last(df, "atr_14", 0)
        close = self._last(df, "close")
        prev  = self._prev(df, "close")
        if atr == 0:
            return None

        move = (close - prev) / prev * 100
        if abs(close - prev) > atr * self.atr_mult:
            rel_vol = self._last(df, "rel_volume", 1.0)
            if rel_vol < 1.5:
                return None
            direction = 1 if close > prev else -1
            strength  = min(0.9, abs(close - prev) / atr / 4)
            return TradeSignal(direction, strength, self.name, close,
                               self._atr_stop(df, direction, close),
                               self._atr_target(df, direction, close, 2.0))
        return None


class RangeBreakoutStrategy(BaseStrategy):
    """Price breaks out of N-bar consolidation range."""
    name = "range_breakout"
    min_bars = 30

    def __init__(self, lookback: int = 20, volatility_compress: float = 0.5):
        self.lookback = lookback
        self.compress = volatility_compress

    def generate_signal(self, df, symbol, regime) -> Optional[TradeSignal]:
        if len(df) < self.lookback + 5:
            return None
        close = float(df["close"].iloc[-1])
        highs = df["high"].iloc[-self.lookback - 1:-1].values
        lows  = df["low"].iloc[-self.lookback - 1:-1].values
        range_high = float(np.max(highs))
        range_low  = float(np.min(lows))
        range_size = range_high - range_low

        if range_size == 0:
            return None

        atr = self._last(df, "atr_14", range_size * 0.1)
        # Only trade breakouts from tight ranges
        if range_size > atr * 5:
            return None

        rel_vol = self._last(df, "rel_volume", 1.0)
        if close > range_high and rel_vol > 1.5:
            strength = min(0.85, rel_vol * 0.2 + (close - range_high) / atr * 0.3)
            return TradeSignal(1, strength, self.name, close,
                               range_low, close + range_size)
        if close < range_low and rel_vol > 1.5:
            strength = min(0.85, rel_vol * 0.2 + (range_low - close) / atr * 0.3)
            return TradeSignal(-1, strength, self.name, close,
                               range_high, close - range_size)
        return None


class BollingerSqueezeBreakout(BaseStrategy):
    """Bollinger Bands inside Keltner Channels → energy coiling → breakout."""
    name = "bb_squeeze_breakout"
    min_bars = 30

    def generate_signal(self, df, symbol, regime) -> Optional[TradeSignal]:
        if not all(c in df.columns for c in ["bb_upper", "bb_lower", "kc_upper", "kc_lower"]):
            return None
        close = self._last(df, "close")
        bb_upper = self._last(df, "bb_upper", 0)
        bb_lower = self._last(df, "bb_lower", 0)
        kc_upper = self._last(df, "kc_upper", 0)
        kc_lower = self._last(df, "kc_lower", 0)

        if bb_upper == 0 or kc_upper == 0:
            return None

        prev_squeeze = self._prev(df, "squeeze", 1, 0) if "squeeze" in df.columns else 0
        curr_squeeze = self._last(df, "squeeze", 0)
        rel_vol = self._last(df, "rel_volume", 1.0)
        mom = self._last(df, "mom_10", 0)

        # Squeeze released
        if prev_squeeze == 1 and curr_squeeze == 0:
            if mom > 0 and rel_vol > 1.3:
                return TradeSignal(1, 0.8, self.name, close,
                                   bb_lower, self._atr_target(df, 1, close, 3.0))
            if mom < 0 and rel_vol > 1.3:
                return TradeSignal(-1, 0.8, self.name, close,
                                   bb_upper, self._atr_target(df, -1, close, 3.0))
        return None


class SupportResistanceBreakout(BaseStrategy):
    """Key S/R level break with volume + momentum confirmation."""
    name = "sr_breakout"
    min_bars = 50

    def __init__(self, proximity_pct: float = 0.003, volume_min: float = 1.8):
        self.proximity_pct = proximity_pct
        self.volume_min    = volume_min

    def generate_signal(self, df, symbol, regime) -> Optional[TradeSignal]:
        from analysis.patterns import detect_support_resistance
        close   = float(df["close"].iloc[-1])
        prev    = float(df["close"].iloc[-2])
        rel_vol = self._last(df, "rel_volume", 1.0)

        if rel_vol < self.volume_min:
            return None

        levels = detect_support_resistance(df)
        resistances = levels.get("resistance", [])
        supports    = levels.get("support", [])

        for r in resistances[:3]:
            if (prev < r * (1 + self.proximity_pct) and
                    close > r * (1 + self.proximity_pct * 2)):
                atr = self._last(df, "atr_14", close * 0.01)
                return TradeSignal(1, min(0.85, rel_vol * 0.25), self.name, close,
                                   r - atr, close + atr * 3)

        for s in supports[:3]:
            if (prev > s * (1 - self.proximity_pct) and
                    close < s * (1 - self.proximity_pct * 2)):
                atr = self._last(df, "atr_14", close * 0.01)
                return TradeSignal(-1, min(0.85, rel_vol * 0.25), self.name, close,
                                   s + atr, close - atr * 3)
        return None


class VolumeBreakoutStrategy(BaseStrategy):
    """Price + volume breakout from multi-bar high/low."""
    name = "volume_breakout"
    min_bars = 25
    applicable_regimes = ["bull", "bear", "high_volatility"]

    def __init__(self, lookback: int = 15, vol_mult: float = 2.5):
        self.lookback = lookback
        self.vol_mult = vol_mult

    def generate_signal(self, df, symbol, regime) -> Optional[TradeSignal]:
        if len(df) < self.lookback + 1:
            return None
        close   = float(df["close"].iloc[-1])
        rel_vol = self._last(df, "rel_volume", 1.0)
        if rel_vol < self.vol_mult:
            return None

        period_high = float(df["high"].iloc[-self.lookback - 1:-1].max())
        period_low  = float(df["low"].iloc[-self.lookback - 1:-1].min())
        is_bull = self._last(df, "is_bullish", 0)
        adx     = self._last(df, "adx", 0)

        if close > period_high and is_bull and adx > 15:
            rng = period_high - period_low
            return TradeSignal(1, min(0.9, rel_vol / 5), self.name, close,
                               period_high - rng * 0.3, close + rng)
        if close < period_low and not is_bull and adx > 15:
            rng = period_high - period_low
            return TradeSignal(-1, min(0.9, rel_vol / 5), self.name, close,
                               period_low + rng * 0.3, close - rng)
        return None


class OpeningRangeBreakout(BaseStrategy):
    """
    Opening range breakout: detect first-bar range of the current session
    then trade breakout from it.
    """
    name = "opening_range_breakout"
    min_bars = 30
    applicable_regimes = ["bull", "bear", "high_volatility"]

    def generate_signal(self, df, symbol, regime) -> Optional[TradeSignal]:
        if len(df) < 5:
            return None
        # Use first 4 bars of available data as proxy "opening range"
        or_high = float(df["high"].iloc[:4].max())
        or_low  = float(df["low"].iloc[:4].min())
        close   = float(df["close"].iloc[-1])
        prev    = float(df["close"].iloc[-2])
        rel_vol = self._last(df, "rel_volume", 1.0)
        or_range = or_high - or_low

        if or_range == 0:
            return None

        if close > or_high and prev <= or_high and rel_vol > 1.5:
            return TradeSignal(1, min(0.8, rel_vol * 0.2), self.name, close,
                               or_low, close + or_range)
        if close < or_low and prev >= or_low and rel_vol > 1.5:
            return TradeSignal(-1, min(0.8, rel_vol * 0.2), self.name, close,
                               or_high, close - or_range)
        return None
