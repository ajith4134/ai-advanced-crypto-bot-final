"""
Pattern-based strategies that use the analysis.patterns module:
  - Candlestick Pattern Signal
  - Chart Pattern Signal (H&S, Double Top/Bottom, Triangles)
  - Harmonic Pattern Signal
  - Elliott Wave Signal
  - Wyckoff Phase Signal
"""
import numpy as np
import pandas as pd
from typing import Optional

from strategies.base_strategy import BaseStrategy, TradeSignal
from analysis.patterns import (detect_candlestick_patterns, detect_chart_patterns,
                                 detect_harmonic_patterns, detect_elliott_wave,
                                 detect_wyckoff_phase)


class CandlestickPatternStrategy(BaseStrategy):
    """Trades high-reliability candlestick patterns with trend context."""
    name = "candlestick_pattern"
    min_bars = 20

    # High-reliability patterns and their typical reliability
    BULLISH_PATTERNS = {
        "Morning Star": 0.85, "Morning Doji Star": 0.85,
        "Abandoned Baby": 0.90, "Three White Soldiers": 0.80,
        "Engulfing Pattern": 0.75, "Hammer": 0.70,
        "Inverted Hammer": 0.65, "Piercing Pattern": 0.70,
        "Harami Pattern": 0.60, "Dragonfly Doji": 0.65,
        "Three Outside Up/Down": 0.75, "Three Inside Up/Down": 0.72,
    }
    BEARISH_PATTERNS = {
        "Evening Star": 0.85, "Evening Doji Star": 0.85,
        "Abandoned Baby": 0.90, "Three Black Crows": 0.80,
        "Engulfing Pattern": 0.75, "Shooting Star": 0.70,
        "Hanging Man": 0.65, "Dark Cloud Cover": 0.70,
        "Gravestone Doji": 0.65, "Two Crows": 0.72,
    }

    def generate_signal(self, df, symbol, regime) -> Optional[TradeSignal]:
        patterns = detect_candlestick_patterns(df)
        if not patterns:
            return None

        close = self._last(df, "close")
        adx   = self._last(df, "adx", 0)
        ema50 = self._last(df, "ema_50", close)

        # Bullish patterns (value > 0)
        for pname, reliability in self.BULLISH_PATTERNS.items():
            if patterns.get(pname, 0) > 0:
                # Confirm with trend context
                trend_factor = 1.1 if close > ema50 else 0.85
                strength = reliability * trend_factor * 0.8
                return TradeSignal(1, min(0.9, strength), self.name, close,
                                   self._atr_stop(df, 1, close),
                                   self._atr_target(df, 1, close, 2.5),
                                   metadata={"pattern": pname})

        # Bearish patterns (value < 0)
        for pname, reliability in self.BEARISH_PATTERNS.items():
            if patterns.get(pname, 0) < 0:
                trend_factor = 1.1 if close < ema50 else 0.85
                strength = reliability * trend_factor * 0.8
                return TradeSignal(-1, min(0.9, strength), self.name, close,
                                   self._atr_stop(df, -1, close),
                                   self._atr_target(df, -1, close, 2.5),
                                   metadata={"pattern": pname})
        return None


class ChartPatternStrategy(BaseStrategy):
    """Trades detected chart patterns with their projected targets."""
    name = "chart_pattern"
    min_bars = 40

    def generate_signal(self, df, symbol, regime) -> Optional[TradeSignal]:
        chart_patterns = detect_chart_patterns(df)
        if not chart_patterns:
            return None

        close = self._last(df, "close")
        best = max(chart_patterns, key=lambda p: p["strength"])

        if best["strength"] < 0.6:
            return None

        direction = 1 if best["direction"] == "bullish" else -1
        target = best.get("target") or self._atr_target(df, direction, close)
        sl     = self._atr_stop(df, direction, close)

        return TradeSignal(direction, best["strength"], self.name, close, sl, target,
                           metadata={"pattern": best["name"],
                                      "strength": best["strength"]})


class HarmonicPatternStrategy(BaseStrategy):
    """Trades harmonic patterns (Gartley, Bat, Butterfly, Crab, ABCD)."""
    name = "harmonic_pattern"
    min_bars = 40

    def generate_signal(self, df, symbol, regime) -> Optional[TradeSignal]:
        harmonics = detect_harmonic_patterns(df)
        if not harmonics:
            return None

        close = self._last(df, "close")
        best = max(harmonics, key=lambda p: p["strength"])

        direction = 1 if best["direction"] == "bullish" else -1
        return TradeSignal(direction, best["strength"] * 0.85, self.name, close,
                           self._atr_stop(df, direction, close),
                           self._atr_target(df, direction, close, 3.0),
                           metadata={"pattern": best["name"]})


class ElliottWaveStrategy(BaseStrategy):
    """Trades in the direction of detected Elliott Wave impulse."""
    name = "elliott_wave"
    min_bars = 60

    def generate_signal(self, df, symbol, regime) -> Optional[TradeSignal]:
        wave = detect_elliott_wave(df)
        if not wave:
            return None

        close     = self._last(df, "close")
        wave_type = wave.get("wave", "")
        conf      = wave.get("confidence", 0.5)

        if "bullish" in wave_type:
            return TradeSignal(1, conf * 0.85, self.name, close,
                               self._atr_stop(df, 1, close, 2.0),
                               self._atr_target(df, 1, close, 4.0),
                               metadata={"wave": wave_type})
        if "bearish" in wave_type:
            return TradeSignal(-1, conf * 0.85, self.name, close,
                               self._atr_stop(df, -1, close, 2.0),
                               self._atr_target(df, -1, close, 4.0),
                               metadata={"wave": wave_type})
        return None


class WyckoffPhaseStrategy(BaseStrategy):
    """Trades based on detected Wyckoff market phase."""
    name = "wyckoff_phase"
    min_bars = 50

    def generate_signal(self, df, symbol, regime) -> Optional[TradeSignal]:
        phase = detect_wyckoff_phase(df)
        close = self._last(df, "close")

        if phase == "accumulation":
            # Buying at the end of accumulation before markup
            return TradeSignal(1, 0.75, self.name, close,
                               self._atr_stop(df, 1, close, 1.5),
                               self._atr_target(df, 1, close, 4.0),
                               metadata={"phase": phase})
        if phase == "distribution":
            # Selling at the end of distribution before markdown
            return TradeSignal(-1, 0.75, self.name, close,
                               self._atr_stop(df, -1, close, 1.5),
                               self._atr_target(df, -1, close, 4.0),
                               metadata={"phase": phase})
        if phase == "markup":
            return TradeSignal(1, 0.65, self.name, close,
                               self._atr_stop(df, 1, close),
                               self._atr_target(df, 1, close, 3.0),
                               metadata={"phase": phase})
        if phase == "re_accumulation":
            return TradeSignal(1, 0.6, self.name, close,
                               self._atr_stop(df, 1, close),
                               self._atr_target(df, 1, close, 2.5),
                               metadata={"phase": phase})
        return None
