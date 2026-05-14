"""
Mean reversion strategies:
  - RSI Extreme Reversion
  - Bollinger Band Reversion
  - Z-Score Mean Reversion
  - VWAP Reversion
  - Keltner Channel Reversion
  - Stochastic Extreme Reversion
  - CCI Extreme Reversion
  - Williams %R Reversion
  - Cointegration Spread Reversion
"""
import numpy as np
import pandas as pd
from typing import Optional

from strategies.base_strategy import BaseStrategy, TradeSignal


class RSIReversionStrategy(BaseStrategy):
    """RSI extreme levels with reversal candle confirmation."""
    name = "rsi_reversion"
    min_bars = 30
    applicable_regimes = ["ranging", "high_volatility"]

    def __init__(self, oversold: float = 28.0, overbought: float = 72.0):
        self.oversold   = oversold
        self.overbought = overbought

    def generate_signal(self, df, symbol, regime) -> Optional[TradeSignal]:
        if "rsi_14" not in df.columns:
            return None
        rsi   = self._last(df, "rsi_14", 50)
        close = self._last(df, "close")
        is_bullish = self._last(df, "is_bullish", 0)
        prev_rsi   = self._prev(df, "rsi_14", 1, 50)

        if rsi < self.oversold and prev_rsi <= rsi and is_bullish:
            strength = min(1.0, (self.oversold - rsi) / self.oversold * 2)
            return TradeSignal(1, strength, self.name, close,
                               self._atr_stop(df, 1, close, 1.0),
                               self._atr_target(df, 1, close, 2.0))
        if rsi > self.overbought and prev_rsi >= rsi and not is_bullish:
            strength = min(1.0, (rsi - self.overbought) / (100 - self.overbought) * 2)
            return TradeSignal(-1, strength, self.name, close,
                               self._atr_stop(df, -1, close, 1.0),
                               self._atr_target(df, -1, close, 2.0))
        return None


class BollingerBandReversionStrategy(BaseStrategy):
    """Price touches/pierces band then reverses."""
    name = "bb_reversion"
    min_bars = 30
    applicable_regimes = ["ranging"]

    def generate_signal(self, df, symbol, regime) -> Optional[TradeSignal]:
        if not all(c in df.columns for c in ["bb_upper", "bb_lower", "bb_pct"]):
            return None
        close    = self._last(df, "close")
        bb_pct   = self._last(df, "bb_pct", 0.5)
        bb_upper = self._last(df, "bb_upper", 0)
        bb_lower = self._last(df, "bb_lower", 0)
        bb_mid   = self._last(df, "bb_mid", close)
        prev_close = self._prev(df, "close")
        adx = self._last(df, "adx", 0)

        if adx > 35:  # Skip in strong trend
            return None

        # Bounce from lower band
        if close < bb_lower and prev_close >= bb_lower:
            rsi = self._last(df, "rsi_14", 50)
            strength = min(0.85, (1 - bb_pct) * 0.6 + (40 - rsi) / 40 * 0.4)
            return TradeSignal(1, max(0.3, strength), self.name, close,
                               bb_lower - (bb_upper - bb_lower) * 0.1,
                               bb_mid)
        # Rejection from upper band
        if close > bb_upper and prev_close <= bb_upper:
            rsi = self._last(df, "rsi_14", 50)
            strength = min(0.85, bb_pct * 0.6 + (rsi - 60) / 40 * 0.4)
            return TradeSignal(-1, max(0.3, strength), self.name, close,
                               bb_upper + (bb_upper - bb_lower) * 0.1,
                               bb_mid)
        return None


class ZScoreReversionStrategy(BaseStrategy):
    """Statistical Z-score extreme reversion."""
    name = "zscore_reversion"
    min_bars = 30
    applicable_regimes = ["ranging"]

    def __init__(self, entry_z: float = 2.0, exit_z: float = 0.5):
        self.entry_z = entry_z
        self.exit_z  = exit_z

    def generate_signal(self, df, symbol, regime) -> Optional[TradeSignal]:
        if "zscore_20" not in df.columns:
            return None
        z     = self._last(df, "zscore_20", 0)
        close = self._last(df, "close")
        adx   = self._last(df, "adx", 0)

        if adx > 35:
            return None

        if z < -self.entry_z:
            strength = min(0.9, abs(z) / 4.0)
            return TradeSignal(1, strength, self.name, close,
                               self._atr_stop(df, 1, close, 1.0),
                               self._atr_target(df, 1, close, 1.5))
        if z > self.entry_z:
            strength = min(0.9, abs(z) / 4.0)
            return TradeSignal(-1, strength, self.name, close,
                               self._atr_stop(df, -1, close, 1.0),
                               self._atr_target(df, -1, close, 1.5))
        return None


class VWAPReversionStrategy(BaseStrategy):
    """Strong deviation from VWAP with exhaustion signal."""
    name = "vwap_reversion"
    min_bars = 20
    applicable_regimes = ["ranging", "high_volatility"]

    def __init__(self, dev_threshold: float = 2.0):
        self.dev_threshold = dev_threshold

    def generate_signal(self, df, symbol, regime) -> Optional[TradeSignal]:
        if "vwap_dev" not in df.columns:
            return None
        dev   = self._last(df, "vwap_dev", 0)
        close = self._last(df, "close")
        vwap  = self._last(df, "vwap", 0)
        rsi   = self._last(df, "rsi_14", 50)
        adx   = self._last(df, "adx", 0)

        if adx > 35 or vwap == 0:
            return None

        if dev < -self.dev_threshold and rsi < 40:
            strength = min(0.8, abs(dev) / 4.0)
            return TradeSignal(1, strength, self.name, close,
                               close - abs(close - vwap) * 0.5, vwap)
        if dev > self.dev_threshold and rsi > 60:
            strength = min(0.8, abs(dev) / 4.0)
            return TradeSignal(-1, strength, self.name, close,
                               close + abs(close - vwap) * 0.5, vwap)
        return None


class KeltnerReversionStrategy(BaseStrategy):
    """Price beyond Keltner channel with RSI confirmation."""
    name = "keltner_reversion"
    min_bars = 30
    applicable_regimes = ["ranging"]

    def generate_signal(self, df, symbol, regime) -> Optional[TradeSignal]:
        if not all(c in df.columns for c in ["kc_upper", "kc_lower"]):
            return None
        close    = self._last(df, "close")
        kc_upper = self._last(df, "kc_upper", 0)
        kc_lower = self._last(df, "kc_lower", 0)
        kc_mid   = self._last(df, "kc_mid", close)
        rsi      = self._last(df, "rsi_14", 50)

        if close < kc_lower and rsi < 35:
            strength = (35 - rsi) / 35.0
            return TradeSignal(1, min(0.8, strength), self.name, close,
                               kc_lower - (kc_upper - kc_lower) * 0.1, kc_mid)
        if close > kc_upper and rsi > 65:
            strength = (rsi - 65) / 35.0
            return TradeSignal(-1, min(0.8, strength), self.name, close,
                               kc_upper + (kc_upper - kc_lower) * 0.1, kc_mid)
        return None


class StochasticReversionStrategy(BaseStrategy):
    """Stochastic K/D cross at extreme levels."""
    name = "stoch_reversion"
    min_bars = 20
    applicable_regimes = ["ranging", "high_volatility"]

    def generate_signal(self, df, symbol, regime) -> Optional[TradeSignal]:
        if not all(c in df.columns for c in ["stoch_k", "stoch_d"]):
            return None
        k = self._last(df, "stoch_k", 50)
        d = self._last(df, "stoch_d", 50)
        close = self._last(df, "close")
        adx   = self._last(df, "adx", 0)

        if adx > 35:
            return None

        if k < 20 and d < 20 and self._crosses_above(df, "stoch_k", "stoch_d"):
            strength = (20 - min(k, d)) / 20.0 * 0.75
            return TradeSignal(1, strength, self.name, close,
                               self._atr_stop(df, 1, close),
                               self._atr_target(df, 1, close, 2.0))
        if k > 80 and d > 80 and self._crosses_below(df, "stoch_k", "stoch_d"):
            strength = (max(k, d) - 80) / 20.0 * 0.75
            return TradeSignal(-1, strength, self.name, close,
                               self._atr_stop(df, -1, close),
                               self._atr_target(df, -1, close, 2.0))
        return None


class CCIReversionStrategy(BaseStrategy):
    """CCI extreme levels reversal."""
    name = "cci_reversion"
    min_bars = 25
    applicable_regimes = ["ranging"]

    def generate_signal(self, df, symbol, regime) -> Optional[TradeSignal]:
        if "cci_20" not in df.columns:
            return None
        cci   = self._last(df, "cci_20", 0)
        prev  = self._prev(df, "cci_20", 1, 0)
        close = self._last(df, "close")
        adx   = self._last(df, "adx", 0)

        if adx > 35:
            return None

        if cci < -150 and prev < cci:  # Turning up from extreme low
            strength = min(0.75, abs(cci + 100) / 200)
            return TradeSignal(1, strength, self.name, close,
                               self._atr_stop(df, 1, close),
                               self._atr_target(df, 1, close, 2.0))
        if cci > 150 and prev > cci:   # Turning down from extreme high
            strength = min(0.75, abs(cci - 100) / 200)
            return TradeSignal(-1, strength, self.name, close,
                               self._atr_stop(df, -1, close),
                               self._atr_target(df, -1, close, 2.0))
        return None


class WilliamsRReversionStrategy(BaseStrategy):
    """Williams %R extreme reversal."""
    name = "willr_reversion"
    min_bars = 20
    applicable_regimes = ["ranging"]

    def generate_signal(self, df, symbol, regime) -> Optional[TradeSignal]:
        if "willr_14" not in df.columns:
            return None
        wr    = self._last(df, "willr_14", -50)
        prev  = self._prev(df, "willr_14", 1, -50)
        close = self._last(df, "close")

        if wr < -85 and prev < wr:
            return TradeSignal(1, 0.6, self.name, close,
                               self._atr_stop(df, 1, close),
                               self._atr_target(df, 1, close, 2.0))
        if wr > -15 and prev > wr:
            return TradeSignal(-1, 0.6, self.name, close,
                               self._atr_stop(df, -1, close),
                               self._atr_target(df, -1, close, 2.0))
        return None
