"""
Order flow and market microstructure strategies:
  - Order Book Imbalance
  - Funding Rate Extreme
  - Liquidation Level Cluster
  - Long/Short Ratio Extreme
  - Open Interest Divergence
  - Bid/Ask Absorption
"""
import numpy as np
import pandas as pd
from typing import Optional, Dict

from strategies.base_strategy import BaseStrategy, TradeSignal


class OrderBookImbalanceStrategy(BaseStrategy):
    """Trade in the direction of strong order book imbalance."""
    name = "ob_imbalance"
    min_bars = 10

    def __init__(self, imbalance_threshold: float = 0.25,
                 min_spread_pct: float = 0.0,
                 max_spread_pct: float = 0.003):
        self.imbalance_threshold = imbalance_threshold
        self.max_spread_pct = max_spread_pct

    def generate_signal(self, df, symbol, regime) -> Optional[TradeSignal]:
        if "ob_imbalance" not in df.columns:
            return None
        imbal  = self._last(df, "ob_imbalance", 0)
        spread = self._last(df, "spread_pct", 0)
        close  = self._last(df, "close")

        if spread > self.max_spread_pct:
            return None

        bid_wall = bool(self._last(df, "bid_wall", 0))
        ask_wall = bool(self._last(df, "ask_wall", 0))

        if imbal > self.imbalance_threshold and not ask_wall:
            strength = min(0.75, imbal * 1.5)
            return TradeSignal(1, strength, self.name, close,
                               self._atr_stop(df, 1, close, 1.0),
                               self._atr_target(df, 1, close, 2.0),
                               metadata={"imbalance": imbal})
        if imbal < -self.imbalance_threshold and not bid_wall:
            strength = min(0.75, abs(imbal) * 1.5)
            return TradeSignal(-1, strength, self.name, close,
                               self._atr_stop(df, -1, close, 1.0),
                               self._atr_target(df, -1, close, 2.0),
                               metadata={"imbalance": imbal})
        return None


class FundingRateStrategy(BaseStrategy):
    """
    Extreme funding rates suggest overcrowded positions.
    Very positive funding → longs over-leveraged → fade SHORT.
    Very negative funding → shorts over-leveraged → fade LONG.
    """
    name = "funding_rate"
    min_bars = 10

    def __init__(self, extreme_threshold: float = 0.001):
        self.threshold = extreme_threshold

    def generate_signal(self, df, symbol, regime) -> Optional[TradeSignal]:
        if "funding_rate" not in df.columns:
            return None
        fr    = self._last(df, "funding_rate", 0)
        close = self._last(df, "close")
        rsi   = self._last(df, "rsi_14", 50)

        if fr > self.threshold and rsi > 55:
            # High funding + price strong → longs overextended, potential short
            return TradeSignal(-1, min(0.7, fr / self.threshold * 0.3), self.name,
                               close, self._atr_stop(df, -1, close),
                               self._atr_target(df, -1, close),
                               metadata={"funding_rate": fr})
        if fr < -self.threshold and rsi < 45:
            # Negative funding + price weak → shorts overextended, potential long
            return TradeSignal(1, min(0.7, abs(fr) / self.threshold * 0.3), self.name,
                               close, self._atr_stop(df, 1, close),
                               self._atr_target(df, 1, close),
                               metadata={"funding_rate": fr})
        return None


class LongShortRatioStrategy(BaseStrategy):
    """Crowd positioning extremes are contrarian signals."""
    name = "long_short_ratio"
    min_bars = 10

    def __init__(self, extreme_long: float = 0.70, extreme_short: float = 0.35):
        self.extreme_long  = extreme_long
        self.extreme_short = extreme_short

    def generate_signal(self, df, symbol, regime) -> Optional[TradeSignal]:
        if "long_account" not in df.columns:
            return None
        long_pct = self._last(df, "long_account", 0.5)
        close    = self._last(df, "close")
        adx      = self._last(df, "adx", 0)

        if adx > 40:  # Don't fade strong trends
            return None

        if long_pct > self.extreme_long:
            # Crowd massively long → contrarian short
            strength = min(0.65, (long_pct - self.extreme_long) * 3)
            return TradeSignal(-1, strength, self.name, close,
                               self._atr_stop(df, -1, close),
                               self._atr_target(df, -1, close),
                               metadata={"long_pct": long_pct})
        if long_pct < self.extreme_short:
            # Crowd massively short → contrarian long
            strength = min(0.65, (self.extreme_short - long_pct) * 3)
            return TradeSignal(1, strength, self.name, close,
                               self._atr_stop(df, 1, close),
                               self._atr_target(df, 1, close),
                               metadata={"long_pct": long_pct})
        return None


class OpenInterestDivergence(BaseStrategy):
    """OI rising with price falling = bearish; OI falling with price rising = exhaustion."""
    name = "oi_divergence"
    min_bars = 10

    def generate_signal(self, df, symbol, regime) -> Optional[TradeSignal]:
        if "open_interest" not in df.columns:
            return None
        oi    = self._last(df, "open_interest", 0)
        close = self._last(df, "close")
        if len(df) < 5 or oi == 0:
            return None

        price_ret = self._last(df, "ret_5", 0)
        # Simple: if OI > 0 and price rising, trend is confirmed
        if oi > 0 and price_ret > 0.01 and self._last(df, "adx", 0) > 20:
            return TradeSignal(1, 0.6, self.name, close,
                               self._atr_stop(df, 1, close),
                               self._atr_target(df, 1, close))
        if oi > 0 and price_ret < -0.01 and self._last(df, "adx", 0) > 20:
            return TradeSignal(-1, 0.6, self.name, close,
                               self._atr_stop(df, -1, close),
                               self._atr_target(df, -1, close))
        return None
