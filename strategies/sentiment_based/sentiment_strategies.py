"""
Sentiment-based strategies:
  - Fear & Greed Index Contrarian
  - Social Sentiment Momentum
  - News Event Momentum
  - On-Chain Stablecoin Velocity
  - Composite Sentiment Score
"""
import numpy as np
import pandas as pd
from typing import Optional

from strategies.base_strategy import BaseStrategy, TradeSignal


class FearGreedStrategy(BaseStrategy):
    """
    Fear & Greed Index contrarian and momentum signals.
    Extreme fear → buy (contrarian).
    Extreme greed → sell (contrarian).
    Rising from extreme → momentum.
    """
    name = "fear_greed"
    min_bars = 5

    def __init__(self, extreme_fear: int = 20, extreme_greed: int = 80):
        self.extreme_fear  = extreme_fear
        self.extreme_greed = extreme_greed

    def generate_signal_from_score(self, fg_score: int, df: pd.DataFrame,
                                    symbol: str, regime: str) -> Optional[TradeSignal]:
        if fg_score is None:
            return None
        close = self._last(df, "close")
        adx   = self._last(df, "adx", 0)

        if fg_score <= self.extreme_fear:
            # Extreme fear = buying opportunity
            strength = (self.extreme_fear - fg_score) / self.extreme_fear * 0.7
            return TradeSignal(1, min(0.75, strength), self.name, close,
                               self._atr_stop(df, 1, close, 2.0),
                               self._atr_target(df, 1, close, 4.0),
                               metadata={"fg_score": fg_score, "mode": "extreme_fear"})

        if fg_score >= self.extreme_greed:
            # Extreme greed = selling opportunity
            strength = (fg_score - self.extreme_greed) / (100 - self.extreme_greed) * 0.7
            return TradeSignal(-1, min(0.75, strength), self.name, close,
                               self._atr_stop(df, -1, close, 2.0),
                               self._atr_target(df, -1, close, 4.0),
                               metadata={"fg_score": fg_score, "mode": "extreme_greed"})
        return None

    def generate_signal(self, df, symbol, regime) -> Optional[TradeSignal]:
        return None  # Uses generate_signal_from_score instead


class SentimentMomentumStrategy(BaseStrategy):
    """Rising positive sentiment + price momentum → long."""
    name = "sentiment_momentum"
    min_bars = 10

    def generate_signal_with_sentiment(self, df: pd.DataFrame, sentiment: float,
                                        symbol: str, regime: str) -> Optional[TradeSignal]:
        """sentiment: -1 to 1 composite score."""
        close = self._last(df, "close")
        adx   = self._last(df, "adx", 0)
        ret5  = self._last(df, "ret_5", 0)

        if sentiment > 0.3 and ret5 > 0.01 and adx > 20:
            strength = min(0.75, sentiment * 0.5 + ret5 * 10)
            return TradeSignal(1, strength, self.name, close,
                               self._atr_stop(df, 1, close),
                               self._atr_target(df, 1, close),
                               metadata={"sentiment": sentiment})
        if sentiment < -0.3 and ret5 < -0.01 and adx > 20:
            strength = min(0.75, abs(sentiment) * 0.5 + abs(ret5) * 10)
            return TradeSignal(-1, strength, self.name, close,
                               self._atr_stop(df, -1, close),
                               self._atr_target(df, -1, close),
                               metadata={"sentiment": sentiment})
        return None

    def generate_signal(self, df, symbol, regime) -> Optional[TradeSignal]:
        # Requires external sentiment injection
        return None


class OnChainSignalStrategy(BaseStrategy):
    """
    On-chain data signals:
    - Stablecoin velocity rising → buying pressure incoming → long
    - Exchange inflow spike → selling pressure → short
    """
    name = "onchain_signal"
    min_bars = 5

    def generate_signal_with_onchain(self, df: pd.DataFrame,
                                      stablecoin_velocity: float,
                                      exchange_inflow_change: float,
                                      symbol: str, regime: str) -> Optional[TradeSignal]:
        close = self._last(df, "close")
        ret10 = self._last(df, "ret_10", 0)

        if stablecoin_velocity > 1.3 and ret10 > 0:
            return TradeSignal(1, 0.65, self.name, close,
                               self._atr_stop(df, 1, close),
                               self._atr_target(df, 1, close),
                               metadata={"stable_vel": stablecoin_velocity})
        if exchange_inflow_change > 0.3 and ret10 < 0:
            return TradeSignal(-1, 0.65, self.name, close,
                               self._atr_stop(df, -1, close),
                               self._atr_target(df, -1, close),
                               metadata={"inflow_chg": exchange_inflow_change})
        return None

    def generate_signal(self, df, symbol, regime) -> Optional[TradeSignal]:
        return None
