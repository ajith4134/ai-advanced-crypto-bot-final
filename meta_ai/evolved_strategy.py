"""Wrapper that turns a StrategyIndividual into a BaseStrategy for the selector."""
from typing import Optional
import pandas as pd
from strategies.base_strategy import BaseStrategy, TradeSignal


class EvolutionaryStrategy(BaseStrategy):
    """Wraps a genetic algorithm-evolved individual as a live strategy."""

    def __init__(self, individual):
        self._individual = individual
        self.name = f"evolved_{individual.name[-8:]}"
        self.min_bars = 20

    def generate_signal(self, df: pd.DataFrame,
                        symbol: str, regime: str) -> Optional[TradeSignal]:
        if len(df) < self.min_bars:
            return None
        row = df.iloc[-1]
        if not self._individual.evaluate(row):
            return None
        close = float(row.get("close", 0))
        if close <= 0:
            return None
        direction = self._individual.direction
        return TradeSignal(
            direction   = direction,
            strength    = float(self._individual.strength),
            strategy    = self.name,
            entry_price = close,
            stop_loss   = self._atr_stop(df, direction, close, 1.5),
            take_profit = self._atr_target(df, direction, close, 3.0),
            metadata    = {
                "fitness":  self._individual.fitness,
                "genes":    len(self._individual.genes),
                "generation": self._individual.generation,
            },
        )
