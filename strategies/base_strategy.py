"""
Base strategy class. All strategies inherit from this.
Each strategy produces a TradeSignal with direction, strength, and metadata.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional, Dict, List
import pandas as pd
import numpy as np


@dataclass
class TradeSignal:
    direction: int          # 1=long, -1=short, 0=no signal
    strength: float         # 0.0 to 1.0 — conviction of this strategy
    strategy_name: str
    entry_price: Optional[float] = None
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    timeframe: str = "15m"
    metadata: Dict = field(default_factory=dict)

    @property
    def is_valid(self) -> bool:
        return self.direction != 0 and self.strength > 0


class BaseStrategy(ABC):
    """
    Base class for all trading strategies.
    Each strategy reads an enriched DataFrame (indicators pre-computed)
    and returns a TradeSignal.
    """

    name: str = "base"
    min_bars: int = 50          # minimum bars required
    applicable_regimes: List[str] = []   # empty = all regimes

    def __call__(self, df: pd.DataFrame, symbol: str = "",
                 regime: str = "unknown") -> Optional[TradeSignal]:
        if len(df) < self.min_bars:
            return None
        # When regime is "unknown" (HMM not yet trained), allow all strategies to run.
        # A specific-regime strategy is only filtered when we actually know the regime.
        if self.applicable_regimes and regime not in self.applicable_regimes and regime != "unknown":
            return None
        return self.generate_signal(df, symbol, regime)

    @abstractmethod
    def generate_signal(self, df: pd.DataFrame, symbol: str,
                         regime: str) -> Optional[TradeSignal]:
        pass

    def _last(self, df: pd.DataFrame, col: str, default=0):
        val = df[col].iloc[-1] if col in df.columns else default
        return float(val) if val is not None and not (isinstance(val, float) and np.isnan(val)) else float(default)

    def _prev(self, df: pd.DataFrame, col: str, n: int = 1, default=0):
        if col not in df.columns or len(df) <= n:
            return float(default)
        val = df[col].iloc[-1 - n]
        return float(val) if val is not None and not (isinstance(val, float) and np.isnan(val)) else float(default)

    def _crosses_above(self, df: pd.DataFrame, col_a: str, col_b: str) -> bool:
        """col_a crosses above col_b on last bar."""
        if len(df) < 2:
            return False
        now_a, now_b = self._last(df, col_a), self._last(df, col_b)
        prev_a, prev_b = self._prev(df, col_a), self._prev(df, col_b)
        return (now_a > now_b) and (prev_a <= prev_b)

    def _crosses_below(self, df: pd.DataFrame, col_a: str, col_b: str) -> bool:
        if len(df) < 2:
            return False
        now_a, now_b = self._last(df, col_a), self._last(df, col_b)
        prev_a, prev_b = self._prev(df, col_a), self._prev(df, col_b)
        return (now_a < now_b) and (prev_a >= prev_b)

    def _atr_stop(self, df: pd.DataFrame, direction: int,
                   entry_price: float, mult: float = 1.5) -> float:
        atr = self._last(df, "atr_14", entry_price * 0.01)
        return entry_price - direction * atr * mult

    def _atr_target(self, df: pd.DataFrame, direction: int,
                     entry_price: float, mult: float = 3.0) -> float:
        atr = self._last(df, "atr_14", entry_price * 0.01)
        return entry_price + direction * atr * mult
