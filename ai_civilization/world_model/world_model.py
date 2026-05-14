"""
WorldModel — top-level aggregator for regime + liquidity + fear/greed +
self-awareness. Exposes a single composite snapshot.

Step 12 hooks read get_world_model().snapshot() to gate trades; the dashboard
displays it in the civilization tab.
"""
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

from core.logger import get_logger

from ai_civilization.world_model.regime_view      import RegimeView,      RegimeReading
from ai_civilization.world_model.liquidity_model  import LiquidityModel,  LiquidityReading
from ai_civilization.world_model.fear_greed_model import FearGreedModel,  FearGreedReading
from ai_civilization.world_model.self_awareness   import (
    SelfAwareness, AwarenessVerdict,
)

log = get_logger("civ.world.world_model")


@dataclass
class WorldSnapshot:
    timestamp:          str
    regime:             RegimeReading
    liquidity:          LiquidityReading
    fear_greed:         FearGreedReading
    awareness:          AwarenessVerdict


class WorldModel:

    def __init__(self):
        self._lock         = threading.Lock()
        self._regime_view  = RegimeView()
        self._liquidity    = LiquidityModel()
        self._fear_greed   = FearGreedModel()
        self._self_aware   = SelfAwareness()
        self._cached: Optional[WorldSnapshot] = None
        self._cached_at: Optional[float] = None

    def snapshot(self, max_age_seconds: int = 5) -> WorldSnapshot:
        """Returns cached snapshot if fresh, else recomputes."""
        with self._lock:
            now = datetime.now(timezone.utc).timestamp()
            if (
                self._cached is not None
                and self._cached_at is not None
                and (now - self._cached_at) < max_age_seconds
            ):
                return self._cached
        return self.refresh()

    def refresh(self) -> WorldSnapshot:
        regime    = self._regime_view.read()
        liquidity = self._liquidity.read()
        fg        = self._fear_greed.read()
        aware     = self._self_aware.evaluate(regime=regime, liquidity=liquidity,
                                              fear_greed=fg)
        snap = WorldSnapshot(
            timestamp = datetime.now(timezone.utc).isoformat(),
            regime    = regime,
            liquidity = liquidity,
            fear_greed = fg,
            awareness = aware,
        )
        with self._lock:
            self._cached = snap
            self._cached_at = datetime.now(timezone.utc).timestamp()
        return snap


_singleton: Optional[WorldModel] = None
_lock = threading.Lock()


def get_world_model() -> WorldModel:
    global _singleton
    with _lock:
        if _singleton is None:
            _singleton = WorldModel()
    return _singleton
