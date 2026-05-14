"""
Strategic memory — portfolio compositions that survived which regimes.

A "composition" is a {strategy_name: weight} mapping. Each row records the
realized Sharpe + max drawdown when that composition was active during a
given regime. Reads inform Executive Capital Governor capital allocation
recommendations and the Reality Validator (Step 8).
"""
import json
import threading
from typing import Any, Optional

from ai_civilization.memory.store import get_memory_store, now_iso


class StrategicMemory:

    def __init__(self):
        self._store = get_memory_store()

    def record_composition(
        self,
        regime:      str,
        composition: dict,
        sharpe:      Optional[float] = None,
        max_dd:      Optional[float] = None,
        n_trades:    int  = 0,
        tags:        str  = "",
    ) -> int:
        return self._store.insert(
            "strategic",
            ts=now_iso(),
            regime=regime,
            composition=json.dumps(composition, sort_keys=True),
            sharpe=sharpe,
            max_dd=max_dd,
            n_trades=int(n_trades),
            tags=tags,
        )

    def best_for_regime(self, regime: str, limit: int = 5) -> list[dict]:
        rows = self._store.query(
            """SELECT * FROM strategic
               WHERE regime=? AND sharpe IS NOT NULL
               ORDER BY sharpe DESC LIMIT ?""",
            (regime, limit),
        )
        for r in rows:
            try:
                r["composition"] = json.loads(r["composition"])
            except Exception:
                pass
        return rows

    def count(self) -> int:
        return self._store.count("strategic")


_singleton: Optional[StrategicMemory] = None
_lock = threading.Lock()


def get_strategic() -> StrategicMemory:
    global _singleton
    with _lock:
        if _singleton is None:
            _singleton = StrategicMemory()
    return _singleton
