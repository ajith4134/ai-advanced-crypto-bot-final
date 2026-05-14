"""
Episodic memory — major events that should NOT be forgotten:
  - large wins / large losses (importance = z-score of pnl)
  - regime transitions
  - drawdown breaches
  - kill switch engagements
  - any event explicitly recorded by reflection (Step 4)
"""
import json
import threading
from typing import Any, Optional

from ai_civilization.memory.store import get_memory_store, now_iso


# Importance threshold above which a trade outcome is auto-promoted to episodic
_IMPORTANCE_FLOOR = 1.5   # roughly 1.5 std devs from the mean pnl


class EpisodicMemory:

    def __init__(self):
        self._store = get_memory_store()

    def record(
        self,
        event_kind: str,
        content: dict,
        importance: float,
        tags: str = "",
    ) -> Optional[int]:
        if importance < _IMPORTANCE_FLOOR and event_kind == "trade_outcome":
            return None
        return self._store.insert(
            "episodic",
            ts=now_iso(),
            event_kind=event_kind,
            importance=float(importance),
            content=json.dumps(content, default=str),
            tags=tags,
        )

    def force_record(
        self,
        event_kind: str,
        content: dict,
        importance: float = 1.0,
        tags: str = "",
    ) -> int:
        """Bypasses the importance floor — for explicit major events."""
        return self._store.insert(
            "episodic",
            ts=now_iso(),
            event_kind=event_kind,
            importance=float(importance),
            content=json.dumps(content, default=str),
            tags=tags,
        )

    def find_similar(self, kind: Optional[str] = None, limit: int = 20) -> list[dict]:
        if kind is None:
            rows = self._store.query(
                "SELECT * FROM episodic ORDER BY importance DESC LIMIT ?", (limit,))
        else:
            rows = self._store.query(
                "SELECT * FROM episodic WHERE event_kind=? ORDER BY importance DESC LIMIT ?",
                (kind, limit))
        for r in rows:
            try:
                r["content"] = json.loads(r["content"])
            except Exception:
                pass
        return rows

    def count(self) -> int:
        return self._store.count("episodic")


_singleton: Optional[EpisodicMemory] = None
_lock = threading.Lock()


def get_episodic() -> EpisodicMemory:
    global _singleton
    with _lock:
        if _singleton is None:
            _singleton = EpisodicMemory()
    return _singleton
