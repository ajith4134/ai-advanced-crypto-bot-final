"""Short-term memory — recent items (trades, debates, signals) with bounded size."""
import json
import threading
from typing import Any, Optional

from ai_civilization.memory.store import get_memory_store, now_iso


_DEFAULT_MAX_ROWS = 2000   # auto-prune to this many entries


class ShortTermMemory:

    def __init__(self, max_rows: int = _DEFAULT_MAX_ROWS):
        self._max_rows = max_rows
        self._store = get_memory_store()
        self._lock  = threading.Lock()

    def add(self, kind: str, content: dict, tags: str = "") -> int:
        rid = self._store.insert(
            "short_term",
            ts=now_iso(),
            kind=kind,
            content=json.dumps(content, default=str),
            tags=tags,
        )
        if rid % 100 == 0:
            self._prune()
        return rid

    def recent(self, kind: Optional[str] = None, limit: int = 50) -> list[dict]:
        if kind is None:
            rows = self._store.query(
                "SELECT * FROM short_term ORDER BY id DESC LIMIT ?", (limit,))
        else:
            rows = self._store.query(
                "SELECT * FROM short_term WHERE kind=? ORDER BY id DESC LIMIT ?",
                (kind, limit))
        for r in rows:
            try:
                r["content"] = json.loads(r["content"])
            except Exception:
                pass
        return rows

    def count(self) -> int:
        return self._store.count("short_term")

    def _prune(self) -> None:
        with self._lock:
            n = self._store.count("short_term")
            if n <= self._max_rows:
                return
            self._store.execute(
                """DELETE FROM short_term WHERE id IN (
                       SELECT id FROM short_term ORDER BY id ASC LIMIT ?
                   )""",
                (n - self._max_rows,),
            )


_singleton: Optional[ShortTermMemory] = None
_lock = threading.Lock()


def get_short_term() -> ShortTermMemory:
    global _singleton
    with _lock:
        if _singleton is None:
            _singleton = ShortTermMemory()
    return _singleton
