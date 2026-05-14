"""
Psychological memory — fear, greed, panic, euphoria signatures.

Each entry captures a market psychological state observed at a point in time.
Used by the world model (Step 9) to recognize when current conditions echo
past psychological regimes.
"""
import json
import threading
from typing import Any, Optional

from ai_civilization.memory.store import get_memory_store, now_iso


# Common signature kinds. Free-form strings allowed; these are conventional.
KIND_PANIC      = "panic"
KIND_EUPHORIA   = "euphoria"
KIND_CAPITULATION = "capitulation"
KIND_COMPLACENCY = "complacency"
KIND_FEAR_GREED = "fear_greed"


class PsychologicalMemory:

    def __init__(self):
        self._store = get_memory_store()

    def record_signature(
        self,
        signature_kind: str,
        signature_data: dict,
        intensity: float = 0.5,
        tags: str = "",
    ) -> int:
        return self._store.insert(
            "psychological",
            ts=now_iso(),
            signature_kind=signature_kind,
            signature_data=json.dumps(signature_data, default=str),
            intensity=float(intensity),
            tags=tags,
        )

    def find_by_kind(self, kind: str, limit: int = 50) -> list[dict]:
        rows = self._store.query(
            "SELECT * FROM psychological WHERE signature_kind=? ORDER BY intensity DESC LIMIT ?",
            (kind, limit),
        )
        for r in rows:
            try:
                r["signature_data"] = json.loads(r["signature_data"])
            except Exception:
                pass
        return rows

    def all_recent(self, limit: int = 100) -> list[dict]:
        rows = self._store.query(
            "SELECT * FROM psychological ORDER BY id DESC LIMIT ?", (limit,))
        for r in rows:
            try:
                r["signature_data"] = json.loads(r["signature_data"])
            except Exception:
                pass
        return rows

    def count(self) -> int:
        return self._store.count("psychological")


_singleton: Optional[PsychologicalMemory] = None
_lock = threading.Lock()


def get_psychological() -> PsychologicalMemory:
    global _singleton
    with _lock:
        if _singleton is None:
            _singleton = PsychologicalMemory()
    return _singleton
