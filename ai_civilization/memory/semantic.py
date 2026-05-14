"""
Semantic memory — abstract truths discovered by reflection.

Each row is a rule like:
  "momentum strategies fail when capital_heat > 0.70"
with structured conditions + a support count + confidence.

Recall is keyword-overlap based for v1 (no LLM, no embedding model). The
vector_store module can be used for richer retrieval where needed.
"""
import json
import re
import threading
from typing import Any, Optional

from ai_civilization.memory.store import get_memory_store, now_iso


_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def _tokens(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(text.lower()))


class SemanticMemory:

    def __init__(self):
        self._store = get_memory_store()

    def add_rule(
        self,
        rule_text:  str,
        conditions: dict,
        confidence: float = 0.5,
        tags:       str   = "",
    ) -> None:
        """Add a rule. If it already exists, support increments and confidence updates."""
        self._store.upsert_semantic(
            rule_text=rule_text,
            conditions=conditions,
            support_inc=1,
            new_confidence=float(confidence),
            tags=tags,
        )

    def retrieve_for_context(self, context_text: str, limit: int = 10) -> list[dict]:
        ctx = _tokens(context_text)
        rows = self._store.query(
            "SELECT * FROM semantic ORDER BY confidence DESC, support DESC LIMIT 200")
        scored: list[tuple[float, dict]] = []
        for r in rows:
            tok = _tokens(r["rule_text"]) | _tokens(r.get("tags", "") or "")
            overlap = len(ctx & tok)
            if overlap == 0:
                continue
            score = overlap * float(r["confidence"]) + 0.001 * float(r["support"])
            try:
                r["conditions"] = json.loads(r["conditions"])
            except Exception:
                pass
            scored.append((score, r))
        scored.sort(reverse=True, key=lambda x: x[0])
        return [r for _, r in scored[:limit]]

    def top_rules(self, limit: int = 20) -> list[dict]:
        rows = self._store.query(
            "SELECT * FROM semantic ORDER BY confidence DESC, support DESC LIMIT ?",
            (limit,))
        for r in rows:
            try:
                r["conditions"] = json.loads(r["conditions"])
            except Exception:
                pass
        return rows

    def count(self) -> int:
        return self._store.count("semantic")


_singleton: Optional[SemanticMemory] = None
_lock = threading.Lock()


def get_semantic() -> SemanticMemory:
    global _singleton
    with _lock:
        if _singleton is None:
            _singleton = SemanticMemory()
    return _singleton
