"""
Vector store — local cosine similarity for text and numeric vectors.

No external dependency beyond numpy. Storage is a JSON file under
storage/ai_civilization/vector_store/. The slot exists so future steps can
embed semantic memory rules, threat signatures, or strategy genomes.

For v1 the only actual user is optional: the world model (Step 9) and
reflection (Step 4) may persist vectors here. Semantic recall in Step 3 uses
keyword overlap (sufficient and faster).
"""
import json
import threading
from pathlib import Path
from typing import Any, Optional

import numpy as np

from core.logger import get_logger
from ai_civilization.config import VECTOR_STORE_DIR

log = get_logger("civ.memory.vector")


class VectorStore:

    def __init__(self, name: str = "default"):
        self._name = name
        self._lock = threading.Lock()
        self._dir  = VECTOR_STORE_DIR
        self._dir.mkdir(parents=True, exist_ok=True)
        self._path = self._dir / f"{name}.json"
        self._vecs: dict[str, np.ndarray] = {}
        self._payloads: dict[str, dict] = {}
        self._load()

    def store(self, key: str, vector: list, payload: Optional[dict] = None) -> None:
        v = np.asarray(vector, dtype=np.float32)
        n = float(np.linalg.norm(v))
        if n > 0:
            v = v / n
        with self._lock:
            self._vecs[key] = v
            self._payloads[key] = payload or {}
            self._save_locked()

    def search(self, query: list, k: int = 5) -> list[tuple[str, float, dict]]:
        q = np.asarray(query, dtype=np.float32)
        n = float(np.linalg.norm(q))
        if n > 0:
            q = q / n
        with self._lock:
            if not self._vecs:
                return []
            keys = list(self._vecs.keys())
            mat  = np.stack([self._vecs[k] for k in keys])
            sims = mat @ q
            order = np.argsort(-sims)[:k]
            return [(keys[i], float(sims[i]), self._payloads[keys[i]]) for i in order]

    def count(self) -> int:
        with self._lock:
            return len(self._vecs)

    def _save_locked(self) -> None:
        try:
            blob = {
                "vectors":  {k: v.tolist() for k, v in self._vecs.items()},
                "payloads": self._payloads,
            }
            self._path.write_text(json.dumps(blob))
        except Exception as e:
            log.error(f"VectorStore save failed: {e}")

    def _load(self) -> None:
        if not self._path.exists():
            return
        try:
            blob = json.loads(self._path.read_text())
            self._vecs = {
                k: np.asarray(v, dtype=np.float32)
                for k, v in blob.get("vectors", {}).items()
            }
            self._payloads = blob.get("payloads", {})
            log.info(f"VectorStore[{self._name}] loaded ({len(self._vecs)} vectors)")
        except Exception as e:
            log.error(f"VectorStore load failed: {e}")


_stores: dict[str, VectorStore] = {}
_lock = threading.Lock()


def get_vector_store(name: str = "default") -> VectorStore:
    with _lock:
        s = _stores.get(name)
        if s is None:
            s = VectorStore(name)
            _stores[name] = s
        return s
