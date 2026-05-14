"""
Procedural memory — execution profile per (strategy x regime x 6-hour bucket).

Runs as an incremental aggregator. On every trade close, the running stats
for the matching cell update. Reads serve other organs (Alpha Architect's
regime-continuation refinement, governor's allocation gates).
"""
import threading
from typing import Optional

from ai_civilization.memory.store import get_memory_store


class ProceduralMemory:

    def __init__(self):
        self._store = get_memory_store()
        self._lock  = threading.Lock()

    @staticmethod
    def _hour_bucket(hour: int) -> int:
        return (int(hour) // 6) * 6

    def update_from_trade(
        self,
        strategy: str,
        regime:   str,
        hour:     int,
        won:      bool,
        pnl_pct:  float,
        mfe_pct:  Optional[float] = None,
        mae_pct:  Optional[float] = None,
    ) -> None:
        bucket = self._hour_bucket(hour)
        with self._lock:
            rows = self._store.query(
                "SELECT * FROM procedural WHERE strategy=? AND regime=? AND hour_bucket=?",
                (strategy, regime, bucket),
            )
            if rows:
                r = rows[0]
                n = int(r["n_trades"])
                wr = float(r["win_rate"])
                mfe = float(r["avg_mfe"])
                mae = float(r["avg_mae"])
                pnl = float(r["avg_pnl"])
                n_new   = n + 1
                wr_new  = (wr * n + (1.0 if won else 0.0)) / n_new
                pnl_new = (pnl * n + float(pnl_pct))      / n_new
                mfe_new = (mfe * n + float(mfe_pct or 0)) / n_new if mfe_pct is not None else mfe
                mae_new = (mae * n + float(mae_pct or 0)) / n_new if mae_pct is not None else mae
            else:
                n_new   = 1
                wr_new  = 1.0 if won else 0.0
                pnl_new = float(pnl_pct)
                mfe_new = float(mfe_pct or 0)
                mae_new = float(mae_pct or 0)
            self._store.upsert_procedural(
                strategy=strategy, regime=regime, hour_bucket=bucket,
                n_trades=n_new, win_rate=wr_new,
                avg_mfe=mfe_new, avg_mae=mae_new, avg_pnl=pnl_new,
            )

    def get_profile(
        self, strategy: str, regime: str, hour: int,
    ) -> Optional[dict]:
        bucket = self._hour_bucket(hour)
        rows = self._store.query(
            "SELECT * FROM procedural WHERE strategy=? AND regime=? AND hour_bucket=?",
            (strategy, regime, bucket),
        )
        return rows[0] if rows else None

    def all_profiles_for_strategy(self, strategy: str) -> list[dict]:
        return self._store.query(
            "SELECT * FROM procedural WHERE strategy=? ORDER BY win_rate DESC",
            (strategy,),
        )

    def count(self) -> int:
        return self._store.count("procedural")


_singleton: Optional[ProceduralMemory] = None
_lock = threading.Lock()


def get_procedural() -> ProceduralMemory:
    global _singleton
    with _lock:
        if _singleton is None:
            _singleton = ProceduralMemory()
    return _singleton
