"""
Strategy graveyard — failed strategies are NOT deleted. They are preserved
with their failure signature so they can be resurrected when current market
conditions match the regime where they originally worked (per the discussion:
"old dead strategies may resurrect in new market conditions").

Sources of admission:
  - Reflection (Step 4) marks chronic underperformers (n>=30, WR<=0.40)
  - Drift detection severity >= 0.5 with degrading direction
  - Meta-councils (Step 8) decide retirement
  - Manual governance action

Resurrection check (Step 7+ may consume): given current regime, return any
graveyard genomes whose pre-death regime_compatibility for that regime was high.
"""
import json
import threading
from datetime import datetime, timezone
from typing import Optional

from core.logger import get_logger

from ai_civilization.config import GRAVEYARD_FILE
from ai_civilization.evolution.registry import get_genome_registry
from ai_civilization.evolution.genome   import Genome, STATUS_GRAVEYARD

log = get_logger("civ.evolution.graveyard")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class Graveyard:
    """
    Lightweight ledger of dead-strategy failure signatures. The full genome
    stays in GenomeRegistry with status=graveyard; this ledger preserves the
    *reason* the strategy died so resurrection logic has structured input.
    """

    def __init__(self):
        self._lock    = threading.Lock()
        self._records: dict[str, dict] = {}   # genome_id -> failure record
        self._load()

    # ── Admission ───────────────────────────────────────────────────────────

    def bury(
        self,
        genome_id:     str,
        cause:         str,
        regime_at_death: str,
        reason_text:   str = "",
        evidence:      Optional[dict] = None,
    ) -> bool:
        reg = get_genome_registry()
        g = reg.get(genome_id)
        if g is None:
            log.warning(f"bury: genome {genome_id} not found")
            return False

        signature = {
            "genome_id":        genome_id,
            "strategy_name":    g.strategy_name,
            "species":          g.species,
            "generation":       g.generation,
            "buried_at":        _now_iso(),
            "cause":            cause,
            "regime_at_death":  regime_at_death,
            "reason_text":      reason_text,
            "evidence":         evidence or {},
            "n_trades_at_death": g.n_trades,
            "win_rate_at_death": g.win_rate,
            "regime_compatibility_at_death": dict(g.regime_compatibility),
        }
        with self._lock:
            self._records[genome_id] = signature
            self._save_locked()

        # Mirror onto the genome itself + flip status
        g.failure_signature = signature
        reg.set_status(genome_id, STATUS_GRAVEYARD, reason=f"buried: {cause}")
        log.warning(f"buried genome {genome_id} ({g.strategy_name}) cause={cause}")
        return True

    # ── Resurrection ────────────────────────────────────────────────────────

    def resurrection_candidates(
        self,
        current_regime:    str,
        min_compatibility: float = 0.55,
        min_pre_death_n:   int   = 20,
    ) -> list[dict]:
        """
        Returns dead strategies whose pre-death regime_compatibility for the
        current regime is high. Caller decides whether to resurrect (Step 7).
        """
        out: list[dict] = []
        with self._lock:
            recs = list(self._records.values())
        for r in recs:
            compat = float(r.get("regime_compatibility_at_death", {}).get(current_regime, 0.0))
            if compat < min_compatibility:
                continue
            if int(r.get("n_trades_at_death", 0)) < min_pre_death_n:
                continue
            out.append({
                "genome_id":      r["genome_id"],
                "strategy_name":  r["strategy_name"],
                "species":        r["species"],
                "regime":         current_regime,
                "compatibility":  compat,
                "buried_at":      r.get("buried_at"),
                "cause":          r.get("cause"),
            })
        out.sort(key=lambda x: -x["compatibility"])
        return out

    def resurrect(self, genome_id: str, reason: str = "") -> bool:
        with self._lock:
            if genome_id not in self._records:
                return False
        reg = get_genome_registry()
        ok = reg.set_status(genome_id, "active", reason=f"resurrect: {reason}")
        if ok:
            with self._lock:
                self._records.pop(genome_id, None)
                self._save_locked()
            log.warning(f"resurrected genome {genome_id} ({reason})")
        return ok

    # ── Inspection ──────────────────────────────────────────────────────────

    def all(self) -> list[dict]:
        with self._lock:
            return list(self._records.values())

    def count(self) -> int:
        with self._lock:
            return len(self._records)

    # ── Persistence ─────────────────────────────────────────────────────────

    def _save_locked(self) -> None:
        try:
            GRAVEYARD_FILE.write_text(json.dumps(self._records, indent=2, default=str))
        except Exception as e:
            log.error(f"Graveyard save failed: {e}")

    def _load(self) -> None:
        if not GRAVEYARD_FILE.exists():
            return
        try:
            self._records = json.loads(GRAVEYARD_FILE.read_text())
            log.info(f"Graveyard loaded {len(self._records)} records")
        except Exception as e:
            log.error(f"Graveyard load failed: {e}")


_singleton: Optional[Graveyard] = None
_lock = threading.Lock()


def get_graveyard() -> Graveyard:
    global _singleton
    with _lock:
        if _singleton is None:
            _singleton = Graveyard()
    return _singleton
