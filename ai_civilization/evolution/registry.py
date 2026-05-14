"""
GenomeRegistry — singleton population of all strategy genomes.

Persisted to storage/ai_civilization/strategy_genomes.json. Indexed by
strategy_name and species for fast lookups. Outcome attribution updates
genome performance + ranking dimensions (Step 7 keeps these calibrated).
"""
import json
import threading
from datetime import datetime, timezone
from typing import Any, Optional

from core.logger import get_logger

from ai_civilization.config            import GENOMES_FILE
from ai_civilization.evolution.genome  import (Genome, STATUS_ACTIVE,
                                               STATUS_GRAVEYARD, STATUS_SUSPENDED)

log = get_logger("civ.evolution.registry")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class GenomeRegistry:

    def __init__(self):
        self._lock = threading.Lock()
        self._genomes: dict[str, Genome] = {}
        self._index_by_name:    dict[str, set[str]] = {}
        self._index_by_species: dict[str, set[str]] = {}
        self._index_by_status:  dict[str, set[str]] = {}
        self._load()

    # ── CRUD ────────────────────────────────────────────────────────────────

    def register(self, genome: Genome) -> str:
        with self._lock:
            self._genomes[genome.genome_id] = genome
            self._index_by_name.setdefault(genome.strategy_name, set()).add(genome.genome_id)
            self._index_by_species.setdefault(genome.species, set()).add(genome.genome_id)
            self._index_by_status.setdefault(genome.status, set()).add(genome.genome_id)
            self._save_locked()
        return genome.genome_id

    def get(self, genome_id: str) -> Optional[Genome]:
        with self._lock:
            return self._genomes.get(genome_id)

    def all(self) -> list[Genome]:
        with self._lock:
            return list(self._genomes.values())

    def all_active(self) -> list[Genome]:
        with self._lock:
            return [g for g in self._genomes.values() if g.status == STATUS_ACTIVE]

    def by_strategy_name(self, name: str) -> list[Genome]:
        with self._lock:
            ids = self._index_by_name.get(name, set())
            return [self._genomes[i] for i in ids if i in self._genomes]

    def by_species(self, species: str) -> list[Genome]:
        with self._lock:
            ids = self._index_by_species.get(species, set())
            return [self._genomes[i] for i in ids
                    if i in self._genomes and self._genomes[i].status == STATUS_ACTIVE]

    def by_status(self, status: str) -> list[Genome]:
        with self._lock:
            ids = self._index_by_status.get(status, set())
            return [self._genomes[i] for i in ids if i in self._genomes]

    def count(self) -> int:
        with self._lock:
            return len(self._genomes)

    def count_active(self) -> int:
        with self._lock:
            return sum(1 for g in self._genomes.values() if g.status == STATUS_ACTIVE)

    # ── Status transitions ──────────────────────────────────────────────────

    def set_status(
        self, genome_id: str, new_status: str, reason: str = ""
    ) -> bool:
        with self._lock:
            g = self._genomes.get(genome_id)
            if g is None:
                return False
            old = g.status
            if old == new_status:
                return False
            self._index_by_status.get(old, set()).discard(genome_id)
            g.status = new_status
            g.last_active = _now_iso()
            g.mutation_history.append({
                "op": "status_change",
                "from": old,
                "to":   new_status,
                "reason": reason,
                "ts": g.last_active,
            })
            self._index_by_status.setdefault(new_status, set()).add(genome_id)
            self._save_locked()
        log.info(f"genome {genome_id}: {old} -> {new_status} ({reason})")
        return True

    def set_status_by_strategy(
        self, strategy_name: str, new_status: str,
        from_status: Optional[str] = None, reason: str = ""
    ) -> int:
        """
        Change status for ALL genomes of a strategy in one call.
        If from_status is given, only genomes currently at that status are changed.
        Returns number of genomes updated.
        """
        updated = 0
        with self._lock:
            ids = list(self._index_by_name.get(strategy_name, set()))
        for gid in ids:
            g = self._genomes.get(gid)
            if g is None:
                continue
            if from_status and g.status != from_status:
                continue
            self.set_status(gid, new_status, reason=reason)
            updated += 1
        return updated

    # ── Performance update ─────────────────────────────────────────────────

    def update_performance(
        self,
        genome_id: str,
        n_trades: Optional[int]   = None,
        win_rate: Optional[float] = None,
        avg_pnl_pct: Optional[float] = None,
        max_drawdown_pct: Optional[float] = None,
        sharpe: Optional[float] = None,
        regime_compatibility: Optional[dict] = None,
    ) -> bool:
        with self._lock:
            g = self._genomes.get(genome_id)
            if g is None:
                return False
            if n_trades        is not None: g.n_trades        = int(n_trades)
            if win_rate        is not None: g.win_rate        = float(win_rate)
            if avg_pnl_pct     is not None: g.avg_pnl_pct     = float(avg_pnl_pct)
            if max_drawdown_pct is not None: g.max_drawdown_pct = float(max_drawdown_pct)
            if sharpe          is not None: g.sharpe          = float(sharpe)
            if regime_compatibility is not None:
                g.regime_compatibility = dict(regime_compatibility)
            g.last_active = _now_iso()
            self._save_locked()
        return True

    def apply_ranking(
        self,
        genome_id: str,
        trust_score:                  Optional[float] = None,
        robustness_score:             Optional[float] = None,
        anti_fragility_score:         Optional[float] = None,
        overfitting_risk_score:       Optional[float] = None,
        confidence_calibration_score: Optional[float] = None,
    ) -> bool:
        with self._lock:
            g = self._genomes.get(genome_id)
            if g is None:
                return False
            for attr, val in (
                ("trust_score", trust_score),
                ("robustness_score", robustness_score),
                ("anti_fragility_score", anti_fragility_score),
                ("overfitting_risk_score", overfitting_risk_score),
                ("confidence_calibration_score", confidence_calibration_score),
            ):
                if val is not None:
                    setattr(g, attr, float(min(1.0, max(0.0, val))))
            self._save_locked()
        return True

    # ── Persistence ─────────────────────────────────────────────────────────

    def _save_locked(self) -> None:
        try:
            payload = {gid: g.to_dict() for gid, g in self._genomes.items()}
            GENOMES_FILE.write_text(json.dumps(payload, indent=2, default=str))
        except Exception as e:
            log.error(f"GenomeRegistry save failed: {e}")

    def _load(self) -> None:
        if not GENOMES_FILE.exists():
            return
        try:
            data = json.loads(GENOMES_FILE.read_text())
            for gid, raw in data.items():
                g = Genome.from_dict(raw)
                self._genomes[gid] = g
                self._index_by_name.setdefault(g.strategy_name, set()).add(gid)
                self._index_by_species.setdefault(g.species, set()).add(gid)
                self._index_by_status.setdefault(g.status, set()).add(gid)
            log.info(f"GenomeRegistry loaded {len(self._genomes)} genomes")
        except Exception as e:
            log.error(f"GenomeRegistry load failed: {e}")


_singleton: Optional[GenomeRegistry] = None
_lock = threading.Lock()


def get_genome_registry() -> GenomeRegistry:
    global _singleton
    with _lock:
        if _singleton is None:
            _singleton = GenomeRegistry()
    return _singleton
