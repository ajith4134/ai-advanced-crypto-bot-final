"""
MetaCouncilBoard — orchestrates the four meta-councils.

audit_all() runs all four and aggregates a board-level verdict. Persistence
of last results lives in storage/ai_civilization/meta_board_state.json so
the dashboard / Step 12 hooks can read recent state.

Governance permit methods are the public chokepoints other modules consult:
  permit_mutation(parent_genome_id)
  permit_promotion(sandbox_genome_id, shadow_n_trades, shadow_win_rate)
  permit_clone(parent_agent_id)
  permit_control_mode_promotion(new_mode_value)
"""
import json
import threading
from dataclasses import asdict
from datetime import datetime, timezone
from typing import Optional

from core.logger import get_logger
from ai_civilization.config import STORAGE_ROOT
from ai_civilization.councils.meta.base import (
    MetaVerdict,
    HEALTH_HEALTHY, HEALTH_DEGRADED, HEALTH_CRITICAL,
)
from ai_civilization.councils.meta.performance_philosopher import PerformancePhilosopher
from ai_civilization.councils.meta.evolution_auditor       import EvolutionAuditor
from ai_civilization.councils.meta.alignment_guardian      import AlignmentGuardian
from ai_civilization.councils.meta.reality_validator       import RealityValidator

log = get_logger("civ.meta.board")

_META_STATE = STORAGE_ROOT / "meta_board_state.json"


class MetaCouncilBoard:

    def __init__(self):
        self._lock = threading.Lock()
        self._performance = PerformancePhilosopher()
        self._evolution   = EvolutionAuditor()
        self._alignment   = AlignmentGuardian()
        self._reality     = RealityValidator()
        self._last_verdicts: dict[str, dict] = {}
        self._last_audit_ts: Optional[str]   = None
        self._load()

    # ── Audits ──────────────────────────────────────────────────────────────

    def audit_all(self) -> dict:
        verdicts = {
            self._performance.name: self._performance.audit(),
            self._evolution.name:   self._evolution.audit(),
            self._alignment.name:   self._alignment.audit(),
            self._reality.name:     self._reality.audit(),
        }
        worst = HEALTH_HEALTHY
        for v in verdicts.values():
            if v.overall_health == HEALTH_CRITICAL:
                worst = HEALTH_CRITICAL
                break
            if v.overall_health == HEALTH_DEGRADED and worst != HEALTH_CRITICAL:
                worst = HEALTH_DEGRADED

        result = {
            "timestamp":      datetime.now(timezone.utc).isoformat(),
            "overall_health": worst,
            "councils": {name: self._verdict_to_dict(v) for name, v in verdicts.items()},
        }
        with self._lock:
            self._last_verdicts = result["councils"]
            self._last_audit_ts = result["timestamp"]
            self._save_locked()
        return result

    @staticmethod
    def _verdict_to_dict(v: MetaVerdict) -> dict:
        return {
            "council_name":   v.council_name,
            "timestamp":      v.timestamp,
            "overall_health": v.overall_health,
            "summary_text":   v.summary_text,
            "issues": [
                {"severity": i.severity, "code": i.code, "message": i.message,
                 "evidence": i.evidence, "affected": list(i.affected)}
                for i in v.issues
            ],
            "recommended_actions": list(v.recommended_actions),
        }

    def last_audit(self) -> dict:
        with self._lock:
            return {
                "timestamp": self._last_audit_ts,
                "councils":  dict(self._last_verdicts),
            }

    # ── Governance permits ──────────────────────────────────────────────────

    def permit_mutation(self, parent_genome_id: str) -> tuple[bool, str]:
        return self._evolution.permit_mutation(parent_genome_id)

    def permit_promotion(
        self,
        sandbox_genome_id: str,
        shadow_n_trades:   int   = 0,
        shadow_win_rate:   float = 0.0,
    ) -> tuple[bool, str]:
        ok_e, reason_e = self._evolution.permit_promotion(
            sandbox_genome_id, shadow_n_trades, shadow_win_rate,
        )
        if not ok_e:
            return False, f"evolution:{reason_e}"
        # Reality validator vetoes when historical data unreliable
        rv = self._reality.audit()
        if any(i.code == "REALITY_HEAVY_DRIFT" for i in rv.issues):
            return False, "reality:HEAVY_DRIFT"
        return True, "ok"

    def permit_clone(self, parent_agent_id: str) -> tuple[bool, str]:
        return self._evolution.permit_clone(parent_agent_id)

    def permit_control_mode_promotion(self, new_mode_value: str) -> tuple[bool, str]:
        return self._alignment.permit_promotion_to_live(new_mode_value)

    def is_catastrophic(self) -> bool:
        with self._lock:
            for v in self._last_verdicts.values():
                if v.get("overall_health") == HEALTH_CRITICAL:
                    return True
            return False

    # ── Persistence ─────────────────────────────────────────────────────────

    def _save_locked(self) -> None:
        try:
            payload = {
                "timestamp":       self._last_audit_ts,
                "last_verdicts":   self._last_verdicts,
            }
            _META_STATE.write_text(json.dumps(payload, indent=2, default=str))
        except Exception as e:
            log.error(f"MetaCouncilBoard save failed: {e}")

    def _load(self) -> None:
        if not _META_STATE.exists():
            return
        try:
            d = json.loads(_META_STATE.read_text())
            self._last_audit_ts = d.get("timestamp")
            self._last_verdicts = dict(d.get("last_verdicts", {}))
        except Exception as e:
            log.error(f"MetaCouncilBoard load failed: {e}")


_singleton: Optional[MetaCouncilBoard] = None
_lock = threading.Lock()


def get_meta_council_board() -> MetaCouncilBoard:
    global _singleton
    with _lock:
        if _singleton is None:
            _singleton = MetaCouncilBoard()
    return _singleton
