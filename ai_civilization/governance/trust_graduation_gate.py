"""
Trust Graduation Gate — the user-facing staged promotion system.

User flow:
  1. Dashboard shows the current control mode + the next stage's criteria.
  2. When all criteria pass, the "Promote to <stage>" button enables.
  3. User clicks. Gate consults meta-board + immutable rules; if all OK,
     calls control_mode.set_mode(target).
  4. Auto-revoke watchdog monitors live performance; if degraded, demotes.
  5. User can demote at any time via demote() or engage the kill switch.
  6. Per-organ override exposed for finer-grained sovereignty (e.g. promote
     sizing first, vetoes only later).
"""
import threading
from dataclasses import asdict
from datetime import datetime, timezone
from typing import Optional

from core.logger import get_logger

from ai_civilization.config import (
    GATE_STAGE_1_BLEND, GATE_STAGE_2_BLEND, GATE_STAGE_3_BLEND,
)
from ai_civilization.control_mode import (
    ControlMode, ControlAuthority, get_control, ORGANS,
)
from ai_civilization.governance.kill_switch        import get_kill_switch
from ai_civilization.governance.promotion_criteria import (
    evaluate_for_stage, CriteriaReport,
)
from ai_civilization.governance.auto_revoke        import get_auto_revoke
from ai_civilization.governance.immutable_rules    import (
    audit as rules_audit, all_rules,
)

log = get_logger("civ.gov.trust_gate")


# Stages a user can request via the dashboard buttons
PROMOTABLE_STAGES = (
    ControlMode.LIVE_STAGE_1,
    ControlMode.LIVE_STAGE_2,
    ControlMode.LIVE_STAGE_3,
    ControlMode.LIVE_SOVEREIGN,
)

DEMOTION_PATH = {
    ControlMode.LIVE_SOVEREIGN: ControlMode.LIVE_STAGE_3,
    ControlMode.LIVE_STAGE_3:   ControlMode.LIVE_STAGE_2,
    ControlMode.LIVE_STAGE_2:   ControlMode.LIVE_STAGE_1,
    ControlMode.LIVE_STAGE_1:   ControlMode.LIVE_ADVISORY,
}


class TrustGraduationGate:

    def __init__(self):
        self._lock = threading.Lock()
        self._control = get_control()

    # ── Evaluation ───────────────────────────────────────────────────────────

    def can_promote_to(self, target: ControlMode) -> tuple[bool, str, CriteriaReport]:
        """Returns (allowed, reason, full_criteria_report)."""
        if target not in PROMOTABLE_STAGES:
            return False, "invalid_target_stage", CriteriaReport(
                target_stage=target.value, criteria=[], all_passed=False,
            )

        # Block if kill switch engaged
        if get_kill_switch().is_engaged():
            return False, "kill_switch_engaged", CriteriaReport(
                target_stage=target.value, criteria=[], all_passed=False,
                blocking_summary="kill switch engaged",
            )

        # Immutable rule violations forbid any promotion
        violations = rules_audit()
        if violations:
            return False, "immutable_rules_violated", CriteriaReport(
                target_stage=target.value, criteria=[], all_passed=False,
                blocking_summary=f"{len(violations)} immutable rule violation(s)",
            )

        report = evaluate_for_stage(target)
        if not report.all_passed:
            return False, f"criteria_unmet:{report.blocking_summary}", report

        # Meta-board veto check
        try:
            from ai_civilization.councils.meta import get_meta_council_board
            ok, why = get_meta_council_board().permit_control_mode_promotion(target.value)
            if not ok:
                return False, f"meta_board:{why}", report
        except Exception as e:
            log.debug(f"meta-board permit unavailable: {e}")

        return True, "ok", report

    # ── Action ───────────────────────────────────────────────────────────────

    def promote_to(self, target: ControlMode, user_reason: str = "") -> dict:
        """User pressed the button. Verify, execute, log."""
        ok, reason, report = self.can_promote_to(target)
        if not ok:
            return {
                "promoted":  False,
                "from":      self._control.get_mode().value,
                "target":    target.value,
                "reason":    reason,
                "criteria":  [asdict(c) for c in report.criteria],
            }
        old_mode = self._control.get_mode().value
        self._control.set_mode(
            target,
            reason=f"trust_graduation: {user_reason or 'user_promote'}",
        )
        log.warning(
            f"TRUST GRADUATION: {old_mode} -> {target.value} "
            f"(user_reason: {user_reason or 'unspecified'})"
        )
        return {
            "promoted":  True,
            "from":      old_mode,
            "target":    target.value,
            "criteria":  [asdict(c) for c in report.criteria],
        }

    def demote(self, user_reason: str = "manual") -> dict:
        """One-step demote in the standard chain (kill switch is a separate path)."""
        cur = self._control.get_mode()
        if cur not in DEMOTION_PATH:
            return {"demoted": False, "reason": "not_in_active_stage",
                    "current": cur.value}
        new_mode = DEMOTION_PATH[cur]
        self._control.set_mode(new_mode, reason=f"manual_demote: {user_reason}")
        log.warning(f"manual demote: {cur.value} -> {new_mode.value}  reason={user_reason}")
        return {"demoted": True, "from": cur.value, "to": new_mode.value,
                "reason": user_reason}

    def emergency_kill(self, user_reason: str = "user_kill_switch") -> dict:
        """Engage kill switch — bypasses civilization fully and sets mode disabled."""
        get_kill_switch().engage(user_reason)
        self._control.set_mode(
            ControlMode.DISABLED,
            reason=f"kill_switch: {user_reason}",
        )
        return {
            "kill_engaged": True,
            "mode":         ControlMode.DISABLED.value,
            "reason":       user_reason,
        }

    # ── Per-organ promotion (finer-grained authority) ────────────────────────

    def override_organ(self, organ: str, weight: float, user_reason: str = "") -> dict:
        if organ not in ORGANS:
            return {"ok": False, "reason": f"unknown_organ:{organ}"}
        # Veto authority cannot be granted before stage 3
        if organ == "veto" and self._control.get_mode() not in (
            ControlMode.LIVE_STAGE_3, ControlMode.LIVE_SOVEREIGN,
            ControlMode.PAPER_SOVEREIGN,
        ):
            return {"ok": False,
                    "reason": "veto_reserved_for_stage_3_or_sovereign"}
        self._control.override_organ_authority(organ, float(weight))
        log.info(f"organ override: {organ}={weight:.2f}  reason={user_reason}")
        return {"ok": True, "organ": organ, "weight": float(weight)}

    # ── Dashboard state ──────────────────────────────────────────────────────

    def dashboard_state(self) -> dict:
        """Everything the dashboard needs to render the gate UI."""
        ctl = get_control()
        cur_mode = ctl.get_mode()

        stages: list[dict] = []
        for target in PROMOTABLE_STAGES:
            ok, reason, report = self.can_promote_to(target)
            blend = {
                ControlMode.LIVE_STAGE_1:  GATE_STAGE_1_BLEND,
                ControlMode.LIVE_STAGE_2:  GATE_STAGE_2_BLEND,
                ControlMode.LIVE_STAGE_3:  GATE_STAGE_3_BLEND,
                ControlMode.LIVE_SOVEREIGN: 1.0,
            }.get(target, 0.0)
            stages.append({
                "name":        target.value,
                "blend":       blend,
                "ready":       ok,
                "blocking":    reason if not ok else "",
                "is_current":  (cur_mode == target),
                "criteria":    [asdict(c) for c in report.criteria],
            })

        return {
            "current_mode":       cur_mode.value,
            "authority":          ctl.status()["authority"],
            "kill_switch":        get_kill_switch().status(),
            "stages":             stages,
            "auto_revoke_status": get_auto_revoke().status(),
            "immutable_rules":    all_rules(),
        }


_singleton: Optional[TrustGraduationGate] = None
_lock = threading.Lock()


def get_trust_gate() -> TrustGraduationGate:
    global _singleton
    with _lock:
        if _singleton is None:
            _singleton = TrustGraduationGate()
    return _singleton
