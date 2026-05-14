"""
Auto-revoke watchdog — if live performance degrades materially vs paper
baseline, the civilization is automatically demoted (one stage at a time)
and an alert is logged. Runs on demand or after each session_review.
"""
import json
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

from core.logger import get_logger

from ai_civilization.config import (
    STORAGE_ROOT,
    GATE_AUTO_REVOKE_DEGRADE_PCT,
)
from ai_civilization.control_mode import (
    ControlMode, ControlAuthority, get_control,
)

log = get_logger("civ.gov.auto_revoke")


_REVOKE_STATE = STORAGE_ROOT / "auto_revoke_state.json"


@dataclass
class RevokeSnapshot:
    last_check_ts:        Optional[str] = None
    last_baseline_wr:     float = 0.0
    last_live_wr:         float = 0.0
    last_live_n_trades:   int   = 0
    last_action:          Optional[str] = None
    last_reason:          Optional[str] = None
    times_demoted:        int = 0


# Demotion path for active stages (one rung down each demote)
_DEMOTION_PATH = {
    ControlMode.LIVE_SOVEREIGN: ControlMode.LIVE_STAGE_3,
    ControlMode.LIVE_STAGE_3:   ControlMode.LIVE_STAGE_2,
    ControlMode.LIVE_STAGE_2:   ControlMode.LIVE_STAGE_1,
    ControlMode.LIVE_STAGE_1:   ControlMode.LIVE_ADVISORY,
}


class AutoRevokeWatchdog:

    def __init__(self):
        self._lock = threading.Lock()
        self._state = RevokeSnapshot()
        self._load()

    # ── Public API ───────────────────────────────────────────────────────────

    def check_and_act(self) -> dict:
        """
        Compares civ live attribution accuracy vs paper baseline. If live
        accuracy is worse than baseline by GATE_AUTO_REVOKE_DEGRADE_PCT, demote
        one stage. Returns a dict describing the action taken.
        """
        ctl = get_control()
        mode = ctl.get_mode()
        if mode not in _DEMOTION_PATH:
            # nothing to demote (advisory or below, or sovereign-without-path)
            return {"action": "no-op", "mode": mode.value, "reason": "not in active stage"}

        baseline_wr, live_wr, live_n = self._compute()
        with self._lock:
            self._state.last_check_ts      = datetime.now(timezone.utc).isoformat()
            self._state.last_baseline_wr   = baseline_wr
            self._state.last_live_wr       = live_wr
            self._state.last_live_n_trades = live_n

        if live_n < 30:
            with self._lock:
                self._state.last_action = "no-op"
                self._state.last_reason = "insufficient_live_sample"
                self._save_locked()
            return {"action": "no-op", "reason": "insufficient_live_sample",
                    "live_n": live_n}

        if baseline_wr <= 0:
            return {"action": "no-op", "reason": "baseline_wr_zero"}

        degrade_ratio = (baseline_wr - live_wr) / baseline_wr
        if degrade_ratio >= GATE_AUTO_REVOKE_DEGRADE_PCT:
            new_mode = _DEMOTION_PATH[mode]
            ctl.set_mode(
                new_mode,
                reason=(
                    f"auto_revoke: live_wr {live_wr:.2f} < baseline_wr "
                    f"{baseline_wr:.2f} by {degrade_ratio:.0%}"
                ),
            )
            with self._lock:
                self._state.last_action = "demote"
                self._state.last_reason = (
                    f"degrade {degrade_ratio:.2%} >= "
                    f"{GATE_AUTO_REVOKE_DEGRADE_PCT:.0%}"
                )
                self._state.times_demoted += 1
                self._save_locked()
            log.warning(
                f"AUTO-REVOKE: demoted {mode.value} -> {new_mode.value} "
                f"(live_wr={live_wr:.2f} vs baseline={baseline_wr:.2f}, "
                f"degrade={degrade_ratio:.0%})"
            )
            return {
                "action":         "demote",
                "old_mode":       mode.value,
                "new_mode":       new_mode.value,
                "baseline_wr":    baseline_wr,
                "live_wr":        live_wr,
                "degrade_ratio":  degrade_ratio,
            }

        with self._lock:
            self._state.last_action = "no-op"
            self._state.last_reason = "within_tolerance"
            self._save_locked()
        return {
            "action":        "no-op",
            "reason":        "within_tolerance",
            "baseline_wr":   baseline_wr,
            "live_wr":       live_wr,
            "degrade_ratio": degrade_ratio,
        }

    def status(self) -> dict:
        with self._lock:
            return {
                "last_check_ts":        self._state.last_check_ts,
                "last_baseline_wr":     self._state.last_baseline_wr,
                "last_live_wr":         self._state.last_live_wr,
                "last_live_n_trades":   self._state.last_live_n_trades,
                "last_action":          self._state.last_action,
                "last_reason":          self._state.last_reason,
                "times_demoted":        self._state.times_demoted,
                "degrade_threshold":    GATE_AUTO_REVOKE_DEGRADE_PCT,
            }

    # ── Internal ─────────────────────────────────────────────────────────────

    @staticmethod
    def _compute() -> tuple[float, float, int]:
        """Returns (baseline_wr, civ_live_wr, civ_live_n_trades)."""
        baseline_wr = 0.0
        try:
            from ai_civilization.governance.promotion_criteria import _baseline_metrics
            baseline_wr = float(_baseline_metrics().get("wr", 0.0))
        except Exception:
            pass
        live_wr = 0.0
        live_n  = 0
        try:
            from ai_civilization.councils import get_civilization_council
            s = get_civilization_council().get_status()
            live_n  = int(s.get("civ_total_deliberations", 0))
            # civ_decision_accuracy_pct is in [0, 100]
            live_wr = float(s.get("civ_decision_accuracy_pct", 0.0)) / 100.0
        except Exception:
            pass
        return baseline_wr, live_wr, live_n

    def _save_locked(self) -> None:
        try:
            _REVOKE_STATE.write_text(json.dumps({
                "last_check_ts":      self._state.last_check_ts,
                "last_baseline_wr":   self._state.last_baseline_wr,
                "last_live_wr":       self._state.last_live_wr,
                "last_live_n_trades": self._state.last_live_n_trades,
                "last_action":        self._state.last_action,
                "last_reason":        self._state.last_reason,
                "times_demoted":      self._state.times_demoted,
            }, indent=2))
        except Exception as e:
            log.error(f"AutoRevoke save failed: {e}")

    def _load(self) -> None:
        if not _REVOKE_STATE.exists():
            return
        try:
            d = json.loads(_REVOKE_STATE.read_text())
            self._state.last_check_ts      = d.get("last_check_ts")
            self._state.last_baseline_wr   = float(d.get("last_baseline_wr", 0.0))
            self._state.last_live_wr       = float(d.get("last_live_wr", 0.0))
            self._state.last_live_n_trades = int(d.get("last_live_n_trades", 0))
            self._state.last_action        = d.get("last_action")
            self._state.last_reason        = d.get("last_reason")
            self._state.times_demoted      = int(d.get("times_demoted", 0))
        except Exception as e:
            log.error(f"AutoRevoke load failed: {e}")


_singleton: Optional[AutoRevokeWatchdog] = None
_lock = threading.Lock()


def get_auto_revoke() -> AutoRevokeWatchdog:
    global _singleton
    with _lock:
        if _singleton is None:
            _singleton = AutoRevokeWatchdog()
    return _singleton
