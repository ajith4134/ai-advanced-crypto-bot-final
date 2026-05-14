"""
Control Mode — defines how much sovereignty the civilization has at any moment.

Two layers:
  1. Mode    — PAPER_SOVEREIGN, LIVE_ADVISORY, LIVE_STAGE_{1,2,3}, LIVE_SOVEREIGN, DISABLED
  2. Authority — per-organ blend weights (signal, sizing, SL, TP, exit, veto)

Hook points read this state to decide whether to use the civilization's
opinion (full / blended / advisory / ignored). Promotion between stages is
controlled by ai_civilization.governance.trust_graduation_gate (Step 10) and
ultimately requires the user to press a dashboard button.
"""
import json
import threading
from dataclasses import dataclass, asdict, field
from datetime import datetime, timezone
from enum import Enum
from typing import Optional

from core.logger import get_logger
from ai_civilization.config import (
    CONTROL_MODE_FILE,
    DEFAULT_PAPER_MODE,
    DEFAULT_LIVE_MODE,
    GATE_STAGE_1_BLEND,
    GATE_STAGE_2_BLEND,
    GATE_STAGE_3_BLEND,
)
# kill_switch is imported lazily inside get_authority() to avoid a circular
# import: governance/__init__.py loads promotion_criteria, which itself imports
# ControlMode from this module — eager import would deadlock at startup.

log = get_logger("civ.control_mode")


class ControlMode(str, Enum):
    DISABLED        = "disabled"
    PAPER_SOVEREIGN = "paper_sovereign"
    LIVE_ADVISORY   = "live_advisory"
    LIVE_STAGE_1    = "live_stage_1"
    LIVE_STAGE_2    = "live_stage_2"
    LIVE_STAGE_3    = "live_stage_3"
    LIVE_SOVEREIGN  = "live_sovereign"


# Organs the civilization can influence.
ORGANS = ("signal", "sizing", "sl", "tp", "exit", "veto")


@dataclass
class OrganAuthority:
    """Per-organ blend weights. 0.0 = no influence, 1.0 = full sovereignty."""
    signal: float = 0.0
    sizing: float = 0.0
    sl:     float = 0.0
    tp:     float = 0.0
    exit:   float = 0.0
    veto:   float = 0.0

    def for_organ(self, organ: str) -> float:
        return float(getattr(self, organ, 0.0))


def _authority_for_mode(mode: ControlMode) -> OrganAuthority:
    """Default per-organ weights for each mode. Per-organ overrides land on top."""
    if mode == ControlMode.DISABLED:
        return OrganAuthority()
    if mode == ControlMode.PAPER_SOVEREIGN:
        return OrganAuthority(1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    if mode == ControlMode.LIVE_ADVISORY:
        # Civilization opinions are logged but not binding.
        return OrganAuthority()
    if mode == ControlMode.LIVE_STAGE_1:
        b = GATE_STAGE_1_BLEND
        return OrganAuthority(b, b, b, b, b, 0.0)   # veto reserved for higher stages
    if mode == ControlMode.LIVE_STAGE_2:
        b = GATE_STAGE_2_BLEND
        return OrganAuthority(b, b, b, b, b, 0.0)
    if mode == ControlMode.LIVE_STAGE_3:
        b = GATE_STAGE_3_BLEND
        return OrganAuthority(b, b, b, b, b, b * 0.5)  # partial veto in stage 3
    if mode == ControlMode.LIVE_SOVEREIGN:
        return OrganAuthority(1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    return OrganAuthority()


@dataclass
class ControlState:
    mode:      ControlMode    = ControlMode.DISABLED
    authority: OrganAuthority = field(default_factory=OrganAuthority)
    bot_mode:  str            = "paper"   # "paper" or "live" (the underlying bot)
    promoted_at: Optional[str] = None
    promoted_reason: Optional[str] = None


class ControlAuthority:
    """Singleton that holds the current control state and persists it."""

    def __init__(self):
        self._lock  = threading.Lock()
        self._state = ControlState()
        self._load()

    # ── Public API ────────────────────────────────────────────────────────────

    def initialize_for_bot_mode(self, bot_mode: str) -> None:
        """
        Called by the civilization boot hook with the bot's actual mode
        ("paper" or "live"). Sets the right default if no persisted state.
        """
        bot_mode = bot_mode.lower()
        with self._lock:
            if self._state.mode == ControlMode.DISABLED:
                default = DEFAULT_PAPER_MODE if bot_mode == "paper" else DEFAULT_LIVE_MODE
                self._state.mode      = ControlMode(default)
                self._state.authority = _authority_for_mode(self._state.mode)
                self._state.bot_mode  = bot_mode
                self._save_locked()
                log.info(
                    f"Control mode initialized: bot={bot_mode}, "
                    f"civ_mode={self._state.mode.value}"
                )

    def get_mode(self) -> ControlMode:
        with self._lock:
            return self._state.mode

    def get_authority(self, organ: str) -> float:
        """Per-organ blend weight, after kill switch check."""
        from ai_civilization.governance.kill_switch import get_kill_switch
        if get_kill_switch().is_engaged():
            return 0.0
        with self._lock:
            return self._state.authority.for_organ(organ)

    def can_decide(self, organ: str) -> bool:
        """True if civilization has any influence over this organ."""
        return self.get_authority(organ) > 0.0

    def is_advisory_only(self) -> bool:
        with self._lock:
            return self._state.mode == ControlMode.LIVE_ADVISORY

    def set_mode(self, new_mode: ControlMode, reason: str) -> None:
        """Used by the Trust Graduation Gate (Step 10) and by dashboard buttons."""
        with self._lock:
            old = self._state.mode
            self._state.mode      = new_mode
            self._state.authority = _authority_for_mode(new_mode)
            self._state.promoted_at = datetime.now(timezone.utc).isoformat()
            self._state.promoted_reason = reason
            self._save_locked()
        log.warning(
            f"Control mode changed: {old.value} -> {new_mode.value}  reason={reason}"
        )

    def override_organ_authority(self, organ: str, weight: float) -> None:
        """Per-organ promotion (e.g. promote sizing first, vetoes later)."""
        if organ not in ORGANS:
            raise ValueError(f"unknown organ: {organ}")
        weight = max(0.0, min(1.0, float(weight)))
        with self._lock:
            setattr(self._state.authority, organ, weight)
            self._save_locked()
        log.info(f"Organ authority override: {organ} -> {weight:.2f}")

    def status(self) -> dict:
        from ai_civilization.governance.kill_switch import get_kill_switch
        with self._lock:
            return {
                "mode":      self._state.mode.value,
                "bot_mode":  self._state.bot_mode,
                "authority": asdict(self._state.authority),
                "kill_switch": get_kill_switch().status(),
                "promoted_at":     self._state.promoted_at,
                "promoted_reason": self._state.promoted_reason,
            }

    # ── Persistence ───────────────────────────────────────────────────────────

    def _save_locked(self) -> None:
        try:
            payload = {
                "mode":      self._state.mode.value,
                "authority": asdict(self._state.authority),
                "bot_mode":  self._state.bot_mode,
                "promoted_at":     self._state.promoted_at,
                "promoted_reason": self._state.promoted_reason,
            }
            CONTROL_MODE_FILE.write_text(json.dumps(payload, indent=2))
        except Exception as e:
            log.error(f"Control mode save failed: {e}")

    def _load(self) -> None:
        if not CONTROL_MODE_FILE.exists():
            return
        try:
            data = json.loads(CONTROL_MODE_FILE.read_text())
            self._state.mode      = ControlMode(data.get("mode", "disabled"))
            auth = data.get("authority", {})
            self._state.authority = OrganAuthority(
                signal=auth.get("signal", 0.0),
                sizing=auth.get("sizing", 0.0),
                sl=auth.get("sl", 0.0),
                tp=auth.get("tp", 0.0),
                exit=auth.get("exit", 0.0),
                veto=auth.get("veto", 0.0),
            )
            self._state.bot_mode        = data.get("bot_mode", "paper")
            self._state.promoted_at     = data.get("promoted_at")
            self._state.promoted_reason = data.get("promoted_reason")
            log.info(f"Control mode loaded: {self._state.mode.value}")
        except Exception as e:
            log.error(f"Control mode load failed: {e}")


_singleton: Optional[ControlAuthority] = None
_singleton_lock = threading.Lock()


def get_control() -> ControlAuthority:
    global _singleton
    with _singleton_lock:
        if _singleton is None:
            _singleton = ControlAuthority()
    return _singleton
