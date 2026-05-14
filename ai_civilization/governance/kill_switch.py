"""
Kill switch — single biggest safety guarantee in the civilization.

When engaged, every civilization hook returns immediately and the bot's
original logic runs untouched. State is persisted so it survives restarts.
Engagement reason is recorded for audit.
"""
import json
import threading
from datetime import datetime, timezone
from typing import Optional

from core.logger import get_logger
from ai_civilization.config import KILL_SWITCH_FILE

log = get_logger("civ.kill_switch")


class KillSwitch:
    """Always-on safety. Engaged → civilization fully bypassed."""

    def __init__(self):
        self._lock = threading.Lock()
        self._engaged: bool = False
        self._reason:  Optional[str] = None
        self._engaged_at: Optional[str] = None
        self._load()

    def is_engaged(self) -> bool:
        with self._lock:
            return self._engaged

    def engage(self, reason: str) -> None:
        with self._lock:
            self._engaged    = True
            self._reason     = reason
            self._engaged_at = datetime.now(timezone.utc).isoformat()
            self._save()
        log.warning(f"CIVILIZATION KILL SWITCH ENGAGED: {reason}")

    def disengage(self) -> None:
        with self._lock:
            self._engaged    = False
            self._reason     = None
            self._engaged_at = None
            self._save()
        log.info("Civilization kill switch disengaged.")

    def status(self) -> dict:
        with self._lock:
            return {
                "engaged":     self._engaged,
                "reason":      self._reason,
                "engaged_at":  self._engaged_at,
            }

    def _save(self) -> None:
        try:
            KILL_SWITCH_FILE.write_text(json.dumps(self.status(), indent=2))
        except Exception as e:
            log.error(f"Kill switch save failed: {e}")

    def _load(self) -> None:
        if not KILL_SWITCH_FILE.exists():
            return
        try:
            state = json.loads(KILL_SWITCH_FILE.read_text())
            self._engaged    = bool(state.get("engaged", False))
            self._reason     = state.get("reason")
            self._engaged_at = state.get("engaged_at")
            if self._engaged:
                log.warning(
                    f"Kill switch was ENGAGED at startup: {self._reason} "
                    f"(since {self._engaged_at}). Civilization is bypassed."
                )
        except Exception as e:
            log.error(f"Kill switch load failed: {e}")


_singleton: Optional[KillSwitch] = None
_singleton_lock = threading.Lock()


def get_kill_switch() -> KillSwitch:
    global _singleton
    with _singleton_lock:
        if _singleton is None:
            _singleton = KillSwitch()
    return _singleton
