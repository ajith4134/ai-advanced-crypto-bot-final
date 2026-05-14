"""
Intelligence Telemetry — lightweight singleton that counts prediction calls
from every intelligence system during each 15-minute audit window.

Any critical-path model calls:
    get_telemetry().record_prediction("ModelName")

The IntelligenceOverseer reads these counts at each audit cycle to determine
whether each intelligence is ACTIVE (actually being called during live trading),
then resets the window for the next cycle.
"""
import time
import threading
from typing import Dict

from core.logger import get_logger

log = get_logger("intelligence_telemetry")


class IntelligenceTelemetry:

    def __init__(self):
        self._lock   = threading.Lock()
        self._counts: Dict[str, int]   = {}   # name → calls in current window
        self._total:  Dict[str, int]   = {}   # name → all-time calls
        self._window_start = time.time()

    def record_prediction(self, name: str) -> None:
        """Called by any intelligence system when it makes a live prediction."""
        with self._lock:
            self._counts[name] = self._counts.get(name, 0) + 1
            self._total[name]  = self._total.get(name,  0) + 1

    def get_counts(self) -> Dict[str, int]:
        """Returns prediction counts in the current window (does NOT reset)."""
        with self._lock:
            return dict(self._counts)

    def get_total(self) -> Dict[str, int]:
        """Returns all-time prediction counts."""
        with self._lock:
            return dict(self._total)

    def reset_window(self) -> Dict[str, int]:
        """Returns counts from the completed window, then resets for the next."""
        with self._lock:
            snapshot = dict(self._counts)
            self._counts.clear()
            self._window_start = time.time()
        return snapshot

    def window_age_minutes(self) -> float:
        return (time.time() - self._window_start) / 60.0


_instance: "IntelligenceTelemetry | None" = None
_lock = threading.Lock()


def get_telemetry() -> IntelligenceTelemetry:
    global _instance
    with _lock:
        if _instance is None:
            _instance = IntelligenceTelemetry()
    return _instance
