"""
BotReader — read-only window into the existing bot.

Lazy: holds weak references to bot_components handed in at startup. Any
component the civilization hasn't been wired to yet returns an empty/default
result instead of raising — Step 12 wires each one.

Subscribes to core.event_bus to stream live trade lifecycle events.
"""
import threading
from typing import Any, Callable, Optional

from core.logger import get_logger
from core import event_bus

log = get_logger("civ.bot_reader")


class BotReader:
    """Reads open/closed trades, capital, intelligence — without writing."""

    def __init__(self):
        self._lock = threading.Lock()
        self._components: dict[str, Any] = {}
        self._event_handlers: list[tuple[str, Callable]] = []

    # ── Component registration (called once at civilization boot) ────────────

    def attach_components(self, components: dict[str, Any]) -> None:
        with self._lock:
            self._components.update(components or {})
        log.info(f"BotReader attached to: {sorted(self._components.keys())}")

    def get_component(self, name: str) -> Optional[Any]:
        with self._lock:
            return self._components.get(name)

    # ── Trade reads ──────────────────────────────────────────────────────────

    def get_open_trades(self) -> list[dict]:
        """Open trades from whichever trader is active. Empty list if none."""
        for trader_key in ("paper_trader", "live_trader", "trader"):
            t = self.get_component(trader_key)
            if t is None:
                continue
            for attr in ("get_open_trades", "open_trades", "_open_trades", "positions"):
                obj = getattr(t, attr, None)
                if obj is None:
                    continue
                try:
                    result = obj() if callable(obj) else obj
                    if result is None:
                        continue
                    return [self._trade_to_dict(x) for x in result]
                except Exception as e:
                    log.debug(f"open_trades read failed via {trader_key}.{attr}: {e}")
        return []

    def get_closed_trades(self, limit: int = 200) -> list[dict]:
        """Closed trades from db_manager. Returns most recent N."""
        try:
            from database import db_manager  # local import to keep boot lazy
            if hasattr(db_manager, "get_closed_trades"):
                rows = db_manager.get_closed_trades(limit=limit)
                return [self._trade_to_dict(r) for r in rows]
        except Exception as e:
            log.debug(f"get_closed_trades failed: {e}")
        return []

    # ── Capital / risk state ─────────────────────────────────────────────────

    def get_capital_state(self) -> dict:
        """Best-effort current capital snapshot. Fields populated as available."""
        snap = {
            "capital":         None,
            "initial_capital": None,
            "open_count":      len(self.get_open_trades()),
            "heat":             None,
        }
        for trader_key in ("paper_trader", "live_trader", "trader"):
            t = self.get_component(trader_key)
            if t is None:
                continue
            for attr_capital, attr_initial in (
                ("_capital", "_initial_capital"),
                ("capital", "initial_capital"),
            ):
                cap = getattr(t, attr_capital, None)
                ini = getattr(t, attr_initial, None)
                if cap is not None and snap["capital"] is None:
                    snap["capital"] = float(cap)
                if ini is not None and snap["initial_capital"] is None:
                    snap["initial_capital"] = float(ini)
        rm = self.get_component("risk_manager")
        if rm is not None:
            for attr in ("get_capital_heat", "capital_heat"):
                obj = getattr(rm, attr, None)
                if obj is None:
                    continue
                try:
                    snap["heat"] = float(obj() if callable(obj) else obj)
                    break
                except Exception:
                    pass
        return snap

    # ── Intelligence snapshot (placeholder until Step 9 fills it) ────────────

    def get_intelligence_snapshot(self) -> dict:
        """
        Returns whatever the civilization can currently read from the 35+
        intelligence features. Each step that connects a new feature appends
        its output here. v1 starts empty; Steps 3-9 populate it.
        """
        snap: dict[str, Any] = {}
        ens = self.get_component("ensemble")
        if ens is not None and hasattr(ens, "get_status"):
            try:
                snap["ensemble_status"] = ens.get_status()
            except Exception:
                pass
        return snap

    # ── Event subscriptions ──────────────────────────────────────────────────

    def subscribe(self, event: str, handler: Callable) -> None:
        event_bus.subscribe(event, handler)
        with self._lock:
            self._event_handlers.append((event, handler))

    def unsubscribe_all(self) -> None:
        with self._lock:
            handlers = list(self._event_handlers)
            self._event_handlers.clear()
        for event, handler in handlers:
            event_bus.unsubscribe(event, handler)

    # ── Internal ─────────────────────────────────────────────────────────────

    @staticmethod
    def _trade_to_dict(obj: Any) -> dict:
        """Normalize trade objects (dataclass / SQLA row / dict) to plain dict."""
        if isinstance(obj, dict):
            return obj
        if hasattr(obj, "__dict__"):
            return {
                k: v for k, v in vars(obj).items()
                if not k.startswith("_")
            }
        if hasattr(obj, "_asdict"):
            return dict(obj._asdict())
        return {"raw": repr(obj)}


_singleton: Optional[BotReader] = None
_singleton_lock = threading.Lock()


def get_bot_reader() -> BotReader:
    global _singleton
    with _singleton_lock:
        if _singleton is None:
            _singleton = BotReader()
    return _singleton


def set_bot_components(components: dict[str, Any]) -> None:
    """Convenience entry point used by main.py civilization boot hook (Step 12)."""
    get_bot_reader().attach_components(components)
