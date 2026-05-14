"""
Module Registry — runtime reader for config/modules.yaml.

Provides:
  get_registry()          → full parsed list of module dicts
  get_module_status()     → list of {id, enabled, status, phase, notes} for dashboard
  is_module_enabled(id)   → bool
  get_live_modules()      → only LIVE+enabled entries
  get_orphaned_modules()  → ORPHANED entries
  get_dead_modules()      → DEAD entries
"""

import threading
from pathlib import Path
from typing import Dict, List, Optional

from core.logger import get_logger

log = get_logger("module_registry")

_REGISTRY_PATH = Path("config/modules.yaml")
_instance: Optional[List[Dict]] = None
_lock = threading.Lock()


def _load() -> List[Dict]:
    try:
        import yaml
    except ImportError:
        log.warning("[ModuleRegistry] PyYAML not available — registry empty")
        return []
    try:
        with open(_REGISTRY_PATH, encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return data if isinstance(data, list) else []
    except Exception as e:
        log.warning(f"[ModuleRegistry] failed to load {_REGISTRY_PATH}: {e}")
        return []


def get_registry() -> List[Dict]:
    """Return the full parsed module list (cached after first load)."""
    global _instance
    if _instance is None:
        with _lock:
            if _instance is None:
                _instance = _load()
    return _instance


def is_module_enabled(module_id: str) -> bool:
    for m in get_registry():
        if m.get("id") == module_id:
            return bool(m.get("enabled", False))
    return False


def get_live_modules() -> List[Dict]:
    return [m for m in get_registry()
            if m.get("status") == "LIVE" and m.get("enabled", False)]


def get_orphaned_modules() -> List[Dict]:
    return [m for m in get_registry() if m.get("status") == "ORPHANED"]


def get_dead_modules() -> List[Dict]:
    return [m for m in get_registry() if m.get("status") == "DEAD"]


def get_module_status(closed_trade_count: int = 0) -> List[Dict]:
    """
    Returns a dashboard-ready status list.
    Each entry: {id, label, enabled, status, phase, min_trades, active, notes}

    'active' = True when enabled AND (min_trades==0 OR closed_trade_count >= min_trades)
    'phase'  = "cold" | "warming N%" | "active" | "orphaned" | "dead" | "disabled"
    """
    results = []
    for m in get_registry():
        mid        = m.get("id", "?")
        enabled    = bool(m.get("enabled", False))
        reg_status = m.get("status", "UNKNOWN")
        min_t      = int(m.get("min_trades", 0))
        notes      = str(m.get("notes", "")).strip()

        if reg_status == "DEAD":
            phase  = "dead"
            active = False
        elif reg_status == "ORPHANED":
            phase  = "orphaned"
            active = False
        elif not enabled:
            phase  = "disabled"
            active = False
        elif min_t == 0:
            phase  = "active"
            active = True
        elif closed_trade_count < min_t:
            pct   = int(closed_trade_count / max(min_t, 1) * 100)
            phase  = f"cold ({pct}%)"
            active = False
        else:
            phase  = "active"
            active = True

        results.append({
            "id":         mid,
            "label":      mid.replace("_", " ").title(),
            "enabled":    enabled,
            "status":     reg_status,
            "phase":      phase,
            "min_trades": min_t,
            "active":     active,
            "notes":      notes,
        })
    return results


def log_summary(closed_trade_count: int = 0) -> None:
    """Log a startup summary of module states."""
    statuses = get_module_status(closed_trade_count)
    live    = sum(1 for s in statuses if s["status"] == "LIVE"    and s["enabled"])
    orphan  = sum(1 for s in statuses if s["status"] == "ORPHANED")
    dead    = sum(1 for s in statuses if s["status"] == "DEAD")
    active  = sum(1 for s in statuses if s["active"])
    cold    = sum(1 for s in statuses if s["status"] == "LIVE" and s["enabled"] and not s["active"])
    log.info(
        f"[ModuleRegistry] {len(statuses)} modules — "
        f"LIVE:{live} active:{active} cold:{cold} | "
        f"ORPHANED:{orphan} DEAD:{dead}"
    )
    for s in statuses:
        if s["status"] == "ORPHANED":
            log.warning(f"[ModuleRegistry] ORPHANED: {s['id']} — {s['notes'][:80]}")
