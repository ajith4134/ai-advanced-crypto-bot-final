"""
Checkpoint system: saves and restores complete bot state so work is
never lost between restarts. Written atomically to prevent corruption.
"""
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from core.logger import get_logger

log = get_logger("checkpoint")

_BASE = Path(__file__).parent.parent
_CHECKPOINT_FILE = _BASE / "checkpoint.json"
_BACKUP_DIR = _BASE / "storage" / "checkpoints"
_BACKUP_DIR.mkdir(parents=True, exist_ok=True)

# In-memory cache — avoids re-reading from disk on every dashboard tick.
# Cache is invalidated whenever save() writes a new file.
_cache: dict = {}
_cache_mtime: float = 0.0

_DEFAULT: dict = {
    "version": "1.0.0",
    "created_at": None,
    "last_saved": None,
    # Leverage unlock state — AI earns this by hitting ≥65% WR over 100 trades
    # Must persist across restarts so the bot doesn't lose earned leverage
    "leverage": {
        "current_max": 20,
        "unlocked": False,
        "unlock_date": None,
    },
    # Model versioning — prevents full retrain on every restart
    "models": {
        "last_trained": None,
        "current_version": 0,
        "best_accuracy": 0.0,
        "total_training_cycles": 0,
    },
    # Capital balances — persisted so sessions continue from where they left off
    "capital": {
        "paper_balance":  None,   # running paper balance; None = use config on first run
        "paper_initial":  None,   # original starting capital for total ROI display
        "live_balance":   None,   # last known live balance (synced from Binance on start)
    },
    # Lightweight trade counter (no open trade list — DB handles that)
    "trading": {
        "paper_trade_count": 0,
        "live_trade_count": 0,
    },
}


def load() -> dict:
    global _cache, _cache_mtime
    if _CHECKPOINT_FILE.exists():
        try:
            mtime = _CHECKPOINT_FILE.stat().st_mtime
            if _cache and mtime == _cache_mtime:
                return _cache      # file unchanged — return cached copy
            with open(_CHECKPOINT_FILE, "r") as f:
                data = json.load(f)
            result = _merge_defaults(data)
            if not _cache:
                # First load in this process — log once at INFO so it's visible in startup log
                log.info(f"Checkpoint loaded (last saved: {data.get('last_saved', 'unknown')})")
            _cache = result
            _cache_mtime = mtime
            return result
        except Exception as e:
            log.error(f"Checkpoint corrupted, loading defaults: {e}")
    cp = _DEFAULT.copy()
    cp["created_at"] = _now()
    return cp


def save(state: dict) -> None:
    global _cache, _cache_mtime
    state["last_saved"] = _now()
    tmp = _CHECKPOINT_FILE.with_suffix(".tmp")
    try:
        with open(tmp, "w") as f:
            json.dump(state, f, indent=2, default=str)
        shutil.move(str(tmp), str(_CHECKPOINT_FILE))
        # Invalidate cache so next load() reads the new file
        _cache = {}
        _cache_mtime = 0.0
    except Exception as e:
        log.error(f"Failed to save checkpoint: {e}")
        if tmp.exists():
            tmp.unlink()


def backup(state: dict, tag: str = "") -> None:
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    name = f"checkpoint_{ts}{('_' + tag) if tag else ''}.json"
    dest = _BACKUP_DIR / name
    try:
        with open(dest, "w") as f:
            json.dump(state, f, indent=2, default=str)
        log.info(f"Checkpoint backed up: {name}")
    except Exception as e:
        log.error(f"Backup failed: {e}")


def _merge_defaults(data: dict) -> dict:
    result = _DEFAULT.copy()
    for k, v in data.items():
        if isinstance(v, dict) and isinstance(result.get(k), dict):
            result[k] = {**result[k], **v}
        else:
            result[k] = v
    return result


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()
