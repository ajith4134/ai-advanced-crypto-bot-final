import os
import yaml
from pathlib import Path
from typing import Any


_BASE = Path(__file__).parent.parent
_CONFIG_PATH = _BASE / "config" / "config.yaml"
_CREDS_PATH = _BASE / "config" / "credentials.yaml"

_config: dict = {}
_creds: dict = {}


def _auto_load() -> None:
    global _config, _creds
    try:
        with open(_CONFIG_PATH, "r") as f:
            _config = yaml.safe_load(f) or {}
    except Exception:
        pass
    try:
        if _CREDS_PATH.exists():
            with open(_CREDS_PATH, "r") as f:
                _creds = yaml.safe_load(f) or {}
    except Exception:
        pass


_auto_load()


def _deep_merge(base: dict, override: dict) -> dict:
    result = base.copy()
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(result.get(k), dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = v
    return result


def load() -> None:
    global _config, _creds
    with open(_CONFIG_PATH, "r") as f:
        _config = yaml.safe_load(f) or {}
    if _CREDS_PATH.exists():
        with open(_CREDS_PATH, "r") as f:
            _creds = yaml.safe_load(f) or {}


def get(path: str, default: Any = None) -> Any:
    """Dot-notation access: get('trading.max_concurrent_trades')"""
    parts = path.split(".")
    node = _config
    for p in parts:
        if isinstance(node, dict):
            node = node.get(p)
        else:
            return default
        if node is None:
            return default
    return node


def cred(path: str, default: Any = None) -> Any:
    """Dot-notation access into credentials: cred('binance.api_key')"""
    parts = path.split(".")
    node = _creds
    for p in parts:
        if isinstance(node, dict):
            node = node.get(p)
        else:
            return default
        if node is None:
            return default
    return node


def set_value(path: str, value: Any) -> None:
    """Runtime override (not persisted). Used by dashboard controls."""
    parts = path.split(".")
    node = _config
    for p in parts[:-1]:
        node = node.setdefault(p, {})
    node[parts[-1]] = value


def save() -> None:
    with open(_CONFIG_PATH, "w") as f:
        yaml.safe_dump(_config, f, default_flow_style=False)


def get_mode() -> str:
    return get("bot.mode", "paper")


def is_live() -> bool:
    return get_mode() == "live"


def is_paper() -> bool:
    return get_mode() == "paper"


def set_mode(mode: str) -> None:
    assert mode in ("paper", "live"), "Mode must be 'paper' or 'live'"
    set_value("bot.mode", mode)


def get_market_type() -> str:
    return get("bot.market_type", "futures")


def is_spot_enabled() -> bool:
    return get("bot.spot_enabled", False)
