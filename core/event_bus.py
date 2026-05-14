"""
Simple synchronous event bus for decoupled communication between modules.
Modules publish events; subscribers react without tight coupling.
"""
from collections import defaultdict
from typing import Callable, Any

from core.logger import get_logger

log = get_logger("event_bus")

_subscribers: dict[str, list[Callable]] = defaultdict(list)


def subscribe(event: str, handler: Callable) -> None:
    _subscribers[event].append(handler)


def unsubscribe(event: str, handler: Callable) -> None:
    if handler in _subscribers[event]:
        _subscribers[event].remove(handler)


def publish(event: str, data: Any = None) -> None:
    for handler in _subscribers.get(event, []):
        try:
            handler(data)
        except Exception as e:
            log.error(f"Event handler error [{event}] {handler.__name__}: {e}")


# Standard event names used across the bot
class Events:
    TRADE_OPENED        = "trade.opened"
    TRADE_CLOSED        = "trade.closed"
    TRADE_UPDATED       = "trade.updated"
    SIGNAL_GENERATED    = "signal.generated"
    MODEL_RETRAINED     = "model.retrained"
    REGIME_CHANGED      = "regime.changed"
    KILL_SWITCH         = "bot.kill_switch"
    BOT_STARTED         = "bot.started"
    BOT_STOPPED         = "bot.stopped"
    MODE_CHANGED        = "bot.mode_changed"
    PRICE_UPDATE        = "price.update"
    DAILY_SUMMARY       = "report.daily_summary"
    EMERGENCY_CLOSE_ALL = "trading.emergency_close_all"
    LEVERAGE_UPGRADED   = "leverage.upgraded"
    CHECKPOINT_SAVED    = "checkpoint.saved"
    SYSTEM_READY        = "system.ready"
    CONCEPT_DRIFT       = "ml.concept_drift"
    BOUNCE_BACK_SIGNAL  = "bounce_back.signal"
