"""
Data Bus — civilization's read-only sensory layer.

Reads everything the existing bot produces:
  - open trades (via paper_trader / live_trader)
  - closed trades (via database.db_manager)
  - 35+ intelligence feature outputs
  - market state snapshots
  - regime classifications

Subscribes to core.event_bus events for real-time reactivity.
NEVER writes back to the bot — civilization influence flows through hooks
(Step 12), not through the data bus.
"""
from ai_civilization.data_bus.bot_reader import (
    BotReader,
    get_bot_reader,
    set_bot_components,
)

__all__ = ["BotReader", "get_bot_reader", "set_bot_components"]
