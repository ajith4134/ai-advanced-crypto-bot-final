"""
AI Civilization Layer — self-governing intelligence ecosystem on top of the bot.

Separate main project. Reads everything the bot produces (open/closed trades,
35+ intelligence features, execution decisions) through ai_civilization.data_bus.
Influences the bot through hooks at decision points. Sovereignty over live
trading is gated by ai_civilization.governance.trust_graduation_gate.

Three guarantees:
  1. The civilization never modifies the bot's risk engine, execution
     permissions, leverage caps, kill switch, or audit logs.
  2. Disabling the civilization (kill switch) leaves the bot fully functional
     using its original logic.
  3. No paid APIs are required. All reasoning is local algorithmic code.
"""

__version__ = "0.1.0-v1-foundation"

# Public API surface — populated by submodules as they come online.
__all__ = [
    "control_mode",
    "data_bus",
    "governance",
]
