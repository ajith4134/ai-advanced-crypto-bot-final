"""
Agent Society — persistent population of specialist agents.

Every agent has goals, beliefs, confidence, specialization, personality biases,
trust score, performance history, and lineage. Trust updates after each
attributed trade outcome. The lifecycle (clone / mutate / merge / retire) is
governed — only the meta-councils (Step 8) and reflection (Step 4) trigger
lifecycle changes; ad-hoc mutation is forbidden.

Public API surface for v1:
    get_registry()       singleton population
    get_economy()        influence / capital / priority calculations
    get_lifecycle()      clone / mutate / merge / retire operations
    seed_society()       bootstrap initial agents from procedural memory
"""
from ai_civilization.society.agent_base  import (
    Agent, AgentPerformance, AgentLineage,
    KIND_STRATEGY, KIND_REGIME, KIND_RISK_GUARDIAN,
)
from ai_civilization.society.registry    import AgentRegistry,  get_registry
from ai_civilization.society.economy     import AgentEconomy,   get_economy
from ai_civilization.society.lifecycle   import AgentLifecycle, get_lifecycle
from ai_civilization.society.seed        import seed_society

__all__ = [
    "Agent", "AgentPerformance", "AgentLineage",
    "KIND_STRATEGY", "KIND_REGIME", "KIND_RISK_GUARDIAN",
    "AgentRegistry",  "get_registry",
    "AgentEconomy",   "get_economy",
    "AgentLifecycle", "get_lifecycle",
    "seed_society",
]
