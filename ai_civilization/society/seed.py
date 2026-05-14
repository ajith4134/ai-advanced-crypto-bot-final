"""
Seed the agent society from existing bot strategies + regimes seen in
procedural memory. Idempotent — only adds agents missing from the registry.
"""
from typing import Any

from core.logger import get_logger
from ai_civilization.society.agent_base import (
    Agent, KIND_STRATEGY, KIND_REGIME, KIND_RISK_GUARDIAN,
)
from ai_civilization.society.registry import get_registry
from ai_civilization.memory.store import get_memory_store

log = get_logger("civ.society.seed")


def _existing_specs(reg, kind: str) -> set[tuple[str, str]]:
    out = set()
    for a in reg.by_kind(kind):
        for k, v in a.specialization.items():
            out.add((str(k), str(v)))
    return out


def seed_society() -> dict:
    """Bootstrap missing strategy / regime / risk-guardian agents."""
    reg = get_registry()
    store = get_memory_store()

    # Distinct strategies + regimes from procedural memory
    rows = store.query(
        "SELECT DISTINCT strategy, regime FROM procedural"
    )
    known_strats = sorted({r["strategy"] for r in rows if r["strategy"]})
    known_regimes = sorted({r["regime"]   for r in rows if r["regime"]})

    existing_strat_specs  = _existing_specs(reg, KIND_STRATEGY)
    existing_regime_specs = _existing_specs(reg, KIND_REGIME)

    added_strats = 0
    for s in known_strats:
        if ("strategy", s) in existing_strat_specs:
            continue
        a = Agent.new(
            kind=KIND_STRATEGY,
            name=f"specialist_{s}",
            specialization={"strategy": s},
            goals=[
                "maximize win rate within specialty",
                "preserve capital during regime mismatch",
            ],
            beliefs={"specialty": s},
        )
        reg.register(a)
        added_strats += 1

    added_regimes = 0
    for r in known_regimes:
        if r in ("", "unknown") or ("regime", r) in existing_regime_specs:
            continue
        a = Agent.new(
            kind=KIND_REGIME,
            name=f"regime_{r}",
            specialization={"regime": r},
            goals=[
                "detect regime continuation vs transition",
                "advise capital allocation per regime",
            ],
            beliefs={"specialty_regime": r},
        )
        reg.register(a)
        added_regimes += 1

    # Always at least one risk guardian
    if not reg.by_kind(KIND_RISK_GUARDIAN):
        rg = Agent.new(
            kind=KIND_RISK_GUARDIAN,
            name="risk_guardian_alpha",
            specialization={"role": "portfolio_risk"},
            goals=["prevent catastrophic drawdown",
                   "veto trades during crowded portfolio"],
            beliefs={"max_heat_threshold": 0.85, "max_dd_threshold": 0.20},
            personality_bias={
                "risk_aversion":      0.85,
                "patience":           0.7,
                "contrarianism":      0.4,
                "conviction_strength": 0.7,
            },
        )
        reg.register(rg)
        added_guardians = 1
    else:
        added_guardians = 0

    summary = {
        "total_agents":     reg.count(),
        "active_agents":    reg.count_active(),
        "added_strategy_specialists":   added_strats,
        "added_regime_specialists":     added_regimes,
        "added_risk_guardians":         added_guardians,
        "known_strategies":             len(known_strats),
        "known_regimes":                len(known_regimes),
    }
    log.info(f"seed_society: {summary}")
    return summary
