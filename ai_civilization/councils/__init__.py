"""
Civilization Councils — the constitutional layer.

Upgrades the existing 3-agent Debate Council:
  Advocate         -> AlphaArchitect             (build thesis, regime, portfolio fit)
  Devil's Advocate -> CatastropheIntelligence    (hidden risk, black swan, drift, contagion)
  Arbiter          -> ExecutiveCapitalGovernor   (final decision, capital allocation, trust)

The CivilizationCouncil wraps the existing meta_ai.debate_council.DebateCouncil:
its API is a strict superset (EnrichedVerdict subclasses-by-fields the original
DebateVerdict). Step 12 hooks decide whether to consume the enriched view based
on ControlAuthority. Existing bot callers continue to work unchanged.
"""
from ai_civilization.councils.enriched_verdict   import EnrichedVerdict
from ai_civilization.councils.alpha_architect    import AlphaArchitect, AlphaThesis
from ai_civilization.councils.catastrophe_intelligence import (
    CatastropheIntelligence,
    CatastropheReport,
)
from ai_civilization.councils.executive_capital_governor import (
    ExecutiveCapitalGovernor,
    GovernorDecision,
)
from ai_civilization.councils.civilization_council import (
    CivilizationCouncil,
    get_civilization_council,
)

__all__ = [
    "EnrichedVerdict",
    "AlphaArchitect", "AlphaThesis",
    "CatastropheIntelligence", "CatastropheReport",
    "ExecutiveCapitalGovernor", "GovernorDecision",
    "CivilizationCouncil", "get_civilization_council",
]
