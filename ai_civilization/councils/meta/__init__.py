"""
Meta-Councils — the constitutional layer above the main DebateCouncil.

Per the ChatGPT discussion (Stage 3), four auditors continuously evaluate
the civilization itself rather than individual trades:

  Performance Philosopher  — are we learning correctly? overfitting? fragile?
  Evolution Auditor        — should this strategy evolve? clone? unsafe adaptation?
  Alignment Guardian       — risk doctrine drift? unsafe autonomy?
  Reality Validator        — assumptions still valid? market changed? data stale?

A MetaCouncilBoard orchestrates all four; downstream modules consult it via
permit_*() methods before risky actions (mutation promotion, agent cloning,
control-mode advancement, etc.). Verdicts are persisted with audit trail.

Pure local code. No LLM. Uses memory tiers + reflection + evolution + society.
"""
from ai_civilization.councils.meta.base import (
    MetaIssue, MetaVerdict,
    SEVERITY_INFO, SEVERITY_WARNING, SEVERITY_CRITICAL,
    HEALTH_HEALTHY, HEALTH_DEGRADED, HEALTH_CRITICAL,
)
from ai_civilization.councils.meta.performance_philosopher import PerformancePhilosopher
from ai_civilization.councils.meta.evolution_auditor       import EvolutionAuditor
from ai_civilization.councils.meta.alignment_guardian      import AlignmentGuardian
from ai_civilization.councils.meta.reality_validator       import RealityValidator
from ai_civilization.councils.meta.board                   import (
    MetaCouncilBoard, get_meta_council_board,
)

__all__ = [
    "MetaIssue", "MetaVerdict",
    "SEVERITY_INFO", "SEVERITY_WARNING", "SEVERITY_CRITICAL",
    "HEALTH_HEALTHY", "HEALTH_DEGRADED", "HEALTH_CRITICAL",
    "PerformancePhilosopher",
    "EvolutionAuditor",
    "AlignmentGuardian",
    "RealityValidator",
    "MetaCouncilBoard", "get_meta_council_board",
]
