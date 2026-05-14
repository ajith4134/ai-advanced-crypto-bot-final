"""
Evolution Auditor — asks:
  - Should this strategy evolve?
  - Should this agent be cloned?
  - Is adaptation becoming dangerous?

Reads:
  - genome registry (counts of active vs sandbox vs graveyard)
  - sandbox simulation results (vs parent comparison)
  - agent society lifecycle history

Provides governance permits for: mutation, sandbox->active promotion, clone.
"""
from typing import Optional

from core.logger import get_logger
from ai_civilization.evolution.registry import get_genome_registry
from ai_civilization.evolution.sandbox  import simulate_genome
from ai_civilization.society.registry   import get_registry as get_agent_registry
from ai_civilization.councils.meta.base import (
    MetaIssue, MetaVerdict,
    SEVERITY_INFO, SEVERITY_WARNING, SEVERITY_CRITICAL,
)

log = get_logger("civ.meta.evolution_auditor")


# Civilization-wide caps — meta-council halts further mutation if exceeded
_MAX_SANDBOX_PER_ACTIVE_RATIO   = 2.0     # too many experiments => halt
_MAX_AGENT_GENERATION           = 8        # cap deep cloning chains
_MIN_SANDBOX_TRADES_FOR_PROMOTE = 200      # promotion gate sample requirement
_MIN_SANDBOX_WR_VS_PARENT       = -0.05    # sandbox WR must not be > 5pts worse than parent


class EvolutionAuditor:

    name = "EvolutionAuditor"

    def audit(self) -> MetaVerdict:
        v = MetaVerdict.now(self.name)

        gen_reg   = get_genome_registry()
        agent_reg = get_agent_registry()

        n_active   = len([g for g in gen_reg.all() if g.status == "active"])
        n_sandbox  = len([g for g in gen_reg.all() if g.status == "sandbox"])
        n_graveyard= len([g for g in gen_reg.all() if g.status == "graveyard"])

        # ── Excess exploration ───────────────────────────────────────────────
        if n_active > 0 and (n_sandbox / n_active) > _MAX_SANDBOX_PER_ACTIVE_RATIO:
            v.add(MetaIssue(
                SEVERITY_WARNING, "CIV_EXCESS_EXPLORATION",
                f"sandbox/active ratio {n_sandbox}/{n_active}="
                f"{n_sandbox/n_active:.2f} exceeds cap "
                f"{_MAX_SANDBOX_PER_ACTIVE_RATIO}",
                evidence={"n_sandbox": n_sandbox, "n_active": n_active},
            ))
            v.recommended_actions.append({
                "op": "halt_mutations",
                "reason": "sandbox population saturated",
            })

        # ── Deep clone chains in agent society ───────────────────────────────
        deep_chain = [a for a in agent_reg.all() if a.lineage.generation >= _MAX_AGENT_GENERATION]
        if deep_chain:
            v.add(MetaIssue(
                SEVERITY_WARNING, "AGENT_DEEP_LINEAGE",
                f"{len(deep_chain)} agents at generation>={_MAX_AGENT_GENERATION}; "
                "consider retiring oldest branches",
                affected=[a.agent_id for a in deep_chain],
            ))

        # ── Graveyard saturation ─────────────────────────────────────────────
        if n_graveyard > 0 and n_active > 0 and (n_graveyard / max(n_active, 1)) > 0.5:
            v.add(MetaIssue(
                SEVERITY_INFO, "CIV_HIGH_GRAVEYARD_RATIO",
                f"{n_graveyard} graveyard vs {n_active} active",
                evidence={"n_graveyard": n_graveyard, "n_active": n_active},
            ))

        return v.finalize()

    # ── Governance permits (called by mutation engine / promotion gate) ─────

    def permit_mutation(self, parent_genome_id: str) -> tuple[bool, str]:
        """Approve/deny a new mutation. Returns (allowed, reason)."""
        gen_reg = get_genome_registry()
        verdict = self.audit()
        if any(i.code == "CIV_EXCESS_EXPLORATION" for i in verdict.issues):
            return False, "EXCESS_EXPLORATION_HALT"
        parent = gen_reg.get(parent_genome_id)
        if parent is None:
            return False, "PARENT_NOT_FOUND"
        if parent.status not in ("active", "promoted"):
            return False, "PARENT_INACTIVE"
        if parent.generation >= _MAX_AGENT_GENERATION:
            return False, "GENERATION_DEPTH_EXCEEDED"
        return True, "ok"

    def permit_promotion(
        self,
        sandbox_genome_id: str,
        shadow_n_trades:   int   = 0,
        shadow_win_rate:   float = 0.0,
    ) -> tuple[bool, str]:
        """
        Approve/deny sandbox -> active promotion. Requires:
          - sandbox sim has run
          - sandbox WR not materially worse than parent
          - shadow stats meet minimum sample (when available)
        """
        gen_reg = get_genome_registry()
        g = gen_reg.get(sandbox_genome_id)
        if g is None or g.status != "sandbox":
            return False, "GENOME_NOT_SANDBOX"

        sim = simulate_genome(sandbox_genome_id)
        if sim is None or sim.n_passed_gates < 30:
            return False, "INSUFFICIENT_SANDBOX_SAMPLE"

        if g.parent_genome_id:
            parent = gen_reg.get(g.parent_genome_id)
            if parent is not None:
                wr_gap = sim.win_rate - parent.win_rate
                if wr_gap < _MIN_SANDBOX_WR_VS_PARENT:
                    return False, f"SANDBOX_WORSE_THAN_PARENT_{wr_gap:.2f}"

        if shadow_n_trades > 0 and shadow_n_trades < _MIN_SANDBOX_TRADES_FOR_PROMOTE:
            return False, f"SHADOW_INSUFFICIENT_{shadow_n_trades}"
        return True, "ok"

    def permit_clone(self, parent_agent_id: str) -> tuple[bool, str]:
        from ai_civilization.society.registry import get_registry as _get_reg
        a = _get_reg().get(parent_agent_id)
        if a is None or a.status != "active":
            return False, "AGENT_NOT_ACTIVE"
        if a.lineage.generation >= _MAX_AGENT_GENERATION:
            return False, "GENERATION_DEPTH_EXCEEDED"
        return True, "ok"
