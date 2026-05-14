"""
Crossbreeder — produces a sandbox child from two parents.

Per the ChatGPT discussion (e.g. "Breakout entries + mean-reversion exits +
volatility-adaptive sizing"), crossbreeding combines genes from parents that
each excel in different conditions. The result lands as status=sandbox.

Selection rule for which parent contributes which gene:
  - entry / market_filters: prefer parent with higher trust + better
    regime_compatibility for parent's specialty regime
  - exit / risk: prefer parent with better max_drawdown control
  - timing / regime_prefs: blend (weighted by trust)
"""
from copy import deepcopy
from datetime import datetime, timezone
from typing import Optional

from core.logger import get_logger
from ai_civilization.evolution.genome   import (
    Genome, GeneSet, STATUS_SANDBOX,
    SPECIES_MOMENTUM, SPECIES_TREND, SPECIES_MEAN_REVERSION,
    SPECIES_BREAKOUT, SPECIES_PATTERN, SPECIES_VOLUME,
    SPECIES_STATISTICAL_ARB, SPECIES_ORDERFLOW, SPECIES_SENTIMENT,
    SPECIES_UNKNOWN,
)
from ai_civilization.evolution.registry import get_genome_registry

log = get_logger("civ.evolution.crossbreed")

# ── Species compatibility table ────────────────────────────────────────────────
# Compatible pairs breed freely and their child gets a 20% fitness ceiling bonus.
# Incompatible pairs are structurally opposed — crossbreeding is blocked.
# Any pair involving SPECIES_UNKNOWN is allowed (no information to block on).

_COMPATIBLE_PAIRS: frozenset = frozenset({
    frozenset({SPECIES_MOMENTUM,       SPECIES_TREND}),           # directional pair
    frozenset({SPECIES_MEAN_REVERSION, SPECIES_STATISTICAL_ARB}), # reversion pair
    frozenset({SPECIES_ORDERFLOW,      SPECIES_VOLUME}),          # microstructure pair
    frozenset({SPECIES_PATTERN,        SPECIES_BREAKOUT}),        # technical pair
    frozenset({SPECIES_SENTIMENT,      SPECIES_MOMENTUM}),        # sentiment drives momentum
})

# These pairs are structurally opposed — crossing them produces confused genomes
_INCOMPATIBLE_PAIRS: frozenset = frozenset({
    frozenset({SPECIES_MOMENTUM,       SPECIES_MEAN_REVERSION}),  # buy-high vs buy-low
    frozenset({SPECIES_TREND,          SPECIES_MEAN_REVERSION}),  # continuation vs reversion
    frozenset({SPECIES_BREAKOUT,       SPECIES_STATISTICAL_ARB}), # breakout vs stat_arb
})

_FITNESS_COMPATIBLE_BONUS = 0.20   # compatible pairs: child fitness ceiling +20%


def _species_compatibility(sp_a: str, sp_b: str) -> str:
    """Returns 'compatible', 'incompatible', or 'neutral'."""
    if sp_a == SPECIES_UNKNOWN or sp_b == SPECIES_UNKNOWN:
        return "neutral"
    pair = frozenset({sp_a, sp_b})
    if pair in _INCOMPATIBLE_PAIRS:
        return "incompatible"
    if pair in _COMPATIBLE_PAIRS:
        return "compatible"
    return "neutral"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _blend_dicts(a: dict, b: dict, weight_a: float) -> dict:
    """Numeric blend; non-numeric values prefer the higher-weight parent."""
    keys = set(a.keys()) | set(b.keys())
    out: dict = {}
    for k in keys:
        va = a.get(k)
        vb = b.get(k)
        if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
            out[k] = float(va) * weight_a + float(vb) * (1 - weight_a)
        elif va is not None and (vb is None or weight_a >= 0.5):
            out[k] = deepcopy(va)
        elif vb is not None:
            out[k] = deepcopy(vb)
    return out


class Crossbreeder:

    def crossbreed(
        self,
        parent_a_id: str,
        parent_b_id: str,
        requested_by: str,
        reason: str,
        new_strategy_name: Optional[str] = None,
    ) -> Optional[str]:
        reg = get_genome_registry()
        a = reg.get(parent_a_id)
        b = reg.get(parent_b_id)
        if a is None or b is None:
            return None
        if a.status not in ("active", "promoted") or b.status not in ("active", "promoted"):
            log.warning("crossbreed: one parent not active/promoted")
            return None

        # ── Species compatibility gate ─────────────────────────────────────────
        compat = _species_compatibility(a.species, b.species)
        if compat == "incompatible":
            log.warning(
                f"crossbreed BLOCKED: {a.species} × {b.species} are structurally "
                f"opposed (momentum↔mean_reversion, trend↔mean_reversion, "
                f"breakout↔statistical_arb). Would produce a confused genome."
            )
            return None

        # Selection weight by trust (used to break numeric blends)
        ta = max(a.trust_score, 1e-3)
        tb = max(b.trust_score, 1e-3)
        weight_a = ta / (ta + tb)

        # Entry + filters from the higher-drawdown-control parent? Actually:
        # Entry: from parent with higher trust (more reliable signal logic)
        entry_donor      = a if a.trust_score >= b.trust_score else b
        # Exit + risk: from parent with smaller max_drawdown (better risk control)
        risk_donor       = a if a.max_drawdown_pct >= b.max_drawdown_pct else b
        # market_filters: union (but cap at 8)
        merged_filters   = list(dict.fromkeys(a.genes.market_filters + b.genes.market_filters))[:8]

        new_genes = GeneSet(
            entry        = deepcopy(entry_donor.genes.entry),
            exit         = deepcopy(risk_donor.genes.exit),
            risk         = deepcopy(risk_donor.genes.risk),
            market_filters = merged_filters,
            timing       = _blend_dicts(a.genes.timing, b.genes.timing, weight_a),
            regime_prefs = _blend_dicts(a.genes.regime_prefs, b.genes.regime_prefs, weight_a),
        )

        # Pick a hybrid strategy name; species inherits from entry donor
        hybrid_name = new_strategy_name or f"{entry_donor.strategy_name}_x_{risk_donor.strategy_name}"

        child = Genome.new(
            strategy_name = hybrid_name,
            species       = entry_donor.species,
            genes         = new_genes,
            parent_genome_id = entry_donor.genome_id,
            generation    = max(a.generation, b.generation) + 1,
        )
        child.status = STATUS_SANDBOX
        child.crossbreed_parents = [a.genome_id, b.genome_id]
        # Inherit conservative prior from average of parents' trust
        child.trust_score = (a.trust_score + b.trust_score) / 2 * 0.5
        child.robustness_score = (a.robustness_score + b.robustness_score) / 2 * 0.7
        child.anti_fragility_score = max(a.anti_fragility_score, b.anti_fragility_score) * 0.7
        child.overfitting_risk_score = 0.5
        child.confidence_calibration_score = 0.5
        child.mutation_history.append({
            "op": "crossbreed",
            "ts": _now_iso(),
            "parents": [a.genome_id, b.genome_id],
            "entry_donor": entry_donor.genome_id,
            "risk_donor":  risk_donor.genome_id,
            "weight_a":    weight_a,
            "requested_by": requested_by,
            "reason":      reason,
        })
        child.tags.extend(["crossbred", f"hybrid_of_{a.species}+{b.species}",
                            f"species_compat:{compat}"])

        # Compatible pairs: record a fitness ceiling bonus so the promotion
        # gate knows this child can be promoted at a 20% higher fitness bar.
        if compat == "compatible":
            child.tags.append(f"fitness_ceiling_bonus:{_FITNESS_COMPATIBLE_BONUS:.2f}")
            log.info(
                f"crossbreed: compatible pair {a.species}×{b.species} — "
                f"child gets +{_FITNESS_COMPATIBLE_BONUS:.0%} fitness ceiling bonus"
            )

        cid = reg.register(child)
        log.info(
            f"crossbreed: {parent_a_id} + {parent_b_id} -> {cid} "
            f"(entry from {entry_donor.genome_id}, risk from {risk_donor.genome_id})"
        )
        return cid


_singleton: Optional[Crossbreeder] = None


def get_crossbreeder() -> Crossbreeder:
    global _singleton
    if _singleton is None:
        _singleton = Crossbreeder()
    return _singleton
