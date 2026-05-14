"""
Mutation engine — produces a sandbox child genome from an active parent.

Mutations are bounded:
  - numeric genes shift by +-X% within hard caps
  - regime_prefs reweighted (not zeroed entirely)
  - market_filters can flip but never remove core risk filters
  - leverage cap can ONLY decrease (governance constraint)

All mutations are governed: requested_by + reason are mandatory and recorded
in mutation_history. The child is registered with status=sandbox; only
Step 7 sandbox + Step 8 meta-councils + Step 10 promotion gate can flip it
to active.
"""
import random
from copy import deepcopy
from datetime import datetime, timezone
from typing import Optional

from core.logger import get_logger
from ai_civilization.evolution.genome   import (
    Genome, GeneSet, STATUS_SANDBOX,
)
from ai_civilization.evolution.registry import get_genome_registry

log = get_logger("civ.evolution.mutation")


# Hard caps — leverage CANNOT be increased by mutation (immutable risk rule)
_HARD_CAPS = {
    "max_position_pct_max":   0.30,
    "leverage_cap_max":       10,
    "leverage_cap_min":       1,
    "signal_threshold_min":   0.40,
    "signal_threshold_max":   0.85,
    "trail_pct_min":          0.10,
    "trail_pct_max":          1.5,
    "tp_atr_mult_min":        0.5,
    "tp_atr_mult_max":        5.0,
    "sl_atr_mult_min":        0.3,
    "sl_atr_mult_max":        3.0,
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _clamp(v: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, v)))


def _perturb_numeric(value: float, scale: float, lo: float, hi: float) -> float:
    delta = (random.random() - 0.5) * 2.0 * scale * value
    return _clamp(value + delta, lo, hi)


class MutationEngine:

    def mutate(
        self,
        parent_id:    str,
        requested_by: str,
        reason:       str,
        intensity:    float = 0.20,
    ) -> Optional[str]:
        """
        Create a sandbox child of parent_id with bounded perturbations.
        Returns child genome_id, or None if parent not found / not active.
        """
        reg = get_genome_registry()
        parent = reg.get(parent_id)
        if parent is None or parent.status not in ("active", "promoted"):
            log.warning(f"mutate: parent {parent_id} not active")
            return None

        intensity = _clamp(intensity, 0.05, 0.50)

        # Read failure constraints for this species — don't repeat known failures
        failure_constraints: dict = {}
        try:
            from ai_civilization.evolution.failure_analyzer import get_failure_analyzer
            failure_constraints = get_failure_analyzer().get_constraints(
                species=parent.species)
        except Exception:
            pass

        new_genes = self._mutate_genes(parent.genes, intensity,
                                       failure_constraints)
        child = Genome.new(
            strategy_name = parent.strategy_name,
            species       = parent.species,
            genes         = new_genes,
            parent_genome_id = parent.genome_id,
            generation    = parent.generation + 1,
        )
        child.status = STATUS_SANDBOX

        # Inherit half of parent's trust as a prior; rest must be earned in sandbox
        child.trust_score = parent.trust_score * 0.5
        child.robustness_score = parent.robustness_score * 0.7
        child.anti_fragility_score = parent.anti_fragility_score * 0.7
        child.overfitting_risk_score = 0.5
        child.confidence_calibration_score = 0.5

        child.mutation_history.append({
            "op": "mutate",
            "ts": _now_iso(),
            "parent_id":    parent.genome_id,
            "intensity":    intensity,
            "requested_by": requested_by,
            "reason":       reason,
        })
        child.tags.append("mutated")

        cid = reg.register(child)
        log.info(
            f"mutate: parent={parent_id} -> child={cid} "
            f"(intensity={intensity:.2f}, reason={reason})"
        )
        return cid

    # ── Gene-level mutation ─────────────────────────────────────────────────

    def _mutate_genes(self, parent_genes: GeneSet, intensity: float,
                      failure_constraints: dict = None) -> GeneSet:
        g = GeneSet(
            entry=deepcopy(parent_genes.entry),
            exit=deepcopy(parent_genes.exit),
            risk=deepcopy(parent_genes.risk),
            market_filters=list(parent_genes.market_filters),
            timing=deepcopy(parent_genes.timing),
            regime_prefs=deepcopy(parent_genes.regime_prefs),
        )

        # ── entry: expression tree (Grammar-Guided GP) ──────────────────────
        # If the parent already has an expression tree, mutate it.
        # If not, 30% chance of bootstrapping a random 1-2 leaf tree.
        # The tree augments (not replaces) the scalar signal_threshold gate.
        try:
            from ai_civilization.evolution.expression_tree import (
                random_tree, mutate_tree, tree_leaf_count,
            )
            if "expression_tree" in g.entry and g.entry["expression_tree"]:
                existing = g.entry["expression_tree"]
                mutated  = mutate_tree(existing, intensity)
                # Prevent bloat: cap at 4 leaves
                if tree_leaf_count(mutated) <= 4:
                    g.entry["expression_tree"] = mutated
                else:
                    g.entry["expression_tree"] = existing
            elif random.random() < 0.30:
                # Bootstrap: create a simple 1-leaf tree to seed GP evolution
                g.entry["expression_tree"] = random_tree(max_depth=1)
        except Exception as _gp_e:
            pass   # GP unavailable — fall back to scalar threshold

        # ── entry: signal_threshold perturbation ────────────────────────────
        if "signal_threshold" in g.entry:
            g.entry["signal_threshold"] = _perturb_numeric(
                float(g.entry["signal_threshold"]), intensity,
                _HARD_CAPS["signal_threshold_min"],
                _HARD_CAPS["signal_threshold_max"],
            )

        # ── exit: trail / tp / sl perturbations ─────────────────────────────
        for k, lo, hi in (
            ("trail_pct",   _HARD_CAPS["trail_pct_min"],   _HARD_CAPS["trail_pct_max"]),
            ("tp_atr_mult", _HARD_CAPS["tp_atr_mult_min"], _HARD_CAPS["tp_atr_mult_max"]),
            ("sl_atr_mult", _HARD_CAPS["sl_atr_mult_min"], _HARD_CAPS["sl_atr_mult_max"]),
        ):
            if k in g.exit:
                g.exit[k] = _perturb_numeric(float(g.exit[k]), intensity, lo, hi)

        # ── risk: max_position_pct (perturbable), leverage (decrease only) ──
        if "max_position_pct" in g.risk:
            g.risk["max_position_pct"] = _perturb_numeric(
                float(g.risk["max_position_pct"]), intensity * 0.5,
                0.01, _HARD_CAPS["max_position_pct_max"],
            )
        if "leverage_cap" in g.risk:
            cur = int(g.risk["leverage_cap"])
            # 30% chance of decreasing by 1; never increase via mutation
            if random.random() < 0.30 and cur > _HARD_CAPS["leverage_cap_min"]:
                g.risk["leverage_cap"] = cur - 1

        # ── market_filters: flip presence of one optional filter ────────────
        # (We never remove filters whose name starts with "core_" — those are immutable risk.)
        optional = [f for f in g.market_filters if not str(f).startswith("core_")]
        if optional and random.random() < intensity:
            target = random.choice(optional)
            g.market_filters.remove(target)
        if random.random() < intensity:
            new_filter = random.choice([
                "min_volume_percentile_30",
                "vol_compression_skip",
                "high_funding_skip",
                "weekend_dampen",
            ])
            if new_filter not in g.market_filters:
                g.market_filters.append(new_filter)

        # ── timing: preferred_hour_buckets perturbation ─────────────────────
        if "preferred_hour_buckets" in g.timing:
            buckets = list(g.timing["preferred_hour_buckets"])
            if buckets and random.random() < intensity:
                idx = random.randrange(len(buckets))
                # Shift by 6 hours either direction
                buckets[idx] = (buckets[idx] + random.choice([-6, 6])) % 24
                g.timing["preferred_hour_buckets"] = buckets

        # ── regime_prefs: reweight without zeroing ──────────────────────────
        avoid_regimes = (failure_constraints or {}).get("avoid_regimes", [])
        if g.regime_prefs:
            for k in list(g.regime_prefs):
                cur = float(g.regime_prefs[k])
                if k in avoid_regimes:
                    # Drive weight toward minimum for known failure regimes
                    g.regime_prefs[k] = _clamp(cur - intensity * 0.5, 0.05, 0.30)
                    log.debug(f"[mutation] suppressed regime_pref '{k}' "
                              f"(failure constraint): {cur:.2f} → {g.regime_prefs[k]:.2f}")
                else:
                    g.regime_prefs[k] = _clamp(
                        cur + (random.random() - 0.5) * intensity, 0.05, 1.0,
                    )

        # ── timing: avoid hours that historically led to failure ─────────────
        avoid_hours = (failure_constraints or {}).get("avoid_hours", [])
        if avoid_hours and "preferred_hour_buckets" in g.timing:
            buckets = list(g.timing["preferred_hour_buckets"])
            # Remove failure hours from preferred buckets
            buckets = [h for h in buckets if h not in avoid_hours]
            if buckets:
                g.timing["preferred_hour_buckets"] = buckets

        return g


_singleton: Optional[MutationEngine] = None


def get_mutation_engine() -> MutationEngine:
    global _singleton
    if _singleton is None:
        _singleton = MutationEngine()
    return _singleton
