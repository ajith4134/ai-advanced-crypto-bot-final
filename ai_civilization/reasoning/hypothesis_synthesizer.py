"""
Hypothesis Synthesizer — generates concrete strategy ideas without an LLM.

Sources:
  - Procedural memory:  high-WR cells -> "this combo works"
  - Semantic rules:     stored conditions for success/failure
  - Genome registry:    parent candidates for mutation / crossbreeding
  - Graveyard:          dead strategies whose pre-death regime matches now
  - World model:        current regime + liquidity + fear/greed
  - Drift signals:      improving strategies worth doubling-down on

Outputs `Hypothesis` objects describing concrete operations the evolution
engine can execute. Each hypothesis carries a confidence + rationale.
"""
from dataclasses import dataclass, field
from typing import Optional

from core.logger import get_logger

from ai_civilization.evolution.registry  import get_genome_registry
from ai_civilization.evolution.graveyard import get_graveyard
from ai_civilization.memory.procedural   import get_procedural
from ai_civilization.memory.semantic     import get_semantic
from ai_civilization.world_model         import get_world_model
from ai_civilization.reflection          import detect_drift

log = get_logger("civ.reasoning.hypothesis")


KIND_MUTATION    = "mutation"
KIND_CROSSBREED  = "crossbreed"
KIND_RESURRECT   = "resurrect"
KIND_RETIRE      = "retire"
KIND_FOCUS       = "focus_capital"


@dataclass
class Hypothesis:
    kind:        str
    confidence:  float
    rationale:   str
    targets:     list = field(default_factory=list)   # genome_ids / strategy names
    params:      dict = field(default_factory=dict)


class HypothesisSynthesizer:

    def synthesize(self, top_n: int = 10) -> list[Hypothesis]:
        """Returns ranked candidate hypotheses (highest confidence first)."""
        out: list[Hypothesis] = []

        snapshot = self._world_snapshot()
        current_regime = snapshot.regime.regime if snapshot else "unknown"

        out += self._h_resurrection(current_regime)
        out += self._h_drift_doubledown()
        out += self._h_chronic_retire()
        out += self._h_high_wr_mutation()
        out += self._h_diversifying_crossbreed()
        out += self._h_focus_capital_high_compat(current_regime)

        out.sort(key=lambda h: -h.confidence)
        return out[:top_n]

    # ── Hypothesis sources ──────────────────────────────────────────────────

    @staticmethod
    def _world_snapshot():
        try:
            return get_world_model().snapshot()
        except Exception:
            return None

    @staticmethod
    def _h_resurrection(current_regime: str) -> list[Hypothesis]:
        """Resurrect dead strategies whose pre-death regime matches current."""
        if current_regime in ("unknown", ""):
            return []
        try:
            cands = get_graveyard().resurrection_candidates(current_regime,
                                                            min_compatibility=0.55,
                                                            min_pre_death_n=20)
        except Exception:
            return []
        out: list[Hypothesis] = []
        for c in cands[:3]:
            out.append(Hypothesis(
                kind=KIND_RESURRECT, confidence=float(c["compatibility"]),
                rationale=(
                    f"{c['strategy_name']} died in past regime; current regime "
                    f"{current_regime} matches its strong-suit "
                    f"(compat={c['compatibility']:.2f})"
                ),
                targets=[c["genome_id"]],
                params={"regime": current_regime},
            ))
        return out

    @staticmethod
    def _h_drift_doubledown() -> list[Hypothesis]:
        """Strategies trending UP in recent WR -> mutate aggressively."""
        try:
            d = detect_drift(max_trades=1500)
        except Exception:
            return []
        out: list[Hypothesis] = []
        reg = get_genome_registry()
        for s in d.signals:
            if s.direction != "improving" or s.severity < 0.40:
                continue
            for g in reg.by_strategy_name(s.strategy):
                if g.status != "active":
                    continue
                out.append(Hypothesis(
                    kind=KIND_MUTATION, confidence=min(0.85, 0.4 + s.severity),
                    rationale=(
                        f"{s.strategy} improving (recent_WR={s.recent_wr:.2f} vs "
                        f"long_WR={s.long_wr:.2f}); mutate to capture upside"
                    ),
                    targets=[g.genome_id],
                    params={"intensity": 0.20},
                ))
        return out

    @staticmethod
    def _h_chronic_retire() -> list[Hypothesis]:
        """Chronic problem cells (procedural WR <= 0.35, n>=30) -> retire."""
        try:
            store = get_procedural()._store
            rows = store.query(
                "SELECT * FROM procedural WHERE n_trades >= 30 AND win_rate <= 0.35"
            )
        except Exception:
            return []
        reg = get_genome_registry()
        out: list[Hypothesis] = []
        for row in rows[:5]:
            for g in reg.by_strategy_name(row["strategy"]):
                if g.status != "active":
                    continue
                conf = min(0.9, 1.0 - float(row["win_rate"]))
                out.append(Hypothesis(
                    kind=KIND_RETIRE, confidence=conf,
                    rationale=(
                        f"chronic underperformer: {row['strategy']} @ "
                        f"{row['regime']} hour {row['hour_bucket']} "
                        f"WR={float(row['win_rate']):.2f} over "
                        f"{int(row['n_trades'])} trades"
                    ),
                    targets=[g.genome_id],
                    params={
                        "regime_at_death": row["regime"],
                        "cause": "chronic_low_wr",
                    },
                ))
        return out

    @staticmethod
    def _h_high_wr_mutation() -> list[Hypothesis]:
        """High-WR active genomes -> low-intensity mutation to discover refinements."""
        reg = get_genome_registry()
        active = [g for g in reg.all_active() if g.n_trades >= 30]
        active.sort(key=lambda g: -g.win_rate)
        out: list[Hypothesis] = []
        for g in active[:3]:
            if g.win_rate < 0.55:
                continue
            out.append(Hypothesis(
                kind=KIND_MUTATION, confidence=0.55 + (g.win_rate - 0.55),
                rationale=(
                    f"{g.strategy_name} achieves WR={g.win_rate:.2f} over "
                    f"{g.n_trades} trades; low-intensity mutation to refine"
                ),
                targets=[g.genome_id],
                params={"intensity": 0.10},
            ))
        return out

    @staticmethod
    def _h_diversifying_crossbreed() -> list[Hypothesis]:
        """Pick best strategy in distinct regimes and propose hybrids."""
        reg = get_genome_registry()
        active = reg.all_active()
        if len(active) < 2:
            return []
        # Best by-regime
        best_by_regime: dict[str, tuple[float, object]] = {}
        for g in active:
            for regime, score in (g.regime_compatibility or {}).items():
                cur = best_by_regime.get(regime)
                if cur is None or float(score) > cur[0]:
                    best_by_regime[regime] = (float(score), g)
        regime_list = list(best_by_regime.keys())
        if len(regime_list) < 2:
            return []
        out: list[Hypothesis] = []
        seen: set[tuple[str, str]] = set()
        for i in range(len(regime_list)):
            for j in range(i+1, len(regime_list)):
                a = best_by_regime[regime_list[i]][1]
                b = best_by_regime[regime_list[j]][1]
                if a.genome_id == b.genome_id:
                    continue
                pair = tuple(sorted([a.genome_id, b.genome_id]))
                if pair in seen:
                    continue
                seen.add(pair)
                conf = (a.trust_score + b.trust_score) / 2 * 0.7
                out.append(Hypothesis(
                    kind=KIND_CROSSBREED, confidence=conf,
                    rationale=(
                        f"hybrid {a.strategy_name}({regime_list[i]}) x "
                        f"{b.strategy_name}({regime_list[j]}) covers "
                        "both regimes"
                    ),
                    targets=[a.genome_id, b.genome_id],
                    params={},
                ))
                if len(out) >= 3:
                    return out
        return out

    @staticmethod
    def _h_focus_capital_high_compat(current_regime: str) -> list[Hypothesis]:
        """Strategies with very high regime_compatibility for the current regime
        get a focus-capital recommendation (not a mutation)."""
        if current_regime in ("unknown", ""):
            return []
        reg = get_genome_registry()
        out: list[Hypothesis] = []
        for g in reg.all_active():
            compat = float((g.regime_compatibility or {}).get(current_regime, 0.0))
            if compat >= 0.65 and g.n_trades >= 30:
                out.append(Hypothesis(
                    kind=KIND_FOCUS, confidence=compat,
                    rationale=(
                        f"{g.strategy_name} has compatibility={compat:.2f} for "
                        f"current regime '{current_regime}'; focus capital here"
                    ),
                    targets=[g.genome_id],
                    params={"regime": current_regime},
                ))
        out.sort(key=lambda h: -h.confidence)
        return out[:3]


_singleton: Optional[HypothesisSynthesizer] = None


def get_hypothesis_synthesizer() -> HypothesisSynthesizer:
    global _singleton
    if _singleton is None:
        _singleton = HypothesisSynthesizer()
    return _singleton
