"""
SelfAwareness — the "when NOT to trade" decider.

Combines:
  RegimeView    (confidence)
  LiquidityModel (health)
  FearGreedModel (fear_greed)
  Drift detection aggregate
  MetaCouncilBoard last health
  Civilization avg overfitting + robustness

Outputs a single AwarenessVerdict with one of three recommendations and the
reasons backing it. Step 12 hooks consult this before allowing trades; the
Executive Capital Governor can already use it to downgrade to APPROVE_DEFER
or REJECT.
"""
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from core.logger import get_logger

from ai_civilization.world_model.regime_view      import RegimeView,      RegimeReading
from ai_civilization.world_model.liquidity_model  import LiquidityModel,  LiquidityReading
from ai_civilization.world_model.fear_greed_model import FearGreedModel,  FearGreedReading

log = get_logger("civ.world.self_awareness")


REC_TRADE_NORMALLY = "trade_normally"
REC_TRADE_REDUCED  = "trade_reduced"
REC_ABSTAIN        = "abstain"


@dataclass
class AwarenessVerdict:
    recommendation:    str         = REC_TRADE_NORMALLY
    uncertainty_score: float       = 0.0   # 0=confident, 1=totally uncertain
    reasons:           list        = field(default_factory=list)   # list[str]
    components:        dict        = field(default_factory=dict)
    summary_text:      str         = ""


class SelfAwareness:

    def evaluate(
        self,
        regime:    Optional[RegimeReading]    = None,
        liquidity: Optional[LiquidityReading] = None,
        fear_greed: Optional[FearGreedReading] = None,
    ) -> AwarenessVerdict:
        regime    = regime    or RegimeView().read()
        liquidity = liquidity or LiquidityModel().read()
        fear_greed = fear_greed or FearGreedModel().read()

        reasons: list[str] = []
        components: dict[str, float] = {}

        # ── Regime confidence ───────────────────────────────────────────────
        components["regime_confidence"] = regime.confidence
        if regime.confidence < 0.30:
            reasons.append(f"REGIME_UNCERTAIN ({regime.confidence:.2f})")

        # ── Liquidity ───────────────────────────────────────────────────────
        components["liquidity_health"] = liquidity.health
        if liquidity.health < 0.30:
            reasons.append(f"THIN_LIQUIDITY ({liquidity.health:.2f})")

        # ── Fear / greed extreme ────────────────────────────────────────────
        components["fear_greed"] = fear_greed.fear_greed
        if fear_greed.fear_greed <= -0.70:
            reasons.append(f"PANIC_REGIME ({fear_greed.fear_greed:.2f})")
        elif fear_greed.fear_greed >= 0.70:
            reasons.append(f"EUPHORIA_REGIME ({fear_greed.fear_greed:.2f})")

        # ── Drift aggregate ─────────────────────────────────────────────────
        drift_agg = 0.0
        try:
            from ai_civilization.reflection import detect_drift
            d = detect_drift(max_trades=1500)
            drift_agg = float(d.aggregate)
            components["drift_aggregate"] = drift_agg
            if drift_agg >= 0.70:
                reasons.append(f"HEAVY_DRIFT ({drift_agg:.2f})")
        except Exception:
            pass

        # ── Meta-council health (uses last cached audit, not a fresh run) ───
        try:
            from ai_civilization.councils.meta import get_meta_council_board
            board = get_meta_council_board()
            last = board.last_audit() or {}
            councils = last.get("councils", {}) or {}
            critical_codes: list[str] = []
            for cname, cdata in councils.items():
                for issue in cdata.get("issues", []) or []:
                    if issue.get("severity") == "critical":
                        critical_codes.append(f"{cname}:{issue.get('code')}")
            components["meta_critical_count"] = len(critical_codes)
            if critical_codes:
                reasons.append(f"META_CRITICAL ({','.join(critical_codes[:3])})")
        except Exception:
            pass

        # ── Civilization avg overfit + robustness ───────────────────────────
        try:
            from ai_civilization.evolution.registry import get_genome_registry
            active = get_genome_registry().all_active()
            if active:
                avg_overfit = float(np.mean([g.overfitting_risk_score for g in active]))
                avg_robust  = float(np.mean([g.robustness_score for g in active]))
                components["avg_overfit"]   = avg_overfit
                components["avg_robustness"] = avg_robust
                if avg_overfit >= 0.65:
                    reasons.append(f"CIV_OVERFIT ({avg_overfit:.2f})")
                if avg_robust < 0.30:
                    reasons.append(f"CIV_FRAGILE ({avg_robust:.2f})")
        except Exception:
            pass

        # ── Aggregate uncertainty ───────────────────────────────────────────
        uncertainty = float(np.clip(
            (1.0 - regime.confidence)            * 0.30
          + (1.0 - liquidity.health)             * 0.20
          + abs(fear_greed.fear_greed)           * 0.15
          + drift_agg                            * 0.20
          + min(components.get("meta_critical_count", 0) / 3.0, 1.0) * 0.15,
            0.0, 1.0,
        ))
        components["uncertainty_score"] = uncertainty

        # ── Recommendation ──────────────────────────────────────────────────
        # meta_critical_count threshold is 3 (not 2) because the same drift
        # event is routinely double-reported by PerformancePhilosopher and
        # RealityValidator — counting it twice at threshold 2 would abstain
        # from a single drift signal. 3 ensures genuinely independent crises.
        recommendation = REC_TRADE_NORMALLY
        critical_triggers = (
            uncertainty >= 0.75
            or components.get("meta_critical_count", 0) >= 3
            or drift_agg >= 0.80
        )
        if critical_triggers:
            recommendation = REC_ABSTAIN
        elif (
            uncertainty >= 0.45
            or len(reasons) >= 3
            or fear_greed.fear_greed <= -0.70
            or fear_greed.fear_greed >=  0.70
            or liquidity.health < 0.30
        ):
            recommendation = REC_TRADE_REDUCED

        v = AwarenessVerdict(
            recommendation=recommendation,
            uncertainty_score=uncertainty,
            reasons=reasons,
            components=components,
        )
        v.summary_text = self._render(v, regime, liquidity, fear_greed)
        return v

    @staticmethod
    def _render(v: AwarenessVerdict,
                r: RegimeReading, l: LiquidityReading, f: FearGreedReading) -> str:
        head = (
            f"[SelfAwareness] rec={v.recommendation}  "
            f"uncertainty={v.uncertainty_score:.2f}  "
            f"regime={r.regime}({r.confidence:.2f})  "
            f"liquidity={l.health:.2f}  fear_greed={f.fear_greed:+.2f} ({f.label})"
        )
        if v.reasons:
            return head + "\n  reasons:\n    - " + "\n    - ".join(v.reasons)
        return head
