"""
EnrichedVerdict — superset of meta_ai.debate_council.DebateVerdict.

Step 12 hooks read either the existing DebateVerdict or this enriched form,
depending on civilization control authority for that organ. All fields from
the original are preserved so callers that only need the legacy fields keep
working.
"""
from dataclasses import dataclass, field
from typing import Optional

from ai_civilization.councils.alpha_architect           import AlphaThesis
from ai_civilization.councils.catastrophe_intelligence  import CatastropheReport
from ai_civilization.councils.executive_capital_governor import GovernorDecision


@dataclass
class EnrichedVerdict:
    # ── Legacy DebateVerdict fields (preserved exactly) ──────────────────────
    decision:        str           = "REJECT"   # APPROVE | APPROVE_SIZED | APPROVE_DEFER | REJECT
    size_multiplier: float         = 1.0
    defer_pct:       float         = 0.0
    hold_limit_bars: Optional[int] = None
    sl_tighten_pct:  float         = 0.0
    advocate_score:  float         = 0.0
    bear_score:      float         = 0.0
    advocate_rep:    float         = 0.5
    bear_rep:        float         = 0.5
    reasoning:       str           = ""
    trade_id:        str           = ""

    # ── Civilization additions ───────────────────────────────────────────────
    alpha_thesis:        Optional[AlphaThesis]        = None
    catastrophe_report:  Optional[CatastropheReport]  = None
    governor_decision:   Optional[GovernorDecision]   = None

    # Civilization's recommended (could differ from legacy `decision` and `size_multiplier`).
    # Step 12 blends these with legacy via ControlAuthority.
    civ_decision:        Optional[str]   = None
    civ_size_multiplier: Optional[float] = None
    civ_sl_tighten_pct:  Optional[float] = None
    civ_reasoning:       str             = ""

    @classmethod
    def from_legacy(cls, v) -> "EnrichedVerdict":
        """Lift a legacy DebateVerdict into an EnrichedVerdict (no civ analysis yet)."""
        return cls(
            decision        = v.decision,
            size_multiplier = v.size_multiplier,
            defer_pct       = v.defer_pct,
            hold_limit_bars = v.hold_limit_bars,
            sl_tighten_pct  = v.sl_tighten_pct,
            advocate_score  = v.advocate_score,
            bear_score      = v.bear_score,
            advocate_rep    = v.advocate_rep,
            bear_rep        = v.bear_rep,
            reasoning       = v.reasoning,
            trade_id        = v.trade_id,
        )
