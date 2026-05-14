"""
Executive Capital Governor — upgraded Arbiter.

Final decision-maker. Inputs are the alpha thesis, catastrophe report, and the
existing DebateCouncil's base verdict. Output is a refined recommendation
covering decision, sizing, SL tightening, capital allocation, and a trust
delta to feed into the agent society / strategy reputation system.

Safety contract for v1: governor can only be MORE conservative than the base
verdict (downgrade decision, shrink size, tighten SL). It cannot upgrade or
loosen anything in v1. Step 12 hooks then blend the governor's output with
the base verdict via ControlAuthority.
"""
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from core.logger import get_logger
from ai_civilization.councils.alpha_architect          import AlphaThesis
from ai_civilization.councils.catastrophe_intelligence import CatastropheReport

log = get_logger("civ.governor")


# Decision ordering for "downgrade only" enforcement.
_DECISION_RANK = {
    "REJECT":         0,
    "APPROVE_DEFER":  1,
    "APPROVE_SIZED":  2,
    "APPROVE":        3,
}


@dataclass
class GovernorDecision:
    final_decision:        str   = "REJECT"
    final_size_multiplier: float = 1.0
    final_sl_tighten_pct:  float = 0.0
    capital_allocation_ok: bool  = True
    capital_allocation_note: str = ""
    trust_delta_strategy:  float = 0.0   # applied to strategy reputation
    trust_delta_agent:     float = 0.0   # applied to producing agent (Step 5)
    reasoning_text:        str   = ""


class ExecutiveCapitalGovernor:

    def decide(
        self,
        base_verdict,                    # meta_ai.debate_council.DebateVerdict
        thesis:    AlphaThesis,
        report:    CatastropheReport,
        capital_state: dict,
        n_open_trades: int,
    ) -> GovernorDecision:
        net_conviction = thesis.thesis_score - report.aggregate_risk

        # Start from base verdict — governor can only tighten.
        final_decision = base_verdict.decision
        final_size     = base_verdict.size_multiplier
        final_sl_tig   = base_verdict.sl_tighten_pct

        # ── Catastrophe-driven downgrades ────────────────────────────────────
        notes: list[str] = []

        if report.aggregate_risk >= 0.70:
            final_decision = self._downgrade(final_decision, "REJECT")
            notes.append(f"reject: aggregate risk {report.aggregate_risk:.2f} >= 0.70")
        elif report.aggregate_risk >= 0.50:
            final_decision = self._downgrade(final_decision, "APPROVE_DEFER")
            notes.append(f"defer: aggregate risk {report.aggregate_risk:.2f} >= 0.50")
        elif report.aggregate_risk >= 0.35:
            final_decision = self._downgrade(final_decision, "APPROVE_SIZED")
            final_size = min(final_size, 0.50)
            final_sl_tig = max(final_sl_tig, 20.0)
            notes.append(f"size×0.50 + SL tighten 20%: risk {report.aggregate_risk:.2f}")

        # ── Specific-threat downgrades ───────────────────────────────────────
        for t in report.threats:
            if t.name == "OVERFIT_RISK" and t.score >= 0.50:
                final_size = min(final_size, 0.50)
                notes.append(f"size×0.50: overfit {t.score:.2f}")
            if t.name == "DRIFT_RISK" and t.score >= 0.50:
                final_sl_tig = max(final_sl_tig, 25.0)
                notes.append(f"SL tighten +25%: drift {t.score:.2f}")
            if t.name == "BLACK_SWAN_RISK" and t.score >= 0.60:
                final_size = min(final_size, 0.40)
                notes.append(f"size×0.40: black-swan {t.score:.2f}")

        # ── Capital allocation gate (portfolio level) ────────────────────────
        cap_ok, cap_note = self._capital_allocation_ok(capital_state, n_open_trades)
        if not cap_ok:
            final_decision = self._downgrade(final_decision, "APPROVE_DEFER")
            notes.append(f"defer: {cap_note}")

        # ── Net conviction sanity check ──────────────────────────────────────
        if net_conviction <= 0.0 and final_decision in ("APPROVE", "APPROVE_SIZED"):
            final_decision = self._downgrade(final_decision, "APPROVE_DEFER")
            notes.append(f"defer: net_conviction={net_conviction:.2f} not positive")

        # ── Trust deltas (Step 5 will consume these) ─────────────────────────
        trust_delta_strat = self._trust_delta(net_conviction, report)

        return GovernorDecision(
            final_decision         = final_decision,
            final_size_multiplier  = float(final_size),
            final_sl_tighten_pct   = float(final_sl_tig),
            capital_allocation_ok  = cap_ok,
            capital_allocation_note = cap_note,
            trust_delta_strategy   = trust_delta_strat,
            trust_delta_agent      = trust_delta_strat,   # same for v1; diverges in Step 5
            reasoning_text         = self._render(
                base_verdict, thesis, report, final_decision,
                final_size, final_sl_tig, net_conviction, notes,
            ),
        )

    # ── Helpers ──────────────────────────────────────────────────────────────

    @staticmethod
    def _downgrade(current: str, target: str) -> str:
        cur_rank = _DECISION_RANK.get(current, 3)
        tgt_rank = _DECISION_RANK.get(target,  0)
        return target if tgt_rank < cur_rank else current

    def _capital_allocation_ok(
        self, capital_state: dict, n_open: int
    ) -> tuple[bool, str]:
        cap = capital_state.get("capital")
        ini = capital_state.get("initial_capital")
        heat = capital_state.get("heat")
        if cap is not None and ini is not None and ini > 0:
            drawdown = (ini - cap) / ini
            if drawdown >= 0.20:
                return False, f"drawdown {drawdown:.2f} >= 20%"
        if heat is not None and heat >= 0.85:
            return False, f"capital heat {heat:.2f} >= 0.85"
        if n_open >= 8:
            return False, f"position count {n_open} >= 8 (saturation)"
        return True, "capital ok"

    def _trust_delta(self, net_conviction: float, report: CatastropheReport) -> float:
        """
        Marginal trust update applied at decision time. Real trust scoring
        happens in record_outcome (Step 5). This is a light prior nudge.
        """
        if report.aggregate_risk >= 0.50:
            return -0.005
        if net_conviction >= 0.30:
            return +0.002
        return 0.0

    def _render(
        self, base, thesis, report, decision, size, sl_tig, net, notes
    ) -> str:
        head = (
            f"[Governor] base={base.decision} -> final={decision}  "
            f"size_x{size:.2f} sl_tighten={sl_tig:.0f}%  "
            f"thesis={thesis.thesis_score:.2f} risk={report.aggregate_risk:.2f} "
            f"net={net:.2f}"
        )
        if notes:
            return head + "\n  " + "\n  ".join(notes)
        return head + "\n  no overrides"
