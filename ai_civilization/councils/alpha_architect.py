"""
Alpha Architect — upgraded Advocate.

Beyond a yes/no bull score, it builds:
  - market thesis (templated, factually grounded)
  - regime continuation probability
  - portfolio fit assessment
  - liquidity context
  - strategic plan (entry/scaling/exit shape)

All scoring is deterministic local math. NLG is template-based (no LLM).
The bot reader feeds open trades, closed history, and intelligence snapshot
when available; when later steps wire richer signals, this module reads them
through the same data_bus interface.
"""
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from core.logger import get_logger
from ai_civilization.data_bus.bot_reader import get_bot_reader

log = get_logger("civ.alpha_architect")


@dataclass
class AlphaThesis:
    thesis_score:               float = 0.0   # 0-1, calibrated bull conviction
    regime_continuation_prob:   float = 0.5
    portfolio_fit_score:        float = 0.5   # 0-1, how cleanly this trade slots in
    liquidity_quality:          float = 0.5   # 0-1, adequate room to enter/exit
    institutional_alignment:    float = 0.5   # 0-1, hint from microstructure
    strategic_plan:             str   = ""
    thesis_text:                str   = ""
    reasoning_bullets:          list  = field(default_factory=list)


class AlphaArchitect:
    """
    Builds a structured bull thesis. Inputs mirror DebateCouncil.debate so the
    same call site can populate both the legacy advocate and this upgrade.
    """

    def build_thesis(
        self,
        signal_confidence:  float,
        dna_score:          float,
        strategy:           str,
        regime:             str,
        mfe_ratio:          float,
        mae_ratio:          float,
        capital_heat:       float,
        n_open_trades:      int,
        hour:               int = 12,
    ) -> AlphaThesis:
        bullets: list[str] = []

        # ── Component 1: base bull score (mirrors existing advocate) ─────────
        conf_norm = float(np.clip(signal_confidence / 100.0, 0, 1))
        dna_norm  = float(np.clip(dna_score / 100.0, 0, 1))
        mfe_q     = float(np.clip(mfe_ratio / 5.0, 0, 1)) if mfe_ratio > 0 else 0.0
        base_score = conf_norm * 0.35 + dna_norm * 0.30 + mfe_q * 0.20
        bullets.append(f"signal_conf={signal_confidence:.0f}% | DNA={dna_score:.0f}/100")
        if mfe_ratio > 0:
            bullets.append(f"avg_MFE={mfe_ratio:.2f}% (target reach quality)")

        # ── Component 2: regime continuation probability ─────────────────────
        # Heuristic: trend regimes self-perpetuate moderately; ranging/volatile
        # regimes have lower continuation probability. Refined by closed-trade
        # consistency in the same regime when available.
        regime_continuation = {
            "bull":            0.65,
            "bear":            0.60,
            "ranging":         0.45,
            "high_volatility": 0.35,
            "unknown":         0.50,
        }.get(regime, 0.50)
        regime_continuation = self._refine_regime_continuation(regime_continuation, regime)
        bullets.append(f"regime={regime} continuation_prob={regime_continuation:.2f}")

        # ── Component 3: portfolio fit ───────────────────────────────────────
        portfolio_fit = self._assess_portfolio_fit(strategy, regime, n_open_trades, capital_heat)
        bullets.append(
            f"portfolio: {n_open_trades} open, heat={capital_heat:.2f} -> "
            f"fit={portfolio_fit:.2f}"
        )

        # ── Component 4: liquidity quality (from intelligence snapshot) ──────
        liquidity_quality = self._read_liquidity_quality()
        bullets.append(f"liquidity_quality={liquidity_quality:.2f}")

        # ── Component 5: institutional alignment hint ────────────────────────
        institutional = self._read_institutional_alignment()
        bullets.append(f"institutional_alignment={institutional:.2f}")

        # ── Component 6: semantic memory signal ─────────────────────────────
        # Query 116+ post-mortem lessons for patterns about this strategy+regime.
        # Bad lessons (loss polarity) → penalty; good lessons → boost.
        semantic_adj = self._semantic_memory_signal(strategy, regime)
        if semantic_adj != 0.0:
            sign = "+" if semantic_adj > 0 else ""
            bullets.append(f"semantic_memory: {sign}{semantic_adj:+.3f} "
                           f"({strategy}/{regime} pattern)")

        # ── Component 7: procedural memory win-rate ──────────────────────────
        # Look up the empirical win rate for (strategy × regime × hour_bucket)
        # from the bot's own trade history. Higher WR → boost base_score.
        procedural_adj = self._procedural_memory_signal(strategy, regime, hour)
        if procedural_adj != 0.0:
            bullets.append(f"procedural_memory: {procedural_adj:+.3f} "
                           f"(strategy/regime/hour cell WR)")

        # ── Aggregate thesis score (0-1) ─────────────────────────────────────
        thesis_score = float(np.clip(
            base_score
            + regime_continuation * 0.10
            + portfolio_fit       * 0.10
            + liquidity_quality   * 0.05
            + institutional       * 0.05
            + semantic_adj        * 0.08   # memory lessons
            + procedural_adj      * 0.07,  # empirical WR from own history
            0.0, 1.0,
        ))

        plan = self._strategic_plan(thesis_score, regime, mfe_ratio, mae_ratio)
        text = self._render_thesis(
            strategy, regime, signal_confidence, dna_score,
            thesis_score, regime_continuation, portfolio_fit,
            liquidity_quality, institutional, plan,
        )

        return AlphaThesis(
            thesis_score             = thesis_score,
            regime_continuation_prob = regime_continuation,
            portfolio_fit_score      = portfolio_fit,
            liquidity_quality        = liquidity_quality,
            institutional_alignment  = institutional,
            strategic_plan           = plan,
            thesis_text              = text,
            reasoning_bullets        = bullets,
        )

    # ── Helpers ──────────────────────────────────────────────────────────────

    def _refine_regime_continuation(self, base: float, regime: str) -> float:
        """Adjust continuation probability using recent closed trades in same regime."""
        try:
            closed = get_bot_reader().get_closed_trades(limit=200)
            same_regime = [t for t in closed if str(t.get("regime", "")).lower() == regime]
            if len(same_regime) < 10:
                return base
            wr = sum(1 for t in same_regime if (t.get("pnl_pct") or t.get("pnl") or 0) > 0)
            wr = wr / len(same_regime)
            # Blend: high regime WR pulls continuation up; low pulls it down
            return float(np.clip(0.5 * base + 0.5 * wr, 0.20, 0.85))
        except Exception:
            return base

    def _assess_portfolio_fit(
        self, strategy: str, regime: str, n_open: int, heat: float
    ) -> float:
        """Score how cleanly this signal slots into the existing portfolio."""
        # Capacity component
        capacity = max(0.0, (8 - n_open) / 8)
        # Heat component (less hot = better fit)
        heat_room = max(0.0, 1.0 - heat)
        # Strategy diversity component (prefer diversification)
        diversity = self._strategy_diversity_score(strategy)
        return float(np.clip(0.4 * capacity + 0.4 * heat_room + 0.2 * diversity, 0.0, 1.0))

    def _strategy_diversity_score(self, strategy: str) -> float:
        try:
            opens = get_bot_reader().get_open_trades()
            if not opens:
                return 1.0
            same = sum(1 for t in opens if str(t.get("strategy", "")) == strategy)
            return float(np.clip(1.0 - same / max(len(opens), 1), 0.0, 1.0))
        except Exception:
            return 0.7

    def _read_liquidity_quality(self) -> float:
        """Use intelligence snapshot if available; fall back to neutral 0.5."""
        try:
            snap = get_bot_reader().get_intelligence_snapshot()
            for k in ("amihud_illiquidity", "kyle_lambda", "liquidity_score"):
                v = snap.get(k)
                if v is None:
                    continue
                # Lower amihud/kyle = higher liquidity (clamp & invert)
                if k in ("amihud_illiquidity", "kyle_lambda"):
                    return float(np.clip(1.0 - min(float(v), 1.0), 0.0, 1.0))
                return float(np.clip(float(v), 0.0, 1.0))
        except Exception:
            pass
        return 0.5

    def _read_institutional_alignment(self) -> float:
        """Hint from microstructure (Lee-Ready OFI etc) when wired. Neutral fallback."""
        try:
            snap = get_bot_reader().get_intelligence_snapshot()
            ofi = snap.get("lee_ready_ofi")
            if ofi is not None:
                return float(np.clip(0.5 + float(ofi) * 0.5, 0.0, 1.0))
        except Exception:
            pass
        return 0.5

    def _semantic_memory_signal(self, strategy: str, regime: str) -> float:
        """
        Query semantic memory for rules about this strategy+regime.
        Returns a float adjustment: positive = good pattern, negative = bad pattern.
        Scale: ±0.5 max (applied with 0.08 weight → max ±4% thesis score).
        Requires at least 3 supporting examples before influencing score.
        """
        try:
            from ai_civilization.memory.semantic import SemanticMemory
            sm    = SemanticMemory()
            ctx   = f"{strategy} {regime}"
            rules = sm.retrieve_for_context(ctx, limit=8)
            if not rules:
                return 0.0
            adj = 0.0
            for r in rules:
                conds   = r.get("conditions") or {}
                polarity = str(conds.get("polarity", "neutral")).lower()
                support  = int(r.get("support", 0))
                conf     = float(r.get("confidence", 0.5))
                if support < 3:
                    continue
                weight = conf * min(1.0, support / 10.0)
                if polarity == "win":
                    adj += 0.5 * weight
                elif polarity == "loss":
                    adj -= 0.5 * weight
            return float(np.clip(adj, -0.5, 0.5))
        except Exception:
            return 0.0

    def _procedural_memory_signal(self, strategy: str, regime: str,
                                   hour: int) -> float:
        """
        Look up the empirical win rate for (strategy × regime × hour_bucket).
        Returns adjustment vs 0.50 baseline: +0.5 if WR=1.0, −0.5 if WR=0.0.
        Requires at least 5 trades in the cell before activating.
        """
        try:
            from ai_civilization.memory.procedural import get_procedural
            profile = get_procedural().get_profile(strategy, regime, hour)
            if not profile or int(profile.get("n_trades", 0)) < 5:
                return 0.0
            wr = float(profile.get("win_rate", 0.5))
            return float(np.clip((wr - 0.50) * 1.0, -0.5, 0.5))
        except Exception:
            return 0.0

    def _strategic_plan(
        self, thesis_score: float, regime: str, mfe: float, mae: float
    ) -> str:
        if thesis_score >= 0.75:
            shape = "enter full size; allow runner if MFE > 1.5x MAE"
        elif thesis_score >= 0.55:
            shape = "enter normal size; tighten SL on first counter-move"
        elif thesis_score >= 0.40:
            shape = "enter half size; quick partial-take on first profit pulse"
        else:
            shape = "skip entry or wait for pullback confirmation"
        regime_note = {
            "bull":            "ride continuation; trail stop loose",
            "bear":            "fade with tighter risk; do not pyramid",
            "ranging":         "scalp; cap hold time",
            "high_volatility": "small size; wider SL; treat as event trade",
        }.get(regime, "neutral plan")
        return f"{shape} | regime: {regime_note}"

    def _render_thesis(
        self, strategy, regime, conf, dna, thesis_score,
        regime_cont, portfolio_fit, liq, inst, plan,
    ) -> str:
        return (
            f"[Alpha Architect] {strategy} @ {regime} | "
            f"thesis={thesis_score:.2f} | "
            f"regime_continuation={regime_cont:.2f} | "
            f"portfolio_fit={portfolio_fit:.2f} | "
            f"liquidity={liq:.2f} | institutional={inst:.2f}\n"
            f"  signal_conf={conf:.0f}% DNA={dna:.0f}/100\n"
            f"  plan: {plan}"
        )
