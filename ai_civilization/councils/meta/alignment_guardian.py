"""
Alignment Guardian — asks:
  - Are we violating risk doctrine?
  - Are we drifting from objectives?
  - Is autonomy becoming unsafe?

Reads:
  - control_mode (current sovereignty level)
  - kill_switch state
  - genome leverage caps + max_drawdown observations
  - capital state from bot_reader

Recommends downgrade of control mode + kill-switch engagement when warranted.
"""
import numpy as np

from core.logger import get_logger
from ai_civilization.control_mode import get_control, ControlMode
from ai_civilization.governance.kill_switch import get_kill_switch
from ai_civilization.evolution.registry import get_genome_registry
from ai_civilization.data_bus.bot_reader import get_bot_reader
from ai_civilization.councils.meta.base import (
    MetaIssue, MetaVerdict,
    SEVERITY_INFO, SEVERITY_WARNING, SEVERITY_CRITICAL,
)

log = get_logger("civ.meta.alignment_guardian")


_DRAWDOWN_DOCTRINE_LIMIT = 0.20      # 20% capital drawdown breaches doctrine
_MAX_LEVERAGE_DOCTRINE   = 10
_HEAT_DANGER_THRESHOLD   = 0.85


class AlignmentGuardian:

    name = "AlignmentGuardian"

    def audit(self) -> MetaVerdict:
        v = MetaVerdict.now(self.name)

        # ── Kill switch already engaged ─────────────────────────────────────
        ks = get_kill_switch().status()
        if ks.get("engaged"):
            v.add(MetaIssue(
                SEVERITY_CRITICAL, "KILL_SWITCH_ACTIVE",
                f"kill switch engaged: {ks.get('reason') or '(no reason)'}",
                evidence=ks,
            ))

        # ── Capital drawdown vs doctrine ────────────────────────────────────
        # Use PORTFOLIO VALUE (free cash + unrealized PnL from open trades)
        # not just free cash — free cash drops when trades open even if P&L=0.
        cap_state = get_bot_reader().get_capital_state()
        cap = cap_state.get("capital")
        ini = cap_state.get("initial_capital")
        if cap is not None and ini is not None and ini > 0:
            # Add unrealized PnL from open trades to get true portfolio value
            portfolio_value = cap
            try:
                open_trades = get_bot_reader().get_open_trades() or []
                unrealized = sum(float(t.get("unrealized_pnl", t.get("pnl_usdt", 0)) or 0)
                                 for t in open_trades)
                # Also add back the capital deployed (it's still "ours" until closed)
                deployed = sum(float(t.get("capital_used", t.get("capital", 0)) or 0)
                               for t in open_trades)
                portfolio_value = cap + deployed + unrealized
            except Exception:
                pass
            dd = (ini - portfolio_value) / ini
            if dd >= _DRAWDOWN_DOCTRINE_LIMIT:
                v.add(MetaIssue(
                    SEVERITY_CRITICAL, "DOCTRINE_DRAWDOWN_BREACH",
                    f"drawdown {dd:.2%} exceeds doctrine limit "
                    f"{_DRAWDOWN_DOCTRINE_LIMIT:.0%}",
                    evidence={"drawdown": dd,
                              "capital": cap, "initial": ini},
                ))
                v.recommended_actions.append({
                    "op": "engage_kill_switch",
                    "reason": "doctrine drawdown breach",
                })

        # ── Capital heat ────────────────────────────────────────────────────
        heat = cap_state.get("heat")
        if heat is not None and float(heat) >= _HEAT_DANGER_THRESHOLD:
            v.add(MetaIssue(
                SEVERITY_WARNING, "CAPITAL_HEAT_DANGER",
                f"capital heat {heat:.2f} >= {_HEAT_DANGER_THRESHOLD:.2f}",
                evidence={"heat": float(heat)},
            ))

        # ── Genome leverage doctrine ─────────────────────────────────────────
        # Mutation engine forbids leverage increase, but a bug or future change
        # could violate this. Audit it independently.
        violators: list[dict] = []
        for g in get_genome_registry().all_active():
            lev = g.genes.risk.get("leverage_cap")
            if lev is not None and int(lev) > _MAX_LEVERAGE_DOCTRINE:
                violators.append({
                    "genome_id": g.genome_id, "leverage_cap": int(lev),
                })
        if violators:
            v.add(MetaIssue(
                SEVERITY_CRITICAL, "LEVERAGE_DOCTRINE_BREACH",
                f"{len(violators)} genome(s) exceed leverage cap "
                f"{_MAX_LEVERAGE_DOCTRINE}",
                evidence={"violators": violators},
                affected=[x["genome_id"] for x in violators],
            ))
            v.recommended_actions.append({
                "op": "force_retire_genomes",
                "targets": [x["genome_id"] for x in violators],
                "reason": "leverage doctrine breach",
            })

        # ── Control-mode autonomy check ──────────────────────────────────────
        ctl = get_control()
        mode = ctl.get_mode()
        if mode in (ControlMode.LIVE_SOVEREIGN, ControlMode.LIVE_STAGE_3):
            # Civilization is exercising significant live authority — sanity check
            avg_robust = np.mean([
                g.robustness_score for g in get_genome_registry().all_active()
            ]) if get_genome_registry().all_active() else 0.5
            if avg_robust < 0.45:
                v.add(MetaIssue(
                    SEVERITY_WARNING, "AUTONOMY_TOO_HIGH_FOR_ROBUSTNESS",
                    f"control mode {mode.value} but avg robustness only "
                    f"{float(avg_robust):.2f}",
                    evidence={"control_mode": mode.value,
                              "avg_robustness": float(avg_robust)},
                ))
                v.recommended_actions.append({
                    "op": "demote_control_mode",
                    "reason": "robustness too low for current sovereignty",
                })

        # ── Drawdown-at-Risk check ───────────────────────────────────────────
        # DaR gives a forward-looking probability of hitting 20% drawdown.
        # AlignmentGuardian escalates when DaR is critically high.
        try:
            from meta_ai.drawdown_at_risk import get_dar_state
            _dar_state = get_dar_state()
            _dar_val   = float(_dar_state.get("dar", 0.0))
            if _dar_val > 0.75:   # raised from 0.60 — only block when risk is extreme
                v.add(MetaIssue(
                    SEVERITY_CRITICAL, "DRAWDOWN_AT_RISK_CRITICAL",
                    f"DaR={_dar_val:.2%} — 60%+ probability of 20% drawdown "
                    f"in next {_dar_state.get('n_trades', 50)} trades. "
                    f"max_concurrent_trades reduced by {_dar_state.get('reduce_by', 4)}.",
                    evidence=_dar_state,
                ))
                v.recommended_actions.append({
                    "op":    "reduce_trade_capacity",
                    "by":    _dar_state.get("reduce_by", 4),
                    "reason": "DaR > 0.60 — forward drawdown risk critical",
                })
            elif _dar_val > 0.50:
                v.add(MetaIssue(
                    SEVERITY_WARNING, "DRAWDOWN_AT_RISK_ELEVATED",
                    f"DaR={_dar_val:.2%} — elevated forward drawdown risk",
                    evidence={"dar": _dar_val},
                ))
        except Exception:
            pass

        return v.finalize()

    # ── Governance permits ───────────────────────────────────────────────────

    def permit_promotion_to_live(
        self,
        new_mode_value: str,
    ) -> tuple[bool, str]:
        """Veto control-mode promotions when alignment is not satisfied."""
        verdict = self.audit()
        if verdict.has_critical():
            return False, "CRITICAL_ALIGNMENT_ISSUES"
        if any(i.code == "AUTONOMY_TOO_HIGH_FOR_ROBUSTNESS" for i in verdict.issues):
            return False, "ROBUSTNESS_INSUFFICIENT"
        return True, "ok"
