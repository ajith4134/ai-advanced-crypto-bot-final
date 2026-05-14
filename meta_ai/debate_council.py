"""
Debate Council — three-agent system for trade signal validation.

Based on "AI Safety via Debate" (Irving et al. 2018) and TradingAgents
(UCLA/MIT, Dec 2024). Adapted for real-time crypto futures trading.

Architecture:
  Agent 1 — Advocate ("Bull")
    Builds the strongest possible BULL case for the trade.
    Uses: feature data, MFE history, regime alignment, DNA score.
    Tracks: conviction accuracy per (strategy, regime, hour_bucket).

  Agent 2 — Devil's Advocate ("Bear")
    Attacks every trade signal with the strongest risk arguments.
    Uses: loss fingerprint history, fee cost, adverse excursion patterns.
    Tracks: risk-warning accuracy per same categories.

  Agent 3 — Arbiter ("Judge")
    Weighs both agents' arguments by their current reputation.
    Has execution access — can APPROVE / APPROVE+MODIFY / REJECT / DEFER.
    Modification targets: position size, entry price quality, hold limit, SL.

Reputation system (Prediction Market Mechanism):
  Each agent maintains a credibility score per (strategy, regime, hour_bucket).
  After each trade close:
    - The agent whose prediction was correct gains +δ reputation
    - δ scales with conviction (high conviction + right = large gain)
    - Wrong with high conviction = large loss
  Arbiter weights each argument by softmax(advocate_rep, bear_rep) in context.

Decisions:
  APPROVE       → trade enters as planned, full size
  APPROVE_SIZED → trade enters but size modified by Arbiter
  APPROVE_DEFER → set a better limit entry, wait for pullback
  REJECT        → skip this signal (logged for learning)

Wired into:
  paper_trader.py and live_trader.py — called between MetaAI gate and
  position sizing, can override sizing and entry parameters.
"""
import json
import math
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from core.logger import get_logger

log = get_logger("debate_council")

_PERSISTENCE_PATH = Path("storage/debate_council_state.json")
_PERSISTENCE_PATH.parent.mkdir(parents=True, exist_ok=True)

# Reputation dynamics
_DELTA_BASE     = 0.05   # base reputation change per outcome
_MAX_REP        = 1.0    # max reputation score
_MIN_REP        = 0.0    # min reputation score
_NEUTRAL_REP    = 0.5    # starting reputation for new categories
_ARBITER_THRESH = 0.60   # arbiter approves only if advocate confidence > this after weighting


@dataclass
class DebateVerdict:
    decision:       str = "REJECT"  # APPROVE | APPROVE_SIZED | APPROVE_DEFER | REJECT
    size_multiplier: float = 1.0  # 0.5 = half, 1.5 = larger (high conviction)
    defer_pct:      float = 0.0   # pullback % to wait for (if APPROVE_DEFER)
    hold_limit_bars: Optional[int] = None  # override max hold time
    sl_tighten_pct: float = 0.0   # tighten SL by this % (0 = no change)
    advocate_score: float = 0.0
    bear_score:     float = 0.0
    advocate_rep:   float = _NEUTRAL_REP
    bear_rep:       float = _NEUTRAL_REP
    reasoning:      str = ""
    trade_id:       str = ""      # set when opened, for outcome tracking


class DebateCouncil:
    """
    Three-agent debate system that evaluates every trade signal before
    execution. All three agents operate in milliseconds using pre-computed
    scores — no LLM calls in the hot path.
    """

    def __init__(self):
        self._lock = threading.Lock()

        # Reputation dicts: key = (strategy, regime, hour_bucket) → score 0-1
        self._advocate_rep: Dict[str, float] = {}
        self._bear_rep:     Dict[str, float] = {}

        # Pending verdicts awaiting outcome: trade_id → (verdict, prediction)
        self._pending: Dict[str, Dict] = {}

        # Stats
        self._total_debates  = 0
        self._approvals      = 0
        self._rejections     = 0
        self._defers         = 0
        self._sized          = 0
        self._advocate_wins  = 0
        self._bear_wins      = 0

        self._load()

    # ── Context key ───────────────────────────────────────────────────────────

    @staticmethod
    def _ctx_key(strategy: str, regime: str, hour: int) -> str:
        """Reputation is tracked per (strategy × regime × 4-hour bucket)."""
        bucket = (hour // 6) * 6   # 0, 6, 12, 18
        return f"{strategy}__{regime}__{bucket:02d}"

    # ── Agent 1: Advocate ─────────────────────────────────────────────────────

    def _advocate_score(
        self,
        signal_confidence:  float,
        dna_score:          float,
        mfe_ratio:          float,
        mae_ratio:          float,
        regime:             str,
        strategy:           str,
        n_open_trades:      int,
        capital_heat:       float,
    ) -> Tuple[float, str]:
        """
        Build the bull case. Returns (score 0-1, reasoning).
        Higher = stronger case for entering the trade.
        """
        reasons = []
        score   = 0.0

        # Signal confidence (normalized to 0-1)
        conf_norm = np.clip(signal_confidence / 100.0, 0, 1)
        score    += conf_norm * 0.35
        reasons.append(f"conf={signal_confidence:.0f}%")

        # DNA match (winner fingerprint)
        dna_norm = np.clip(dna_score / 100.0, 0, 1)
        score   += dna_norm * 0.30
        reasons.append(f"DNA={dna_score:.0f}/100")

        # Historical MFE quality (does this type of trade tend to reach its target?)
        if mfe_ratio > 0:
            mfe_quality = np.clip(mfe_ratio / 5.0, 0, 1)   # 5% MFE = max score
            score      += mfe_quality * 0.20
            reasons.append(f"MFE={mfe_ratio:.1f}%")

        # Regime alignment bonus
        regime_bonus = {
            "bull":            0.08 if strategy in ("roc_momentum", "dual_momentum", "wyckoff_phase") else 0.04,
            "bear":            0.06,
            "ranging":         0.05,
            "high_volatility": 0.03,
            "unknown":         0.0,
        }
        score += regime_bonus.get(regime, 0.04)
        reasons.append(f"regime={regime}")

        # Portfolio capacity bonus (fewer open trades = more room)
        cap_bonus = max(0, (5 - n_open_trades) / 5 * 0.07)
        score    += cap_bonus

        score = float(np.clip(score, 0, 1))
        return score, " | ".join(reasons)

    # ── Agent 2: Devil's Advocate ─────────────────────────────────────────────

    def _bear_score(
        self,
        signal_confidence:  float,
        dna_score:          float,
        mae_ratio:          float,
        mfe_ratio:          float,
        strategy:           str,
        capital_heat:       float,
        fees_pct:           float,
        n_open_trades:      int,
    ) -> Tuple[float, str]:
        """
        Build the bear case (reasons this trade will FAIL).
        Returns (risk_score 0-1, reasoning). Higher = bigger risk.
        """
        reasons = []
        risk    = 0.0

        # Low DNA score = matches loser fingerprint
        loser_signal = np.clip((100 - dna_score) / 100.0, 0, 1)
        risk        += loser_signal * 0.30
        if dna_score < 50:
            reasons.append(f"LOSER_DNA={dna_score:.0f}/100")

        # Confidence discount when historically overconfident
        if signal_confidence > 70:
            # CB3 found 73.9% avg conf but only 46.5% WR → overconfidence risk
            risk    += 0.10
            reasons.append(f"overconf_risk={signal_confidence:.0f}%")

        # Adverse excursion tendency
        if mae_ratio > 1.5:
            mae_risk = np.clip(mae_ratio / 3.0, 0, 1) * 0.25
            risk    += mae_risk
            reasons.append(f"high_MAE={mae_ratio:.1f}%")

        # Fee cost relative to expected profit
        # Expected gross profit ≈ signal_confidence% × avg_win ($9) - fees ($0.27)
        expected_gross = (signal_confidence / 100.0) * 9.0 - 0.27
        if expected_gross < 1.0:
            risk    += 0.15
            reasons.append(f"low_EV=${expected_gross:.2f}")

        # Portfolio heat warning
        if capital_heat > 0.70:
            risk    += 0.15
            reasons.append(f"portfolio_hot={capital_heat*100:.0f}%")

        # Too many concurrent positions
        if n_open_trades >= 6:
            risk    += 0.10
            reasons.append(f"crowded={n_open_trades}_open")

        risk = float(np.clip(risk, 0, 1))
        return risk, " | ".join(reasons) if reasons else "no major risks"

    # ── Agent 3: Arbiter ──────────────────────────────────────────────────────

    def _arbiter_decide(
        self,
        adv_score: float, adv_rep: float, adv_reasoning: str,
        bear_score: float, bear_rep: float, bear_reasoning: str,
        signal_confidence: float,
        strategy: str,
    ) -> DebateVerdict:
        """
        Weigh advocate and bear arguments by their current reputation.
        Produce a final execution decision.
        """
        # Reputation-weighted net conviction
        # advocate argues FOR, bear argues AGAINST
        adv_weighted  = adv_score  * (0.4 + adv_rep  * 0.6)   # 0.4–1.0 weight range
        bear_weighted = bear_score * (0.4 + bear_rep  * 0.6)

        # Net conviction: positive = enter, negative = skip
        net = adv_weighted - bear_weighted

        verdict = DebateVerdict(
            advocate_score = round(adv_score  * 100, 1),
            bear_score     = round(bear_score * 100, 1),
            advocate_rep   = round(adv_rep,  3),
            bear_rep       = round(bear_rep, 3),
        )

        if net >= 0.25:
            # Strong advocate win
            verdict.decision = "APPROVE"
            if adv_weighted > 0.75 and bear_weighted < 0.25:
                # Very high conviction — allow slight size increase
                verdict.size_multiplier = 1.25
                verdict.decision        = "APPROVE_SIZED"
                self._sized            += 1
            verdict.reasoning = (
                f"APPROVE: net_conviction={net:.2f} | "
                f"adv={adv_weighted:.2f} (rep={adv_rep:.2f}) vs "
                f"bear={bear_weighted:.2f} (rep={bear_rep:.2f})"
            )
            self._approvals += 1

        elif net >= 0.05:
            # Marginal advocate win — enter but defer for better price
            pullback = 0.15   # wait for 0.15% pullback (same as existing limit order logic)
            verdict.decision    = "APPROVE_DEFER"
            verdict.defer_pct   = pullback
            verdict.size_multiplier = 0.8  # slightly smaller until better price
            verdict.reasoning   = (
                f"DEFER: marginal conviction={net:.2f} — wait for "
                f"{pullback:.2f}% pullback entry"
            )
            self._defers += 1

        elif net >= -0.10:
            # Near tie — take trade but halve size and tighten SL
            verdict.decision        = "APPROVE_SIZED"
            verdict.size_multiplier = 0.5
            verdict.sl_tighten_pct  = 20.0  # tighten SL by 20%
            verdict.reasoning       = (
                f"APPROVE_SIZED×0.5: close debate net={net:.2f} — "
                f"reduced size + tighter SL"
            )
            self._approvals += 1
            self._sized     += 1

        else:
            # Bear wins — reject
            verdict.decision   = "REJECT"
            verdict.reasoning  = (
                f"REJECT: bear wins net={net:.2f} | "
                f"bear={bear_weighted:.2f} (rep={bear_rep:.2f}) | "
                f"risks: {bear_reasoning}"
            )
            self._rejections += 1

        return verdict

    # ── Main entry point ──────────────────────────────────────────────────────

    def debate(
        self,
        signal_confidence:  float,
        dna_score:          float,
        strategy:           str,
        regime:             str,
        mfe_ratio:          float,
        mae_ratio:          float,
        capital_heat:       float,
        n_open_trades:      int,
        fees_pct:           float = 0.08,
        hour:               int   = None,
        trade_id:           str   = "",
    ) -> DebateVerdict:
        """
        Run the full 3-agent debate for one trade signal.
        Returns a DebateVerdict with the execution decision.

        Args:
            signal_confidence: strategy selector confidence 0-100
            dna_score:         TradeDNA score 0-100
            strategy:          strategy name (for reputation lookup)
            regime:            market regime (bull/bear/ranging/volatile)
            mfe_ratio:         historical avg MFE for this strategy (%)
            mae_ratio:         historical avg MAE for this strategy (%)
            capital_heat:      portfolio heat 0-1
            n_open_trades:     current open position count
            fees_pct:          round-trip fee as % of notional
            hour:              UTC hour (for reputation bucket)
            trade_id:          for outcome tracking
        """
        self._total_debates += 1

        if hour is None:
            import datetime
            hour = datetime.datetime.utcnow().hour

        ctx = self._ctx_key(strategy, regime, hour)

        with self._lock:
            adv_rep  = self._advocate_rep.get(ctx, _NEUTRAL_REP)
            bear_rep = self._bear_rep.get(ctx, _NEUTRAL_REP)

        adv_score,  adv_reason  = self._advocate_score(
            signal_confidence, dna_score, mfe_ratio, mae_ratio,
            regime, strategy, n_open_trades, capital_heat,
        )
        bear_score, bear_reason = self._bear_score(
            signal_confidence, dna_score, mae_ratio, mfe_ratio,
            strategy, capital_heat, fees_pct, n_open_trades,
        )

        verdict = self._arbiter_decide(
            adv_score, adv_rep, adv_reason,
            bear_score, bear_rep, bear_reason,
            signal_confidence, strategy,
        )
        verdict.trade_id = trade_id

        # Store pending for outcome tracking
        if trade_id:
            with self._lock:
                self._pending[trade_id] = {
                    "ctx":          ctx,
                    "adv_score":    adv_score,
                    "bear_score":   bear_score,
                    "decision":     verdict.decision,
                    "predicted_win": verdict.decision in ("APPROVE", "APPROVE_SIZED", "APPROVE_DEFER"),
                }

        log.debug(
            f"[Debate] {strategy}@{regime} | "
            f"adv={adv_score:.2f}(rep={adv_rep:.2f}) "
            f"bear={bear_score:.2f}(rep={bear_rep:.2f}) → {verdict.decision} "
            f"×{verdict.size_multiplier}"
        )
        return verdict

    # ── Outcome feedback (reputation update) ──────────────────────────────────

    def record_outcome(self, trade_id: str, won: bool) -> None:
        """
        Called after trade close. Updates advocate/bear reputation based on
        whether the trade went as debated.
        """
        with self._lock:
            pending = self._pending.pop(trade_id, None)

        if pending is None:
            return

        ctx           = pending["ctx"]
        predicted_win = pending["predicted_win"]
        adv_score     = pending["adv_score"]
        bear_score    = pending["bear_score"]

        # Determine who was right
        adv_correct  = (predicted_win and won) or (not predicted_win and not won)
        bear_correct = not adv_correct

        # δ scales with how confident each agent was
        adv_delta  = _DELTA_BASE * (0.5 + adv_score)   # high conviction = bigger swing
        bear_delta = _DELTA_BASE * (0.5 + bear_score)

        with self._lock:
            cur_adv  = self._advocate_rep.get(ctx, _NEUTRAL_REP)
            cur_bear = self._bear_rep.get(ctx, _NEUTRAL_REP)

            if adv_correct:
                self._advocate_rep[ctx] = min(_MAX_REP, cur_adv + adv_delta)
                self._bear_rep[ctx]     = max(_MIN_REP, cur_bear - bear_delta * 0.5)
                self._advocate_wins    += 1
            else:
                self._advocate_rep[ctx] = max(_MIN_REP, cur_adv - adv_delta)
                self._bear_rep[ctx]     = min(_MAX_REP, cur_bear + bear_delta * 0.5)
                self._bear_wins        += 1

        if self._total_debates % 50 == 0:
            self._save()

    # ── Status ────────────────────────────────────────────────────────────────

    def get_status(self) -> Dict:
        with self._lock:
            avg_adv  = np.mean(list(self._advocate_rep.values())) if self._advocate_rep else _NEUTRAL_REP
            avg_bear = np.mean(list(self._bear_rep.values())) if self._bear_rep else _NEUTRAL_REP
        total = max(self._total_debates, 1)
        return {
            "total_debates":    self._total_debates,
            "approvals":        self._approvals,
            "rejections":       self._rejections,
            "defers":           self._defers,
            "approval_rate":    round(self._approvals / total * 100, 1),
            "rejection_rate":   round(self._rejections / total * 100, 1),
            "advocate_wins":    self._advocate_wins,
            "bear_wins":        self._bear_wins,
            "avg_advocate_rep": round(float(avg_adv),  3),
            "avg_bear_rep":     round(float(avg_bear), 3),
            "contexts_tracked": len(self._advocate_rep),
        }

    # ── Persistence ───────────────────────────────────────────────────────────

    def _save(self) -> None:
        try:
            state = {
                "advocate_rep":  self._advocate_rep,
                "bear_rep":      self._bear_rep,
                "stats": {
                    "total_debates": self._total_debates,
                    "approvals":     self._approvals,
                    "rejections":    self._rejections,
                    "defers":        self._defers,
                    "advocate_wins": self._advocate_wins,
                    "bear_wins":     self._bear_wins,
                },
            }
            _PERSISTENCE_PATH.write_text(json.dumps(state, indent=2))
        except Exception as _e:
            log.debug(f"DebateCouncil save error: {_e}")

    def _load(self) -> None:
        try:
            if _PERSISTENCE_PATH.exists():
                state = json.loads(_PERSISTENCE_PATH.read_text())
                with self._lock:
                    self._advocate_rep = state.get("advocate_rep", {})
                    self._bear_rep     = state.get("bear_rep", {})
                    st = state.get("stats", {})
                    self._total_debates  = st.get("total_debates", 0)
                    self._approvals      = st.get("approvals", 0)
                    self._rejections     = st.get("rejections", 0)
                    self._defers         = st.get("defers", 0)
                    self._advocate_wins  = st.get("advocate_wins", 0)
                    self._bear_wins      = st.get("bear_wins", 0)
                log.info(
                    f"DebateCouncil loaded — {self._total_debates} debates, "
                    f"{len(self._advocate_rep)} reputation contexts"
                )
        except Exception as _e:
            log.debug(f"DebateCouncil load error: {_e}")


# ── Singleton ──────────────────────────────────────────────────────────────────

_council: Optional[DebateCouncil] = None
_council_lock = threading.Lock()


def get_debate_council() -> DebateCouncil:
    global _council
    with _council_lock:
        if _council is None:
            _council = DebateCouncil()
    return _council
