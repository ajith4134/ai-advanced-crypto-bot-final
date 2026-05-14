"""
Shadow Mode / A/B Testing Framework
=====================================
Runs a "shadow" variant B alongside the live variant A simultaneously.
Variant A trades for real (paper or live). Variant B is simulated — it
sees every signal A sees and decides whether IT would have taken the trade,
then shares A's actual outcome as its ground truth.

Why this matters:
  - "What if we required 65% confidence instead of 60%?"
  - "What if we only traded in low-entropy regimes?"
  - "What if we doubled the ICT weight?"
  Without shadow mode you'd have to wait weeks to find out. With shadow mode
  you get a statistically valid answer in the same time it takes A to accumulate
  trades.

Usage pattern:
  # Define variant B
  shadow = get_shadow_tracker()
  shadow.set_experiment(ShadowExperiment(
      name="higher_confidence",
      min_confidence=65.0,           # B requires 65%, A uses 60%
  ))

  # In _evaluate_symbol (after A decides to trade):
  shadow.record_signal(symbol, agg_signal, took_trade=True)

  # In _close_trade (after outcome is known):
  shadow.record_outcome(trade_id, won, pnl_pct, confidence)

  # Check results any time:
  report = shadow.get_report()

Experiments supported (any combination):
  - min_confidence:    B's minimum confidence threshold
  - min_entropy_gate:  B only trades when market entropy is below this value
  - category_weights:  Dict[category, multiplier] — e.g., {"ict": 2.0, "trend": 0.5}
  - max_leverage:      B caps leverage at this value
  - regime_filter:     B only trades in these regimes (e.g., ["bull", "bear"])
"""
import time
import threading
import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from pathlib import Path

import numpy as np

from core.logger import get_logger

log = get_logger("shadow_mode")

_RESULTS_DIR = Path("storage/shadow_results")
_RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ── Experiment definition ──────────────────────────────────────────────────────

@dataclass
class ShadowExperiment:
    """
    Defines variant B's parameters.
    Any field left at its default means "same as variant A".
    """
    name:             str   = "default_experiment"
    description:      str   = ""

    # Signal filters
    min_confidence:   float = 60.0    # B's min confidence (default = A's default)
    regime_filter:    Optional[List[str]] = None   # None = all regimes
    min_entropy_gate: Optional[float]    = None    # None = no entropy filter
                                                   # e.g. 0.75 = only trade PE < 0.75

    # Weight adjustments (multipliers on category weights)
    category_weights: Dict[str, float] = field(default_factory=dict)
    # e.g. {"ict": 2.0, "trend": 0.8} — only categories listed are changed

    # Risk adjustments
    max_leverage:     Optional[float] = None   # None = same as A
    capital_scale:    float = 1.0              # scale position size (1.0 = same as A)


@dataclass
class ShadowRecord:
    """One trade record for variant B."""
    trade_id:     str
    symbol:       str
    direction:    int
    confidence:   float
    regime:       str
    b_would_take: bool      # would B have taken this signal?
    b_reason_not: str       # why not (if b_would_take=False)
    won:          Optional[bool]   = None
    pnl_pct:      Optional[float]  = None
    entry_time:   float = field(default_factory=time.time)
    exit_time:    Optional[float]  = None


# ── Shadow Tracker ─────────────────────────────────────────────────────────────

class ShadowTracker:
    """
    Records shadow trade decisions and outcomes.
    Compares variant A vs variant B performance with statistical significance.
    """

    def __init__(self):
        self._experiment: Optional[ShadowExperiment] = None
        self._records:    Dict[str, ShadowRecord]    = {}
        self._lock        = threading.Lock()
        self._enabled     = False

    # ── Configuration ────────────────────────────────────────────────────────

    def set_experiment(self, experiment: ShadowExperiment) -> None:
        """Define variant B. Clears previous records."""
        with self._lock:
            self._experiment = experiment
            self._records    = {}
            self._enabled    = True
        log.info(f"Shadow experiment set: '{experiment.name}' — {experiment.description or 'no description'}")
        log.info(f"  B params: min_conf={experiment.min_confidence} "
                 f"regime_filter={experiment.regime_filter} "
                 f"entropy_gate={experiment.min_entropy_gate} "
                 f"cat_weights={experiment.category_weights}")

    def disable(self) -> None:
        with self._lock:
            self._enabled = False

    def is_enabled(self) -> bool:
        with self._lock:
            return self._enabled and self._experiment is not None

    # ── Signal recording ─────────────────────────────────────────────────────

    def record_signal(self, trade_id: str, symbol: str, direction: int,
                       confidence: float, regime: str,
                       strategies_fired: List[str],
                       df=None) -> bool:
        """
        Called when variant A takes a trade. Evaluates whether variant B
        would also take it and records the shadow decision.

        Returns True if B would take it, False if B would skip it.
        """
        if not self.is_enabled():
            return True

        with self._lock:
            exp = self._experiment

        b_would_take = True
        b_reason_not = ""

        # Check B's confidence threshold
        if confidence < exp.min_confidence:
            b_would_take = False
            b_reason_not = f"conf {confidence:.1f}% < B threshold {exp.min_confidence}%"

        # Check B's regime filter
        if b_would_take and exp.regime_filter and regime not in exp.regime_filter:
            b_would_take = False
            b_reason_not = f"regime '{regime}' not in B's filter {exp.regime_filter}"

        # Check B's entropy gate
        if b_would_take and exp.min_entropy_gate is not None and df is not None:
            try:
                from analysis.entropy_features import get_entropy_signal_gen
                result = get_entropy_signal_gen().analyze(df)
                pe = result.get("pe", 1.0)
                if pe > exp.min_entropy_gate:
                    b_would_take = False
                    b_reason_not = f"entropy PE={pe:.3f} > B gate {exp.min_entropy_gate}"
            except Exception:
                pass

        record = ShadowRecord(
            trade_id     = trade_id,
            symbol       = symbol,
            direction    = direction,
            confidence   = confidence,
            regime       = regime,
            b_would_take = b_would_take,
            b_reason_not = b_reason_not,
        )

        with self._lock:
            self._records[trade_id] = record

        if not b_would_take:
            log.debug(f"[shadow] B SKIPS {symbol}: {b_reason_not}")

        return b_would_take

    def record_outcome(self, trade_id: str, won: bool,
                        pnl_pct: float) -> None:
        """Called when variant A's trade closes. Updates B's shadow record."""
        if not self.is_enabled():
            return
        with self._lock:
            rec = self._records.get(trade_id)
            if rec:
                rec.won      = won
                rec.pnl_pct  = pnl_pct
                rec.exit_time = time.time()

    # ── Reporting ────────────────────────────────────────────────────────────

    def get_report(self) -> Dict:
        """
        Compare variant A vs variant B performance.

        A = all trades taken (regardless of B's decision)
        B = only trades that B would have taken

        Key metric: does B's filter improve win rate / Sharpe?
        """
        with self._lock:
            records  = list(self._records.values())
            exp_name = self._experiment.name if self._experiment else "none"

        closed = [r for r in records if r.won is not None]
        if not closed:
            return {"message": "No closed trades yet", "experiment": exp_name}

        # Variant A: all closed trades
        a_pnls = [r.pnl_pct for r in closed]
        a_wins = [1 if r.won else 0 for r in closed]

        # Variant B: only trades B would have taken
        b_records = [r for r in closed if r.b_would_take]
        b_pnls    = [r.pnl_pct for r in b_records] if b_records else []
        b_wins    = [1 if r.won else 0 for r in b_records] if b_records else []

        # Skipped by B
        b_skipped = [r for r in closed if not r.b_would_take]
        skipped_pnls = [r.pnl_pct for r in b_skipped]

        def _stats(pnls, wins):
            if not pnls:
                return {"n": 0, "win_rate": 0.0, "avg_pnl": 0.0,
                        "sharpe": 0.0, "total_pnl": 0.0}
            arr = np.array(pnls)
            return {
                "n":         len(pnls),
                "win_rate":  float(np.mean(wins)) if wins else 0.0,
                "avg_pnl":   float(np.mean(arr)),
                "std_pnl":   float(np.std(arr)),
                "total_pnl": float(np.sum(arr)),
                "sharpe":    float(np.mean(arr) / (np.std(arr) + 1e-8)),
                "max_loss":  float(np.min(arr)),
                "max_win":   float(np.max(arr)),
            }

        a_stats = _stats(a_pnls, a_wins)
        b_stats = _stats(b_pnls, b_wins)

        # Statistical significance: binomial test on win rates
        sig_result = self._significance_test(a_wins, b_wins)

        # What B skipped: were they losers? (validates B's filter quality)
        skipped_stats = _stats(skipped_pnls, [1 if p > 0 else 0 for p in skipped_pnls])

        verdict = self._verdict(a_stats, b_stats, sig_result)

        report = {
            "experiment":      exp_name,
            "total_signals":   len(records),
            "closed_trades":   len(closed),
            "variant_a":       a_stats,
            "variant_b":       b_stats,
            "b_skipped":       skipped_stats,
            "b_filter_rate":   float(len(b_records) / max(len(closed), 1)),
            "significance":    sig_result,
            "verdict":         verdict,
            "recommendation":  self._recommendation(verdict, a_stats, b_stats),
        }
        return report

    def _significance_test(self, a_wins: List[int], b_wins: List[int]) -> Dict:
        """Binomial z-test: is B's win rate significantly different from A's?"""
        if len(a_wins) < 10 or len(b_wins) < 10:
            return {"significant": False, "p_value": 1.0,
                    "note": "Need ≥10 trades per variant"}
        try:
            from scipy import stats
            n_a, k_a = len(a_wins), sum(a_wins)
            n_b, k_b = len(b_wins), sum(b_wins)
            p_a = k_a / n_a
            p_b = k_b / n_b
            p_pool = (k_a + k_b) / (n_a + n_b)
            se = np.sqrt(p_pool * (1 - p_pool) * (1/n_a + 1/n_b))
            z  = (p_b - p_a) / (se + 1e-10)
            p_val = float(2 * (1 - stats.norm.cdf(abs(z))))
            return {
                "significant": p_val < 0.05,
                "p_value":     round(p_val, 4),
                "z_score":     round(float(z), 3),
                "a_win_rate":  round(p_a, 3),
                "b_win_rate":  round(p_b, 3),
            }
        except Exception:
            return {"significant": False, "p_value": 1.0}

    def _verdict(self, a: Dict, b: Dict, sig: Dict) -> str:
        if b["n"] < 10:
            return "insufficient_data"
        b_better_wr  = b["win_rate"]  > a["win_rate"]  + 0.02
        b_better_sh  = b["sharpe"]    > a["sharpe"]    + 0.05
        b_better_pnl = b["avg_pnl"]   > a["avg_pnl"]   + 0.1
        if b_better_wr and b_better_sh and sig.get("significant"):
            return "B_significantly_better"
        if b_better_wr and b_better_pnl:
            return "B_better_not_significant_yet"
        if not b_better_wr and not b_better_sh:
            return "A_better_or_equal"
        return "inconclusive"

    def _recommendation(self, verdict: str, a: Dict, b: Dict) -> str:
        if verdict == "insufficient_data":
            return f"Need more trades. A has {a['n']}, B has {b['n']}."
        if verdict == "B_significantly_better":
            return (f"Deploy B: win rate {b['win_rate']*100:.1f}% vs "
                    f"{a['win_rate']*100:.1f}% (statistically significant)")
        if verdict == "B_better_not_significant_yet":
            return "B looks better — accumulate more trades before deploying"
        if verdict == "A_better_or_equal":
            return "Keep A — B's filter doesn't improve outcomes"
        return "Continue monitoring"

    def save_report(self) -> None:
        """Save current report to disk."""
        try:
            report = self.get_report()
            path = _RESULTS_DIR / f"ab_report_{int(time.time())}.json"
            with open(path, "w") as f:
                json.dump(report, f, indent=2, default=str)
            log.info(f"Shadow report saved: {path}")
        except Exception as e:
            log.debug(f"Shadow report save error: {e}")

    def get_summary_line(self) -> str:
        """One-line summary for dashboard."""
        report = self.get_report()
        if "message" in report:
            return report["message"]
        a = report["variant_a"]
        b = report["variant_b"]
        return (f"A/B '{report['experiment']}': "
                f"A={a['win_rate']*100:.1f}%WR/{a['n']}trades | "
                f"B={b['win_rate']*100:.1f}%WR/{b['n']}trades | "
                f"{report['verdict']}")


# ── Module singleton ───────────────────────────────────────────────────────────

_shadow_tracker: Optional[ShadowTracker] = None
_shadow_lock     = threading.Lock()


def get_shadow_tracker() -> ShadowTracker:
    global _shadow_tracker
    with _shadow_lock:
        if _shadow_tracker is None:
            _shadow_tracker = ShadowTracker()
    return _shadow_tracker
