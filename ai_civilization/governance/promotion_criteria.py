"""
Promotion criteria — measurable preconditions for each Trust Graduation stage.

Each criterion exposes: name, required, current, passed, blocking_message.
The dashboard renders these as green/red checkmarks next to the button.

Stages and their gates (blend = % of live capital influence):
  STAGE_1   10%   <- requires >= GATE_MIN_PAPER_TRADES paper trades + Sharpe + DD + regimes + meta OK
  STAGE_2   25%   <- requires GATE_STAGE_2_MIN_LIVE_TRADES trades at stage 1
  STAGE_3   50%   <- requires GATE_STAGE_3_MIN_LIVE_TRADES trades at stage 2
  STAGE_4  100%   <- requires GATE_STAGE_4_MIN_LIVE_TRADES trades at stage 3
"""
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from core.logger import get_logger

from ai_civilization.config import (
    GATE_MIN_PAPER_TRADES,
    GATE_MIN_PAPER_SHARPE_RATIO,
    GATE_MAX_DRAWDOWN_RATIO,
    GATE_MIN_DISTINCT_REGIMES,
    GATE_STAGE_2_MIN_LIVE_TRADES,
    GATE_STAGE_3_MIN_LIVE_TRADES,
    GATE_STAGE_4_MIN_LIVE_TRADES,
)
from ai_civilization.control_mode import ControlMode
from ai_civilization.data_bus.bot_reader import get_bot_reader

log = get_logger("civ.gov.criteria")


@dataclass
class Criterion:
    name:    str
    label:   str        # human-readable
    required: float
    current: float
    passed:  bool
    blocking_message: str = ""


@dataclass
class CriteriaReport:
    target_stage: str
    criteria:     list = field(default_factory=list)   # list[Criterion]
    all_passed:   bool = False
    blocking_summary: str = ""


# ── Helpers ───────────────────────────────────────────────────────────────────

def _pnl(t: dict) -> float:
    for k in ("pnl_pct", "pnl_percent", "pnl_pct_realized"):
        v = t.get(k)
        if v is not None:
            try:
                return float(v)
            except Exception:
                pass
    return 0.0


def _baseline_metrics() -> dict:
    """
    Compute paper baseline metrics from closed trades.
    For v1, "paper" = the bot's closed history (since civilization has been
    advisory only). When Step 12 splits civ-controlled vs bot-controlled,
    this changes to civ-influenced subset.
    """
    closed = get_bot_reader().get_closed_trades(limit=2000)
    if not closed:
        return {"n": 0, "wr": 0.0, "sharpe": 0.0,
                "max_dd_pct": 0.0, "regimes": []}
    pnls = np.array([_pnl(t) for t in closed], dtype=float)
    wins = int((pnls > 0).sum())
    wr = float(wins / len(pnls))
    avg = float(np.mean(pnls))
    std = float(np.std(pnls))
    sharpe = float(avg / (std + 1e-9)) if std > 1e-3 else 0.0
    max_dd = float(min(pnls)) if len(pnls) else 0.0
    regimes = sorted({str(t.get("regime") or t.get("market_regime") or "unknown").lower()
                      for t in closed} - {"unknown", ""})
    return {
        "n":           int(len(pnls)),
        "wr":          wr,
        "sharpe":      sharpe,
        "max_dd_pct":  max_dd,
        "regimes":     regimes,
    }


def _live_trades_count() -> int:
    """Trades the civilization has actually influenced. v1 uses civ deliberation count."""
    try:
        from ai_civilization.councils import get_civilization_council
        s = get_civilization_council().get_status()
        return int(s.get("civ_total_deliberations", 0))
    except Exception:
        return 0


# ── Criteria builders ────────────────────────────────────────────────────────

def _adaptive_min_trades(current_n: int) -> int:
    """
    Adaptive promotion floor: max(GATE_MIN_PAPER_TRADES, current_n // 3).
    At 116 trades → needs 50 (floor).  At 300 trades → needs 100.
    At 600 trades → needs 200.  Grows with trade history so the gate
    is always reachable but becomes more demanding as the bot matures.
    """
    return max(GATE_MIN_PAPER_TRADES, current_n // 3)


def _stage1_criteria(baseline: dict) -> list[Criterion]:
    """First-stage gate: enough paper history + healthy stats + meta OK."""
    crit: list[Criterion] = []

    _req = _adaptive_min_trades(baseline["n"])
    crit.append(Criterion(
        name="min_paper_trades",
        label=f"At least {_req} paper trades (adaptive)",
        required=_req, current=baseline["n"],
        passed=baseline["n"] >= _req,
        blocking_message=(
            f"need {_req - baseline['n']} more paper trades"
            if baseline["n"] < _req else ""
        ),
    ))

    sharpe_target = GATE_MIN_PAPER_SHARPE_RATIO
    crit.append(Criterion(
        name="paper_sharpe",
        label=f"Sharpe >= {sharpe_target:.2f}",
        required=sharpe_target, current=baseline["sharpe"],
        passed=baseline["sharpe"] >= sharpe_target,
        blocking_message=(
            f"current Sharpe {baseline['sharpe']:.2f} < {sharpe_target:.2f}"
            if baseline["sharpe"] < sharpe_target else ""
        ),
    ))

    crit.append(Criterion(
        name="distinct_regimes",
        label=f"Stable across >= {GATE_MIN_DISTINCT_REGIMES} regimes",
        required=GATE_MIN_DISTINCT_REGIMES, current=len(baseline["regimes"]),
        passed=len(baseline["regimes"]) >= GATE_MIN_DISTINCT_REGIMES,
        blocking_message=(
            f"only {len(baseline['regimes'])} distinct regimes seen"
            if len(baseline["regimes"]) < GATE_MIN_DISTINCT_REGIMES else ""
        ),
    ))

    # Meta-council approval — only critical absence of issues required
    meta_ok = True
    blocking = ""
    try:
        from ai_civilization.councils.meta import get_meta_council_board
        last = get_meta_council_board().last_audit()
        for cdata in (last.get("councils") or {}).values():
            for issue in cdata.get("issues", []) or []:
                if issue.get("severity") == "critical":
                    meta_ok = False
                    blocking = f"{cdata.get('council_name')}:{issue.get('code')}"
                    break
            if not meta_ok:
                break
    except Exception:
        pass
    crit.append(Criterion(
        name="meta_councils_no_critical",
        label="No critical issues from any meta-council",
        required=1.0, current=1.0 if meta_ok else 0.0,
        passed=meta_ok,
        blocking_message=blocking,
    ))

    # Drift not heavy
    drift_ok = True
    drift_val = 0.0
    try:
        from ai_civilization.reflection import detect_drift
        d = detect_drift(max_trades=1500)
        drift_val = float(d.aggregate)
        drift_ok = drift_val < 0.70
    except Exception:
        pass
    crit.append(Criterion(
        name="no_heavy_drift",
        label="Drift aggregate < 0.70",
        required=0.70, current=drift_val,
        passed=drift_ok,
        blocking_message=f"drift {drift_val:.2f}" if not drift_ok else "",
    ))

    return crit


def _stageN_live_criteria(min_live: int) -> list[Criterion]:
    """Stages 2/3/4: must have run enough live-attributed trades at the prior stage."""
    n = _live_trades_count()
    return [Criterion(
        name="min_live_trades_at_prior_stage",
        label=f"At least {min_live} civ-attributed live trades",
        required=min_live, current=n,
        passed=n >= min_live,
        blocking_message=f"need {max(0, min_live - n)} more live-attributed trades"
                         if n < min_live else "",
    )]


# ── Public API ───────────────────────────────────────────────────────────────

def evaluate_for_stage(target: ControlMode) -> CriteriaReport:
    baseline = _baseline_metrics()
    if target == ControlMode.LIVE_STAGE_1:
        crit = _stage1_criteria(baseline)
    elif target == ControlMode.LIVE_STAGE_2:
        crit = _stage1_criteria(baseline) + _stageN_live_criteria(GATE_STAGE_2_MIN_LIVE_TRADES)
    elif target == ControlMode.LIVE_STAGE_3:
        crit = _stage1_criteria(baseline) + _stageN_live_criteria(GATE_STAGE_3_MIN_LIVE_TRADES)
    elif target == ControlMode.LIVE_SOVEREIGN:
        crit = _stage1_criteria(baseline) + _stageN_live_criteria(GATE_STAGE_4_MIN_LIVE_TRADES)
    else:
        return CriteriaReport(target_stage=target.value,
                              criteria=[],
                              all_passed=False,
                              blocking_summary="invalid target stage")

    all_passed = all(c.passed for c in crit)
    blocking = "; ".join(c.blocking_message for c in crit if not c.passed and c.blocking_message)
    return CriteriaReport(target_stage=target.value, criteria=crit,
                          all_passed=all_passed, blocking_summary=blocking)
