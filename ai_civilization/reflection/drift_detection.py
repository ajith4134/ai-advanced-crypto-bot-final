"""
Concept drift detection — flags when a strategy's behavior has shifted.

Compares recent-window WR / avg-pnl against long-term baselines per strategy.
Outputs a DriftReport listing affected strategies with severity scores. The
Reality Validator (Step 8) and Catastrophe Intelligence consume these.
"""
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from core.logger import get_logger
from ai_civilization.data_bus.bot_reader import get_bot_reader

log = get_logger("civ.reflection.drift")


@dataclass
class DriftSignal:
    strategy:        str
    severity:        float    # 0-1
    direction:       str      # "improving" | "degrading"
    recent_wr:       float
    long_wr:         float
    recent_pnl:      float
    long_pnl:        float
    n_recent:        int
    n_long:          int


@dataclass
class DriftReport:
    signals:         list = field(default_factory=list)   # list[DriftSignal]
    aggregate:       float = 0.0
    summary_text:    str   = ""


_RECENT_WINDOW = 25
_MIN_LONG      = 50
_DRIFT_THRESH  = 0.15      # 15-point WR shift = significant drift


def _pnl(t: dict) -> float:
    for k in ("pnl_pct", "pnl_percent", "pnl_pct_realized"):
        v = t.get(k)
        if v is not None:
            try:
                return float(v)
            except Exception:
                pass
    return 0.0


def _strat(t: dict) -> str:
    return str(t.get("strategy") or t.get("strategy_name") or "unknown")


def detect_drift(max_trades: int = 1500) -> DriftReport:
    closed = get_bot_reader().get_closed_trades(limit=max_trades)
    if len(closed) < (_MIN_LONG + _RECENT_WINDOW):
        return DriftReport(summary_text="insufficient history for drift detection")

    by_strat: dict[str, list[dict]] = {}
    for t in closed:
        by_strat.setdefault(_strat(t), []).append(t)

    signals: list[DriftSignal] = []
    for strat, trades in by_strat.items():
        if len(trades) < (_MIN_LONG + _RECENT_WINDOW):
            continue
        recent = trades[-_RECENT_WINDOW:]
        long_  = trades[:-_RECENT_WINDOW]
        r_wr   = sum(1 for t in recent if _pnl(t) > 0) / len(recent)
        l_wr   = sum(1 for t in long_  if _pnl(t) > 0) / len(long_)
        r_pnl  = float(np.mean([_pnl(t) for t in recent]))
        l_pnl  = float(np.mean([_pnl(t) for t in long_]))
        diff_wr = r_wr - l_wr
        if abs(diff_wr) < _DRIFT_THRESH:
            continue
        severity = min(1.0, abs(diff_wr) / 0.30 + abs(r_pnl - l_pnl) * 0.05)
        signals.append(DriftSignal(
            strategy   = strat,
            severity   = severity,
            direction  = "improving" if diff_wr > 0 else "degrading",
            recent_wr  = r_wr,
            long_wr    = l_wr,
            recent_pnl = r_pnl,
            long_pnl   = l_pnl,
            n_recent   = len(recent),
            n_long     = len(long_),
        ))

    aggregate = float(min(1.0, np.mean([s.severity for s in signals]))) if signals else 0.0

    return DriftReport(
        signals      = signals,
        aggregate    = aggregate,
        summary_text = _render(signals, aggregate),
    )


def _render(signals: list[DriftSignal], aggregate: float) -> str:
    if not signals:
        return "[Drift] no significant drift detected"
    head = f"[Drift] aggregate={aggregate:.2f}  affected_strategies={len(signals)}"
    rows = [
        f"  - {s.strategy} {s.direction.upper()} severity={s.severity:.2f} "
        f"recent_WR={s.recent_wr:.2f} vs long_WR={s.long_wr:.2f} "
        f"(n_recent={s.n_recent} n_long={s.n_long})"
        for s in sorted(signals, key=lambda x: -x.severity)
    ]
    return "\n".join([head] + rows)
