"""
Reality Validator — asks:
  - Are our assumptions still valid?
  - Did the market fundamentally change?
  - Is historical data now misleading?

Reads:
  - drift detection (recent vs long-term)
  - regime distribution (current vs historical)
  - semantic memory churn (new rules per session)
  - episodic events (recent extreme outcomes)
"""
from collections import Counter
from typing import Any

import numpy as np

from core.logger import get_logger
from ai_civilization.data_bus.bot_reader import get_bot_reader
from ai_civilization.memory.semantic     import get_semantic
from ai_civilization.memory.episodic     import get_episodic
from ai_civilization.reflection          import detect_drift
from ai_civilization.councils.meta.base  import (
    MetaIssue, MetaVerdict,
    SEVERITY_INFO, SEVERITY_WARNING, SEVERITY_CRITICAL,
)

log = get_logger("civ.meta.reality_validator")


_DRIFT_AGGREGATE_WARN     = 0.50
_DRIFT_AGGREGATE_CRITICAL = 0.75
_REGIME_DISTRIBUTION_SHIFT_WARN = 0.30   # JSD-like proxy threshold
_RECENT_LOSS_EVENT_THRESHOLD    = 5      # in last 200 trades
_SEMANTIC_CHURN_HIGH            = 30     # rules added in past audit window


class RealityValidator:

    name = "RealityValidator"

    def audit(self) -> MetaVerdict:
        v = MetaVerdict.now(self.name)

        # ── Drift aggregate (recent vs long-term WR shift) ──────────────────
        try:
            drift = detect_drift(max_trades=1500)
            if drift.aggregate >= _DRIFT_AGGREGATE_CRITICAL:
                v.add(MetaIssue(
                    SEVERITY_CRITICAL, "REALITY_HEAVY_DRIFT",
                    f"aggregate drift={drift.aggregate:.2f} -- historical data "
                    "may no longer reflect current behavior",
                    evidence={"aggregate": drift.aggregate,
                              "n_signals":  len(drift.signals)},
                    affected=[s.strategy for s in drift.signals],
                ))
                v.recommended_actions.append({
                    "op": "rerun_calibration",
                    "reason": "drift heavy",
                })
            elif drift.aggregate >= _DRIFT_AGGREGATE_WARN:
                v.add(MetaIssue(
                    SEVERITY_WARNING, "REALITY_DRIFT_WARN",
                    f"aggregate drift={drift.aggregate:.2f}",
                    evidence={"aggregate": drift.aggregate},
                    affected=[s.strategy for s in drift.signals],
                ))
        except Exception as e:
            log.debug(f"drift unavailable: {e}")

        # ── Regime distribution shift (recent 100 vs prior history) ────────
        try:
            closed = get_bot_reader().get_closed_trades(limit=1000)
            if len(closed) >= 200:
                recent = closed[-100:]
                prior  = closed[:-100]
                shift  = self._regime_distribution_shift(recent, prior)
                if shift >= _REGIME_DISTRIBUTION_SHIFT_WARN:
                    v.add(MetaIssue(
                        SEVERITY_WARNING, "REGIME_DISTRIBUTION_SHIFT",
                        f"recent regime mix differs from history (shift={shift:.2f})",
                        evidence={"shift_score": shift,
                                  "recent_n": len(recent), "prior_n": len(prior)},
                    ))
        except Exception as e:
            log.debug(f"regime distribution check failed: {e}")

        # ── Recent extreme loss events ──────────────────────────────────────
        try:
            ep = get_episodic()
            recent_losses = [
                e for e in ep.find_similar(limit=50)
                if e.get("event_kind") == "trade_loss" and float(e.get("importance", 0)) >= 2.5
            ]
            if len(recent_losses) >= _RECENT_LOSS_EVENT_THRESHOLD:
                v.add(MetaIssue(
                    SEVERITY_WARNING, "TAIL_LOSS_CLUSTER",
                    f"{len(recent_losses)} extreme-loss events in episodic "
                    "memory -- tail risk repeating",
                    evidence={"n_events": len(recent_losses)},
                ))
        except Exception as e:
            log.debug(f"episodic check failed: {e}")

        # ── Semantic churn ──────────────────────────────────────────────────
        try:
            n_rules = get_semantic().count()
            if n_rules >= _SEMANTIC_CHURN_HIGH:
                v.add(MetaIssue(
                    SEVERITY_INFO, "SEMANTIC_RULE_VOLUME",
                    f"{n_rules} semantic rules accumulated -- knowledge expanding",
                    evidence={"n_rules": n_rules},
                ))
        except Exception as e:
            log.debug(f"semantic count failed: {e}")

        return v.finalize()

    # ── Helpers ─────────────────────────────────────────────────────────────

    @staticmethod
    def _regime_distribution_shift(recent: list[dict], prior: list[dict]) -> float:
        """
        Crude L1 distance between regime distributions, in [0, 1] (a 100% shift
        => 1.0). Doesn't need scipy; uses Counter.
        """
        def dist(trades):
            c = Counter(str(t.get("regime") or t.get("market_regime") or "unknown").lower()
                        for t in trades)
            tot = sum(c.values()) or 1
            return {k: v / tot for k, v in c.items()}
        a = dist(recent)
        b = dist(prior)
        keys = set(a) | set(b)
        return float(0.5 * sum(abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in keys))
