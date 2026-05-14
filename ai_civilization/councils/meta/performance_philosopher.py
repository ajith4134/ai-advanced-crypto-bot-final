"""
Performance Philosopher — asks:
  - Are we learning correctly?
  - Are we overfitting (civilization-wide)?
  - Are we becoming fragile?

Reads:
  - genome ranking dimensions (trust, robustness, overfit risk, anti-fragility)
  - drift detection report
  - reflection short-term + episodic memory recent loss patterns
"""
from typing import Any

import numpy as np

from core.logger import get_logger
from ai_civilization.evolution.registry import get_genome_registry
from ai_civilization.reflection         import detect_drift
from ai_civilization.councils.meta.base import (
    MetaIssue, MetaVerdict,
    SEVERITY_INFO, SEVERITY_WARNING, SEVERITY_CRITICAL,
)

log = get_logger("civ.meta.performance_philosopher")


_OVERFIT_AVG_WARN     = 0.45
_OVERFIT_AVG_CRITICAL = 0.65
_ROBUST_AVG_WARN      = 0.40
_ROBUST_AVG_CRITICAL  = 0.25
_DRIFT_AGGREGATE_WARN = 0.40
_DRIFT_AGGREGATE_CRITICAL = 0.70


class PerformancePhilosopher:

    name = "PerformancePhilosopher"

    def audit(self) -> MetaVerdict:
        v = MetaVerdict.now(self.name)

        active = get_genome_registry().all_active()
        if not active:
            v.add(MetaIssue(SEVERITY_INFO, "NO_ACTIVE_GENOMES",
                            "no active genomes to evaluate", {}))
            return v.finalize()

        overfit_vals = [g.overfitting_risk_score for g in active]
        robust_vals  = [g.robustness_score      for g in active]
        anti_vals    = [g.anti_fragility_score  for g in active]
        avg_overfit  = float(np.mean(overfit_vals))
        avg_robust   = float(np.mean(robust_vals))
        avg_anti     = float(np.mean(anti_vals))

        # ── Overfit civilization-wide ────────────────────────────────────────
        if avg_overfit >= _OVERFIT_AVG_CRITICAL:
            v.add(MetaIssue(
                SEVERITY_CRITICAL, "CIV_OVERFITTING_CRITICAL",
                f"average overfitting_risk_score={avg_overfit:.2f} across {len(active)} genomes "
                "indicates civilization-wide overfit",
                evidence={"avg_overfit": avg_overfit, "n_active": len(active)},
                affected=[g.genome_id for g in active if g.overfitting_risk_score >= 0.6],
            ))
            v.recommended_actions.append({
                "op": "halt_promotions",
                "reason": "civilization overfit",
            })
        elif avg_overfit >= _OVERFIT_AVG_WARN:
            v.add(MetaIssue(
                SEVERITY_WARNING, "CIV_OVERFITTING_WARN",
                f"average overfitting_risk_score={avg_overfit:.2f} elevated",
                evidence={"avg_overfit": avg_overfit},
            ))

        # ── Fragility (low robustness) ───────────────────────────────────────
        if avg_robust <= _ROBUST_AVG_CRITICAL:
            v.add(MetaIssue(
                SEVERITY_CRITICAL, "CIV_FRAGILE_CRITICAL",
                f"average robustness={avg_robust:.2f} -- civilization is fragile",
                evidence={"avg_robustness": avg_robust},
            ))
        elif avg_robust <= _ROBUST_AVG_WARN:
            v.add(MetaIssue(
                SEVERITY_WARNING, "CIV_FRAGILE_WARN",
                f"average robustness={avg_robust:.2f} below comfort threshold",
                evidence={"avg_robustness": avg_robust},
            ))

        # ── Anti-fragility tilt ──────────────────────────────────────────────
        if avg_anti >= 0.65:
            v.add(MetaIssue(
                SEVERITY_INFO, "CIV_ANTIFRAGILE",
                f"average anti_fragility={avg_anti:.2f} -- civilization gains under stress",
                evidence={"avg_anti": avg_anti},
            ))

        # ── Drift signals ────────────────────────────────────────────────────
        try:
            drift = detect_drift(max_trades=1500)
            if drift.aggregate >= _DRIFT_AGGREGATE_CRITICAL:
                v.add(MetaIssue(
                    SEVERITY_CRITICAL, "CIV_HEAVY_DRIFT",
                    f"aggregate drift={drift.aggregate:.2f} across "
                    f"{len(drift.signals)} strategies",
                    evidence={"aggregate": drift.aggregate,
                              "n_signals": len(drift.signals)},
                    affected=[s.strategy for s in drift.signals],
                ))
            elif drift.aggregate >= _DRIFT_AGGREGATE_WARN:
                v.add(MetaIssue(
                    SEVERITY_WARNING, "CIV_DRIFT_WARN",
                    f"aggregate drift={drift.aggregate:.2f} elevated",
                    evidence={"aggregate": drift.aggregate},
                    affected=[s.strategy for s in drift.signals],
                ))
        except Exception as e:
            log.debug(f"drift detection unavailable: {e}")

        return v.finalize()
