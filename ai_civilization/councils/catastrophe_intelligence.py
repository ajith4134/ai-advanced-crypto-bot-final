"""
Catastrophe Intelligence — upgraded Devil's Advocate.

Hunts seven risk dimensions before any trade:
  1. Hidden correlation risk (this signal correlated with already-open positions)
  2. Overfitting risk (recent strategy WR diverges from long-term)
  3. Black swan risk (extreme regime indicators)
  4. Manipulation risk (microstructure anomalies, when wired)
  5. Liquidation cascade risk (when wired to liquidation_cascade analysis)
  6. Contagion risk (cross-asset correlation pressure)
  7. Drift / unknown unknowns (concept drift signals)

All deterministic local math. Outputs an aggregated risk score plus a list of
detected threats with their individual scores so the dashboard can show why.
"""
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from core.logger import get_logger
from ai_civilization.data_bus.bot_reader import get_bot_reader

log = get_logger("civ.catastrophe")


@dataclass
class Threat:
    name:       str
    score:      float       # 0-1 severity
    evidence:   str         # short factual line


@dataclass
class CatastropheReport:
    aggregate_risk:           float = 0.0   # 0-1, weighted aggregate
    correlation_risk:         float = 0.0
    overfit_risk:             float = 0.0
    black_swan_risk:          float = 0.0
    manipulation_risk:        float = 0.0
    liquidation_cascade_risk: float = 0.0
    contagion_risk:           float = 0.0
    drift_risk:               float = 0.0
    threats:                  list  = field(default_factory=list)
    threat_text:              str   = ""


class CatastropheIntelligence:

    # Component weights for aggregation (sum ~ 1.0)
    _W = {
        "correlation":         0.20,
        "overfit":             0.15,
        "black_swan":          0.15,
        "manipulation":        0.10,
        "liquidation_cascade": 0.15,
        "contagion":           0.10,
        "drift":               0.15,
    }

    def assess(
        self,
        signal_confidence: float,
        dna_score:         float,
        strategy:          str,
        regime:            str,
        mae_ratio:         float,
        capital_heat:      float,
        n_open_trades:     int,
    ) -> CatastropheReport:
        threats: list[Threat] = []

        correlation        = self._correlation_risk(strategy)
        overfit            = self._overfit_risk(strategy)
        black_swan         = self._black_swan_risk(regime, mae_ratio, capital_heat)
        manipulation       = self._manipulation_risk()
        liq_cascade        = self._liquidation_cascade_risk()
        contagion          = self._contagion_risk(capital_heat, n_open_trades)
        drift              = self._drift_risk()

        if correlation > 0.30:
            threats.append(Threat("CORRELATION_RISK", correlation,
                f"open positions correlate with this strategy ({correlation:.2f})"))
        if overfit > 0.30:
            threats.append(Threat("OVERFIT_RISK", overfit,
                f"recent vs long-term WR diverged ({overfit:.2f})"))
        if black_swan > 0.30:
            threats.append(Threat("BLACK_SWAN_RISK", black_swan,
                f"regime={regime} MAE={mae_ratio:.2f}% heat={capital_heat:.2f}"))
        if manipulation > 0.30:
            threats.append(Threat("MANIPULATION_RISK", manipulation,
                f"microstructure anomaly score={manipulation:.2f}"))
        if liq_cascade > 0.30:
            threats.append(Threat("LIQUIDATION_CASCADE_RISK", liq_cascade,
                f"cascade pressure={liq_cascade:.2f}"))
        if contagion > 0.30:
            threats.append(Threat("CONTAGION_RISK", contagion,
                f"portfolio heat + crowding => {contagion:.2f}"))
        if drift > 0.30:
            threats.append(Threat("DRIFT_RISK", drift,
                f"concept drift signal={drift:.2f}"))

        aggregate = float(np.clip(
            self._W["correlation"]         * correlation
          + self._W["overfit"]             * overfit
          + self._W["black_swan"]          * black_swan
          + self._W["manipulation"]        * manipulation
          + self._W["liquidation_cascade"] * liq_cascade
          + self._W["contagion"]           * contagion
          + self._W["drift"]               * drift,
            0.0, 1.0,
        ))

        return CatastropheReport(
            aggregate_risk           = aggregate,
            correlation_risk         = correlation,
            overfit_risk             = overfit,
            black_swan_risk          = black_swan,
            manipulation_risk        = manipulation,
            liquidation_cascade_risk = liq_cascade,
            contagion_risk           = contagion,
            drift_risk               = drift,
            threats                  = threats,
            threat_text              = self._render(threats, aggregate, strategy, regime),
        )

    # ── Risk dimension scorers ───────────────────────────────────────────────

    def _correlation_risk(self, strategy: str) -> float:
        """Open positions sharing the same strategy or regime concentrate risk."""
        try:
            opens = get_bot_reader().get_open_trades()
            if not opens:
                return 0.0
            same_strat = sum(1 for t in opens if str(t.get("strategy", "")) == strategy)
            ratio = same_strat / max(len(opens), 1)
            crowding_factor = min(len(opens) / 8.0, 1.0)
            return float(np.clip(0.6 * ratio + 0.4 * crowding_factor * ratio, 0.0, 1.0))
        except Exception:
            return 0.0

    def _overfit_risk(self, strategy: str) -> float:
        """Recent N-trade WR diverges from long-term WR for this strategy."""
        try:
            closed = get_bot_reader().get_closed_trades(limit=300)
            same = [t for t in closed if str(t.get("strategy", "")) == strategy]
            if len(same) < 30:
                return 0.0
            recent = same[-15:]
            long_term = same[:-15] if len(same) > 30 else same
            def wr(seq):
                wins = sum(1 for t in seq if (t.get("pnl_pct") or t.get("pnl") or 0) > 0)
                return wins / max(len(seq), 1)
            r_wr = wr(recent)
            l_wr = wr(long_term)
            divergence = abs(r_wr - l_wr)
            # Recent overperforming long-term is the dangerous direction
            penalty = (r_wr - l_wr) if r_wr > l_wr else 0.0
            return float(np.clip(0.6 * divergence + 0.4 * penalty, 0.0, 1.0))
        except Exception:
            return 0.0

    def _black_swan_risk(self, regime: str, mae_ratio: float, heat: float) -> float:
        """High vol regime + high historical MAE + high portfolio heat = elevated tail risk."""
        regime_factor = {
            "high_volatility": 0.55,
            "bear":            0.30,
            "ranging":         0.15,
            "bull":            0.10,
            "unknown":         0.25,
        }.get(regime, 0.20)
        mae_factor  = float(np.clip(mae_ratio / 4.0, 0.0, 0.4))
        heat_factor = float(np.clip(heat * 0.5, 0.0, 0.4))
        return float(np.clip(regime_factor + mae_factor + heat_factor, 0.0, 1.0))

    def _manipulation_risk(self) -> float:
        """Pull from microstructure features when wired; else neutral-low."""
        try:
            snap = get_bot_reader().get_intelligence_snapshot()
            anomaly = snap.get("lnn_anomaly_score") or snap.get("anomaly_score")
            if anomaly is not None:
                return float(np.clip(float(anomaly), 0.0, 1.0))
        except Exception:
            pass
        return 0.10

    def _liquidation_cascade_risk(self) -> float:
        """From liquidation_cascade analysis when wired."""
        try:
            snap = get_bot_reader().get_intelligence_snapshot()
            cascade = snap.get("liquidation_cascade") or snap.get("cascade_pressure")
            if cascade is not None:
                return float(np.clip(float(cascade), 0.0, 1.0))
        except Exception:
            pass
        return 0.10

    def _contagion_risk(self, capital_heat: float, n_open: int) -> float:
        """Crude contagion proxy = portfolio heat * position crowding."""
        crowd = min(n_open / 8.0, 1.0)
        return float(np.clip(capital_heat * crowd, 0.0, 1.0))

    def _drift_risk(self) -> float:
        """From concept drift detector when wired."""
        try:
            snap = get_bot_reader().get_intelligence_snapshot()
            drift = snap.get("concept_drift_score") or snap.get("drift_score")
            if drift is not None:
                return float(np.clip(float(drift), 0.0, 1.0))
        except Exception:
            pass
        return 0.05

    # ── NLG ──────────────────────────────────────────────────────────────────

    def _render(
        self, threats: list[Threat], aggregate: float, strategy: str, regime: str
    ) -> str:
        if not threats:
            return (
                f"[Catastrophe Intel] {strategy}@{regime}: "
                f"no major threats (aggregate_risk={aggregate:.2f})"
            )
        lines = [
            f"[Catastrophe Intel] {strategy}@{regime} aggregate_risk={aggregate:.2f}",
            "  threats:",
        ]
        for t in sorted(threats, key=lambda x: -x.score):
            lines.append(f"    - {t.name} ({t.score:.2f}): {t.evidence}")
        return "\n".join(lines)
