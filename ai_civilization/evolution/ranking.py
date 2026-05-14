"""
Ranking — calibrate the 5 ranking dimensions on every active genome.

  trust_score                 — recent realized win rate (clipped)
  robustness_score            — stability across regimes (low variance of
                                 regime_compatibility => high robustness)
  anti_fragility_score        — performance during high-vol regime vs other
                                 regimes (gains when stressed => high anti-frag)
  overfitting_risk_score      — recent vs long-term WR divergence per strategy
  confidence_calibration_score- abs(declared confidence - realized WR)
                                 (best-effort; needs entry confidence column)

All scores in [0, 1]. Run on demand or after every session_review.
"""
from typing import Optional

import numpy as np

from core.logger import get_logger
from ai_civilization.data_bus.bot_reader import get_bot_reader
from ai_civilization.evolution.registry  import get_genome_registry
from ai_civilization.evolution.genome    import Genome

log = get_logger("civ.evolution.ranking")


def _strategy(t: dict) -> str:
    return str(t.get("strategy") or t.get("strategy_name") or "unknown")


def _pnl(t: dict) -> float:
    for k in ("pnl_pct", "pnl_percent", "pnl_pct_realized"):
        v = t.get(k)
        if v is not None:
            try:
                return float(v)
            except Exception:
                pass
    return 0.0


def _conf(t: dict) -> Optional[float]:
    for k in ("confidence", "signal_confidence", "entry_confidence"):
        v = t.get(k)
        if v is not None:
            try:
                return float(v)
            except Exception:
                pass
    return None


def _trust(genome: Genome, history: list[dict]) -> float:
    same = [t for t in history if _strategy(t) == genome.strategy_name]
    if not same:
        return float(np.clip(genome.win_rate, 0.0, 1.0))
    recent = same[-50:]
    wr = sum(1 for t in recent if _pnl(t) > 0) / max(len(recent), 1)
    return float(np.clip(wr, 0.0, 1.0))


def _robustness(genome: Genome) -> float:
    vals = list(genome.regime_compatibility.values())
    if len(vals) < 2:
        return 0.5
    sd = float(np.std(vals))
    return float(np.clip(1.0 - sd * 1.5, 0.0, 1.0))


def _anti_fragility(genome: Genome, history: list[dict]) -> float:
    same = [t for t in history if _strategy(t) == genome.strategy_name]
    if len(same) < 30:
        return 0.5
    high_vol = [t for t in same
                if str(t.get("regime", "")).lower() == "high_volatility"]
    other    = [t for t in same
                if str(t.get("regime", "")).lower() != "high_volatility"]
    if len(high_vol) < 10 or len(other) < 10:
        return 0.5
    wr_high = sum(1 for t in high_vol if _pnl(t) > 0) / len(high_vol)
    wr_norm = sum(1 for t in other     if _pnl(t) > 0) / len(other)
    diff = wr_high - wr_norm
    # >0 => anti-fragile; <0 => fragile
    return float(np.clip(0.5 + diff, 0.0, 1.0))


def _overfit(genome: Genome, history: list[dict]) -> float:
    same = [t for t in history if _strategy(t) == genome.strategy_name]
    if len(same) < 60:
        return 0.5
    recent = same[-25:]
    long_  = same[:-25]
    r_wr   = sum(1 for t in recent if _pnl(t) > 0) / max(len(recent), 1)
    l_wr   = sum(1 for t in long_  if _pnl(t) > 0) / max(len(long_), 1)
    # Divergence ABOVE long-term is the dangerous direction
    divergence = max(0.0, r_wr - l_wr)
    return float(np.clip(divergence * 2.0, 0.0, 1.0))


def _calibration(genome: Genome, history: list[dict]) -> float:
    same = [t for t in history if _strategy(t) == genome.strategy_name]
    confs_outcomes = [(_conf(t), _pnl(t) > 0) for t in same if _conf(t) is not None]
    if len(confs_outcomes) < 30:
        return 0.5
    declared = float(np.mean([c for c, _ in confs_outcomes])) / 100.0
    realized = float(np.mean([1.0 if w else 0.0 for _, w in confs_outcomes]))
    gap = abs(declared - realized)
    # Smaller gap = better calibration
    return float(np.clip(1.0 - gap * 2.0, 0.0, 1.0))


def calibrate_all(active_only: bool = True) -> dict:
    """Re-score all genomes; returns a summary dict."""
    reg = get_genome_registry()
    history = get_bot_reader().get_closed_trades(limit=2000)

    genomes = reg.all_active() if active_only else reg.all()
    n = 0
    for g in genomes:
        trust   = _trust(g, history)
        robust  = _robustness(g)
        anti    = _anti_fragility(g, history)
        overfit = _overfit(g, history)
        calib   = _calibration(g, history)
        reg.apply_ranking(
            g.genome_id,
            trust_score                  = trust,
            robustness_score             = robust,
            anti_fragility_score         = anti,
            overfitting_risk_score       = overfit,
            confidence_calibration_score = calib,
        )
        n += 1

    return {"calibrated": n, "history_size": len(history)}


def rank_top(metric: str = "trust_score", limit: int = 10) -> list[dict]:
    """Convenience listing — top N active genomes by a given metric."""
    reg = get_genome_registry()
    rows: list[dict] = []
    for g in reg.all_active():
        rows.append({
            "genome_id":     g.genome_id,
            "strategy_name": g.strategy_name,
            "species":       g.species,
            "trust_score":   g.trust_score,
            "robustness_score":     g.robustness_score,
            "anti_fragility_score": g.anti_fragility_score,
            "overfitting_risk_score":       g.overfitting_risk_score,
            "confidence_calibration_score": g.confidence_calibration_score,
            "n_trades": g.n_trades,
            "win_rate": g.win_rate,
        })
    rows.sort(key=lambda r: -float(r.get(metric, 0)))
    return rows[:limit]
