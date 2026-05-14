"""
Sandbox simulation worlds — score genomes against historical trade outcomes.

For v1 we use *ex-post* simulation: given a population of historical closed
trades, evaluate which would pass a genome's gates (regime_prefs, timing,
filters) and score the resulting subset. This isn't a re-execution of
strategy logic — it scores the genome's GATING + PARAMETER choices against
real outcomes that already happened in your bot.

Step 12 will optionally add live shadow trading via the ShadowTrader.
"""
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

import numpy as np

from core.logger import get_logger
from ai_civilization.data_bus.bot_reader import get_bot_reader
from ai_civilization.evolution.genome    import Genome
from ai_civilization.evolution.registry  import get_genome_registry

log = get_logger("civ.evolution.sandbox")


@dataclass
class SimResult:
    genome_id:        str
    n_input_trades:   int   = 0
    n_passed_gates:   int   = 0
    win_rate:         float = 0.0
    avg_pnl_pct:      float = 0.0
    median_pnl_pct:   float = 0.0
    sharpe_proxy:     float = 0.0
    max_drawdown:     float = 0.0
    regime_breakdown: dict  = field(default_factory=dict)
    notes:            str   = ""


def _hour_of(t: dict) -> int:
    ts = t.get("opened_at") or t.get("entry_time") or t.get("closed_at")
    if isinstance(ts, datetime):
        return ts.hour
    try:
        return datetime.fromisoformat(str(ts).replace("Z", "+00:00")).hour
    except Exception:
        return 0


def _pnl(t: dict) -> float:
    for k in ("pnl_pct", "pnl_percent", "pnl_pct_realized"):
        v = t.get(k)
        if v is not None:
            try:
                return float(v)
            except Exception:
                pass
    return 0.0


def _regime(t: dict) -> str:
    return str(t.get("regime") or t.get("market_regime") or "unknown").lower()


def _strategy(t: dict) -> str:
    return str(t.get("strategy") or t.get("strategy_name") or "unknown")


class SandboxWorld:
    """One sandbox per genome. Reusable; call .simulate() repeatedly."""

    def __init__(self, genome: Genome):
        self.genome = genome

    def simulate(
        self,
        trade_population: Optional[list[dict]] = None,
        scope_to_strategy: bool = True,
        min_regime_compat: float = 0.40,
    ) -> SimResult:
        if trade_population is None:
            trade_population = get_bot_reader().get_closed_trades(limit=2000)
        if not trade_population:
            return SimResult(genome_id=self.genome.genome_id,
                             notes="no historical trades available")

        # Optionally restrict to trades produced by THIS genome's strategy
        # (so a momentum mutation is evaluated against momentum history)
        if scope_to_strategy and self.genome.strategy_name:
            base_pool = [t for t in trade_population
                         if _strategy(t) == self.genome.strategy_name]
            # If the new (mutated) name doesn't match any history, fall back
            # to the parent strategy's history via tag heuristic.
            if not base_pool:
                base_pool = trade_population
        else:
            base_pool = trade_population

        # Apply gates
        passed = [t for t in base_pool if self._passes_gates(t, min_regime_compat)]
        if not passed:
            return SimResult(genome_id=self.genome.genome_id,
                             n_input_trades=len(base_pool),
                             notes="no trades passed gates")

        pnls    = np.array([_pnl(t) for t in passed], dtype=float)
        wins    = (pnls > 0).sum()
        wr      = float(wins / len(pnls))
        avg     = float(np.mean(pnls))
        median  = float(np.median(pnls))
        std     = float(np.std(pnls))
        sharpe  = float(np.clip(avg / (std + 1e-9), -5.0, 5.0)) if std > 1e-3 else 0.0
        max_dd  = float(np.min(pnls))

        # Regime breakdown — WR per regime in the passed subset
        regime_breakdown: dict[str, dict] = {}
        for t in passed:
            r = _regime(t)
            d = regime_breakdown.setdefault(r, {"n": 0, "wins": 0, "pnl": 0.0})
            d["n"] += 1
            d["pnl"] += _pnl(t)
            if _pnl(t) > 0:
                d["wins"] += 1
        for r, d in regime_breakdown.items():
            d["win_rate"] = round(d["wins"] / max(d["n"], 1), 3)
            d["avg_pnl"]  = round(d["pnl"]  / max(d["n"], 1), 3)

        return SimResult(
            genome_id        = self.genome.genome_id,
            n_input_trades   = len(base_pool),
            n_passed_gates   = len(passed),
            win_rate         = round(wr, 3),
            avg_pnl_pct      = round(avg, 3),
            median_pnl_pct   = round(median, 3),
            sharpe_proxy     = round(sharpe, 3),
            max_drawdown     = round(max_dd, 3),
            regime_breakdown = regime_breakdown,
        )

    # ── Gates ────────────────────────────────────────────────────────────────

    def _passes_gates(self, t: dict, min_regime_compat: float) -> bool:
        # Regime prefs gate
        if self.genome.genes.regime_prefs:
            r = _regime(t)
            compat = float(self.genome.genes.regime_prefs.get(r, 0.5))
            if compat < min_regime_compat:
                return False
        # Timing gate
        preferred = self.genome.genes.timing.get("preferred_hour_buckets") or []
        if preferred:
            bucket = (_hour_of(t) // 6) * 6
            if bucket not in preferred:
                return False
        return True


def simulate_genome(genome_id: str, **kwargs) -> Optional[SimResult]:
    g = get_genome_registry().get(genome_id)
    if g is None:
        return None
    return SandboxWorld(g).simulate(**kwargs)
