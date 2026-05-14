"""
Genetic Strategy Evolution
============================
Uses genetic algorithms to discover new trading rules automatically.
Strategies are "DNA" — rules that can be mutated and crossbred.

Each individual = a set of indicator conditions like:
  "IF rsi_14 < 35 AND adx > 25 AND ema_9 > ema_21 AND volume > 1.5× avg
   THEN LONG with strength 0.7"

Fitness = Sharpe ratio × win_rate on historical data.

Evolution loop (runs in background, weekly):
  1. Generate initial population of random rules
  2. Evaluate fitness of each rule on recent historical data
  3. Select top 20% (elitism)
  4. Crossover: combine two parent rules to create child rules
  5. Mutate: randomly change indicator thresholds by ±10%
  6. Repeat 50 generations
  7. Best rule → registered as new EvolutionaryStrategy in selector

After 50 generations the genetic algorithm typically finds rule combinations
that no human would think to test but have provable edge on real data.
"""
import time
import threading
import random
import json
import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from core.logger import get_logger

log = get_logger("genetic_evo")

_RESULTS_DIR = Path("storage/genetic_strategies")
_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Available indicators and their typical ranges
_INDICATOR_SPACE = {
    "rsi_14":      {"min": 10, "max": 90,  "long_lo": 20, "long_hi": 45,
                    "short_lo": 55, "short_hi": 85},
    "adx":         {"min": 10, "max": 70,  "long_lo": 20, "long_hi": 60,
                    "short_lo": 20, "short_hi": 60},
    "bb_pct":      {"min": 0,  "max": 1,   "long_lo": 0.0, "long_hi": 0.25,
                    "short_lo": 0.75, "short_hi": 1.0},
    "roc_10":      {"min": -15,"max": 15,  "long_lo": 0.5, "long_hi": 10.0,
                    "short_lo": -10.0, "short_hi": -0.5},
    "zscore_20":   {"min": -3, "max": 3,   "long_lo": -3.0, "long_hi": -1.0,
                    "short_lo": 1.0, "short_hi": 3.0},
    "rel_volume":  {"min": 0.3,"max": 5,   "long_lo": 1.2, "long_hi": 5.0,
                    "short_lo": 1.2, "short_hi": 5.0},
    "macd_hist":   {"min": -5, "max": 5,   "long_lo": 0.0, "long_hi": 5.0,
                    "short_lo": -5.0, "short_hi": 0.0},
    "vwap_dev":    {"min": -5, "max": 5,   "long_lo": -5.0, "long_hi": -0.3,
                    "short_lo": 0.3, "short_hi": 5.0},
}


@dataclass
class StrategyGene:
    """
    One condition in a strategy rule: indicator op threshold.
    E.g.: rsi_14 < 35.0
    """
    indicator: str
    operator:  str   # "<", ">", "between"
    value1:    float
    value2:    float = 0.0   # used for "between"

    def evaluate(self, row: pd.Series) -> bool:
        val = float(row.get(self.indicator, 0) or 0)
        if self.operator == "<":
            return val < self.value1
        if self.operator == ">":
            return val > self.value1
        if self.operator == "between":
            return self.value1 <= val <= self.value2
        return False

    def mutate(self, mutation_rate: float = 0.15) -> "StrategyGene":
        g = copy.copy(self)
        if random.random() < mutation_rate:
            g.value1 *= random.uniform(0.85, 1.15)
            g.value2 *= random.uniform(0.85, 1.15)
        if random.random() < 0.05:   # rarely flip operator
            g.operator = random.choice(["<", ">"])
        return g

    def to_dict(self) -> Dict:
        return {"indicator": self.indicator, "operator": self.operator,
                "value1": round(self.value1, 3), "value2": round(self.value2, 3)}


@dataclass
class StrategyIndividual:
    """
    One complete strategy = list of conditions + direction + strength.
    All conditions must be TRUE for the strategy to fire.
    """
    genes:      List[StrategyGene]
    direction:  int    # 1 or -1
    strength:   float  = 0.6
    fitness:    float  = 0.0     # legacy scalar (kept for backward compat)
    generation: int    = 0
    name:       str    = ""
    # NSGA-II multi-objective scores (filled by _evaluate_objectives)
    sharpe:        float = 0.0
    win_rate_obj:  float = 0.0
    max_drawdown:  float = 0.0
    pareto_rank:   int   = 999   # 1 = non-dominated (best)

    def __post_init__(self):
        if not self.name:
            self.name = f"evolved_{int(time.time() * 1000) % 1_000_000}"

    def evaluate(self, row: pd.Series) -> bool:
        return all(g.evaluate(row) for g in self.genes)

    def crossover(self, other: "StrategyIndividual") -> "StrategyIndividual":
        """Single-point crossover."""
        if len(self.genes) < 2 or len(other.genes) < 2:
            return copy.deepcopy(self)
        pt      = random.randint(1, min(len(self.genes), len(other.genes)) - 1)
        child_genes = self.genes[:pt] + other.genes[pt:]
        direction   = random.choice([self.direction, other.direction])
        return StrategyIndividual(
            genes=child_genes, direction=direction,
            generation=max(self.generation, other.generation) + 1,
        )

    def mutate(self, rate: float = 0.15) -> "StrategyIndividual":
        ind = copy.deepcopy(self)
        ind.genes = [g.mutate(rate) for g in ind.genes]
        # Sometimes add or remove a gene
        if random.random() < 0.1 and len(ind.genes) < 5:
            ind.genes.append(_random_gene(ind.direction))
        if random.random() < 0.1 and len(ind.genes) > 2:
            ind.genes.pop(random.randint(0, len(ind.genes) - 1))
        ind.name = f"evolved_{int(time.time() * 1000) % 1_000_000}"
        return ind

    def to_dict(self) -> Dict:
        return {
            "name":      self.name,
            "direction": self.direction,
            "strength":  self.strength,
            "genes":     [g.to_dict() for g in self.genes],
            "fitness":   round(self.fitness, 4),
            "generation":self.generation,
        }


def _random_gene(direction: int) -> StrategyGene:
    """Generate a random indicator condition biased toward the given direction."""
    ind  = random.choice(list(_INDICATOR_SPACE.keys()))
    spec = _INDICATOR_SPACE[ind]
    if direction == 1:
        lo, hi = spec["long_lo"], spec["long_hi"]
        op     = "<" if lo < hi * 0.5 else ">"
    else:
        lo, hi = spec["short_lo"], spec["short_hi"]
        op     = ">" if lo > hi * 0.5 else "<"
    val = random.uniform(lo, hi)
    return StrategyGene(ind, op, round(val, 3))


def _random_individual() -> StrategyIndividual:
    direction = random.choice([1, -1])
    n_genes   = random.randint(2, 4)
    genes     = [_random_gene(direction) for _ in range(n_genes)]
    return StrategyIndividual(genes=genes, direction=direction)


class GeneticEvolutionEngine:
    """Evolves new strategy rules using a genetic algorithm."""

    def __init__(self, pop_size: int = 50, n_generations: int = 30):
        self._pop_size     = pop_size
        self._n_gens       = n_generations
        self._population:  List[StrategyIndividual] = []
        self._hall_of_fame:List[StrategyIndividual] = []
        self._running      = False
        self._lock         = threading.Lock()

    def start(self, run_every_days: float = 7.0) -> None:
        self._running = True
        threading.Thread(
            target=self._evolution_loop,
            args=(run_every_days,),
            daemon=True, name="genetic-evo"
        ).start()
        log.info(f"Genetic evolution engine started "
                 f"(pop={self._pop_size}, gens={self._n_gens}, "
                 f"runs every {run_every_days}d)")

    def run_now(self, symbols: List[str] = None) -> List[StrategyIndividual]:
        """Run evolution immediately. Returns best strategies found."""
        symbols = symbols or ["BTCUSDT", "ETHUSDT"]
        log.info(f"Genetic evolution starting: {symbols}")

        # Fetch historical data
        historical = {}
        for sym in symbols:
            try:
                from data.market_data import get_ohlcv
                from analysis.indicators import compute_all
                df = get_ohlcv(sym, "15m", limit=600, futures=True)
                if df is not None:
                    historical[sym] = compute_all(df)
                    log.info(f"  {sym}: {len(historical[sym])} bars loaded")
            except Exception as e:
                log.debug(f"Data fetch {sym}: {e}")

        if not historical:
            log.warning("No historical data for genetic evolution")
            return []

        # Initialise population
        self._population = [_random_individual() for _ in range(self._pop_size)]

        for gen in range(self._n_gens):
            # Evaluate all 3 objectives (Sharpe, WinRate, MaxDrawdown)
            for ind in self._population:
                self._evaluate_objectives(ind, historical)

            # NSGA-II Pareto ranking — replaces single-score sort
            from ai_civilization.evolution.nsga2 import nsga2_rank
            _obj_map = {
                id(ind): {
                    "sharpe":        ind.sharpe,
                    "win_rate":      ind.win_rate_obj,
                    "max_drawdown":  ind.max_drawdown,
                }
                for ind in self._population
            }
            # Use id() as key since StrategyIndividual isn't hashable by name
            _id_to_ind = {id(ind): ind for ind in self._population}
            _ranked = nsga2_rank({str(k): v for k, v in _obj_map.items()})
            # Apply pareto_rank back onto individuals
            _rank_map = {r[0]: r[1] for r in _ranked}
            for ind in self._population:
                ind.pareto_rank = _rank_map.get(str(id(ind)), 999)
            # Sort by Pareto rank (ascending), then legacy fitness (descending)
            self._population.sort(key=lambda x: (x.pareto_rank, -x.fitness))
            best = self._population[0]

            if gen % 5 == 0:
                _r1_count = sum(1 for ind in self._population if ind.pareto_rank == 1)
                log.info(f"  Gen {gen}/{self._n_gens}: "
                         f"best Pareto rank={best.pareto_rank} fitness={best.fitness:.3f} "
                         f"({best.name}) rank-1 count={_r1_count}/{len(self._population)}")

            # Elite: top 20% survive (all Pareto rank-1, fill rest with rank-2)
            elite_n   = max(2, self._pop_size // 5)
            elite     = self._population[:elite_n]

            # New population: elite + crossover/mutation children
            children  = []
            while len(children) < self._pop_size - elite_n:
                p1 = random.choice(elite[:10])
                p2 = random.choice(self._population[:20])
                if random.random() < 0.7:
                    child = p1.crossover(p2)
                else:
                    child = copy.deepcopy(p1)
                child = child.mutate(rate=0.15)
                children.append(child)

            self._population = elite + children

        # Hall of fame: top 5 from Pareto rank 1 (non-dominated front)
        # Only promote Pareto rank 1 individuals — as per NSGA-II spec
        final_sorted = sorted(self._population,
                               key=lambda x: (x.pareto_rank, -x.fitness))
        new_hof = [ind for ind in final_sorted[:5]
                   if ind.pareto_rank == 1 and ind.fitness > 0.3]

        with self._lock:
            self._hall_of_fame.extend(new_hof)
            self._hall_of_fame = sorted(
                self._hall_of_fame,
                key=lambda x: (x.pareto_rank, -x.fitness))[:20]

        if new_hof:
            log.info(
                f"Evolution complete (NSGA-II): {len(new_hof)} Pareto-rank-1 strategies "
                f"| best Sharpe={new_hof[0].sharpe:.3f} "
                f"WR={new_hof[0].win_rate_obj:.2%} "
                f"MaxDD={new_hof[0].max_drawdown:.2%}"
            )
            self._save_results(new_hof)
            self._register_best(new_hof[0])
        else:
            log.info("Evolution complete: no strategies met fitness threshold")

        return new_hof

    def _evaluate_objectives(self, ind: StrategyIndividual,
                              historical: Dict[str, pd.DataFrame]) -> None:
        """
        Evaluate all 3 NSGA-II objectives and store on `ind` in-place.
        Also sets the legacy `ind.fitness` scalar for backward compatibility.

        Objectives:
          ind.sharpe        — Sharpe ratio (higher = better)
          ind.win_rate_obj  — win rate 0-1 (higher = better)
          ind.max_drawdown  — max drawdown fraction (lower is better; stored positive)
        """
        all_trades: List[float] = []
        equity_curve: List[float] = [1.0]   # for drawdown computation

        for sym, df in historical.items():
            if len(df) < 50:
                continue

            in_trade    = False
            entry_price = 0.0
            entry_bar   = 0
            running_cap = 1.0

            for i in range(20, len(df)):
                row = df.iloc[i]
                if not in_trade:
                    if ind.evaluate(row):
                        in_trade    = True
                        entry_price = float(row["close"])
                        entry_bar   = i
                else:
                    close = float(row["close"])
                    atr   = float(row.get("atr_14", close * 0.01) or close * 0.01)
                    sl    = entry_price - ind.direction * atr * 1.5
                    tp    = entry_price + ind.direction * atr * 3.0

                    exited = False
                    if ind.direction == 1 and (close <= sl or close >= tp):
                        exited = True
                    elif ind.direction == -1 and (close >= sl or close <= tp):
                        exited = True
                    if i - entry_bar > 20:
                        exited = True

                    if exited:
                        pnl = (close - entry_price) / entry_price * ind.direction
                        all_trades.append(pnl)
                        running_cap *= (1.0 + pnl)
                        equity_curve.append(running_cap)
                        in_trade = False

                if len(all_trades) >= 100:
                    break

        if len(all_trades) < 5:
            ind.sharpe = ind.win_rate_obj = ind.max_drawdown = 0.0
            ind.fitness = 0.0
            return

        trades     = np.array(all_trades)
        win_rate   = float(np.mean(trades > 0))
        avg_pnl    = float(np.mean(trades))
        std_pnl    = float(np.std(trades))
        sharpe     = avg_pnl / (std_pnl + 1e-8) * np.sqrt(len(trades))

        # Max drawdown from equity curve
        eq = np.array(equity_curve)
        peak = np.maximum.accumulate(eq)
        dd   = (peak - eq) / np.maximum(peak, 1e-9)
        max_dd = float(dd.max())

        # Store multi-objective scores
        ind.sharpe       = float(sharpe)
        ind.win_rate_obj = float(win_rate)
        ind.max_drawdown = float(max_dd)

        # Legacy scalar fitness (kept for backward compat, used in logs)
        count_pen   = min(1.0, len(all_trades) / 20.0)
        overfit_pen = 1.0 if win_rate < 0.9 else 0.5
        ind.fitness = float(sharpe * win_rate * count_pen * overfit_pen)

    def _evaluate_fitness(self, ind: StrategyIndividual,
                           historical: Dict[str, pd.DataFrame]) -> float:
        """Legacy wrapper kept for backward compatibility."""
        self._evaluate_objectives(ind, historical)
        return ind.fitness

    def _register_best(self, best: StrategyIndividual) -> None:
        """Register the best evolved strategy into the selector and civilization."""
        try:
            from meta_ai.evolved_strategy import EvolutionaryStrategy
            from strategies.selector import get_selector_instance
            sel = get_selector_instance()
            if sel:
                strat = EvolutionaryStrategy(best)
                key   = f"{strat.name}_{id(strat)}"
                with sel._lock:
                    sel._strategies[key] = (strat, "evolved")
                    sel._strategy_weights[key] = 1.0
                log.info(f"Registered evolved strategy: {best.name} "
                         f"(fitness={best.fitness:.3f})")
        except Exception as e:
            log.debug(f"Register evolved strategy error: {e}")

        # Bridge: also register in AI Civilization GenomeRegistry so both
        # evolution systems share performance data and the civilization can
        # apply its own mutation/crossbreeding on top of this evolved rule.
        try:
            from ai_civilization.evolution.genome_trade_bridge import (
                register_evolved_individual)
            register_evolved_individual(
                individual   = best,
                sharpe       = float(getattr(best, "sharpe",       0.0)),
                win_rate     = float(getattr(best, "win_rate_obj", 0.5)),
                max_drawdown = float(getattr(best, "max_drawdown", 0.0)),
            )
        except Exception as _be:
            log.debug(f"GenomeBridge register_evolved_individual error: {_be}")

    def _save_results(self, strategies: List[StrategyIndividual]) -> None:
        try:
            ts   = int(time.time())
            path = _RESULTS_DIR / f"evolved_{ts}.json"
            with open(path, "w") as f:
                json.dump([s.to_dict() for s in strategies], f, indent=2)
            # Keep last 10 evolution results
            old = sorted(_RESULTS_DIR.glob("evolved_*.json"))[:-10]
            for f in old:
                f.unlink(missing_ok=True)
        except Exception as e:
            log.debug(f"Save results error: {e}")

    def _evolution_loop(self, run_every_days: float) -> None:
        time.sleep(3600)   # 1h warmup
        while self._running:
            try:
                self.run_now()
            except Exception as e:
                log.error(f"Evolution loop error: {e}")
            time.sleep(run_every_days * 86400)

    def get_hall_of_fame(self) -> List[Dict]:
        with self._lock:
            return [s.to_dict() for s in self._hall_of_fame]


_evo: Optional[GeneticEvolutionEngine] = None
_evo_lock = threading.Lock()

def get_genetic_engine() -> GeneticEvolutionEngine:
    global _evo
    with _evo_lock:
        if _evo is None:
            _evo = GeneticEvolutionEngine()
    return _evo
