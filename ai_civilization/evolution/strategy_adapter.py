"""
CivilizationGenomeAdapter
=========================
Wraps an existing BaseStrategy with genome-learned calibration so that
top-ranked active civilization genomes vote alongside the 60+ built-in
strategies during every signal scan.

What the genome adds on top of the raw strategy signal:
  - Regime gate  : suppress signal when genome's regime_compatibility for
                   the current regime is below REGIME_MIN_COMPAT (0.35)
  - Strength mod : scale strength by the genome's regime preference score
                   (good genome in favored regime → signal up to 1.3×)
  - Trust weight : registered in the selector at trust_score × BASE_WEIGHT
                   so a high-trust genome outweighs a low-trust one

Only STATUS_ACTIVE genomes are injected. Sandbox genomes continue
shadow-tracking only.
"""
from typing import Optional

import numpy as np
import pandas as pd

from strategies.base_strategy import BaseStrategy, TradeSignal
from ai_civilization.evolution.genome import Genome

REGIME_MIN_COMPAT = 0.35   # genome must score at least this in current regime
BASE_WEIGHT       = 1.1    # weight floor; genome trust_score scales this up


def _genome_label(genome: Genome) -> str:
    """
    Return a human-readable strategy label that reflects how this genome
    was created.  This string lands directly in the trades.strategy DB column.

    Labels:
      ai_strategy_<name>   — seeded from an existing built-in strategy
      ai_evolved_<name>    — produced by DEAP/GP genetic evolution
      ai_mutated_<name>    — single-parent mutation of another genome
      ai_crossbred_<name>  — two-parent crossbreeding of two genomes
    """
    tags = genome.tags or []
    if "genetic_evolution" in tags or "evolved" in tags:
        return f"ai_evolved_{genome.strategy_name}"
    if getattr(genome, "crossbreed_parents", None):
        return f"ai_crossbred_{genome.strategy_name}"
    if getattr(genome, "parent_genome_id", None):
        return f"ai_mutated_{genome.strategy_name}"
    return f"ai_strategy_{genome.strategy_name}"


class CivilizationGenomeAdapter(BaseStrategy):
    """
    Wraps one BaseStrategy + one Genome.
    Name format (in DB strategy column):
      ai_strategy_<name>   — genome wrapping a seeded built-in strategy
      ai_evolved_<name>    — genome produced by genetic evolution
      ai_mutated_<name>    — genome produced by mutation
      ai_crossbred_<name>  — genome produced by crossbreeding
    """

    def __init__(self, base_strategy: BaseStrategy, genome: Genome):
        self._base    = base_strategy
        self._genome  = genome
        self.name     = _genome_label(genome)
        self.min_bars = base_strategy.min_bars

    # Called by selector as strategy(df, symbol, regime)
    def generate_signal(
        self,
        df:     pd.DataFrame,
        symbol: str   = "",
        regime: str   = "unknown",
    ) -> Optional[TradeSignal]:

        # 1. Regime compatibility gate
        compat = float(
            self._genome.genes.regime_prefs.get(regime, 0.0)
            or self._genome.genes.regime_prefs.get("unknown", 0.5)
        )
        if regime not in ("unknown", "") and compat < REGIME_MIN_COMPAT:
            return None

        # 2. Delegate to base strategy
        sig = self._base.generate_signal(df, symbol, regime)
        if sig is None or not sig.is_valid:
            return None

        # 3a. Expression tree gate (Grammar-Guided GP)
        # If the genome has evolved an expression tree, evaluate it against
        # the current bar. Tree must pass; otherwise signal is suppressed.
        _expr_tree = self._genome.genes.entry.get("expression_tree")
        if _expr_tree:
            try:
                from ai_civilization.evolution.expression_tree import evaluate_tree
                if not evaluate_tree(_expr_tree, df):
                    return None   # tree conditions not met — no signal
            except Exception:
                pass   # evaluation error → don't block (tree is optional)

        # 3b. Apply signal_threshold from genome entry genes
        threshold = float(
            self._genome.genes.entry.get("signal_threshold", 0.0) or 0.0
        )
        if sig.strength < threshold:
            return None

        # 4. Regime-preference strength modifier (0.7× to 1.3×)
        regime_mult = float(np.clip(0.7 + compat * 1.2, 0.7, 1.3))
        adjusted_strength = float(np.clip(sig.strength * regime_mult, 0.0, 1.0))

        return TradeSignal(
            direction    = sig.direction,
            strength     = adjusted_strength,
            strategy_name = self.name,
            entry_price  = sig.entry_price,
            stop_loss    = sig.stop_loss,
            take_profit  = sig.take_profit,
            timeframe    = sig.timeframe,
            metadata     = {
                **sig.metadata,
                "genome_id":    self._genome.genome_id,
                "trust_score":  self._genome.trust_score,
                "regime_compat": compat,
                "base_strategy": self._genome.strategy_name,
                "generation":   self._genome.generation,
            },
        )

    def selector_weight(self) -> float:
        """Weight to register this genome in the selector."""
        return float(np.clip(BASE_WEIGHT * (0.5 + self._genome.trust_score), 0.5, 2.0))
