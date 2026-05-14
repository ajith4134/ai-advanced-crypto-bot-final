"""
Seed strategy genomes from your existing bot.

Idempotent. For each unique strategy in procedural memory:
  - if no genome exists -> create one with classified species
  - in any case, refresh its performance fields from the procedural aggregate

Also computes initial regime_compatibility per (strategy x regime) cell using
realized win rate as a starting score. Step 7 will calibrate this further.
"""
from collections import defaultdict
from typing import Any

import numpy as np

from core.logger import get_logger
from ai_civilization.memory.store         import get_memory_store
from ai_civilization.evolution.registry   import get_genome_registry
from ai_civilization.evolution.species    import classify_species
from ai_civilization.evolution.genome     import Genome, GeneSet

log = get_logger("civ.evolution.seed")


def seed_genomes() -> dict:
    """One genome per unique strategy in procedural memory."""
    reg   = get_genome_registry()
    store = get_memory_store()

    rows = store.query("SELECT * FROM procedural")
    if not rows:
        log.info("seed_genomes: procedural memory empty; nothing to seed")
        return {"created": 0, "updated": 0, "total": reg.count()}

    # Aggregate per strategy
    by_strat: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_strat[str(r["strategy"])].append(r)

    created = 0
    updated = 0

    for strat_name, cells in by_strat.items():
        if not strat_name or strat_name == "unknown":
            continue
        species = classify_species(strat_name)

        # Aggregated performance across all (regime x hour) cells for this strategy
        n_trades_total = sum(int(c["n_trades"]) for c in cells)
        if n_trades_total == 0:
            continue
        wr   = sum(float(c["win_rate"]) * int(c["n_trades"]) for c in cells) / n_trades_total
        pnl  = sum(float(c["avg_pnl"])  * int(c["n_trades"]) for c in cells) / n_trades_total
        mfes = [float(c["avg_mfe"]) for c in cells]
        maes = [float(c["avg_mae"]) for c in cells]
        # Sharpe proxy: mean pnl / std pnl across cells; meaningless with <5
        # samples and tiny variance, so we floor n and clip the result.
        all_pnls = [float(c["avg_pnl"]) for c in cells]
        if len(all_pnls) >= 5 and np.std(all_pnls) > 1e-3:
            sharpe = float(np.clip(np.mean(all_pnls) / np.std(all_pnls), -5.0, 5.0))
        else:
            sharpe = 0.0
        max_dd = float(min(all_pnls)) if all_pnls else 0.0

        # Regime compatibility = WR weighted by sample size, normalised to [0, 1]
        regime_compat: dict[str, float] = {}
        regime_buckets: dict[str, list] = defaultdict(list)
        for c in cells:
            regime = str(c["regime"]).lower()
            regime_buckets[regime].append((int(c["n_trades"]), float(c["win_rate"])))
        for regime, items in regime_buckets.items():
            tot_n = sum(n for n, _ in items)
            if tot_n == 0:
                continue
            wr_w = sum(n * w for n, w in items) / tot_n
            # Score in [0, 1] — already in that range as a WR
            regime_compat[regime] = round(float(min(1.0, max(0.0, wr_w))), 3)

        existing = reg.by_strategy_name(strat_name)
        if not existing:
            # Build initial gene set from observed timing/regime preferences
            best_buckets = sorted(cells, key=lambda c: -float(c["win_rate"]))[:3]
            timing_genes = {
                "preferred_hour_buckets": [int(c["hour_bucket"]) for c in best_buckets],
            }
            genes = GeneSet(
                entry={"signal_threshold": 0.55},
                exit={"trail_pct": 0.5, "tp_atr_mult": 2.0, "sl_atr_mult": 1.0},
                risk={"max_position_pct": 0.10, "leverage_cap": 5},
                market_filters=[],
                timing=timing_genes,
                regime_prefs=regime_compat,
            )
            g = Genome.new(
                strategy_name=strat_name,
                species=species,
                genes=genes,
                generation=0,
            )
            g.tags.append("seeded_v1")
            reg.register(g)
            reg.update_performance(
                g.genome_id,
                n_trades=n_trades_total,
                win_rate=wr,
                avg_pnl_pct=pnl,
                max_drawdown_pct=max_dd,
                sharpe=sharpe,
                regime_compatibility=regime_compat,
            )
            # Initial trust = realised WR (clipped); robustness from sharpe sign
            reg.apply_ranking(
                g.genome_id,
                trust_score=float(min(1.0, max(0.0, wr))),
                robustness_score=float(min(1.0, max(0.0, 0.5 + sharpe * 0.1))),
                anti_fragility_score=0.5,
                overfitting_risk_score=0.5,
                confidence_calibration_score=0.5,
            )
            created += 1
        else:
            # Update existing v1 seed with refreshed aggregates
            g = existing[0]
            reg.update_performance(
                g.genome_id,
                n_trades=n_trades_total,
                win_rate=wr,
                avg_pnl_pct=pnl,
                max_drawdown_pct=max_dd,
                sharpe=sharpe,
                regime_compatibility=regime_compat,
            )
            updated += 1

    summary = {
        "created":         created,
        "updated":         updated,
        "total":           reg.count(),
        "active":          reg.count_active(),
        "species_counts":  {sp: len(reg.by_species(sp)) for sp in [
            "momentum", "trend", "mean_reversion", "breakout",
            "pattern", "volume", "statistical_arb", "orderflow",
            "sentiment", "unknown",
        ]},
    }
    log.info(f"seed_genomes: {summary}")
    return summary
