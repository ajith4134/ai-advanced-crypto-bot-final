"""
Genome Trade Bridge
===================
Bidirectional connection between the AI Civilization's evolution system
and live trade execution.

Direction 1 — Genome → Trade:
  Evolved exit parameters (trail_pct) blend into ExitEngine per-trade
  trailing distance.  Evolved risk parameters (max_position_pct) apply
  a soft cap inside RiskManager.calculate_position_size().

Direction 2 — Trade → Genome:
  StrategyCoroner and MetaFailurePredictor outcomes update genome status
  (suspend / reactivate), so dead strategies stop voting in signal generation.

Direction 3 — Evolution Bridge:
  When GeneticEvolution (meta_ai/) discovers a top StrategyIndividual,
  register_evolved_individual() creates a corresponding Genome in the
  civilization's GenomeRegistry.  Both evolution systems then see the
  same strategy, share performance data, and the civilization can apply
  its own mutation/crossbreeding on top.

Cold-start guards throughout:
  - Genome must have n_trades >= _MIN_GENOME_TRADES
  - Genome trust_score >= _MIN_TRUST_SCORE
  - Civilization not booted → all functions return neutral defaults
"""

from typing import Dict, Optional

from core.logger import get_logger

log = get_logger("genome_bridge")

_MIN_GENOME_TRADES = 8      # genome needs at least 8 tracked trades before influencing
_MIN_TRUST_SCORE   = 0.35   # genome trust floor before exit/risk genes apply
_TRAIL_BLEND       = 0.40   # weight given to genome trail_pct (60% stays with calibrator)
_RISK_CAP_BLEND    = 0.30   # weight given to genome max_position_pct cap


# ── Direction 1: Genome → Exit parameters ─────────────────────────────────────

def get_exit_genes_for_strategy(strategy_name: str,
                                 calibrator_trail: float) -> Dict:
    """
    Return blended trailing stop distance for a strategy's best active genome.

    Args:
      strategy_name    -- e.g. "parabolic_sar"
      calibrator_trail -- current AdaptiveTailgateCalibrator trail_pct baseline

    Returns dict:
      trail_pct  float -- blended trailing distance % (replaces raw calibrator value)
      source     str   -- "genome_blend" | "genome_cold" | "calibrator_only"
      genome_id  str   -- contributing genome id (empty if none)
      reasoning  str
    """
    neutral = {
        "trail_pct": calibrator_trail,
        "source":    "calibrator_only",
        "genome_id": "",
        "reasoning": "no genome influence",
    }
    if not strategy_name:
        return neutral
    try:
        reg    = _get_registry()
        genome = _best_genome(reg, strategy_name)
        if genome is None:
            return neutral

        if genome.n_trades < _MIN_GENOME_TRADES or genome.trust_score < _MIN_TRUST_SCORE:
            return {**neutral, "source": "genome_cold",
                    "reasoning": (f"genome cold (n={genome.n_trades} "
                                  f"trust={genome.trust_score:.2f})")}

        trail_gene = float(genome.genes.exit.get("trail_pct") or 0.0)
        if trail_gene <= 0:
            return neutral

        # Blend: calibrator dominates (60%), genome nudges (40%)
        blended = calibrator_trail * (1.0 - _TRAIL_BLEND) + trail_gene * _TRAIL_BLEND
        # Safety bounds: never below 0.2% or above 5.0%
        blended = max(0.20, min(5.0, blended))

        return {
            "trail_pct": blended,
            "source":    "genome_blend",
            "genome_id": genome.genome_id,
            "reasoning": (f"genome[{genome.genome_id[-6:]}] "
                          f"trail={trail_gene:.2f}% blend={_TRAIL_BLEND:.0%} "
                          f"→ {blended:.2f}% (base={calibrator_trail:.2f}%)"),
        }
    except Exception as _e:
        log.debug(f"[GenomeBridge] get_exit_genes failed '{strategy_name}': {_e}")
        return neutral


# ── Direction 1: Genome → Risk / sizing parameters ────────────────────────────

def get_risk_genes_for_strategy(strategy_name: str,
                                 base_capital: float,
                                 total_capital: float) -> float:
    """
    Apply genome-evolved max_position_pct as a soft cap on capital per trade.
    Never INCREASES capital — only caps it when the genome says to be smaller.

    Args:
      strategy_name -- e.g. "rsi_reversion"
      base_capital  -- capital calculated by RiskManager (confidence-scaled)
      total_capital -- total bot capital (for % calculation)

    Returns adjusted capital (float, always <= base_capital).
    """
    if base_capital <= 0 or total_capital <= 0 or not strategy_name:
        return base_capital
    try:
        reg    = _get_registry()
        genome = _best_genome(reg, strategy_name)
        if genome is None:
            return base_capital

        if genome.n_trades < _MIN_GENOME_TRADES or genome.trust_score < _MIN_TRUST_SCORE:
            return base_capital

        max_pct = float(genome.genes.risk.get("max_position_pct") or 0.0)
        if max_pct <= 0:
            return base_capital

        genome_cap = total_capital * max_pct
        if genome_cap >= base_capital:
            return base_capital  # genome is not more restrictive — no change

        # Soft cap: 30% weight on genome cap, 70% on base
        blended = base_capital * (1.0 - _RISK_CAP_BLEND) + genome_cap * _RISK_CAP_BLEND
        blended = max(5.0, blended)  # never below $5

        log.debug(f"[GenomeBridge] risk cap '{strategy_name}': "
                  f"base=${base_capital:.1f} genome_cap=${genome_cap:.1f} "
                  f"→ ${blended:.1f} (max_pct={max_pct*100:.1f}%)")
        return blended
    except Exception as _e:
        log.debug(f"[GenomeBridge] get_risk_genes failed '{strategy_name}': {_e}")
        return base_capital


# ── Direction 2: Trade → Genome status ────────────────────────────────────────

def suspend_genome_for_strategy(strategy_name: str,
                                 reason: str = "coroner") -> None:
    """
    Called by StrategyCoroner or MetaFailurePredictor when suspending a strategy.
    Sets all active genomes for this strategy to STATUS_SUSPENDED so they stop
    voting in signal generation.
    """
    if not strategy_name:
        return
    try:
        from ai_civilization.evolution.genome import STATUS_SUSPENDED
        reg = _get_registry()
        reg.set_status_by_strategy(strategy_name, STATUS_SUSPENDED,
                                   reason=f"suspended_by_{reason}")
        log.info(f"[GenomeBridge] genome(s) for '{strategy_name}' → SUSPENDED "
                 f"(triggered by {reason})")
    except Exception as _e:
        log.debug(f"[GenomeBridge] suspend failed '{strategy_name}': {_e}")


def reactivate_genome_for_strategy(strategy_name: str) -> None:
    """
    Called by StrategyCoroner when reactivating a strategy.
    Restores STATUS_ACTIVE for suspended genomes of this strategy.
    """
    if not strategy_name:
        return
    try:
        from ai_civilization.evolution.genome import STATUS_ACTIVE, STATUS_SUSPENDED
        reg = _get_registry()
        reg.set_status_by_strategy(strategy_name, STATUS_ACTIVE,
                                   from_status=STATUS_SUSPENDED,
                                   reason="reactivated_by_coroner")
        log.info(f"[GenomeBridge] genome(s) for '{strategy_name}' → ACTIVE "
                 f"(reactivated by coroner)")
    except Exception as _e:
        log.debug(f"[GenomeBridge] reactivate failed '{strategy_name}': {_e}")


# ── Direction 3: GeneticEvolution → GenomeRegistry bridge ─────────────────────

def register_evolved_individual(individual,
                                 sharpe: float = 0.0,
                                 win_rate: float = 0.5,
                                 max_drawdown: float = 0.0) -> Optional[str]:
    """
    Bridge: when GeneticEvolution (meta_ai/genetic_evolution.py) discovers a
    top-ranked StrategyIndividual, call this to register it as a Genome in the
    civilization's GenomeRegistry.

    This lets the civilization:
      - Track the evolved rule's live performance
      - Apply its own mutation/crossbreeding on top
      - Gate the rule by regime/timing via CivilizationGenomeAdapter
      - Sandbox-test it and promote it through trust graduation

    Args:
      individual   -- StrategyIndividual from meta_ai.genetic_evolution
      sharpe       -- NSGA-II Sharpe objective
      win_rate     -- NSGA-II win_rate objective
      max_drawdown -- NSGA-II max_drawdown objective (negative = loss)

    Returns genome_id if registered, None on failure.
    """
    try:
        import uuid
        from ai_civilization.evolution.genome  import Genome, GeneSet, STATUS_ACTIVE
        from ai_civilization.evolution.species import classify_species

        strat_name = getattr(individual, "name", "") or f"evolved_{uuid.uuid4().hex[:8]}"
        # Avoid duplicate registrations for same evolved name
        reg = _get_registry()
        existing = reg.by_strategy_name(strat_name)
        if existing:
            log.debug(f"[GenomeBridge] evolved '{strat_name}' already registered — skip")
            return existing[0].genome_id

        species = classify_species(strat_name)

        # Encode StrategyGene conditions as an expression_tree in entry genes
        conditions = []
        for g in getattr(individual, "genes", []):
            conditions.append({
                "indicator": getattr(g, "indicator", ""),
                "operator":  getattr(g, "operator",  ">"),
                "value1":    float(getattr(g, "value1", 0.0)),
                "value2":    float(getattr(g, "value2", 0.0)),
            })

        gene_set = GeneSet(
            entry={
                "signal_threshold": float(getattr(individual, "strength", 0.60)),
                "expression_tree": {"conditions": conditions, "logic": "AND"},
                "direction": int(getattr(individual, "direction", 1)),
            },
            exit={},
            risk={},
            regime_prefs={"unknown": 0.5},
        )

        # Trust score derived from Sharpe: Sharpe 2.0 → trust 0.70, Sharpe 0 → 0.30
        trust = min(0.75, max(0.30, 0.30 + sharpe * 0.20))

        genome = Genome(
            genome_id       = f"GEN-evolved-{strat_name[:20]}-{uuid.uuid4().hex[:8]}",
            strategy_name   = strat_name,
            species         = species,
            generation      = int(getattr(individual, "generation", 0)),
            genes           = gene_set,
            n_trades        = 0,
            win_rate        = float(win_rate),
            sharpe          = float(sharpe),
            max_drawdown_pct= float(max_drawdown),
            trust_score     = trust,
            status          = STATUS_ACTIVE,
            tags            = ["evolved", "genetic_evolution"],
        )

        gid = reg.register(genome)
        log.info(f"[GenomeBridge] registered evolved genome '{strat_name}' "
                 f"Sharpe={sharpe:.2f} WR={win_rate:.1%} → {gid[:24]}…")
        return gid
    except Exception as _e:
        log.debug(f"[GenomeBridge] register_evolved_individual failed: {_e}")
        return None


# ── Option A: Sandbox promotion ───────────────────────────────────────────────

def run_sandbox_promotion(min_win_rate: float = 0.42,
                           min_passed_gates: int = 5,
                           min_sharpe: float = 0.0,
                           top_n: int = 5) -> dict:
    """
    Run ex-post sandbox simulation on all STATUS_SANDBOX genomes and
    promote the top_n qualifying ones to STATUS_ACTIVE.

    Promotion criteria (all must pass):
      win_rate       >= min_win_rate     (default 0.42 — above random)
      n_passed_gates >= min_passed_gates (default 5 — enough data)
      sharpe_proxy   >= min_sharpe       (default 0.0 — non-negative)

    Returns a report dict with:
      promoted    list[str]  — strategy names promoted
      rejected    list[str]  — strategy names simulated but not promoted
      skipped     list[str]  — strategy names with no historical trades
      total_run   int
    """
    from ai_civilization.evolution.genome   import STATUS_SANDBOX, STATUS_ACTIVE
    from ai_civilization.evolution.sandbox  import SandboxWorld
    from database.db_manager                import get_closed_trades
    from core.logger                        import get_logger
    _log = get_logger("genome_bridge.sandbox")

    reg      = _get_registry()
    sandboxes = reg.by_status(STATUS_SANDBOX)
    if not sandboxes:
        return {"promoted": [], "rejected": [], "skipped": [], "total_run": 0,
                "message": "No sandbox genomes found"}

    # Load trade history once
    try:
        trades = get_closed_trades(limit=5000)
    except Exception as _e:
        return {"promoted": [], "rejected": [], "skipped": [], "total_run": 0,
                "message": f"DB read failed: {_e}"}

    results = []
    for genome in sandboxes:
        try:
            sim = SandboxWorld(genome).simulate(
                trade_population  = trades,
                scope_to_strategy = True,
                min_regime_compat = 0.30,   # slightly relaxed for sandbox
            )
            results.append((genome, sim))
        except Exception as _e:
            _log.debug(f"[SandboxPromotion] sim failed for {genome.genome_id}: {_e}")

    # Filter qualifying genomes
    qualified = [
        (g, s) for g, s in results
        if (s.n_passed_gates >= min_passed_gates
            and s.win_rate   >= min_win_rate
            and s.sharpe_proxy >= min_sharpe)
    ]
    # Sort best-first by composite score: win_rate × (1 + sharpe)
    qualified.sort(
        key=lambda x: x[1].win_rate * (1.0 + max(0.0, x[1].sharpe_proxy)),
        reverse=True,
    )

    promoted = []
    rejected = []
    skipped  = []

    for genome, sim in results:
        if sim.n_passed_gates == 0:
            skipped.append(genome.strategy_name)
            continue
        if (genome, sim) in qualified[:top_n]:
            reg.set_status(genome.genome_id, STATUS_ACTIVE,
                           reason=(f"sandbox_promotion "
                                   f"WR={sim.win_rate:.2f} "
                                   f"Sharpe={sim.sharpe_proxy:.2f} "
                                   f"n={sim.n_passed_gates}"))
            reg.update_performance(
                genome.genome_id,
                win_rate    = sim.win_rate,
                avg_pnl_pct = sim.avg_pnl_pct,
                sharpe      = sim.sharpe_proxy,
            )
            promoted.append(
                f"{genome.strategy_name} "
                f"(WR={sim.win_rate:.0%} Sharpe={sim.sharpe_proxy:.2f} "
                f"n={sim.n_passed_gates})"
            )
            _log.info(f"[SandboxPromotion] ✅ PROMOTED {genome.strategy_name} "
                      f"WR={sim.win_rate:.2%} Sharpe={sim.sharpe_proxy:.2f} "
                      f"n={sim.n_passed_gates}")
        else:
            rejected.append(
                f"{genome.strategy_name} "
                f"(WR={sim.win_rate:.0%} n={sim.n_passed_gates})"
            )

    return {
        "promoted":  promoted,
        "rejected":  rejected,
        "skipped":   skipped,
        "total_run": len(results),
        "message":   (f"Promoted {len(promoted)}/{len(results)} sandbox genomes "
                      f"(criteria: WR>={min_win_rate:.0%} "
                      f"gates>={min_passed_gates} "
                      f"Sharpe>={min_sharpe:.1f})"),
    }


# ── Internal helpers ───────────────────────────────────────────────────────────

def _get_registry():
    from ai_civilization.evolution.registry import get_genome_registry
    return get_genome_registry()


def _best_genome(registry, strategy_name: str):
    """
    Return the highest-trust active or promoted genome for a strategy.
    Falls back to partial name match (handles civ_ prefixes and evolved names).
    """
    from ai_civilization.evolution.genome import STATUS_ACTIVE, STATUS_PROMOTED
    _live = (STATUS_ACTIVE, STATUS_PROMOTED)

    candidates = registry.by_strategy_name(strategy_name)
    alive = [g for g in candidates if g.status in _live]

    if not alive:
        # Partial match fallback
        for g in registry.all_active():
            if (strategy_name in g.strategy_name
                    or g.strategy_name in strategy_name):
                alive.append(g)

    if not alive:
        return None
    return max(alive, key=lambda g: g.trust_score)
