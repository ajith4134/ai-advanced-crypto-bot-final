"""
EvolutionScheduler
==================
Background thread that drives the AI civilization's genetic evolution cycle.

Two interleaved cycles:

  EVOLVE cycle (every 24 h):
    1. Rank all active genomes by trust_score.
    2. Skip if fewer than MIN_ACTIVE_FOR_EVOLUTION active genomes exist
       (not enough evidence yet — bot is still warming up).
    3. Mutate the top-2 genomes → two new STATUS_SANDBOX children.
    4. Find the best compatible species pair among the top-5 genomes.
       Crossbreed them → one new STATUS_SANDBOX child.
    After this cycle, the shadow_trader begins tracking the new sandbox
    genomes against live trades automatically (via the event bus).

  PROMOTE cycle (every 6 h):
    1. Call run_sandbox_promotion() — this evaluates every STATUS_SANDBOX
       genome against closed-trade history, promotes qualifying ones to
       STATUS_ACTIVE, and rejects the rest (they remain in sandbox until
       more evidence accumulates or they are culled).
    2. If any genomes were promoted, call inject_civilization_genomes() on
       the running selector so the new active genomes immediately start
       voting on signals.

The scheduler is started by civilization_boot() and stopped by
civilization_shutdown(). It runs as a daemon thread so it never blocks
the bot from exiting.
"""
import threading
import time
from datetime import datetime, timezone
from typing import Optional

from core.logger import get_logger

log = get_logger("civ.evolution.scheduler")

# ── Tunables ─────────────────────────────────────────────────────────────────
EVOLVE_INTERVAL_H  = 24       # hours between evolution runs
PROMOTE_INTERVAL_H = 6        # hours between promotion checks
MIN_ACTIVE_FOR_EVOLUTION = 3  # skip mutation/crossbreed if fewer active genomes
MUTATE_TOP_N       = 2        # how many top genomes to mutate each cycle
CROSSBREED_PAIRS   = 1        # how many crossbreeds to attempt each cycle
MUTATION_INTENSITY = 0.20     # bounded perturbation scale (5–50%, default 20%)
SANDBOX_PROMOTE_MIN_WR = 0.42 # sandbox must beat this win-rate to promote
SANDBOX_PROMOTE_MIN_GATES = 5 # minimum shadow-tracked trades before evaluation

_EVOLVE_INTERVAL_S  = EVOLVE_INTERVAL_H  * 3600
_PROMOTE_INTERVAL_S = PROMOTE_INTERVAL_H * 3600


# ── Species compatibility (mirrors crossbreeder's table for pair selection) ──
_COMPATIBLE_PAIRS = {
    frozenset({"momentum",      "trend"}),
    frozenset({"mean_reversion","statistical_arb"}),
    frozenset({"orderflow",     "volume"}),
    frozenset({"pattern",       "breakout"}),
    frozenset({"sentiment",     "momentum"}),
}
_INCOMPATIBLE_PAIRS = {
    frozenset({"momentum",      "mean_reversion"}),
    frozenset({"trend",         "mean_reversion"}),
    frozenset({"breakout",      "statistical_arb"}),
}


def _species_compat(a: str, b: str) -> str:
    if a == "unknown" or b == "unknown":
        return "neutral"
    pair = frozenset({a, b})
    if pair in _INCOMPATIBLE_PAIRS:
        return "incompatible"
    if pair in _COMPATIBLE_PAIRS:
        return "compatible"
    return "neutral"


class EvolutionScheduler:

    def __init__(self):
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._last_evolve_ts:  float = 0.0
        self._last_promote_ts: float = 0.0
        self._selector_ref = None   # set after selector is initialised

    def set_selector(self, selector) -> None:
        """Give the scheduler a reference to the live StrategySelector so it
        can call inject_civilization_genomes() after each promotion."""
        self._selector_ref = selector

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._loop, daemon=True, name="evo-scheduler")
        self._thread.start()
        log.info(
            f"[EvoScheduler] started — evolve every {EVOLVE_INTERVAL_H}h, "
            f"promote every {PROMOTE_INTERVAL_H}h"
        )

    def stop(self) -> None:
        self._stop_event.set()

    # ── Main loop ─────────────────────────────────────────────────────────────

    def _loop(self) -> None:
        # Stagger first check by 10 min so the bot has time to warm up
        time.sleep(600)
        while not self._stop_event.is_set():
            now = time.time()
            try:
                if now - self._last_promote_ts >= _PROMOTE_INTERVAL_S:
                    self._run_promote()
                    self._last_promote_ts = time.time()

                if now - self._last_evolve_ts >= _EVOLVE_INTERVAL_S:
                    self._run_evolve()
                    self._last_evolve_ts = time.time()
            except Exception as e:
                log.error(f"[EvoScheduler] loop error: {e}", exc_info=True)

            # Check again in 5 minutes
            self._stop_event.wait(timeout=300)

    # ── Evolve cycle ──────────────────────────────────────────────────────────

    def _run_evolve(self) -> None:
        log.info("[EvoScheduler] === EVOLVE CYCLE START ===")
        try:
            from ai_civilization.evolution.registry       import get_genome_registry
            from ai_civilization.evolution.mutation_engine import get_mutation_engine
            from ai_civilization.evolution.crossbreeder    import get_crossbreeder

            reg     = get_genome_registry()
            actives = reg.all_active()

            if len(actives) < MIN_ACTIVE_FOR_EVOLUTION:
                log.info(
                    f"[EvoScheduler] only {len(actives)} active genomes — "
                    f"need {MIN_ACTIVE_FOR_EVOLUTION} before evolving. Skipping."
                )
                return

            # Rank by trust_score descending
            ranked = sorted(actives, key=lambda g: g.trust_score, reverse=True)
            log.info(
                f"[EvoScheduler] {len(actives)} active genomes — "
                f"top: {[g.strategy_name for g in ranked[:5]]}"
            )

            # ── Mutation: top MUTATE_TOP_N genomes ────────────────────────────
            engine   = get_mutation_engine()
            mutated  = []
            for parent in ranked[:MUTATE_TOP_N]:
                ts_tag = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M")
                child_id = engine.mutate(
                    parent_id    = parent.genome_id,
                    requested_by = "evolution_scheduler",
                    reason       = f"scheduled_mutation_{ts_tag}",
                    intensity    = MUTATION_INTENSITY,
                )
                if child_id:
                    mutated.append(child_id)
                    log.info(
                        f"[EvoScheduler] mutated {parent.strategy_name} "
                        f"(trust={parent.trust_score:.2f}) → sandbox {child_id[:24]}…"
                    )

            # ── Crossbreed: 1 compatible pair from top-5 ─────────────────────
            breeder    = get_crossbreeder()
            top5       = ranked[:5]
            crossbred  = []
            attempts   = 0
            for i, ga in enumerate(top5):
                if len(crossbred) >= CROSSBREED_PAIRS:
                    break
                for gb in top5[i + 1:]:
                    if attempts >= CROSSBREED_PAIRS * 3:   # cap search iterations
                        break
                    attempts += 1
                    compat = _species_compat(ga.species, gb.species)
                    if compat == "incompatible":
                        log.debug(
                            f"[EvoScheduler] skip crossbreed "
                            f"{ga.strategy_name}×{gb.strategy_name}: incompatible species"
                        )
                        continue
                    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M")
                    child_id = breeder.crossbreed(
                        parent_a_id  = ga.genome_id,
                        parent_b_id  = gb.genome_id,
                        requested_by = "evolution_scheduler",
                        reason       = f"scheduled_crossbreed_{ts_tag} compat={compat}",
                    )
                    if child_id:
                        crossbred.append(child_id)
                        log.info(
                            f"[EvoScheduler] crossbred "
                            f"{ga.strategy_name}({ga.species}) × "
                            f"{gb.strategy_name}({gb.species}) "
                            f"[{compat}] → sandbox {child_id[:24]}…"
                        )
                    break   # one crossbreed per pair scan

            log.info(
                f"[EvoScheduler] EVOLVE DONE — "
                f"{len(mutated)} mutations, {len(crossbred)} crossbreeds → all sandbox"
            )

        except Exception as e:
            log.error(f"[EvoScheduler] _run_evolve error: {e}", exc_info=True)

    # ── Promote cycle ─────────────────────────────────────────────────────────

    def _run_promote(self) -> None:
        log.info("[EvoScheduler] === PROMOTE CYCLE START ===")
        try:
            from ai_civilization.evolution.genome_trade_bridge import run_sandbox_promotion

            report = run_sandbox_promotion(
                min_win_rate   = SANDBOX_PROMOTE_MIN_WR,
                min_passed_gates = SANDBOX_PROMOTE_MIN_GATES,
                min_sharpe     = 0.0,
                top_n          = 5,
            )
            log.info(f"[EvoScheduler] PROMOTE: {report['message']}")
            if report["promoted"]:
                log.info(f"[EvoScheduler] PROMOTED: {report['promoted']}")
                # Refresh selector so newly active genomes start voting immediately
                self._refresh_selector()
            if report["rejected"]:
                log.debug(f"[EvoScheduler] Not yet promoted: {report['rejected']}")
        except Exception as e:
            log.error(f"[EvoScheduler] _run_promote error: {e}", exc_info=True)

    def _refresh_selector(self) -> None:
        """Inject newly promoted active genomes into the running selector."""
        if self._selector_ref is not None:
            try:
                n = self._selector_ref.inject_civilization_genomes()
                log.info(f"[EvoScheduler] selector refreshed — {n} active genomes injected")
            except Exception as e:
                log.debug(f"[EvoScheduler] selector refresh failed: {e}")
        else:
            log.debug("[EvoScheduler] no selector reference — genome injection skipped")


# ── Singleton ─────────────────────────────────────────────────────────────────

_scheduler: Optional[EvolutionScheduler] = None
_sched_lock = threading.Lock()


def get_evolution_scheduler() -> EvolutionScheduler:
    global _scheduler
    with _sched_lock:
        if _scheduler is None:
            _scheduler = EvolutionScheduler()
    return _scheduler
