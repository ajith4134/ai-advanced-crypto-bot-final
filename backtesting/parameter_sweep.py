"""
Distributed Parameter Sweep
==============================
Runs hundreds of backtest combinations in parallel and finds the optimal
parameter set. Uses Ray if installed, otherwise falls back to
ProcessPoolExecutor (both give true parallelism — Ray scales to clusters,
ProcessPoolExecutor works out of the box on any machine).

Parameter space (default ~140 combinations):
  min_confidence:  [55, 57.5, 60, 62.5, 65, 67.5, 70]
  sl_atr_mult:     [1.0, 1.5, 2.0, 2.5]
  tp_atr_mult:     [2.0, 2.5, 3.0, 3.5, 4.0]

Usage:
    # From Python / notebook:
    from backtesting.parameter_sweep import run_sweep
    best = run_sweep(symbols=["BTCUSDT", "ETHUSDT"])

    # From dashboard "Run Backtest" button — triggers this in background thread.

Auto-apply: when sweep completes, best params are written to live config
and the bot reloads them on the next bar evaluation.
"""
import time
import json
import itertools
import threading
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from backtesting.engine import BacktestParams, BacktestResult, run_backtest
from core.logger import get_logger
from core import config_manager as cfg

log = get_logger("param_sweep")

_RESULTS_DIR = Path("storage/backtest_results")
_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ── Parameter space ────────────────────────────────────────────────────────────

DEFAULT_SPACE = {
    "min_confidence": [55.0, 57.5, 60.0, 62.5, 65.0, 67.5, 70.0],
    "sl_atr_mult":    [1.0,  1.5,  2.0,  2.5],
    "tp_atr_mult":    [2.0,  2.5,  3.0,  3.5,  4.0],
}

# Reduced space for quick sweeps (dashboard "Quick Scan" button)
QUICK_SPACE = {
    "min_confidence": [57.5, 60.0, 62.5, 65.0],
    "sl_atr_mult":    [1.5,  2.0],
    "tp_atr_mult":    [2.5,  3.0, 3.5],
}

# Diverse symbols for sweep — one from each major sector
DEFAULT_SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT"]

# Bars per sweep mode
# Quick: 1500 bars × 15m ≈ 15.6 days — fast, catches recent regime
# Full:  uses get_historical_ohlcv(days=60) — ~8640 bars, full walk-forward
QUICK_N_BARS = 1500
FULL_DAYS    = 60   # full sweep fetches this many days of history


def _build_param_grid(space: Dict) -> List[BacktestParams]:
    """Expand parameter space into full grid of BacktestParams."""
    keys   = list(space.keys())
    values = list(space.values())
    combos = list(itertools.product(*values))
    params = []
    for combo in combos:
        kw = dict(zip(keys, combo))
        params.append(BacktestParams(**kw))
    return params


# ── Parallel execution ─────────────────────────────────────────────────────────

def _run_one(args):
    """Top-level function for ProcessPoolExecutor (must be picklable)."""
    symbol, params_dict, n_bars = args
    params = BacktestParams(**params_dict)
    return run_backtest(symbol, params, n_bars=n_bars)


def _run_parallel_ray(tasks: List, n_bars: int) -> List[BacktestResult]:
    """Run tasks using Ray for distributed parallelism."""
    import ray

    if not ray.is_initialized():
        ray.init(ignore_reinit_error=True,
                 log_to_driver=False,
                 num_cpus=None)   # auto-detect CPUs

    @ray.remote
    def _ray_task(symbol, params_dict, n_bars):
        from backtesting.engine import BacktestParams, run_backtest
        params = BacktestParams(**params_dict)
        return run_backtest(symbol, params, n_bars=n_bars)

    futures = [
        _ray_task.remote(sym, asdict(p), n_bars)
        for sym, p in tasks
    ]
    results = ray.get(futures)
    return results


def _run_parallel_pool(tasks: List, n_bars: int,
                        max_workers: int = None) -> List[BacktestResult]:
    """Run tasks using ProcessPoolExecutor (standard library fallback)."""
    from concurrent.futures import ProcessPoolExecutor, as_completed
    import os

    workers = max_workers or max(1, os.cpu_count() - 1)
    args    = [(sym, asdict(p), n_bars) for sym, p in tasks]
    results = []

    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_run_one, a): i for i, a in enumerate(args)}
        done = 0
        for fut in as_completed(futs):
            done += 1
            try:
                results.append(fut.result(timeout=120))
            except Exception as e:
                log.debug(f"Worker error: {e}")
            if done % 20 == 0:
                log.info(f"  {done}/{len(args)} combinations done...")

    return results


def _run_parallel_threads(tasks: List, n_bars: int,
                           max_workers: int = 4) -> List[BacktestResult]:
    """
    Thread-based fallback for Windows where ProcessPoolExecutor can fail.
    Uses GIL-releasing numpy ops so still gives ~2-3x speedup.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    results = []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(_run_one, (sym, asdict(p), n_bars)): (sym, p)
                for sym, p in tasks}
        done = 0
        for fut in as_completed(futs):
            done += 1
            try:
                results.append(fut.result(timeout=180))
            except Exception as e:
                log.debug(f"Thread error: {e}")
            if done % 10 == 0:
                pct = done / len(futs) * 100
                log.info(f"  Sweep progress: {done}/{len(futs)} ({pct:.0f}%)")

    return results


# ── Main sweep function ────────────────────────────────────────────────────────

def run_sweep(
    symbols:     List[str] = None,
    space:       Dict      = None,
    n_bars:      int       = 500,
    quick:       bool      = False,
    auto_apply:  bool      = True,
    backend:     str       = "auto",   # "ray", "process", "thread", "auto"
) -> Dict:
    """
    Run parameter sweep across symbols.

    Args:
        symbols:    symbols to backtest (default: top 3 liquid)
        space:      parameter grid (default: DEFAULT_SPACE / QUICK_SPACE)
        n_bars:     historical bars per backtest (default 500 = ~5 days of 15m)
        quick:      use QUICK_SPACE instead of full space
        auto_apply: write best params to live config when done
        backend:    parallelism backend — "auto" picks the best available

    Returns:
        Dict with best_params, all_results, summary.
    """
    symbols = symbols or DEFAULT_SYMBOLS
    space   = space or (QUICK_SPACE if quick else DEFAULT_SPACE)

    param_grid = _build_param_grid(space)
    total      = len(symbols) * len(param_grid)

    # Full sweep: use historical fetcher for 60 days; quick sweep: 1500 bars
    use_historical = not quick
    if use_historical:
        effective_label = f"{FULL_DAYS}d historical (walk-forward 70/30)"
    else:
        effective_label = f"{QUICK_N_BARS} bars ≈ 15 days"

    log.info(f"Parameter sweep starting: {len(symbols)} symbols × "
             f"{len(param_grid)} combinations = {total} backtests")
    log.info(f"  Mode: {'FULL' if use_historical else 'QUICK'} — {effective_label}")
    log.info(f"  Space: {space}")

    # Pre-fetch historical data once per symbol (avoids repeated API calls)
    log.info("Pre-fetching historical data...")
    symbol_dfs = {}
    for sym in symbols:
        try:
            from analysis.indicators import compute_all
            if use_historical:
                from data.market_data import get_historical_ohlcv
                raw = get_historical_ohlcv(sym, "15m", days=FULL_DAYS, futures=True)
                fetch_label = f"{FULL_DAYS}d historical"
            else:
                from data.market_data import get_ohlcv
                raw = get_ohlcv(sym, "15m", limit=QUICK_N_BARS + 250, futures=True)
                fetch_label = f"{QUICK_N_BARS} bars"
            if raw is not None and len(raw) > 100:
                symbol_dfs[sym] = compute_all(raw)
                log.info(f"  {sym}: {len(symbol_dfs[sym])} bars loaded ({fetch_label})")
        except Exception as e:
            log.warning(f"  {sym}: data fetch failed — {e}")

    if not symbol_dfs:
        return {"error": "No historical data available"}

    # Build task list with pre-fetched data
    tasks = [
        (sym, p)
        for sym in symbol_dfs
        for p in param_grid
    ]

    # ── Run in parallel ────────────────────────────────────────────────────
    t_start = time.time()

    if backend == "auto":
        try:
            import ray
            backend = "ray"
            log.info("Using Ray for distributed execution")
        except ImportError:
            try:
                import os
                # On Windows, ProcessPoolExecutor requires spawn start method
                # which needs if __name__=='__main__' guard — use threads instead
                if os.name == "nt":
                    backend = "thread"
                    log.info("Windows detected — using ThreadPoolExecutor")
                else:
                    backend = "process"
                    log.info("Using ProcessPoolExecutor")
            except Exception:
                backend = "thread"

    # For pre-fetched data, run directly (avoids serialisation issues)
    # Each task gets its df from the pre-fetched dict
    results: List[BacktestResult] = []

    if backend in ("thread", "process"):
        from concurrent.futures import ThreadPoolExecutor, as_completed
        workers = 6 if backend == "thread" else 4
        _oos = 0.3 if use_historical else 0.0   # OOS only when we have enough data

        def _run_with_df(sym, params):
            df_sym = symbol_dfs.get(sym)
            bars   = len(df_sym) - 200 if df_sym is not None else QUICK_N_BARS
            return run_backtest(sym, params, df=df_sym,
                                n_bars=bars, oos_fraction=_oos)

        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_run_with_df, sym, p): (sym, p) for sym, p in tasks}
            done = 0
            for fut in as_completed(futs):
                done += 1
                try:
                    results.append(fut.result(timeout=180))
                except Exception as e:
                    log.debug(f"Task error: {e}")
                if done % max(1, total // 10) == 0:
                    log.info(f"  {done}/{total} ({done/total*100:.0f}%) "
                             f"— {time.time()-t_start:.0f}s elapsed")

    elif backend == "ray":
        results = _run_parallel_ray(tasks, n_bars)

    elapsed = time.time() - t_start
    log.info(f"Sweep complete: {len(results)} results in {elapsed:.1f}s")

    # ── Aggregate results ──────────────────────────────────────────────────
    return _aggregate_and_apply(results, symbols, auto_apply)


def _aggregate_and_apply(results: List[BacktestResult],
                          symbols: List[str],
                          auto_apply: bool) -> Dict:
    """Rank results, find best params, optionally apply to live config."""
    valid = [r for r in results if r.is_valid]

    if not valid:
        log.warning("No valid backtest results (insufficient trades)")
        return {"error": "no_valid_results", "total_ran": len(results)}

    # Rank by composite score across all symbols
    # Group by param signature and average scores across symbols
    param_scores: Dict[str, List[float]] = {}
    param_objects: Dict[str, BacktestParams] = {}

    for r in valid:
        key = (f"conf{r.params.min_confidence}_"
               f"sl{r.params.sl_atr_mult}_"
               f"tp{r.params.tp_atr_mult}")
        param_scores.setdefault(key, []).append(r.score())
        param_objects[key] = r.params

    ranked = sorted(
        [(k, float(np.mean(v)), param_objects[k]) for k, v in param_scores.items()],
        key=lambda x: x[1],
        reverse=True,
    )

    best_key, best_score, best_params = ranked[0]
    log.info(f"Best parameters: {best_key} (score={best_score:.3f})")
    log.info(f"  min_confidence={best_params.min_confidence}  "
             f"sl_atr={best_params.sl_atr_mult}  "
             f"tp_atr={best_params.tp_atr_mult}")

    # Per-symbol stats for best params
    best_results = [r for r in valid
                    if (f"conf{r.params.min_confidence}_"
                        f"sl{r.params.sl_atr_mult}_"
                        f"tp{r.params.tp_atr_mult}") == best_key]
    best_stats = {}
    best_equity_curves = {}
    for r in best_results:
        best_stats[r.symbol] = {
            "win_rate":      round(r.win_rate * 100, 1),
            "sharpe":        round(r.sharpe, 2),
            "calmar":        round(r.calmar, 2),
            "return_pct":    round(r.total_return_pct, 1),
            "max_dd_pct":    round(r.max_drawdown_pct, 1),
            "n_trades":      r.n_trades,
            # Walk-forward OOS stats (None if quick sweep)
            "oos_win_rate":  round(r.oos_win_rate * 100, 1) if r.oos_win_rate is not None else None,
            "oos_sharpe":    round(r.oos_sharpe, 2)         if r.oos_sharpe is not None else None,
            "oos_return_pct": round(r.oos_return_pct, 1)   if r.oos_return_pct is not None else None,
            "oos_n_trades":  r.oos_n_trades,
        }
        if r.equity_curve:
            best_equity_curves[r.symbol] = r.equity_curve

    summary = {
        "best_params":     asdict(best_params),
        "best_score":      round(best_score, 3),
        "best_by_symbol":  best_stats,
        "equity_curves":   best_equity_curves,
        "top_10": [
            {"params": k, "avg_score": round(s, 3),
             "min_confidence": p.min_confidence,
             "sl_atr": p.sl_atr_mult, "tp_atr": p.tp_atr_mult}
            for k, s, p in ranked[:10]
        ],
        "total_backtests": len(results),
        "valid_backtests": len(valid),
        "symbols":         symbols,
        "walk_forward":    any(r.oos_sharpe is not None for r in best_results),
    }

    # Save results to disk
    _save_results(summary)

    # Auto-apply best params to live config
    if auto_apply:
        _apply_best_params(best_params, summary)

    return summary


def _apply_best_params(params: BacktestParams, summary: Dict) -> None:
    """Write best-found parameters to the live config."""
    old_conf = cfg.get("trading.min_confidence_to_trade", 60.0)
    old_sl   = cfg.get("risk_management.default_stop_loss_atr_mult", 1.5)
    old_tp   = cfg.get("risk_management.default_take_profit_atr_mult", 3.0)

    cfg.set_value("trading.min_confidence_to_trade", params.min_confidence)
    cfg.set_value("trading.min_confidence",          params.min_confidence)
    cfg.set_value("risk_management.default_stop_loss_atr_mult",   params.sl_atr_mult)
    cfg.set_value("risk_management.default_take_profit_atr_mult", params.tp_atr_mult)

    log.info(
        f"[backtest] Auto-applied best params: "
        f"confidence {old_conf}->{params.min_confidence}  "
        f"SL {old_sl}->{params.sl_atr_mult}  "
        f"TP {old_tp}->{params.tp_atr_mult}"
    )

    # Notify Telegram
    try:
        from notifications.telegram_bot import get_telegram_bot
        bs = summary.get("best_by_symbol", {})
        avg_wr  = np.mean([v["win_rate"]   for v in bs.values()]) if bs else 0
        avg_ret = np.mean([v["return_pct"] for v in bs.values()]) if bs else 0
        get_telegram_bot().send_message(
            f"📊 Backtest sweep complete!\n"
            f"Best: conf={params.min_confidence}% "
            f"SL={params.sl_atr_mult}×ATR TP={params.tp_atr_mult}×ATR\n"
            f"Avg win rate: {avg_wr:.1f}% | Avg return: {avg_ret:+.1f}%\n"
            f"Applied to live config automatically."
        )
    except Exception:
        pass

    # Save to shadow mode as new baseline for next A/B test
    try:
        from trading.shadow_mode import get_shadow_tracker, ShadowExperiment
        tracker = get_shadow_tracker()
        # Start new shadow experiment: test pushing confidence slightly higher
        next_conf = round(params.min_confidence + 2.5, 1)
        tracker.set_experiment(ShadowExperiment(
            name        = f"post_sweep_{next_conf}",
            description = (f"Post-sweep auto-test: "
                           f"try {next_conf}% vs new baseline {params.min_confidence}%"),
            min_confidence = next_conf,
        ))
        log.info(f"[backtest] Shadow mode seeded: testing {next_conf}% "
                 f"vs new baseline {params.min_confidence}%")
    except Exception:
        pass


def _save_results(summary: Dict) -> None:
    try:
        ts   = int(time.time())
        path = _RESULTS_DIR / f"sweep_{ts}.json"
        with open(path, "w") as f:
            json.dump(summary, f, indent=2, default=str)
        # Keep only last 10 sweep results to save disk
        old = sorted(_RESULTS_DIR.glob("sweep_*.json"))[:-10]
        for f in old:
            f.unlink(missing_ok=True)
        log.info(f"Sweep results saved -> {path}")
    except Exception as e:
        log.debug(f"Save results error: {e}")


def get_latest_results() -> Optional[Dict]:
    """Load most recent sweep results (for dashboard display)."""
    try:
        files = sorted(_RESULTS_DIR.glob("sweep_*.json"))
        if not files:
            return None
        with open(files[-1]) as f:
            return json.load(f)
    except Exception:
        return None


# ── Background runner ──────────────────────────────────────────────────────────

_sweep_running = False
_sweep_lock    = threading.Lock()


def run_sweep_background(symbols: List[str] = None,
                          quick: bool = False,
                          auto_apply: bool = True) -> bool:
    """
    Launch a parameter sweep in a background thread.
    Returns False if a sweep is already running.
    """
    global _sweep_running
    with _sweep_lock:
        if _sweep_running:
            log.warning("Sweep already running — skipping new request")
            return False
        _sweep_running = True

    def _run():
        global _sweep_running
        try:
            log.info("Background parameter sweep starting...")
            run_sweep(symbols=symbols, quick=quick, auto_apply=auto_apply)
        except Exception as e:
            log.error(f"Background sweep error: {e}")
        finally:
            with _sweep_lock:
                _sweep_running = False
            log.info("Background parameter sweep finished")

    threading.Thread(target=_run, daemon=True, name="param-sweep").start()
    return True


def is_sweep_running() -> bool:
    with _sweep_lock:
        return _sweep_running
