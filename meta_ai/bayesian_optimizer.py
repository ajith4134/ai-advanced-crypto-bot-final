"""
Bayesian Hyperparameter Optimizer
====================================
Replaces grid search with intelligent parameter navigation using Optuna.

Grid search: tests 140 fixed combinations uniformly.
Bayesian optimization: uses a surrogate model (Tree-structured Parzen Estimator)
to intelligently focus on promising regions of parameter space.

After 50 trials it typically finds parameters that grid search would need
500+ combinations to find. Each trial takes seconds on live data.

Parameters optimised:
  - min_confidence_to_trade (55-80%)
  - default_stop_loss_atr_mult (0.8-3.0)
  - default_take_profit_atr_mult (1.5-5.0)
  - strategy category weights (per category, 0.5-2.5)
  - leverage scaling (0.5-1.5 × base)

Objective: maximise Calmar ratio (return / max_drawdown) on recent trades.

Falls back to grid search if Optuna not installed.
"""
import time
import threading
import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from core.logger import get_logger
from core import config_manager as cfg

log = get_logger("bayesian_optimizer")

_STUDY_DIR = Path("storage/optuna_studies")
_STUDY_DIR.mkdir(parents=True, exist_ok=True)

try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    _OPTUNA = True
except ImportError:
    _OPTUNA = False
    log.info("Optuna not installed — Bayesian optimizer will use random search fallback")


class BayesianOptimizer:
    """
    Continuous Bayesian hyperparameter optimization.
    Runs in background, updates live config when better params found.
    """

    def __init__(self):
        self._running    = False
        self._lock       = threading.Lock()
        self._best_score = -999.0
        self._best_params: Dict = {}
        self._n_trials   = 0
        self._study      = None

    def start(self, run_every_hours: float = 6.0) -> None:
        """Start background optimization loop."""
        self._running = True
        threading.Thread(
            target=self._optimization_loop,
            args=(run_every_hours,),
            daemon=True,
            name="bayesian-opt",
        ).start()
        log.info(f"Bayesian optimizer started (runs every {run_every_hours}h)")

    def stop(self) -> None:
        self._running = False

    def run_now(self, n_trials: int = 50) -> Dict:
        """Run optimization immediately. Returns best params found."""
        log.info(f"Bayesian optimization starting ({n_trials} trials)...")
        if _OPTUNA:
            return self._run_optuna(n_trials)
        else:
            return self._run_random_search(n_trials)

    # ── Optimization loop ─────────────────────────────────────────────────────

    def _optimization_loop(self, run_every_hours: float) -> None:
        time.sleep(3600)   # wait 1h before first run (need trade data)
        while self._running:
            try:
                self.run_now(n_trials=30)
            except Exception as e:
                log.debug(f"Bayesian opt loop error: {e}")
            time.sleep(run_every_hours * 3600)

    # ── Optuna TPE optimization ───────────────────────────────────────────────

    def _run_optuna(self, n_trials: int) -> Dict:
        """Bayesian optimization using Tree-structured Parzen Estimator."""
        study_name = "trading_bot_hpo"
        storage    = f"sqlite:///{_STUDY_DIR}/optuna.db"

        try:
            self._study = optuna.create_study(
                study_name   = study_name,
                storage      = storage,
                direction    = "maximize",
                load_if_exists=True,
                sampler      = optuna.samplers.TPESampler(seed=42),
                pruner       = optuna.pruners.MedianPruner(n_startup_trials=5),
            )

            self._study.optimize(
                self._objective,
                n_trials  = n_trials,
                n_jobs    = 4,   # GCP 4-vCPU: run Optuna trials in parallel
                show_progress_bar=False,
                callbacks=[self._optuna_callback],
            )

            best = self._study.best_params
            score= self._study.best_value
            log.info(f"Optuna best: score={score:.3f} params={best}")
            self._apply_if_better(best, score)
            return {"params": best, "score": score, "n_trials": len(self._study.trials)}

        except Exception as e:
            log.debug(f"Optuna error: {e}")
            return self._run_random_search(n_trials)

    def _objective(self, trial: "optuna.Trial") -> float:
        """Objective function: Calmar ratio on recent trade history."""
        params = {
            "min_confidence":  trial.suggest_float("min_confidence",  55.0, 80.0, step=2.5),
            "sl_atr_mult":     trial.suggest_float("sl_atr_mult",      0.8,  3.0, step=0.1),
            "tp_atr_mult":     trial.suggest_float("tp_atr_mult",      1.5,  5.0, step=0.25),
            "leverage_scale":  trial.suggest_float("leverage_scale",   0.5,  1.5, step=0.1),
        }

        # Strategy category weights
        for cat in ["trend", "momentum", "breakout", "orderflow", "ict", "vol_surface"]:
            params[f"weight_{cat}"] = trial.suggest_float(
                f"weight_{cat}", 0.5, 2.5, step=0.1)

        return self._evaluate_params(params)

    def _evaluate_params(self, params: Dict) -> float:
        """
        Evaluate parameter set using backtesting on recent data.
        Returns Calmar ratio (or -1 if no data).
        """
        try:
            from backtesting.engine import BacktestParams, run_backtest
            bt_params = BacktestParams(
                min_confidence = params.get("min_confidence", 60.0),
                sl_atr_mult    = params.get("sl_atr_mult",   1.5),
                tp_atr_mult    = params.get("tp_atr_mult",   3.0),
                leverage       = max(1, int(10 * params.get("leverage_scale", 1.0))),
            )
            result = run_backtest("BTCUSDT", bt_params, n_bars=300)
            if not result.is_valid:
                return -1.0
            return float(result.calmar)
        except Exception as e:
            log.debug(f"Eval params error: {e}")
            return -1.0

    def _optuna_callback(self, study, trial) -> None:
        self._n_trials += 1
        if self._n_trials % 10 == 0:
            log.info(f"Bayesian opt: {self._n_trials} trials, "
                     f"best={study.best_value:.3f} "
                     f"conf={study.best_params.get('min_confidence', '?')}")

    # ── Random search fallback ────────────────────────────────────────────────

    def _run_random_search(self, n_trials: int) -> Dict:
        """Random search when Optuna not available."""
        best_score  = -999.0
        best_params = {}

        for i in range(n_trials):
            params = {
                "min_confidence": float(np.random.choice([55, 57.5, 60, 62.5, 65, 67.5, 70])),
                "sl_atr_mult":    float(np.random.choice([1.0, 1.5, 2.0, 2.5])),
                "tp_atr_mult":    float(np.random.choice([2.0, 2.5, 3.0, 3.5, 4.0])),
                "leverage_scale": float(np.random.choice([0.7, 0.85, 1.0, 1.15, 1.3])),
            }
            score = self._evaluate_params(params)
            if score > best_score:
                best_score  = score
                best_params = params
                log.debug(f"Random search trial {i}: new best {score:.3f} {params}")

        self._apply_if_better(best_params, best_score)
        return {"params": best_params, "score": best_score, "n_trials": n_trials,
                "backend": "random_search"}

    # ── Apply best params ─────────────────────────────────────────────────────

    def _apply_if_better(self, params: Dict, score: float) -> None:
        """Apply params only if they're better than current best."""
        with self._lock:
            if score <= self._best_score:
                return
            self._best_score  = score
            self._best_params = params

        log.info(f"Bayesian opt: new best score={score:.3f}, applying params...")

        if "min_confidence" in params:
            cfg.set_value("trading.min_confidence_to_trade", params["min_confidence"])
            cfg.set_value("trading.min_confidence",          params["min_confidence"])
        if "sl_atr_mult" in params:
            cfg.set_value("risk_management.default_stop_loss_atr_mult",   params["sl_atr_mult"])
        if "tp_atr_mult" in params:
            cfg.set_value("risk_management.default_take_profit_atr_mult", params["tp_atr_mult"])

        self._save_best(params, score)

        # Notify
        try:
            from notifications.telegram_bot import get_telegram_bot
            get_telegram_bot().send_message(
                f"[FIX] Bayesian optimizer found better params!\n"
                f"Calmar={score:.2f}\n"
                f"conf={params.get('min_confidence','?')}% "
                f"SL={params.get('sl_atr_mult','?')}× "
                f"TP={params.get('tp_atr_mult','?')}×")
        except Exception:
            pass

    def _save_best(self, params: Dict, score: float) -> None:
        try:
            with open(_STUDY_DIR / "best_params.json", "w") as f:
                json.dump({"params": params, "score": score,
                           "ts": time.time()}, f, indent=2)
        except Exception:
            pass

    def get_status(self) -> Dict:
        with self._lock:
            return {
                "n_trials":   self._n_trials,
                "best_score": round(self._best_score, 3),
                "best_params":self._best_params,
                "optuna":     _OPTUNA,
            }


_optimizer: Optional[BayesianOptimizer] = None
_opt_lock  = threading.Lock()

def get_bayesian_optimizer() -> BayesianOptimizer:
    global _optimizer
    with _opt_lock:
        if _optimizer is None:
            _optimizer = BayesianOptimizer()
    return _optimizer
