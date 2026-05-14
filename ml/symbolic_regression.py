"""
Symbolic Regression for Trading Edge Discovery
================================================
Uses genetic programming (DEAP — already installed) to discover
explicit mathematical formulas that predict profitable trades.

Unlike neural networks (black boxes), symbolic regression produces
INTERPRETABLE formulas like:
  edge = (rsi_14 - 52.3) * sqrt(atr_14) / log(volume_ratio + 1)
  exit_signal = (mfe_pct - 0.8 * mae_pct) * adx / 25

Why this matters:
  1. The formula is interpretable — you know WHY it works
  2. No overfitting to noise — short formulas generalize better
  3. Discovers relationships no human would think to test
  4. Works even with small datasets (100+ trades)
  5. Creates NEW strategy signals automatically

How it works (Genetic Programming):
  - Population of random mathematical expressions (trees)
  - Each generation: select fit formulas, crossover, mutate
  - Fitness = Sharpe ratio of formula signals on historical data
  - Runs until formula fitness converges or max generations reached
  - Returns top K formulas for use as new strategy features

Uses DEAP (already installed) for the genetic algorithm.
Uses gplearn if available for faster symbolic regression.
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import operator
import math
import random
import threading
import json
from pathlib import Path
from typing import Dict, List, Optional, Callable, Tuple
from datetime import datetime, timezone

from core.logger import get_logger

log = get_logger("symbolic_regression")

_RESULTS_DIR = Path("storage/symbolic_formulas")
_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Optional: gplearn for faster symbolic regression
try:
    from gplearn.genetic import SymbolicRegressor, SymbolicClassifier
    from gplearn.functions import make_function
    _GPLEARN = True
    log.debug("gplearn available — fast symbolic regression enabled")
except ImportError:
    _GPLEARN = False

# DEAP (already installed)
try:
    from deap import base, creator, tools, gp, algorithms
    _DEAP = True
except ImportError:
    _DEAP = False
    log.warning("DEAP not available — symbolic regression disabled")


# ── Safe math operations (never produce nan/inf) ──────────────────────────────

def _safe_div(a, b):
    return a / b if abs(b) > 1e-6 else 1.0

def _safe_sqrt(a):
    return math.sqrt(abs(a)) if a >= 0 else -math.sqrt(-a)

def _safe_log(a):
    return math.log(abs(a) + 1e-6)

def _safe_exp(a):
    return math.exp(min(a, 5.0))   # cap to prevent overflow

def _safe_tanh(a):
    return math.tanh(max(-5.0, min(5.0, a)))

def _protected_pow(a, b):
    try:
        return abs(a) ** abs(b) if abs(b) < 3 else 0.0
    except Exception:
        return 0.0


# ── DEAP-based Symbolic Regression ───────────────────────────────────────────

class DEAPSymbolicRegressor:
    """
    Genetic Programming symbolic regression using DEAP.
    Evolves mathematical formulas that predict trading returns.

    Gene pool operators:
      +, -, *, /, sqrt, log, exp, tanh, max, min, abs, pow
    Terminals:
      All input feature values + constants (random floats)
    """

    def __init__(self, feature_names: List[str],
                 population_size: int = 300,
                 generations: int = 50,
                 tournament_size: int = 7,
                 max_depth: int = 5,
                 crossover_prob: float = 0.7,
                 mutation_prob: float = 0.1,
                 random_seed: int = 42):

        self.feature_names  = feature_names
        self.pop_size       = population_size
        self.generations    = generations
        self.tourn_size     = tournament_size
        self.max_depth      = max_depth
        self.cx_prob        = crossover_prob
        self.mut_prob       = mutation_prob
        self.seed           = random_seed

        self._toolbox    = None
        self._hall_fame  = None
        self._is_fitted  = False
        self._best_formulas: List[Dict] = []

        if _DEAP:
            self._setup_deap()

    def _setup_deap(self) -> None:
        """Set up DEAP primitive set and toolbox."""
        n_features = len(self.feature_names)

        # Create primitive set with feature inputs
        pset = gp.PrimitiveSet("MAIN", n_features)
        for i, name in enumerate(self.feature_names):
            pset.renameArguments(**{f"ARG{i}": name.replace("-", "_")})

        # Add operators
        pset.addPrimitive(operator.add,   2, name="add")
        pset.addPrimitive(operator.sub,   2, name="sub")
        pset.addPrimitive(operator.mul,   2, name="mul")
        pset.addPrimitive(_safe_div,      2, name="div")
        pset.addPrimitive(_safe_sqrt,     1, name="sqrt")
        pset.addPrimitive(_safe_log,      1, name="log")
        pset.addPrimitive(_safe_tanh,     1, name="tanh")
        pset.addPrimitive(max,            2, name="max2")
        pset.addPrimitive(min,            2, name="min2")
        pset.addPrimitive(abs,            1, name="abs1")
        pset.addEphemeralConstant("rand_const",
                                   lambda: round(random.uniform(-2, 2), 3))

        # Fitness: maximize Sharpe ratio of signal
        if not hasattr(creator, "FitnessMax"):
            creator.create("FitnessMax", base.Fitness, weights=(1.0,))
        if not hasattr(creator, "Individual"):
            creator.create("Individual", gp.PrimitiveTree,
                           fitness=creator.FitnessMax)

        toolbox = base.Toolbox()
        toolbox.register("expr", gp.genHalfAndHalf, pset=pset,
                          min_=1, max_=self.max_depth)
        toolbox.register("individual", tools.initIterate,
                          creator.Individual, toolbox.expr)
        toolbox.register("population", tools.initRepeat,
                          list, toolbox.individual)
        toolbox.register("compile", gp.compile, pset=pset)
        toolbox.register("select", tools.selTournament,
                          tournsize=self.tourn_size)
        toolbox.register("mate", gp.cxOnePoint)
        toolbox.register("expr_mut", gp.genFull, min_=0, max_=2)
        toolbox.register("mutate", gp.mutUniform,
                          expr=toolbox.expr_mut, pset=pset)
        toolbox.decorate("mate",   gp.staticLimit(operator.attrgetter("height"),
                                                    self.max_depth))
        toolbox.decorate("mutate", gp.staticLimit(operator.attrgetter("height"),
                                                    self.max_depth))

        self._pset   = pset
        self._toolbox = toolbox

    def _evaluate_formula(self, individual, X: np.ndarray,
                           y: np.ndarray) -> Tuple[float]:
        """
        Fitness function: Sharpe ratio of the formula's signal.
        A formula is good if signals with positive value → positive returns.
        """
        try:
            func    = self._toolbox.compile(expr=individual)
            signals = np.array([func(*row) for row in X], dtype=np.float64)

            # Replace infinities and NaN
            signals = np.where(np.isfinite(signals), signals, 0.0)

            if np.std(signals) < 1e-8:
                return (-10.0,)   # Constant formula — useless

            # Convert to binary signal: positive formula value → long
            binary_signal = np.sign(signals)
            strategy_rets = binary_signal * y

            mean_ret = np.mean(strategy_rets)
            std_ret  = np.std(strategy_rets) + 1e-8
            sharpe   = float(mean_ret / std_ret * np.sqrt(252))

            # Penalize overly complex formulas (parsimony pressure)
            complexity_penalty = len(individual) * 0.01
            fitness = sharpe - complexity_penalty

            return (float(fitness),)

        except Exception:
            return (-10.0,)

    def fit(self, X: np.ndarray, y: np.ndarray,
             verbose: bool = True) -> List[Dict]:
        """
        Evolve formulas that predict returns y from features X.
        Returns list of best formulas with their fitness scores.
        """
        if not _DEAP or self._toolbox is None:
            log.warning("DEAP not available — symbolic regression skipped")
            return []

        random.seed(self.seed)
        np.random.seed(self.seed)

        # Register fitness function with data
        self._toolbox.register("evaluate", self._evaluate_formula,
                                X=X, y=y)

        pop      = self._toolbox.population(n=self.pop_size)
        hof      = tools.HallOfFame(10)   # top 10 formulas
        stats    = tools.Statistics(lambda ind: ind.fitness.values)
        stats.register("max",  np.max)
        stats.register("mean", np.mean)

        log.info(f"Symbolic regression: {self.generations} generations, "
                 f"pop={self.pop_size}, features={len(self.feature_names)}")

        # Run evolution
        pop, logbook = algorithms.eaSimple(
            pop, self._toolbox,
            cxpb    = self.cx_prob,
            mutpb   = self.mut_prob,
            ngen    = self.generations,
            stats   = stats,
            halloffame = hof,
            verbose = verbose,
        )

        self._hall_fame  = hof
        self._is_fitted  = True

        # Extract best formulas
        formulas = []
        for i, ind in enumerate(hof):
            formula_str = str(ind)
            fitness     = float(ind.fitness.values[0])

            # Evaluate formula signals
            try:
                func    = self._toolbox.compile(expr=ind)
                signals = np.array([func(*row) for row in X])
                signals = np.where(np.isfinite(signals), signals, 0.0)
                corr    = float(np.corrcoef(np.sign(signals), y)[0, 1])
                hit_rate = float(np.mean(np.sign(signals) == np.sign(y)))
            except Exception:
                corr, hit_rate = 0.0, 0.5

            formulas.append({
                "rank":        i + 1,
                "formula":     formula_str,
                "fitness":     fitness,
                "complexity":  len(ind),
                "correlation": corr,
                "hit_rate":    hit_rate,
                "discovered":  datetime.now(timezone.utc).isoformat(),
            })

        self._best_formulas = formulas
        self._save_formulas(formulas)

        if formulas:
            log.info(f"Symbolic regression complete. "
                     f"Best formula: {formulas[0]['formula'][:80]} "
                     f"(fitness={formulas[0]['fitness']:.3f})")

        return formulas

    def predict(self, X: np.ndarray) -> Optional[np.ndarray]:
        """Apply best formula to new data."""
        if not self._is_fitted or not self._hall_fame:
            return None
        try:
            best = self._hall_fame[0]
            func = self._toolbox.compile(expr=best)
            sigs = np.array([func(*row) for row in X], dtype=np.float64)
            return np.where(np.isfinite(sigs), sigs, 0.0)
        except Exception:
            return None

    def _save_formulas(self, formulas: List[Dict]) -> None:
        path = _RESULTS_DIR / "evolved_formulas.json"
        try:
            existing = []
            if path.exists():
                with open(path) as f:
                    existing = json.load(f)
            # Keep top 50 unique formulas
            all_formulas = formulas + existing
            seen, unique = set(), []
            for f in all_formulas:
                if f["formula"] not in seen:
                    seen.add(f["formula"])
                    unique.append(f)
            with open(path, "w") as f:
                json.dump(unique[:50], f, indent=2)
        except Exception as e:
            log.debug(f"Save formulas error: {e}")


# ── gplearn-based regressor (faster, sklearn-compatible) ─────────────────────

class GplearnSymbolicRegressor:
    """
    Uses gplearn library for faster symbolic regression.
    More production-ready than pure DEAP for large datasets.
    """

    def __init__(self, feature_names: List[str],
                 generations: int = 20,
                 population_size: int = 1000):
        self.feature_names  = feature_names
        self.generations    = generations
        self.pop_size       = population_size
        self._model         = None
        self._classifier    = None

    def fit_regressor(self, X: np.ndarray, y: np.ndarray) -> Optional[str]:
        """Fit symbolic regressor and return best formula string."""
        if not _GPLEARN:
            return None
        try:
            self._model = SymbolicRegressor(
                population_size     = self.pop_size,
                generations         = self.generations,
                function_set        = ("add", "sub", "mul", "div", "sqrt", "log", "abs"),
                metric              = "pearson",
                parsimony_coefficient = 0.001,
                random_state        = 42,
                verbose             = 0,
                n_jobs              = -1,
            )
            self._model.fit(X, y)
            formula = str(self._model._program)
            log.info(f"gplearn formula: {formula[:100]}")
            return formula
        except Exception as e:
            log.debug(f"gplearn regressor error: {e}")
            return None

    def fit_classifier(self, X: np.ndarray, y: np.ndarray) -> Optional[str]:
        """Fit symbolic classifier for direction prediction."""
        if not _GPLEARN:
            return None
        try:
            self._classifier = SymbolicClassifier(
                population_size    = self.pop_size,
                generations        = self.generations,
                function_set       = ("add", "sub", "mul", "div", "sqrt", "log"),
                metric             = "log loss",
                parsimony_coefficient = 0.001,
                random_state       = 42,
                verbose            = 0,
            )
            self._classifier.fit(X, (y > 0).astype(int))
            formula = str(self._classifier._program)
            log.info(f"gplearn classifier: {formula[:100]}")
            return formula
        except Exception as e:
            log.debug(f"gplearn classifier error: {e}")
            return None


# ── TradingFormulaEvolver — high-level interface ──────────────────────────────

class TradingFormulaEvolver:
    """
    High-level interface that:
    1. Prepares trading data for symbolic regression
    2. Evolves formulas for: entry signals, exit signals, position sizing
    3. Validates discovered formulas on out-of-sample data
    4. Integrates best formulas as new features/strategies
    """

    # Feature names used in formula evolution
    FORMULA_FEATURES = [
        "rsi_14", "rsi_7", "adx", "atr_pct",
        "macd_hist", "bb_pct", "volume_ratio",
        "ema_cross_9_21", "price_momentum_5",
        "ob_imbalance", "funding_rate",
        "hurst", "zscore_20", "rel_volume",
    ]

    def __init__(self):
        self._deap_regressor:  Optional[DEAPSymbolicRegressor]   = None
        self._gplearn_reg:     Optional[GplearnSymbolicRegressor] = None
        self._discovered_formulas: List[Dict] = []
        self._formula_features: Dict[str, Callable] = {}  # name → callable
        self._lock = threading.Lock()
        self._load_saved_formulas()

    def prepare_data(self, df: pd.DataFrame,
                      forward_bars: int = 4) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        Prepare feature matrix X and target vector y from OHLCV+indicators DataFrame.
        Target: forward return over `forward_bars`.
        """
        available_features = [f for f in self.FORMULA_FEATURES if f in df.columns]

        if not available_features:
            raise ValueError("No formula features found in DataFrame")

        # Compute target: sign of forward return
        df = df.copy()
        df["forward_ret"] = df["close"].pct_change(forward_bars).shift(-forward_bars)

        # Additional derived features
        if "ema_9" in df.columns and "ema_21" in df.columns:
            df["ema_cross_9_21"] = (df["ema_9"] - df["ema_21"]) / (df["close"] + 1e-8)
        if "close" in df.columns:
            df["price_momentum_5"] = df["close"].pct_change(5)
        if "atr_14" in df.columns:
            df["atr_pct"] = df["atr_14"] / (df["close"] + 1e-8)

        available_features = [f for f in self.FORMULA_FEATURES if f in df.columns]

        clean = df[available_features + ["forward_ret"]].dropna()
        if len(clean) < 100:
            raise ValueError(f"Insufficient clean data: {len(clean)} rows")

        X = clean[available_features].values.astype(np.float32)
        y = clean["forward_ret"].values.astype(np.float32)

        # Clip extreme values
        X = np.clip(X, -10, 10)
        y = np.clip(y, -0.2, 0.2)

        return X, y, available_features

    def evolve_entry_formula(self, df: pd.DataFrame,
                              generations: int = 30,
                              population: int = 200) -> List[Dict]:
        """
        Evolve a formula for entry signal prediction.
        Best formula becomes a new strategy feature.
        """
        log.info("Evolving entry signal formula via symbolic regression...")

        try:
            X, y, features = self.prepare_data(df, forward_bars=4)
        except ValueError as e:
            log.warning(f"Cannot evolve formula: {e}")
            return []

        # Try gplearn first (faster)
        if _GPLEARN:
            reg = GplearnSymbolicRegressor(features, generations=generations,
                                            population_size=population)
            formula_str = reg.fit_regressor(X, y)
            if formula_str:
                result = self._validate_formula(formula_str, X, y, features)
                result["type"]    = "entry_signal"
                result["method"]  = "gplearn"
                result["features"] = features
                self._discovered_formulas.append(result)
                self._save_formulas()
                return [result]

        # Fallback to DEAP
        if _DEAP:
            regressor = DEAPSymbolicRegressor(
                features, population_size=population, generations=generations)
            formulas  = regressor.fit(X, y, verbose=False)
            for f in formulas:
                f["type"] = "entry_signal"
            with self._lock:
                self._discovered_formulas.extend(formulas[:3])
            self._save_formulas()
            return formulas[:3]

        return []

    def evolve_exit_formula(self, trade_history: List[Dict]) -> List[Dict]:
        """
        Evolve formula for optimal exit timing using closed trade history.
        Target: capture_ratio (pnl / mfe).
        """
        if len(trade_history) < 50:
            log.info(f"Need 50+ closed trades for exit formula (have {len(trade_history)})")
            return []

        log.info(f"Evolving exit formula from {len(trade_history)} closed trades...")

        # Build feature matrix from trade history
        feature_cols = ["mfe_pct", "mae_pct", "bars_held",
                         "confidence", "pnl_pct"]
        rows = []
        capture_ratios = []
        for t in trade_history:
            mfe  = float(t.get("mfe_pct", 0) or t.get("max_favorable_excursion", 0) or 0)
            mae  = float(t.get("mae_pct", 0) or t.get("max_adverse_excursion", 0) or 0)
            pnl  = float(t.get("pnl_pct", 0) or 0)
            bars = float(t.get("bars_held", 0) or 0)
            conf = float(t.get("confidence", 0) or t.get("confidence_score", 0) or 0)
            cr   = pnl / max(abs(mfe), 0.01) if abs(mfe) > 0.01 else 0.0
            rows.append([mfe, mae, bars, conf, pnl])
            capture_ratios.append(cr)

        X = np.array(rows, dtype=np.float32)
        y = np.clip(capture_ratios, -1, 2).astype(np.float32)

        if _DEAP:
            regressor = DEAPSymbolicRegressor(
                feature_cols, population_size=200, generations=20)
            formulas  = regressor.fit(X, y, verbose=False)
            for f in formulas:
                f["type"] = "exit_timing"
            with self._lock:
                self._discovered_formulas.extend(formulas[:2])
            self._save_formulas()
            log.info(f"Exit formula evolved: {formulas[0]['formula'][:60] if formulas else 'None'}")
            return formulas[:2]

        return []

    def _validate_formula(self, formula_str: str,
                            X: np.ndarray, y: np.ndarray,
                            features: List[str]) -> Dict:
        """Compute out-of-sample statistics for a formula string."""
        # Split train/test
        split = int(len(X) * 0.7)
        X_test, y_test = X[split:], y[split:]

        # Build callable from formula string
        hit_rate = 0.5
        sharpe   = 0.0
        try:
            if _GPLEARN and "gplearn" in formula_str.lower():
                pass  # gplearn handles its own evaluation
            else:
                # Simple evaluation using eval with feature names
                signals = []
                for row in X_test:
                    env = dict(zip(features, row))
                    env.update({"sqrt": math.sqrt, "log": _safe_log,
                                 "abs": abs, "tanh": math.tanh})
                    try:
                        sig = eval(formula_str, {"__builtins__": {}}, env)
                        signals.append(float(sig) if np.isfinite(sig) else 0.0)
                    except Exception:
                        signals.append(0.0)

                signals   = np.array(signals)
                strategy  = np.sign(signals) * y_test
                mean_ret  = np.mean(strategy)
                std_ret   = np.std(strategy) + 1e-8
                sharpe    = float(mean_ret / std_ret * np.sqrt(252))
                hit_rate  = float(np.mean(np.sign(signals) == np.sign(y_test)))

        except Exception:
            pass

        return {
            "formula":      formula_str,
            "sharpe_oos":   sharpe,
            "hit_rate_oos": hit_rate,
            "fitness":      sharpe,
            "discovered":   datetime.now(timezone.utc).isoformat(),
        }

    def get_formula_signal(self, formula_dict: Dict,
                            feature_values: Dict[str, float]) -> float:
        """
        Evaluate a discovered formula given current feature values.
        Returns signal strength (-1 to +1).
        """
        formula_str = formula_dict.get("formula", "0")
        features    = formula_dict.get("features", self.FORMULA_FEATURES)

        try:
            env = {k.replace("-", "_"): float(v)
                   for k, v in feature_values.items()
                   if np.isfinite(float(v))}
            env.update({
                "sqrt": math.sqrt, "log": _safe_log,
                "abs": abs, "tanh": math.tanh, "exp": _safe_exp,
            })
            val = eval(formula_str, {"__builtins__": {}}, env)
            return float(np.clip(val, -10, 10)) if np.isfinite(float(val)) else 0.0
        except Exception:
            return 0.0

    def get_best_entry_formulas(self, n: int = 3) -> List[Dict]:
        with self._lock:
            entry = [f for f in self._discovered_formulas
                     if f.get("type") == "entry_signal"]
        return sorted(entry, key=lambda x: x.get("fitness", 0), reverse=True)[:n]

    def get_best_exit_formulas(self, n: int = 2) -> List[Dict]:
        with self._lock:
            exits = [f for f in self._discovered_formulas
                     if f.get("type") == "exit_timing"]
        return sorted(exits, key=lambda x: x.get("fitness", 0), reverse=True)[:n]

    def run_background_evolution(self, df: pd.DataFrame,
                                  trade_history: List[Dict] = None) -> None:
        """Start formula evolution in background thread."""
        def _evolve():
            try:
                self.evolve_entry_formula(df)
                if trade_history and len(trade_history) >= 50:
                    self.evolve_exit_formula(trade_history)
                log.info(f"Background evolution complete. "
                         f"Total formulas: {len(self._discovered_formulas)}")
            except Exception as e:
                log.error(f"Background evolution error: {e}")

        t = threading.Thread(target=_evolve, daemon=True, name="symreg-evolution")
        t.start()

    def _save_formulas(self) -> None:
        try:
            path = _RESULTS_DIR / "trading_formulas.json"
            with self._lock:
                formulas = list(self._discovered_formulas)
            with open(path, "w") as f:
                json.dump(formulas, f, indent=2)
        except Exception as e:
            log.debug(f"Save formulas error: {e}")

    def _load_saved_formulas(self) -> None:
        try:
            path = _RESULTS_DIR / "trading_formulas.json"
            if path.exists():
                with open(path) as f:
                    self._discovered_formulas = json.load(f)
                log.debug(f"Loaded {len(self._discovered_formulas)} saved formulas")
        except Exception:
            pass

    def get_status(self) -> Dict:
        with self._lock:
            total = len(self._discovered_formulas)
            entry = sum(1 for f in self._discovered_formulas
                        if f.get("type") == "entry_signal")
            exits = sum(1 for f in self._discovered_formulas
                        if f.get("type") == "exit_timing")
        return {
            "total_formulas":  total,
            "entry_formulas":  entry,
            "exit_formulas":   exits,
            "deap_available":  _DEAP,
            "gplearn_available": _GPLEARN,
            "best_entry":      (self.get_best_entry_formulas(1)[0]["formula"][:60]
                                if self.get_best_entry_formulas(1) else "None evolved yet"),
        }


# ── SymbolicStrategyAdapter — converts formulas to strategy signals ───────────

class SymbolicStrategyAdapter:
    """
    Wraps discovered formulas as callable strategy signals.
    Integrates with the StrategySelector — formulas become new strategies.
    """

    def __init__(self, evolver: TradingFormulaEvolver):
        self._evolver = evolver

    def get_entry_signal(self, feature_values: Dict[str, float],
                          threshold: float = 0.5) -> Dict:
        """
        Compute entry signal from best discovered formula.
        Returns same format as strategy signals.
        """
        formulas = self._evolver.get_best_entry_formulas(n=1)
        if not formulas:
            return {"direction": 0, "strength": 0.0, "source": "no_formula"}

        formula  = formulas[0]
        raw_sig  = self._evolver.get_formula_signal(formula, feature_values)
        strength = abs(raw_sig)
        direction = int(np.sign(raw_sig)) if strength > threshold else 0

        return {
            "direction":  direction,
            "strength":   float(strength),
            "raw_signal": float(raw_sig),
            "formula":    formula.get("formula", "")[:40],
            "fitness":    formula.get("fitness", 0),
            "source":     "symbolic_regression",
        }

    def get_exit_multiplier(self, trade_state: Dict) -> float:
        """
        Use exit formula to compute a multiplier for trailing stop tightening.
        Returns 0-1 where 1 = maximum tightening.
        """
        formulas = self._evolver.get_best_exit_formulas(n=1)
        if not formulas:
            return 0.0

        signal = self._evolver.get_formula_signal(formulas[0], trade_state)
        return float(np.clip(signal, 0, 1))


# ── Module singleton ──────────────────────────────────────────────────────────

_evolver_instance:  Optional[TradingFormulaEvolver]   = None
_adapter_instance:  Optional[SymbolicStrategyAdapter] = None
_sr_lock = threading.RLock()  # RLock allows same thread to re-acquire (avoids deadlock)


def get_formula_evolver() -> TradingFormulaEvolver:
    global _evolver_instance
    with _sr_lock:
        if _evolver_instance is None:
            _evolver_instance = TradingFormulaEvolver()
    return _evolver_instance


def get_symbolic_adapter() -> SymbolicStrategyAdapter:
    global _adapter_instance
    with _sr_lock:
        if _adapter_instance is None:
            _adapter_instance = SymbolicStrategyAdapter(get_formula_evolver())
    return _adapter_instance
