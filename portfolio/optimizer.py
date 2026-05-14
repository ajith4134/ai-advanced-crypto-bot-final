"""
Portfolio Optimizer — allocates capital across multiple symbols using advanced
portfolio theory methods:

  1. Hierarchical Risk Parity (HRP) — PyPortfolioOpt / custom
  2. Black-Litterman with AI-generated views
  3. Mean-Variance Optimization (MVO / Markowitz)
  4. Risk Parity (Equal Risk Contribution)
  5. Minimum Variance portfolio
  6. Maximum Sharpe Ratio portfolio
  7. Kelly Criterion multi-asset extension

The optimizer runs periodically (every N hours) and advises the trading engine
on capital allocations per symbol. It also tracks rolling correlations to
feed into the risk manager's correlation filter.
"""

import numpy as np
import pandas as pd
import json
import threading
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple
from pathlib import Path

from core.logger import get_logger
from core import config_manager as cfg
from data.market_data import get_ohlcv
from database.db_manager import get_trade_stats

log = get_logger("portfolio_optimizer")

# Optional heavy imports with graceful fallback
try:
    from pypfopt import (
        EfficientFrontier, HRPOpt, BlackLittermanModel,
        expected_returns, risk_models, objective_functions,
        CovarianceShrinkage,
    )
    from pypfopt.black_litterman import market_implied_risk_aversion
    _PYPFOPT = True
except ImportError:
    _PYPFOPT = False
    log.warning("PyPortfolioOpt not installed — using fallback equal-weight allocation")

try:
    import riskfolio as rp
    _RISKFOLIO = True
except ImportError:
    _RISKFOLIO = False


class PortfolioOptimizer:
    """
    Computes optimal capital allocations across active trading symbols.
    Runs asynchronously and provides allocations to the trading engine.
    """

    def __init__(self):
        self._lock              = threading.Lock()
        self._allocations: Dict[str, float] = {}   # symbol → fraction of capital
        self._correlation_matrix: Optional[pd.DataFrame] = None
        self._last_optimized:    Optional[datetime] = None
        self._running           = False
        self._thread:           Optional[threading.Thread] = None

        self._optimize_interval_hours = cfg.get("portfolio.optimize_interval_hours", 4)
        self._lookback_days   = cfg.get("portfolio.lookback_days", 60)
        self._min_symbols     = cfg.get("portfolio.min_symbols_for_optimization", 5)
        self._risk_aversion   = cfg.get("portfolio.risk_aversion", 1.0)
        self._max_weight      = cfg.get("portfolio.max_single_weight", 0.25)  # 25% per symbol
        self._method          = cfg.get("portfolio.method", "hrp")   # hrp/bl/mvo/rp/min_var/max_sharpe

        self._storage_path = Path(cfg.get("storage.optimizer_path", "storage/portfolio"))
        self._storage_path.mkdir(parents=True, exist_ok=True)

    # ── Public API ─────────────────────────────────────────────────────────────

    def start(self) -> None:
        self._running = True
        self._thread = threading.Thread(
            target=self._optimize_loop, daemon=True, name="portfolio_optimizer")
        self._thread.start()
        log.info("Portfolio optimizer started")

    def stop(self) -> None:
        self._running = False

    def get_allocation(self, symbol: str, default: float = 0.10) -> float:
        """Returns the fraction of total capital allocated to this symbol."""
        with self._lock:
            return self._allocations.get(symbol, default)

    def get_all_allocations(self) -> Dict[str, float]:
        with self._lock:
            return dict(self._allocations)

    def get_correlation_matrix(self) -> Optional[pd.DataFrame]:
        with self._lock:
            return self._correlation_matrix.copy() if self._correlation_matrix is not None else None

    def force_optimize(self, symbols: List[str]) -> Dict[str, float]:
        """Synchronously run optimization for given symbols and return weights."""
        return self._run_optimization(symbols)

    def get_status(self) -> Dict:
        with self._lock:
            return {
                "method":         self._method,
                "last_optimized": self._last_optimized.isoformat() if self._last_optimized else None,
                "num_symbols":    len(self._allocations),
                "allocations":    dict(self._allocations),
            }

    # ── Optimization loop ──────────────────────────────────────────────────────

    def _optimize_loop(self) -> None:
        import time
        while self._running:
            try:
                # Get currently active symbols from scanner
                from trading.scanner import SymbolScanner
                symbols = self._get_active_symbols()
                if len(symbols) >= self._min_symbols:
                    self._run_optimization(symbols)
            except Exception as e:
                log.error(f"Portfolio optimization error: {e}", exc_info=True)
            time.sleep(self._optimize_interval_hours * 3600)

    def _get_active_symbols(self) -> List[str]:
        """Get symbols currently being traded or scanned."""
        try:
            from database.db_manager import get_open_trades
            open_trades = get_open_trades()
            symbols = list({t["symbol"] for t in open_trades})
            # Also get top scanner symbols
            try:
                from trading.scanner import SymbolScanner
                # Use module-level singleton if available
                import importlib, sys
                if "trading.paper_trader" in sys.modules:
                    pt = sys.modules["trading.paper_trader"]
                    scanner = getattr(pt, "_scanner_instance", None)
                    if scanner:
                        top = scanner.get_top_symbols(20)
                        symbols += [s.symbol for s in top]
            except Exception:
                pass
            return list(set(symbols))
        except Exception:
            return []

    # ── Core optimization ──────────────────────────────────────────────────────

    def _run_optimization(self, symbols: List[str]) -> Dict[str, float]:
        log.info(f"Running portfolio optimization ({self._method}) for {len(symbols)} symbols")

        # Fetch price history
        prices_df = self._fetch_price_matrix(symbols)
        if prices_df is None or len(prices_df) < 30:
            log.warning("Not enough price history for optimization — using equal weights")
            equal = {s: 1.0 / len(symbols) for s in symbols}
            with self._lock:
                self._allocations = equal
            return equal

        # Compute returns
        returns_df = prices_df.pct_change().dropna()

        # Compute correlation matrix
        corr = returns_df.corr()
        with self._lock:
            self._correlation_matrix = corr

        # Select method
        weights = {}
        try:
            if self._method == "hrp" and _PYPFOPT:
                weights = self._hrp(returns_df)
            elif self._method == "bl" and _PYPFOPT:
                weights = self._black_litterman(prices_df, returns_df)
            elif self._method == "mvo" and _PYPFOPT:
                weights = self._max_sharpe(prices_df)
            elif self._method == "min_var" and _PYPFOPT:
                weights = self._min_variance(prices_df)
            elif self._method == "rp":
                weights = self._risk_parity(returns_df)
            else:
                weights = self._hrp_fallback(returns_df) if not _PYPFOPT else self._hrp(returns_df)
        except Exception as e:
            log.warning(f"Optimization method {self._method} failed: {e} — using risk parity fallback")
            weights = self._risk_parity(returns_df)

        # Apply max weight constraint
        weights = self._apply_constraints(weights)

        with self._lock:
            self._allocations = weights
            self._last_optimized = datetime.now(timezone.utc)

        self._save_allocations(weights)

        log.info(f"Portfolio optimization complete. Top weights: "
                 f"{sorted(weights.items(), key=lambda x: -x[1])[:5]}")
        return weights

    # ── Method implementations ─────────────────────────────────────────────────

    def _hrp(self, returns_df: pd.DataFrame) -> Dict[str, float]:
        """Hierarchical Risk Parity via PyPortfolioOpt."""
        hrp = HRPOpt(returns_df)
        hrp.optimize()
        weights = hrp.clean_weights()
        return {k: float(v) for k, v in weights.items() if float(v) > 0.001}

    def _hrp_fallback(self, returns_df: pd.DataFrame) -> Dict[str, float]:
        """
        Pure-Python HRP when PyPortfolioOpt is unavailable.
        Based on López de Prado (2016).
        """
        from scipy.cluster.hierarchy import linkage, dendrogram, leaves_list
        from scipy.spatial.distance import squareform

        corr = returns_df.corr().values
        np.fill_diagonal(corr, 1.0)
        corr = np.clip(corr, -1, 1)

        dist = np.sqrt(0.5 * (1 - corr))
        np.fill_diagonal(dist, 0)

        condensed = squareform(dist)
        Z = linkage(condensed, method="single")
        order = leaves_list(Z)

        symbols = list(returns_df.columns)
        cov = returns_df.cov().values

        # Recursive bisection
        weights_arr = self._hrp_recursive_bisection(cov, order)
        return {symbols[i]: float(weights_arr[i]) for i in range(len(symbols))}

    def _hrp_recursive_bisection(self, cov: np.ndarray, items: list) -> np.ndarray:
        """Recursive bisection step for HRP."""
        n = len(items)
        weights = np.ones(n)
        if n <= 1:
            return weights

        def cluster_var(idx):
            sub_cov = cov[np.ix_(idx, idx)]
            inv_var = 1.0 / np.diag(sub_cov).clip(1e-10)
            w = inv_var / inv_var.sum()
            return float(w @ sub_cov @ w)

        def recursive(indices):
            if len(indices) <= 1:
                return
            half = len(indices) // 2
            left, right = indices[:half], indices[half:]

            # Map to original indices
            left_orig = [items[i] for i in left]
            right_orig = [items[i] for i in right]

            v_left  = cluster_var(left_orig)
            v_right = cluster_var(right_orig)

            total = v_left + v_right
            alpha = 1 - v_left / total if total > 0 else 0.5

            weights[left]  *= alpha
            weights[right] *= (1 - alpha)

            recursive(left)
            recursive(right)

        idx_arr = list(range(n))
        recursive(idx_arr)
        weights /= weights.sum()
        return weights

    def _black_litterman(self, prices_df: pd.DataFrame,
                          returns_df: pd.DataFrame) -> Dict[str, float]:
        """Black-Litterman with AI-generated views from win rates."""
        mu = expected_returns.mean_historical_return(prices_df)
        S  = CovarianceShrinkage(prices_df).ledoit_wolf()

        # Generate views from trade performance stats
        views = {}
        confidences = []
        for symbol in prices_df.columns:
            try:
                stats = get_trade_stats(symbol=symbol)
                if stats["total"] >= 5:
                    wr = stats["win_rate"]
                    avg_ret = stats.get("avg_win_pct", 0.01)
                    # View: expected return = scaled by win rate
                    view_return = avg_ret * (wr - 0.5) * 2  # range: -avg_ret to +avg_ret
                    views[symbol] = view_return / 100.0
                    confidences.append(min(0.95, max(0.05, wr)))
            except Exception:
                pass

        if len(views) < 2:
            return self._max_sharpe(prices_df)

        view_symbols = list(views.keys())
        P = pd.DataFrame(0.0, index=range(len(view_symbols)), columns=prices_df.columns)
        q = []
        for i, sym in enumerate(view_symbols):
            P.loc[i, sym] = 1.0
            q.append(views[sym])

        bl = BlackLittermanModel(S, pi=mu, P=P.values, Q=np.array(q),
                                  omega="idzorek", view_confidences=confidences)
        ret_bl = bl.bl_returns()
        S_bl   = bl.bl_cov()

        ef = EfficientFrontier(ret_bl, S_bl)
        ef.add_objective(objective_functions.L2_reg, gamma=0.1)
        ef.max_sharpe(risk_free_rate=0.02)
        weights = ef.clean_weights()
        return {k: float(v) for k, v in weights.items() if float(v) > 0.001}

    def _max_sharpe(self, prices_df: pd.DataFrame) -> Dict[str, float]:
        mu = expected_returns.mean_historical_return(prices_df)
        S  = CovarianceShrinkage(prices_df).ledoit_wolf()
        ef = EfficientFrontier(mu, S)
        ef.add_objective(objective_functions.L2_reg, gamma=0.1)
        ef.max_sharpe(risk_free_rate=0.02)
        weights = ef.clean_weights()
        return {k: float(v) for k, v in weights.items() if float(v) > 0.001}

    def _min_variance(self, prices_df: pd.DataFrame) -> Dict[str, float]:
        mu = expected_returns.mean_historical_return(prices_df)
        S  = CovarianceShrinkage(prices_df).ledoit_wolf()
        ef = EfficientFrontier(mu, S)
        ef.min_volatility()
        weights = ef.clean_weights()
        return {k: float(v) for k, v in weights.items() if float(v) > 0.001}

    def _risk_parity(self, returns_df: pd.DataFrame) -> Dict[str, float]:
        """
        Equal Risk Contribution portfolio.
        Each asset contributes equally to total portfolio variance.
        Uses iterative optimization.
        """
        from scipy.optimize import minimize

        cov = returns_df.cov().values
        n = len(returns_df.columns)
        symbols = list(returns_df.columns)

        def portfolio_variance(w):
            return float(w @ cov @ w)

        def risk_contributions(w):
            port_var = portfolio_variance(w)
            if port_var < 1e-12:
                return np.ones(n) / n
            marginal = cov @ w
            rc = w * marginal / port_var
            return rc

        def objective(w):
            rc = risk_contributions(w)
            target = np.ones(n) / n
            return float(np.sum((rc - target) ** 2))

        w0 = np.ones(n) / n
        bounds = [(0.001, self._max_weight)] * n
        constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]

        result = minimize(objective, w0, method="SLSQP",
                          bounds=bounds, constraints=constraints,
                          options={"maxiter": 500, "ftol": 1e-9})

        if result.success:
            w = result.x
            w = np.clip(w, 0, self._max_weight)
            w /= w.sum()
            return {symbols[i]: float(w[i]) for i in range(n)}
        else:
            return {s: 1.0 / n for s in symbols}

    def _kelly_multi_asset(self, returns_df: pd.DataFrame) -> Dict[str, float]:
        """
        Continuous Kelly Criterion for multi-asset portfolio.
        f* = Σ^-1 * mu (scaled to unit sum, capped at max_weight)
        """
        mu = returns_df.mean().values
        cov = returns_df.cov().values
        symbols = list(returns_df.columns)
        n = len(symbols)

        try:
            cov_inv = np.linalg.pinv(cov)
            kelly_f = cov_inv @ mu
            kelly_f = np.clip(kelly_f, 0, None)
            if kelly_f.sum() > 0:
                kelly_f /= kelly_f.sum()
            else:
                kelly_f = np.ones(n) / n
        except Exception:
            kelly_f = np.ones(n) / n

        return {symbols[i]: float(kelly_f[i]) for i in range(n)}

    # ── Helpers ────────────────────────────────────────────────────────────────

    def _apply_constraints(self, weights: Dict[str, float]) -> Dict[str, float]:
        """Apply max weight per asset and re-normalize."""
        w = dict(weights)
        # Cap
        for k in w:
            w[k] = min(w[k], self._max_weight)
        # Normalize
        total = sum(w.values())
        if total > 0:
            w = {k: v / total for k, v in w.items()}
        return w

    def _fetch_price_matrix(self, symbols: List[str]) -> Optional[pd.DataFrame]:
        """Fetch daily close prices for all symbols and align into a DataFrame."""
        lookback = self._lookback_days
        price_series = {}

        for sym in symbols:
            try:
                df = get_ohlcv(sym, "1d", limit=lookback + 5, futures=True)
                if df is not None and len(df) >= 20:
                    df = df.set_index("timestamp") if "timestamp" in df.columns else df
                    price_series[sym] = df["close"].astype(float)
            except Exception as e:
                log.debug(f"Price fetch failed for {sym}: {e}")

        if len(price_series) < 2:
            return None

        prices_df = pd.DataFrame(price_series)
        prices_df = prices_df.dropna(how="all").ffill().dropna()
        return prices_df

    def _save_allocations(self, weights: Dict[str, float]) -> None:
        try:
            out = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "method":    self._method,
                "weights":   weights,
            }
            path = self._storage_path / "latest_allocation.json"
            with open(path, "w") as f:
                json.dump(out, f, indent=2)
        except Exception as e:
            log.debug(f"Failed to save allocations: {e}")

    def load_saved_allocations(self) -> Dict[str, float]:
        """Load last saved allocations on startup."""
        try:
            path = self._storage_path / "latest_allocation.json"
            if path.exists():
                with open(path) as f:
                    data = json.load(f)
                weights = data.get("weights", {})
                with self._lock:
                    self._allocations = weights
                return weights
        except Exception:
            pass
        return {}

    # ── Correlation analysis ───────────────────────────────────────────────────

    def get_highly_correlated_pairs(self, threshold: float = 0.80) -> List[Tuple[str, str, float]]:
        """
        Returns pairs of symbols with correlation > threshold.
        Used by RiskManager to enforce correlation limits.
        """
        with self._lock:
            corr = self._correlation_matrix
        if corr is None:
            return []

        pairs = []
        symbols = list(corr.columns)
        for i in range(len(symbols)):
            for j in range(i + 1, len(symbols)):
                c = float(corr.iloc[i, j])
                if abs(c) >= threshold:
                    pairs.append((symbols[i], symbols[j], c))
        return sorted(pairs, key=lambda x: -abs(x[2]))

    def compute_portfolio_metrics(self, weights: Dict[str, float],
                                   returns_df: pd.DataFrame) -> Dict:
        """Compute Sharpe, Sortino, max drawdown for a given allocation."""
        try:
            w = np.array([weights.get(s, 0) for s in returns_df.columns])
            w /= w.sum() if w.sum() > 0 else 1

            port_returns = returns_df.values @ w
            excess = port_returns - 0.02 / 252  # daily risk-free rate

            sharpe  = float(np.sqrt(252) * np.mean(excess) / np.std(excess)) if np.std(excess) > 0 else 0
            neg     = excess[excess < 0]
            sortino = float(np.sqrt(252) * np.mean(excess) / np.std(neg)) if len(neg) > 0 and np.std(neg) > 0 else 0
            cum     = np.cumprod(1 + port_returns)
            dd      = float(np.min(cum / np.maximum.accumulate(cum) - 1))

            return {
                "sharpe":       round(sharpe, 3),
                "sortino":      round(sortino, 3),
                "max_drawdown": round(dd * 100, 2),
                "annual_vol":   round(float(np.std(port_returns) * np.sqrt(252)) * 100, 2),
                "annual_return": round(float(np.mean(port_returns) * 252) * 100, 2),
            }
        except Exception as e:
            log.debug(f"Portfolio metrics error: {e}")
            return {}
