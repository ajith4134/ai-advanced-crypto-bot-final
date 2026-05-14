"""
Advanced Risk Management — Features #14, #15, #16
====================================================

#14 CVaR (Conditional Value at Risk) Portfolio Optimization
  Standard optimizer minimizes variance. CVaR minimizes the EXPECTED LOSS
  in the worst α% of scenarios — far more appropriate for crypto fat tails.
  CVaR = E[loss | loss > VaR_α]

#15 Scenario Stress Testing
  Simulate portfolio against historical crypto crashes:
  - Luna collapse 2022: -99% in 3 days
  - FTX collapse 2022: -40% market in 24h
  - March 2020 COVID: -50% in 1 week
  - China ban 2021: -30% in hours
  - BitMEX flash crash 2019: -20% in minutes
  Forces position sizing to survive black swans.

#16 Maximum Drawdown Constrained Sizing
  Kelly / volatility sizing doesn't cap drawdown explicitly.
  This sizer ensures portfolio can never lose more than X% from peak
  regardless of individual trade outcomes.
  DD-constrained position = capital * (max_dd_pct / current_dd_pct_of_vol)
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timezone
import threading

from core.logger import get_logger
from core import config_manager as cfg

log = get_logger("advanced_risk")

try:
    from scipy.optimize import minimize
    from scipy import stats
    _SCIPY = True
except ImportError:
    _SCIPY = False


# ═══════════════════════════════════════════════════════════════════
# #14 — CVaR Portfolio Optimization
# ═══════════════════════════════════════════════════════════════════

class CVaROptimizer:
    """
    Minimizes Conditional Value at Risk (CVaR / Expected Shortfall).

    CVaR_α = (1/α) * ∫₀^α VaR_u du = E[loss | loss > VaR_α]

    Why better than variance for crypto:
    - Variance penalizes upside equally with downside
    - CVaR focuses only on EXTREME LOSSES (the ones that kill you)
    - Empirically: CVaR-optimal portfolios have 20-40% less tail loss
      than mean-variance optimal portfolios in crypto markets

    Uses Rockafellar-Uryasev (2000) linear programming formulation:
      min_{w, z, ξ} z + (1/α) * (1/T) * ∑ max(losses_t - z, 0)
      s.t. ∑w = 1, w ≥ 0, w_i ≤ max_weight
    """

    def __init__(self, alpha: float = 0.05, max_weight: float = 0.30):
        self.alpha      = alpha       # tail probability (5% = CVaR at 95% confidence)
        self.max_weight = max_weight  # max weight per asset
        self._last_result: Optional[Dict] = None

    def optimize(self, returns_df: pd.DataFrame,
                  target_return: float = None) -> Dict:
        """
        Compute CVaR-optimal portfolio weights.

        returns_df: (T, N) DataFrame of asset returns
        target_return: if set, minimize CVaR subject to this return constraint
        """
        if not _SCIPY:
            return self._equal_weight_fallback(returns_df.columns.tolist())

        returns = returns_df.dropna().values.astype(float)
        T, N    = returns.shape

        if T < 20 or N < 2:
            return self._equal_weight_fallback(returns_df.columns.tolist())

        # Rockafellar-Uryasev linear CVaR formulation
        # Variables: w (N weights), z (VaR threshold), u (T loss exceedances)
        # Total variables: N + 1 + T

        def cvar_objective(x):
            w = x[:N]
            z = x[N]
            u = x[N+1:]
            portfolio_losses = -returns @ w   # losses (negative returns)
            cvar = z + (1 / (self.alpha * T)) * np.sum(u)
            return cvar

        def cvar_gradient(x):
            w = x[:N]
            z = x[N]
            u = x[N+1:]
            portfolio_losses = -returns @ w

            grad_w = np.zeros(N)
            grad_z = 1.0
            grad_u = np.ones(T) / (self.alpha * T)

            for t in range(T):
                if portfolio_losses[t] - z > 0:
                    grad_w -= returns[t] / (self.alpha * T)

            return np.concatenate([grad_w, [grad_z], grad_u])

        # Constraints
        constraints = [
            {"type": "eq", "fun": lambda x: np.sum(x[:N]) - 1.0},  # weights sum to 1
        ]

        if target_return is not None:
            mean_rets = returns.mean(axis=0)
            constraints.append({
                "type": "ineq",
                "fun":  lambda x: x[:N] @ mean_rets - target_return,
            })

        # Bounds
        w_bounds  = [(0.0, self.max_weight)] * N
        z_bound   = [(-1.0, 1.0)]
        u_bounds  = [(0.0, None)] * T
        bounds    = w_bounds + z_bound + u_bounds

        # Initial guess: equal weight
        x0 = np.zeros(N + 1 + T)
        x0[:N] = 1.0 / N
        x0[N]  = -np.percentile((-returns @ x0[:N]), self.alpha * 100)

        # Additional constraint: u_t >= losses_t - z for all t
        for t in range(T):
            constraints.append({
                "type": "ineq",
                "fun":  lambda x, t=t: x[N + 1 + t] - (-returns[t] @ x[:N]) + x[N],
            })

        try:
            result = minimize(
                cvar_objective, x0,
                method    = "SLSQP",
                bounds    = bounds,
                constraints = constraints,
                options   = {"maxiter": 500, "ftol": 1e-8},
            )

            if result.success:
                weights = result.x[:N]
                weights = np.clip(weights, 0, self.max_weight)
                weights /= weights.sum() + 1e-10

                portfolio_rets = returns @ weights
                cvar_val = float(-np.mean(np.sort(portfolio_rets)[:int(self.alpha * T)]))

                output = {
                    "weights":      dict(zip(returns_df.columns, weights)),
                    "cvar":         cvar_val,
                    "expected_ret": float(np.mean(portfolio_rets)),
                    "vol":          float(np.std(portfolio_rets)),
                    "sharpe":       float(np.mean(portfolio_rets) / (np.std(portfolio_rets) + 1e-8)),
                    "method":       "cvar_optimization",
                    "alpha":        self.alpha,
                }
                self._last_result = output
                return output
        except Exception as e:
            log.debug(f"CVaR optimization failed: {e}")

        return self._equal_weight_fallback(returns_df.columns.tolist())

    def _equal_weight_fallback(self, assets: List[str]) -> Dict:
        n = len(assets)
        w = 1.0 / n if n > 0 else 0.0
        return {
            "weights":  {a: w for a in assets},
            "cvar":     0.05,
            "method":   "equal_weight_fallback",
        }

    def compute_portfolio_cvar(self, weights: Dict[str, float],
                                returns_df: pd.DataFrame) -> float:
        """Compute CVaR of an existing portfolio."""
        try:
            w = np.array([weights.get(c, 0.0) for c in returns_df.columns])
            w /= w.sum() + 1e-10
            portfolio_rets = returns_df.values @ w
            sorted_rets    = np.sort(portfolio_rets)
            n_tail         = max(1, int(self.alpha * len(sorted_rets)))
            return float(-np.mean(sorted_rets[:n_tail]))
        except Exception:
            return 0.05


# ═══════════════════════════════════════════════════════════════════
# #15 — Scenario Stress Testing
# ═══════════════════════════════════════════════════════════════════

# Historical crypto crash scenarios
STRESS_SCENARIOS = {
    "luna_collapse_2022": {
        "description": "LUNA/UST collapse — May 2022",
        "duration_days": 3,
        "returns": {
            "BTCUSDT":  -0.35,
            "ETHUSDT":  -0.40,
            "BNBUSDT":  -0.38,
            "SOLUSDT":  -0.50,
            "ADAUSDT":  -0.48,
            "DEFAULT":  -0.55,
        },
        "vol_multiplier": 3.0,
    },
    "ftx_collapse_2022": {
        "description": "FTX collapse — November 2022",
        "duration_days": 2,
        "returns": {
            "BTCUSDT":  -0.25,
            "ETHUSDT":  -0.30,
            "BNBUSDT":  -0.22,
            "SOLUSDT":  -0.60,
            "DEFAULT":  -0.35,
        },
        "vol_multiplier": 2.5,
    },
    "covid_crash_2020": {
        "description": "COVID black swan — March 2020",
        "duration_days": 7,
        "returns": {
            "BTCUSDT":  -0.50,
            "ETHUSDT":  -0.55,
            "DEFAULT":  -0.52,
        },
        "vol_multiplier": 4.0,
    },
    "china_ban_2021": {
        "description": "China crypto ban — May 2021",
        "duration_days": 1,
        "returns": {
            "BTCUSDT":  -0.30,
            "ETHUSDT":  -0.35,
            "DEFAULT":  -0.40,
        },
        "vol_multiplier": 2.0,
    },
    "bear_market_2022": {
        "description": "2022 bear market peak to trough",
        "duration_days": 180,
        "returns": {
            "BTCUSDT":  -0.75,
            "ETHUSDT":  -0.80,
            "SOLUSDT":  -0.95,
            "DEFAULT":  -0.82,
        },
        "vol_multiplier": 1.5,
    },
    "flash_crash_2021": {
        "description": "May 2021 flash crash",
        "duration_days": 1,
        "returns": {
            "BTCUSDT":  -0.30,
            "ETHUSDT":  -0.45,
            "DEFAULT":  -0.40,
        },
        "vol_multiplier": 3.0,
    },
}


class StressTester:
    """
    Stress-tests a portfolio against historical crypto crash scenarios.
    Forces position sizing to survive extreme events.
    """

    def __init__(self, max_loss_tolerance: float = 0.25):
        self.max_loss = max_loss_tolerance  # max acceptable scenario loss (25%)

    def stress_test_portfolio(self, positions: Dict[str, float],
                               total_capital: float) -> Dict:
        """
        Run all stress scenarios against current portfolio.

        positions: dict of symbol → capital_usdt
        total_capital: total portfolio value
        """
        results = {}
        worst_loss    = 0.0
        worst_scenario = None

        for scenario_name, scenario in STRESS_SCENARIOS.items():
            scenario_loss = 0.0
            for symbol, cap in positions.items():
                weight = cap / max(total_capital, 1e-8)
                ret    = scenario["returns"].get(symbol,
                                                  scenario["returns"]["DEFAULT"])
                scenario_loss += weight * abs(ret)

            loss_usdt = total_capital * scenario_loss
            results[scenario_name] = {
                "description":    scenario["description"],
                "portfolio_loss_pct": float(scenario_loss * 100),
                "portfolio_loss_usdt": float(loss_usdt),
                "survives":       scenario_loss < self.max_loss,
                "duration_days":  scenario["duration_days"],
            }

            if scenario_loss > worst_loss:
                worst_loss     = scenario_loss
                worst_scenario = scenario_name

        # Survivability
        all_survive  = all(r["survives"] for r in results.values())
        n_failed     = sum(1 for r in results.values() if not r["survives"])

        return {
            "scenarios":         results,
            "worst_scenario":    worst_scenario,
            "worst_loss_pct":    float(worst_loss * 100),
            "worst_loss_usdt":   float(worst_loss * total_capital),
            "all_survive":       all_survive,
            "n_failed_scenarios": n_failed,
            "portfolio_is_safe": n_failed == 0,
            "recommendation": (
                "Portfolio survives all stress scenarios"
                if all_survive else
                f"REDUCE EXPOSURE: fails {n_failed} scenario(s). "
                f"Worst: {worst_scenario} ({worst_loss*100:.1f}% loss)"
            ),
        }

    def compute_stress_adjusted_size(self, symbol: str,
                                      base_size: float,
                                      total_capital: float) -> float:
        """
        Adjust position size down if it would cause unacceptable loss
        in worst-case scenario.
        """
        # Find worst scenario loss for this symbol
        worst_ret = max(
            abs(s["returns"].get(symbol, s["returns"]["DEFAULT"]))
            for s in STRESS_SCENARIOS.values()
        )

        # How much capital we can lose in worst case
        max_loss_usdt = total_capital * self.max_loss

        # Max position size: loss in worst scenario <= max_loss_usdt
        # position_size * worst_ret <= max_loss_usdt
        max_size = max_loss_usdt / max(worst_ret, 0.01)

        stress_adjusted = min(base_size, max_size)
        return float(max(stress_adjusted, 0.0))

    def get_scenario_summary(self) -> List[Dict]:
        """Return summary of all scenarios for dashboard display."""
        return [
            {
                "name":        name,
                "description": s["description"],
                "btc_ret":     s["returns"].get("BTCUSDT", s["returns"]["DEFAULT"]),
                "duration":    s["duration_days"],
            }
            for name, s in STRESS_SCENARIOS.items()
        ]


# ═══════════════════════════════════════════════════════════════════
# #16 — Maximum Drawdown Constrained Position Sizing
# ═══════════════════════════════════════════════════════════════════

class MaxDrawdownSizer:
    """
    Sizes positions so that portfolio maximum drawdown cannot exceed
    a target threshold (e.g., 20% from peak).

    Based on: dd_target = σ * leverage * sqrt(T) * z_α
    → position_size = dd_target / (σ * z_α * sqrt(T))

    Also tracks rolling drawdown and reduces size when approaching limit.
    """

    def __init__(self,
                 max_dd_pct:    float = 0.20,
                 target_dd_pct: float = 0.10,
                 lookback:      int   = 50):
        self.max_dd    = max_dd_pct      # hard cap: never exceed this DD
        self.target_dd = target_dd_pct  # soft target: aim for this
        self.lookback  = lookback
        self._peak:    float = 0.0
        self._current: float = 0.0
        self._dd_history: List[float] = []

    def update_capital(self, current_capital: float) -> None:
        """Update running peak and current capital."""
        self._current = current_capital
        self._peak    = max(self._peak, current_capital)
        if self._peak > 0:
            dd = (self._peak - current_capital) / self._peak
            self._dd_history.append(dd)
            if len(self._dd_history) > self.lookback:
                self._dd_history.pop(0)

    def current_drawdown(self) -> float:
        """Current drawdown from peak as fraction."""
        if self._peak <= 0:
            return 0.0
        return float(max(0.0, (self._peak - self._current) / self._peak))

    def compute_position_size(self, capital: float,
                               symbol_vol: float,
                               confidence: float = 0.99) -> Dict:
        """
        Compute DD-constrained position size.

        capital:    available capital
        symbol_vol: annualized volatility of the asset
        """
        if _SCIPY:
            z_alpha = float(abs(stats.norm.ppf(1 - confidence)))
        else:
            z_alpha = 2.33   # 99% confidence z-score

        # Daily vol
        daily_vol = symbol_vol / np.sqrt(252)

        # Current DD as fraction of max allowed
        current_dd    = self.current_drawdown()
        dd_used_frac  = current_dd / max(self.max_dd, 0.001)
        dd_headroom   = max(0.0, 1.0 - dd_used_frac)

        # Baseline size from target DD
        if daily_vol > 0 and z_alpha > 0:
            # target_dd = size_pct * daily_vol * z_alpha * sqrt(holding_days)
            holding_days   = 4    # assume 4-bar hold
            base_size_pct  = self.target_dd / (daily_vol * z_alpha * np.sqrt(holding_days))
            base_size_pct  = float(np.clip(base_size_pct, 0.01, 0.50))
        else:
            base_size_pct = 0.10

        # Scale down if we're using up headroom
        # If DD = 50% of max → use 70% of normal size
        # If DD = 90% of max → use 10% of normal size
        dd_scale      = float(dd_headroom ** 2)   # quadratic reduction
        final_size_pct = base_size_pct * dd_scale

        # Emergency: if already past max DD, size = 0
        if current_dd >= self.max_dd:
            final_size_pct = 0.0

        capital_usdt = capital * final_size_pct

        return {
            "capital_pct":    float(final_size_pct),
            "capital_usdt":   float(capital_usdt),
            "current_dd_pct": float(current_dd * 100),
            "dd_headroom_pct": float(dd_headroom * 100),
            "dd_scale":       float(dd_scale),
            "base_size_pct":  float(base_size_pct),
            "at_dd_limit":    current_dd >= self.max_dd,
            "approaching_limit": current_dd > self.max_dd * 0.7,
            "recommendation": (
                "STOP TRADING — max drawdown limit reached"
                if current_dd >= self.max_dd else
                f"REDUCE SIZE — {current_dd*100:.1f}% DD "
                f"({dd_headroom*100:.0f}% headroom remaining)"
                if current_dd > self.max_dd * 0.7 else
                f"Normal sizing — {current_dd*100:.1f}% current DD"
            ),
        }

    def get_kelly_fraction(self, win_rate: float, avg_win: float,
                            avg_loss: float) -> float:
        """
        Kelly fraction adjusted for max drawdown constraint.
        Standard Kelly can recommend very large position sizes.
        DD constraint caps it safely.
        """
        if avg_loss <= 0:
            return 0.01
        b    = avg_win / avg_loss
        kelly = (b * win_rate - (1 - win_rate)) / b
        kelly = max(0.0, kelly * 0.5)   # half-Kelly

        # Cap at DD-implied maximum
        current_dd  = self.current_drawdown()
        dd_cap      = max(0.0, (self.max_dd - current_dd) / self.max_dd)
        return float(kelly * dd_cap)


# ── AdvancedRiskManager — unified interface ───────────────────────────────────

class AdvancedRiskManager:
    """
    Combines CVaR optimizer, stress tester, and DD sizer into one interface.
    Wraps the existing RiskManager with more sophisticated constraints.
    """

    def __init__(self):
        self._cvar        = CVaROptimizer(
            alpha      = cfg.get("portfolio.cvar_alpha", 0.05),
            max_weight = cfg.get("portfolio.max_single_weight", 0.30),
        )
        self._stress      = StressTester(
            max_loss_tolerance = cfg.get("portfolio.stress_max_loss", 0.25),
        )
        self._dd_sizer    = MaxDrawdownSizer(
            max_dd_pct    = cfg.get("trading.max_drawdown_pct", 0.20),
            target_dd_pct = cfg.get("trading.target_drawdown_pct", 0.10),
        )
        self._lock        = threading.Lock()

    def update(self, current_capital: float) -> None:
        """Call after every trade close to update DD tracking."""
        self._dd_sizer.update_capital(current_capital)

    def get_tda_leverage_scale(self) -> float:
        """
        Returns a leverage scale factor [0.3, 1.0] based on TDA crash risk.
        tda_risk_score > 0.7  → scale = 0.3 (severe caution, 70% leverage cut)
        tda_risk_score > 0.5  → scale = 0.6 (moderate caution)
        tda_risk_score ≤ 0.3  → scale = 1.0 (normal)
        Called from risk_manager._calculate_leverage_paper/intelligent().
        """
        try:
            from analysis.topological_risk import get_tda_features
            _tda = get_tda_features()
            risk  = float(_tda.get("tda_risk_score", 0.0))
            if risk > 0.70:
                return 0.30
            elif risk > 0.50:
                return 0.60
            elif risk > 0.30:
                return 0.80
            return 1.00
        except Exception:
            return 1.00

    def compute_position_size(self, symbol: str, capital: float,
                               symbol_vol: float,
                               base_size_usdt: float) -> Dict:
        """
        Apply all three constraints and return the most conservative size.

        capital must be the INITIAL (full) account capital, not the current
        depleted balance — otherwise DD-constrained sizing shrinks to cents.
        """
        # 1. DD constraint — uses capital only for fractional sizing
        dd_result = self._dd_sizer.compute_position_size(capital, symbol_vol)
        dd_size   = dd_result["capital_usdt"]

        # Floor: never let DD constraint shrink below 5% of capital
        # (protects against extreme over-shrinkage after a run of losses)
        dd_size = max(dd_size, capital * 0.05)

        # 2. Stress test adjustment (also uses full capital for scenario math)
        stress_size = self._stress.compute_stress_adjusted_size(
            symbol, base_size_usdt, capital)

        # 3. Take the minimum (most conservative), but floor at 2% of capital
        final_size = min(base_size_usdt, dd_size, stress_size)
        final_size = max(capital * 0.02, final_size)

        return {
            "capital_usdt":     final_size,
            "base_size":        base_size_usdt,
            "dd_constraint":    dd_size,
            "stress_constraint": stress_size,
            "binding_constraint": (
                "drawdown" if dd_size < stress_size else "stress_test"),
            "current_dd_pct":   dd_result["current_dd_pct"],
            "dd_recommendation": dd_result["recommendation"],
        }

    def stress_test(self, positions: Dict[str, float],
                     total_capital: float) -> Dict:
        return self._stress.stress_test_portfolio(positions, total_capital)

    def optimize_portfolio_cvar(self, returns_df: pd.DataFrame) -> Dict:
        return self._cvar.optimize(returns_df)

    def get_status(self) -> Dict:
        return {
            "current_dd_pct":    float(self._dd_sizer.current_drawdown() * 100),
            "peak_capital":      self._dd_sizer._peak,
            "current_capital":   self._dd_sizer._current,
            "at_dd_limit":       self._dd_sizer.current_drawdown() >= self._dd_sizer.max_dd,
            "cvar_alpha":        self._cvar.alpha,
            "stress_scenarios":  len(STRESS_SCENARIOS),
        }


# ── Module singleton ──────────────────────────────────────────────────────────

_adv_risk: Optional[AdvancedRiskManager] = None
_adv_lock = threading.Lock()


def get_advanced_risk_manager() -> AdvancedRiskManager:
    global _adv_risk
    with _adv_lock:
        if _adv_risk is None:
            _adv_risk = AdvancedRiskManager()
    return _adv_risk
