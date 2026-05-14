"""
Optimal Stopping Models for Crypto Trade Exit Decisions
=======================================================

Two mathematical frameworks:

1. OptimalStoppingExit  — Bellman-equation dynamic programming on a
   discretised (PnL, time) state space.  Solves for the optimal exit
   boundary V*(P, t) by backward induction.

2. OrnsteinUhlenbeckExit — OU-process model for mean-reverting assets.
   Fits θ (mean-reversion speed), μ (long-run mean), σ (volatility) via
   MLE / method of moments, then computes the optimal exit level and the
   expected hitting time to a target price.

Both classes are fully self-contained and require only NumPy / SciPy.
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
from typing import Optional, Tuple
from scipy.optimize import minimize_scalar, minimize
from scipy.stats import norm

from core.logger import get_logger

log = get_logger("optimal_stopping")


# ---------------------------------------------------------------------------
# Helper: discretised normal CDF for the Bellman roll-forward
# ---------------------------------------------------------------------------

def _normal_cdf(x: float, mu: float, sigma: float) -> float:
    """Standard-library-free CDF of N(mu, sigma²)."""
    return float(norm.cdf(x, loc=mu, scale=max(sigma, 1e-10)))


# ===========================================================================
# 1.  OptimalStoppingExit
# ===========================================================================

class OptimalStoppingExit:
    """
    Bellman-equation optimal stopping for trade exits.

    State space
    -----------
    PnL axis  : *n_pnl* evenly-spaced points on [pnl_min, pnl_max]  (default -50 % … +200 %)
    Time axis : *n_time* steps  0 … max_bars  (default 300 bars)

    The value function V(P, t) satisfies:

        V(P, T)   = P                              (terminal: forced exit)
        V(P, t)   = max( P,  E[V(P + dP, t+1)] )

    where dP = μ·dt + σ·√dt·Z,  Z ~ N(0,1),  dt = 1 bar.

    The solution is computed once at construction / after parameter changes
    via backward induction.  Inference (should_exit_now, compute_exit_boundary)
    then just look up values in the pre-solved table.
    """

    # Grid defaults
    PNL_MIN: float = -50.0     # % lower bound
    PNL_MAX: float = 200.0     # % upper bound
    N_PNL:   int   = 500       # grid resolution on PnL axis
    MAX_BARS: int  = 300       # maximum number of bars to maturity
    N_MC:    int   = 200       # Monte-Carlo integration points (quadrature)

    def __init__(
        self,
        pnl_min:  float = PNL_MIN,
        pnl_max:  float = PNL_MAX,
        n_pnl:    int   = N_PNL,
        max_bars: int   = MAX_BARS,
        n_mc:     int   = N_MC,
    ):
        self.pnl_min  = pnl_min
        self.pnl_max  = pnl_max
        self.n_pnl    = n_pnl
        self.max_bars = max_bars
        self.n_mc     = n_mc

        # Discretised PnL grid (% values)
        self.pnl_grid = np.linspace(pnl_min, pnl_max, n_pnl, dtype=np.float64)
        self.dpnl     = self.pnl_grid[1] - self.pnl_grid[0]

        # Value function table: shape (n_pnl, max_bars+1)
        # Computed lazily when parameters are known
        self._V: Optional[np.ndarray] = None
        self._last_params: Tuple = ()

    # ------------------------------------------------------------------
    # Private: dynamic programming solver
    # ------------------------------------------------------------------

    def _solve(self, mu: float, sigma: float, dt: float = 1.0,
               risk_free_rate: float = 0.0) -> np.ndarray:
        """
        Backward induction to solve the Bellman equation.

        Returns
        -------
        V : np.ndarray, shape (n_pnl, max_bars+1)
            V[i, t] = optimal value at PnL level pnl_grid[i] with t bars remaining.
        """
        params = (round(mu, 6), round(sigma, 6), round(dt, 6), round(risk_free_rate, 6))
        if self._last_params == params and self._V is not None:
            return self._V

        n_p = self.n_pnl
        n_t = self.max_bars + 1
        V   = np.empty((n_p, n_t), dtype=np.float64)

        # Terminal condition: forced exit at t=0 → receive current PnL
        V[:, 0] = self.pnl_grid

        # Pre-compute Gauss-Hermite quadrature weights for E[V(P + dP)]
        # dP = mu*dt + sigma*sqrt(dt)*Z  →  integrate over Z ~ N(0,1)
        z_points, z_weights = np.polynomial.hermite.hermgauss(self.n_mc)
        # Gauss-Hermite: ∫f(x)e^{-x²}dx ≈ Σ w_i f(x_i)
        # For N(0,1) expectation: E[f(Z)] = (1/√π) Σ w_i f(√2 · x_i)
        z_nodes   = np.sqrt(2.0) * z_points          # shape (n_mc,)
        z_weights = z_weights / np.sqrt(np.pi)        # normalised weights

        sigma_dt  = sigma * np.sqrt(dt)
        mu_dt     = mu * dt
        discount  = np.exp(-risk_free_rate * dt)

        # Backward sweep: t = 1 … max_bars  (bars remaining)
        for t in range(1, n_t):
            # For each PnL level, compute E[V(P + dP, t-1)]
            # dP = mu_dt + sigma_dt * z_node  for each quadrature node
            continuation = np.zeros(n_p, dtype=np.float64)
            for k in range(self.n_mc):
                delta_p   = mu_dt + sigma_dt * z_nodes[k]
                next_pnl  = self.pnl_grid + delta_p          # shape (n_p,)
                # Interpolate V at next_pnl from the already-computed column t-1
                v_next    = np.interp(next_pnl, self.pnl_grid, V[:, t - 1])
                continuation += z_weights[k] * v_next

            continuation *= discount

            # Bellman: V(P, t) = max(P, continuation)
            V[:, t] = np.maximum(self.pnl_grid, continuation)

        self._V           = V
        self._last_params = params
        return V

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def compute_exit_boundary(
        self,
        current_pnl_pct:    float,
        volatility:          float,
        drift:               float,
        time_remaining_bars: int,
        risk_free_rate:      float = 0.0,
    ) -> float:
        """
        Compute the optimal exit threshold given current state.

        The "exit boundary" is the *lowest PnL level* at which immediate exit
        is preferred over continuation, i.e. the smallest P* such that
        V(P*, t) = P*.

        Parameters
        ----------
        current_pnl_pct    : current unrealised P&L in percent
        volatility          : per-bar σ (in percent)
        drift               : per-bar μ (in percent)
        time_remaining_bars : bars left until forced close
        risk_free_rate      : per-bar risk-free rate for discounting

        Returns
        -------
        float : optimal exit threshold in percent
                If current PnL ≥ threshold → consider exiting.
        """
        t = int(np.clip(time_remaining_bars, 0, self.max_bars))
        V = self._solve(drift, volatility, dt=1.0, risk_free_rate=risk_free_rate)

        # The optimal stopping boundary at horizon t is the lowest PnL
        # where V(P, t) = P (immediate exit dominates continuation).
        # Because V is concave in P, there exists a threshold P*(t) such that:
        #   P < P*(t)  →  continue holding  (continuation > P)
        #   P ≥ P*(t)  →  exit now          (P ≥ continuation)
        exercise_mask = (self.pnl_grid >= V[:, t] - 1e-9)
        if exercise_mask.any():
            boundary = float(self.pnl_grid[exercise_mask][0])
        else:
            # Entire grid: continuation dominates → boundary at maximum
            boundary = float(self.pnl_max)

        return boundary

    def should_exit_now(
        self,
        current_pnl_pct:    float,
        volatility:          float,
        drift:               float,
        time_remaining_bars: int,
        risk_free_rate:      float = 0.0,
    ) -> bool:
        """
        True if immediate exit is at least as valuable as continuation.

        Implements the Bellman stopping rule:
            exit iff  P ≥ E[V(P + dP, t-1)]
        """
        t = int(np.clip(time_remaining_bars, 0, self.max_bars))
        V = self._solve(drift, volatility, dt=1.0, risk_free_rate=risk_free_rate)

        # Interpolate V(current_pnl, t)
        v_now = float(np.interp(current_pnl_pct, self.pnl_grid, V[:, t]))

        # If the immediate payoff equals the optimal value, exit is optimal
        # (with a small tolerance for floating-point equality)
        return current_pnl_pct >= v_now - 1e-8

    def compute_continuation_value(
        self,
        pnl_series: np.ndarray,
        sigma:      float,
        mu:         float,
    ) -> float:
        """
        Expected value of *holding* the position vs exiting at the current
        PnL, estimated from a realised PnL time series.

        The continuation value is approximated as the expected future PnL
        under the GBM model with fitted μ, σ, discounted to the present.

        Parameters
        ----------
        pnl_series : array of historical per-bar PnL changes (%)
        sigma      : per-bar volatility (%; pass 0 to re-estimate from series)
        mu         : per-bar drift (%; pass 0 to re-estimate from series)

        Returns
        -------
        float : expected continuation value in percent
        """
        if len(pnl_series) < 2:
            return 0.0

        if sigma == 0.0:
            sigma = float(np.std(np.diff(pnl_series)))
        if mu == 0.0:
            mu = float(np.mean(np.diff(pnl_series)))

        current_pnl = float(pnl_series[-1])
        t_remaining = max(1, self.max_bars - len(pnl_series))

        V = self._solve(mu, sigma)
        continuation = float(np.interp(current_pnl, self.pnl_grid, V[:, t_remaining]))
        return continuation

    # ------------------------------------------------------------------
    # Drift / volatility estimators
    # ------------------------------------------------------------------

    @staticmethod
    def _estimate_drift(price_series: np.ndarray) -> float:
        """
        Estimate the per-bar log-return drift μ from a price series.

        μ̂ = mean of log-returns  (annualised to per-bar by construction)

        Returns
        -------
        float : drift estimate in percent per bar
        """
        if len(price_series) < 2:
            return 0.0
        log_returns = np.diff(np.log(np.maximum(price_series, 1e-10)))
        return float(np.mean(log_returns)) * 100.0  # to percent

    @staticmethod
    def _estimate_volatility(price_series: np.ndarray) -> float:
        """
        Estimate realised per-bar volatility σ from a price series.

        σ̂ = std of log-returns (close-to-close realised volatility)

        Returns
        -------
        float : volatility estimate in percent per bar
        """
        if len(price_series) < 2:
            return 1.0  # fallback: 1% per bar
        log_returns = np.diff(np.log(np.maximum(price_series, 1e-10)))
        return float(np.std(log_returns, ddof=1)) * 100.0  # to percent


# ===========================================================================
# 2.  OrnsteinUhlenbeckExit
# ===========================================================================

class OrnsteinUhlenbeckExit:
    """
    Ornstein-Uhlenbeck (OU) optimal exit model for mean-reverting assets.

    The price process is modelled as:

        dP = θ (μ - P) dt + σ dW

    where
        θ  > 0  — speed of mean reversion
        μ       — long-run mean (equilibrium price)
        σ  > 0  — diffusion (instantaneous volatility)
        dW      — Wiener process increment

    Discretised (Euler-Maruyama, Δt = 1 bar):

        P_{t+1} = P_t + θ(μ - P_t)Δt + σ√Δt · Z,   Z ~ N(0,1)

    which can be rewritten as:

        P_{t+1} = α P_t + β + ε

    with  α = 1 - θΔt,  β = θ μ Δt,  ε ~ N(0, σ²Δt).

    Parameters are estimated via OLS on the discretised form (method of
    moments / maximum likelihood — equivalent for Gaussian noise).

    The optimal exit level is determined by maximising the expected P&L
    at the moment the price hits a target, minus a per-bar holding cost.
    """

    def __init__(self, holding_cost_per_bar: float = 0.01):
        """
        Parameters
        ----------
        holding_cost_per_bar : opportunity cost per bar held (% of position).
        """
        self.theta: float = 0.1    # mean-reversion speed
        self.mu:    float = 0.0    # long-run mean price
        self.sigma: float = 1.0    # OU diffusion coefficient
        self.holding_cost = holding_cost_per_bar
        self._fitted = False

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------

    def fit(self, price_series: np.ndarray) -> dict:
        """
        Fit the OU parameters (θ, μ, σ) to a price series using OLS on
        the discretised form  P_{t+1} = α P_t + β + ε.

        Parameters
        ----------
        price_series : 1-D array of prices (at least 10 observations)

        Returns
        -------
        dict with keys: theta, mu, sigma, half_life_bars
        """
        prices = np.asarray(price_series, dtype=np.float64)
        if len(prices) < 10:
            log.warning("[OU] Too few data points for reliable fitting; using defaults.")
            return {"theta": self.theta, "mu": self.mu, "sigma": self.sigma,
                    "half_life_bars": float("inf")}

        P_t   = prices[:-1]   # shape (n-1,)
        P_tp1 = prices[1:]    # shape (n-1,)

        # OLS: P_{t+1} = α·P_t + β + ε
        # Normal equations via numpy
        X     = np.column_stack([P_t, np.ones(len(P_t))])          # (n-1, 2)
        coefs = np.linalg.lstsq(X, P_tp1, rcond=None)[0]           # [α, β]
        alpha = float(coefs[0])
        beta  = float(coefs[1])

        # Recover OU parameters from discrete-time representation
        # α = 1 - θ·Δt  →  θ = 1 - α   (Δt = 1 bar)
        # β = θ·μ·Δt    →  μ = β / (θ·Δt)
        theta = max(1.0 - alpha, 1e-6)   # ensure positivity
        mu    = beta / theta if abs(theta) > 1e-10 else float(np.mean(prices))

        # Residual standard deviation → σ
        residuals = P_tp1 - (alpha * P_t + beta)
        sigma     = float(np.std(residuals, ddof=2))

        # Enforce numerical sanity
        theta = float(np.clip(theta, 1e-4, 5.0))
        sigma = float(max(sigma, 1e-6))

        self.theta   = theta
        self.mu      = mu
        self.sigma   = sigma
        self._fitted = True

        half_life = np.log(2.0) / theta if theta > 0 else float("inf")

        log.info(
            f"[OU] Fitted — θ={theta:.4f}  μ={mu:.4f}  σ={sigma:.4f}  "
            f"half-life={half_life:.1f} bars"
        )
        return {
            "theta":          theta,
            "mu":             mu,
            "sigma":          sigma,
            "half_life_bars": half_life,
        }

    # ------------------------------------------------------------------
    # Optimal exit level
    # ------------------------------------------------------------------

    def optimal_exit_level(
        self,
        current_pnl:    float,
        position_entry: float,
        max_bars:       int = 300,
    ) -> float:
        """
        Compute the optimal exit *price* for the position.

        For a long position opened at *position_entry*, the optimal exit
        level maximises:

            E[PnL at hitting time] - holding_cost * E[hitting time]

        The expected P&L when the price hits a target T is simply T - entry.
        The expected hitting time is given by `expected_hitting_time`.

        We search over candidate target levels in [current_price, 3 * mu]
        using a scalar optimiser.

        Parameters
        ----------
        current_pnl    : current unrealised PnL in percent
        position_entry : entry price (units consistent with the fitted series)
        max_bars       : cap on expected hitting time in the objective

        Returns
        -------
        float : optimal exit price level
        """
        if not self._fitted:
            log.warning("[OU] Model not fitted; returning mu as exit level.")
            return self.mu

        # Infer approximate current price from entry + pnl
        current_price = position_entry * (1.0 + current_pnl / 100.0)

        # If price is already above the OU mean, the optimal target is likely
        # close to the mean (mean reversion pulls price back down).
        # If below, we wait for reversion upward.
        lb = min(current_price, self.mu) * 0.9
        ub = max(current_price, self.mu) * 1.5

        def _objective(target: float) -> float:
            """Negative expected net PnL (we minimise)."""
            if target <= position_entry:
                return 0.0   # no gain from this target
            pnl_at_target = (target - position_entry) / position_entry * 100.0
            ht = self.expected_hitting_time(current_price, target)
            ht = min(ht, float(max_bars))
            net = pnl_at_target - self.holding_cost * ht
            return -net   # negate for minimiser

        result = minimize_scalar(_objective, bounds=(lb, ub), method="bounded",
                                  options={"xatol": 1e-4})
        return float(result.x)

    # ------------------------------------------------------------------
    # Expected hitting time
    # ------------------------------------------------------------------

    def expected_hitting_time(
        self,
        current_price: float,
        target_price:  float,
        dt:            float = 1.0,
        max_steps:     int   = 1000,
        n_samples:     int   = 5_000,
    ) -> float:
        """
        Expected number of bars until the OU price process hits *target_price*,
        starting from *current_price*.

        Closed-form solutions for OU hitting times are non-trivial (involve
        parabolic cylinder functions).  We therefore estimate via Monte-Carlo
        simulation of the discretised OU process.

        Parameters
        ----------
        current_price : starting price level
        target_price  : price level to be hit
        dt            : bar length (default 1)
        max_steps     : hard cap on simulation length
        n_samples     : number of Monte-Carlo paths

        Returns
        -------
        float : expected hitting time in bars
                Returns max_steps if target is unreachable within that horizon.
        """
        if abs(target_price - current_price) < 1e-10:
            return 0.0

        theta = self.theta
        mu    = self.mu
        sigma = self.sigma
        sqrt_dt = np.sqrt(dt)

        # Determine crossing direction
        going_up = target_price > current_price

        # Simulate n_samples OU paths
        rng          = np.random.default_rng(42)
        prices       = np.full(n_samples, current_price, dtype=np.float64)
        hit_times    = np.full(n_samples, max_steps, dtype=np.float64)
        active       = np.ones(n_samples, dtype=bool)

        for step in range(1, max_steps + 1):
            n_active = int(active.sum())
            if n_active == 0:
                break
            Z = rng.standard_normal(n_active)
            prices[active] += (theta * (mu - prices[active]) * dt
                               + sigma * sqrt_dt * Z)

            if going_up:
                just_hit = active & (prices >= target_price)
            else:
                just_hit = active & (prices <= target_price)

            hit_times[just_hit] = step
            active[just_hit]    = False

        return float(np.mean(hit_times))
