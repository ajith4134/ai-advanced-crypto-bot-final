"""
Lévy Processes for Crypto Jump Modeling
=========================================
Standard GBM (Black-Scholes) assumes price moves continuously — no jumps.
Crypto reality: prices jump discontinuously due to:
  - Exchange hacks (Mt.Gox -80% overnight)
  - Regulatory announcements (China ban: -30% in hours)
  - Liquidation cascades (LUNA: -99% in 3 days)
  - CEX failures (FTX: -95% in 2 days)
  - Whale manipulations, flash crashes

Lévy processes model these jumps explicitly:
  dS/S = μdt + σdW + ∑ Jᵢ   (jump-diffusion)
where Jᵢ are random jumps arriving at rate λ with size distribution F(x).

Three models implemented:

1. Merton Jump-Diffusion
   - Jumps arrive at Poisson rate λ
   - Jump sizes are log-normally distributed: log(1+J) ~ N(μⱼ, σⱼ²)
   - Good for: rare large jumps (hacks, regulatory)

2. Normal Inverse Gaussian (NIG)
   - Pure Lévy process, infinite activity (many small jumps)
   - 4 parameters: α (tail heaviness), β (skewness), δ (scale), μ (location)
   - Best overall fit for crypto return distributions

3. Kou Double-Exponential Jump-Diffusion
   - Asymmetric jumps: up-jumps have different size distribution than down-jumps
   - Realistic for crypto: down-jumps larger and more frequent than up-jumps

Applications in trading:
  1. Jump detection: is THIS move a jump or normal diffusion?
  2. Tail-adjusted VaR: better risk estimation for stop-loss placement
  3. Jump-adjusted position sizing: reduce size when jump risk is high
  4. Jump momentum: after a detected jump, trade the continuation
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import threading
import warnings
warnings.filterwarnings("ignore")

from core.logger import get_logger

log = get_logger("levy_processes")

try:
    from scipy import stats
    from scipy.optimize import minimize
    from scipy.special import kv, gamma as sp_gamma
    _SCIPY = True
except ImportError:
    _SCIPY = False
    log.warning("scipy not available — Lévy fitting disabled")


# ── Merton Jump-Diffusion ─────────────────────────────────────────────────────

class MertonJumpDiffusion:
    """
    Merton (1976) jump-diffusion model.

    dS/S = (μ - λk̄)dt + σdW + JdN(t)

    Parameters:
      μ  = drift
      σ  = diffusion volatility
      λ  = jump intensity (jumps per unit time)
      μⱼ = mean log jump size
      σⱼ = std of log jump size
      k̄  = E[J] = exp(μⱼ + σⱼ²/2) - 1 (mean percentage jump)
    """

    def __init__(self):
        self.mu    = 0.0    # drift
        self.sigma = 0.02   # diffusion vol
        self.lam   = 0.1    # jump rate (per bar)
        self.mu_j  = -0.05  # mean log jump (-5% mean jump)
        self.sig_j = 0.08   # std of log jump
        self._fitted = False

    def fit(self, returns: np.ndarray, dt: float = 1/252) -> Dict:
        """
        Fit Merton parameters to observed return series using MLE.
        """
        if not _SCIPY or len(returns) < 50:
            return {"fitted": False, "reason": "insufficient data or scipy missing"}

        returns = np.asarray(returns, dtype=float)
        returns = returns[np.isfinite(returns)]

        def neg_log_likelihood(params):
            mu, sigma, lam, mu_j, sig_j = params
            if sigma <= 0 or sig_j <= 0 or lam < 0:
                return 1e10

            # Log-likelihood: mixture of Poisson-weighted Gaussians
            ll = 0.0
            for n in range(10):   # truncate Poisson sum at 10
                p_n  = np.exp(-lam * dt) * (lam * dt)**n / np.math.factorial(n)
                mu_n = (mu - 0.5 * sigma**2) * dt + n * mu_j
                sig_n = np.sqrt(sigma**2 * dt + n * sig_j**2)
                if sig_n > 0:
                    component = p_n * stats.norm.pdf(returns, loc=mu_n, scale=sig_n)
                    ll += component

            ll = np.clip(ll, 1e-300, None)
            return -np.sum(np.log(ll))

        # Initial guess from moments
        r_mean = float(np.mean(returns))
        r_std  = float(np.std(returns))
        x0     = [r_mean, r_std * 0.8, 0.1, -0.05, 0.08]
        bounds = [(-1, 1), (1e-6, 2), (0, 10), (-2, 2), (1e-6, 2)]

        try:
            result = minimize(neg_log_likelihood, x0, bounds=bounds,
                              method="L-BFGS-B",
                              options={"maxiter": 200, "ftol": 1e-9})
            if result.success:
                self.mu, self.sigma, self.lam, self.mu_j, self.sig_j = result.x
                self._fitted = True
        except Exception as e:
            log.debug(f"Merton fit error: {e}")
            # Fall back to moment matching
            self._moment_match(returns, dt)

        return {
            "fitted":    self._fitted,
            "mu":        self.mu,
            "sigma":     self.sigma,
            "lambda":    self.lam,
            "mu_j":      self.mu_j,
            "sigma_j":   self.sig_j,
            "k_bar":     float(np.exp(self.mu_j + 0.5 * self.sig_j**2) - 1),
            "jump_var_frac": float(
                self.lam * (self.mu_j**2 + self.sig_j**2) /
                max(self.sigma**2 + self.lam * (self.mu_j**2 + self.sig_j**2), 1e-8)
            ),
        }

    def _moment_match(self, returns: np.ndarray, dt: float) -> None:
        """Simple moment matching as fallback."""
        m1 = float(np.mean(returns))
        m2 = float(np.var(returns))
        m3 = float(stats.skew(returns)) if _SCIPY else 0.0
        m4 = float(stats.kurtosis(returns)) if _SCIPY else 3.0

        # Excess kurtosis from jumps: κ₄ = λ*(μⱼ⁴ + 6μⱼ²σⱼ² + 3σⱼ⁴)
        excess_kurt = max(0, m4)
        self.lam    = max(0.01, excess_kurt * 0.1)
        self.mu_j   = float(np.sign(m3) * 0.05)
        self.sig_j  = max(0.02, np.sqrt(excess_kurt * 0.01 + 1e-6))
        self.sigma  = max(0.001, np.sqrt(max(0, m2 - self.lam * self.sig_j**2)))
        self.mu     = m1
        self._fitted = True

    def is_jump(self, ret: float, threshold_sigma: float = 3.0) -> Tuple[bool, float]:
        """
        Classify a single return as jump or diffusion.
        Returns (is_jump, jump_probability).
        """
        if not self._fitted:
            # Simple z-score fallback
            return abs(ret) > threshold_sigma * self.sigma, 0.0

        # P(jump | observation) via Bayes
        p_jump   = 1 - np.exp(-self.lam)
        p_no_jump = np.exp(-self.lam)

        if _SCIPY:
            # P(ret | jump) — mixture of jump + diffusion
            p_ret_jump = (
                p_jump *
                stats.norm.pdf(ret, loc=self.mu + self.mu_j,
                               scale=np.sqrt(self.sigma**2 + self.sig_j**2))
            )
            # P(ret | no jump) — pure diffusion
            p_ret_diff = p_no_jump * stats.norm.pdf(ret, loc=self.mu, scale=self.sigma)

            total = p_ret_jump + p_ret_diff + 1e-300
            posterior_jump = float(p_ret_jump / total)
        else:
            z = abs(ret - self.mu) / max(self.sigma, 1e-8)
            posterior_jump = float(min(1.0, z / 5.0))

        return posterior_jump > 0.5, posterior_jump

    def var(self, confidence: float = 0.99, horizon: int = 1) -> float:
        """Value at Risk using Merton distribution (better tail estimation)."""
        if not _SCIPY:
            return -float(stats.norm.ppf(1 - confidence) * self.sigma * np.sqrt(horizon))

        # Simulate return distribution using Merton
        n_sim = 10_000
        n_jumps = np.random.poisson(self.lam * horizon, n_sim)
        jump_sizes = np.array([
            np.sum(np.random.normal(self.mu_j, self.sig_j, max(1, n)))
            if n > 0 else 0.0
            for n in n_jumps
        ])
        diffusion = np.random.normal(
            (self.mu - 0.5 * self.sigma**2) * horizon,
            self.sigma * np.sqrt(horizon), n_sim)
        returns_sim = diffusion + jump_sizes
        return float(np.percentile(returns_sim, (1 - confidence) * 100))


# ── Normal Inverse Gaussian (NIG) ────────────────────────────────────────────

class NIGDistribution:
    """
    Normal Inverse Gaussian (NIG) distribution.
    A pure Lévy process with infinite activity — infinitely many small jumps.

    Parameterized by: α (tail), β (skewness), δ (scale), μ (location)
    α > |β| ensures valid distribution.

    NIG fits crypto returns better than any Gaussian-based model because:
    - Fat tails (α controls heaviness)
    - Asymmetric tails (β > 0 = right-heavy, β < 0 = left-heavy)
    - Crypto has β < 0: downside jumps larger than upside
    """

    def __init__(self):
        self.alpha = 10.0   # tail heaviness (larger = thinner tails)
        self.beta  = -2.0   # skewness (negative = left-skewed = crypto typical)
        self.delta = 0.02   # scale
        self.mu    = 0.0    # location
        self._fitted = False

    def fit(self, returns: np.ndarray) -> Dict:
        """Fit NIG parameters via MLE."""
        if not _SCIPY or len(returns) < 30:
            return {"fitted": False}

        returns = np.asarray(returns)[np.isfinite(returns)]

        def nig_pdf(x, alpha, beta, delta, mu):
            """NIG probability density function."""
            alpha = max(alpha, 1e-6)
            delta = max(delta, 1e-8)
            gamma = np.sqrt(alpha**2 - beta**2)
            q     = np.sqrt(delta**2 + (x - mu)**2)
            pdf   = (alpha * delta * kv(1, alpha * q) *
                     np.exp(delta * gamma + beta * (x - mu)) /
                     (np.pi * q))
            return np.clip(pdf, 1e-300, None)

        def neg_ll(params):
            a, b, d, m = params
            if a <= abs(b) or d <= 0:
                return 1e10
            pdf_vals = nig_pdf(returns, a, b, d, m)
            return -np.sum(np.log(pdf_vals + 1e-300))

        # Initialize from sample moments
        m  = float(np.mean(returns))
        s  = float(np.std(returns))
        sk = float(stats.skew(returns))
        x0 = [10.0, -1.0, s, m]
        bounds = [(1e-3, 1000), (-999, 999), (1e-8, 10), (-1, 1)]

        try:
            res = minimize(neg_ll, x0, bounds=bounds, method="L-BFGS-B",
                           options={"maxiter": 300})
            if res.success and res.fun < 1e9:
                self.alpha, self.beta, self.delta, self.mu = res.x
                self._fitted = True
        except Exception as e:
            log.debug(f"NIG fit error: {e}")
            # Simple moment matching
            self.delta = s
            self.beta  = -abs(sk) * 0.5
            self.alpha = max(abs(self.beta) + 1, 5.0)
            self._fitted = True

        return {
            "fitted":   self._fitted,
            "alpha":    self.alpha,
            "beta":     self.beta,
            "delta":    self.delta,
            "mu":       self.mu,
            "mean":     self.mu + self.delta * self.beta / np.sqrt(self.alpha**2 - self.beta**2),
            "variance": self.delta * self.alpha**2 / (self.alpha**2 - self.beta**2) ** 1.5,
            "skewness": 3 * self.beta / (self.alpha * np.sqrt(self.delta) *
                        (1 - (self.beta/self.alpha)**2)**0.25),
        }

    def var(self, confidence: float = 0.99) -> float:
        """VaR using NIG distribution — more accurate than Gaussian for crypto."""
        if not self._fitted or not _SCIPY:
            return 0.0
        # Simulate NIG via Normal-Inverse Gaussian mixing
        gamma = np.sqrt(self.alpha**2 - self.beta**2)
        ig    = stats.invgauss.rvs(
            mu=self.delta / gamma, scale=self.delta**2, size=50_000)
        nig   = self.mu + self.beta * ig + np.sqrt(ig) * np.random.normal(size=50_000)
        return float(np.percentile(nig, (1 - confidence) * 100))

    def pdf(self, x: float) -> float:
        """Evaluate NIG density at x."""
        if not self._fitted or not _SCIPY:
            return 0.0
        try:
            gamma = np.sqrt(self.alpha**2 - self.beta**2)
            q     = np.sqrt(self.delta**2 + (x - self.mu)**2)
            return float(self.alpha * self.delta * kv(1, self.alpha * q) *
                         np.exp(self.delta * gamma + self.beta * (x - self.mu)) /
                         (np.pi * q))
        except Exception:
            return 0.0


# ── Kou Double-Exponential Jump-Diffusion ─────────────────────────────────────

class KouJumpDiffusion:
    """
    Kou (2002) double-exponential jump-diffusion.
    Jumps have ASYMMETRIC distribution:
      P(up jump of size x) ~ η₁ * exp(-η₁*x)   for x > 0
      P(down jump of size x) ~ η₂ * exp(-η₂*|x|) for x < 0
    p = probability of an up-jump, 1-p = probability of down-jump.

    Crypto reality: η₂ < η₁ means down-jumps are larger than up-jumps.
    """

    def __init__(self):
        self.mu    = 0.0    # drift
        self.sigma = 0.02   # diffusion vol
        self.lam   = 0.5    # total jump rate
        self.p     = 0.4    # probability of up-jump (usually < 0.5 in crypto)
        self.eta1  = 40.0   # up-jump decay (smaller = larger up-jumps)
        self.eta2  = 20.0   # down-jump decay (smaller = larger down-jumps)
        self._fitted = False

    def fit(self, returns: np.ndarray) -> Dict:
        """Fit Kou parameters."""
        if not _SCIPY or len(returns) < 50:
            return {"fitted": False}

        returns = np.asarray(returns)[np.isfinite(returns)]
        pos_rets = returns[returns > 0]
        neg_rets  = np.abs(returns[returns < 0])

        # Estimate exponential rate from tail
        if len(pos_rets) > 5:
            self.eta1 = float(1.0 / np.mean(pos_rets))
        if len(neg_rets) > 5:
            self.eta2 = float(1.0 / np.mean(neg_rets))

        self.p     = max(0.05, min(0.95, len(pos_rets) / len(returns)))
        self.sigma = float(np.std(returns) * 0.7)   # diffusion part of variance
        self.mu    = float(np.mean(returns))

        # Jump rate from excess kurtosis
        kurt = float(stats.kurtosis(returns))
        self.lam = max(0.01, min(5.0, abs(kurt) * 0.1))
        self._fitted = True

        mean_jump = self.p / self.eta1 - (1 - self.p) / self.eta2
        return {
            "fitted":       True,
            "sigma":        self.sigma,
            "lambda":       self.lam,
            "p_up":         self.p,
            "eta1_up":      self.eta1,
            "eta2_down":    self.eta2,
            "mean_jump":    float(self.lam * mean_jump),
            "mean_up_jump": float(1.0 / self.eta1),
            "mean_dn_jump": float(1.0 / self.eta2),
            "asymmetry":    float(self.eta1 / self.eta2),  # > 1 means larger down-jumps
        }

    def simulate(self, n_steps: int, n_paths: int = 1,
                  dt: float = 1/252) -> np.ndarray:
        """Simulate paths under Kou model."""
        returns = np.zeros((n_steps, n_paths))
        for t in range(n_steps):
            # Diffusion
            diff = np.random.normal(self.mu * dt, self.sigma * np.sqrt(dt), n_paths)
            # Jumps
            n_jumps = np.random.poisson(self.lam * dt, n_paths)
            jump_sizes = np.zeros(n_paths)
            for i, nj in enumerate(n_jumps):
                if nj > 0:
                    for _ in range(nj):
                        if np.random.random() < self.p:
                            jump_sizes[i] += np.random.exponential(1/self.eta1)
                        else:
                            jump_sizes[i] -= np.random.exponential(1/self.eta2)
            returns[t] = diff + jump_sizes
        return returns

    def var(self, confidence: float = 0.99, horizon: int = 1) -> float:
        """Simulate VaR under Kou model."""
        sim = self.simulate(horizon, n_paths=20_000, dt=1.0)
        total_returns = sim.sum(axis=0)
        return float(np.percentile(total_returns, (1 - confidence) * 100))


# ── Jump Detector ─────────────────────────────────────────────────────────────

class JumpDetector:
    """
    Detects when current price moves are Lévy jumps vs normal diffusion.
    Combines multiple statistical tests for robust detection.
    """

    def __init__(self):
        self._merton = MertonJumpDiffusion()
        self._nig    = NIGDistribution()
        self._fitted = False
        self._sigma  = 0.02
        self._jump_history: List[Dict] = []

    def fit(self, returns: np.ndarray) -> None:
        """Fit all jump models to historical return series."""
        if len(returns) < 30:
            return
        self._merton.fit(returns)
        self._nig.fit(returns)
        self._sigma  = float(np.std(returns))
        self._fitted = True

    def is_jump(self, ret: float, rolling_sigma: float = None) -> Dict:
        """
        Multi-test jump classification.
        Returns dict with: is_jump, probability, size_in_sigma, type.
        """
        sig = rolling_sigma or self._sigma or 0.02
        z_score = abs(ret) / max(sig, 1e-8)

        # Test 1: Z-score threshold (simple)
        z_test = z_score > 3.0

        # Test 2: Merton posterior probability
        if self._fitted:
            merton_jump, merton_prob = self._merton.is_jump(ret)
        else:
            merton_jump  = z_test
            merton_prob  = float(z_score / 10.0)

        # Test 3: NIG tail probability
        nig_prob = 0.0
        if self._fitted and _SCIPY:
            try:
                nig_pdf_at_ret = self._nig.pdf(ret)
                nig_pdf_at_0   = self._nig.pdf(0.0)
                if nig_pdf_at_0 > 0:
                    nig_prob = 1.0 - float(nig_pdf_at_ret / nig_pdf_at_0)
            except Exception:
                pass

        # Combine
        combined_prob = (0.4 * float(merton_prob) +
                         0.3 * float(nig_prob) +
                         0.3 * float(min(1.0, z_score / 5.0)))

        is_jump = combined_prob > 0.6 or z_score > 4.0

        jump_type = (
            "extreme"    if z_score > 6.0 else
            "large"      if z_score > 4.0 else
            "moderate"   if z_score > 3.0 else
            "borderline" if combined_prob > 0.5 else
            "none"
        )

        result = {
            "is_jump":         is_jump,
            "combined_prob":   float(combined_prob),
            "merton_prob":     float(merton_prob),
            "z_score":         float(z_score),
            "return":          float(ret),
            "direction":       1 if ret > 0 else -1,
            "jump_type":       jump_type,
            "sigma_multiple":  float(z_score),
        }

        if is_jump:
            self._jump_history.append(result)
            if len(self._jump_history) > 100:
                self._jump_history.pop(0)

        return result

    def get_recent_jumps(self, n: int = 10) -> List[Dict]:
        return self._jump_history[-n:]


# ── LévyRiskModel — main interface ────────────────────────────────────────────

class LevyRiskModel:
    """
    Combines all Lévy models into a unified risk assessment tool.
    Used for: better VaR, position sizing, stop-loss placement.
    """

    def __init__(self):
        self._merton   = MertonJumpDiffusion()
        self._nig      = NIGDistribution()
        self._kou      = KouJumpDiffusion()
        self._detector = JumpDetector()
        self._cache:   Dict[str, Dict] = {}
        self._cache_ts: Dict[str, float] = {}
        self._lock     = threading.Lock()
        self._cache_ttl = 1800   # 30 min

    def fit(self, symbol: str, returns: np.ndarray) -> Dict:
        """Fit all models to observed returns."""
        import time
        if not len(returns) >= 30:
            return {"fitted": False}

        self._merton.fit(returns)
        self._nig.fit(returns)
        self._kou.fit(returns)
        self._detector.fit(returns)

        result = {
            "fitted":          True,
            "merton_lambda":   self._merton.lam,
            "merton_sigma":    self._merton.sigma,
            "nig_alpha":       self._nig.alpha,
            "nig_beta":        self._nig.beta,
            "kou_eta_ratio":   self._kou.eta1 / max(self._kou.eta2, 1e-8),
            "jump_var_frac":   float(
                self._merton.lam * (self._merton.mu_j**2 + self._merton.sig_j**2) /
                max(self._merton.sigma**2 + self._merton.lam *
                    (self._merton.mu_j**2 + self._merton.sig_j**2), 1e-8)
            ),
        }

        with self._lock:
            self._cache[symbol]    = result
            self._cache_ts[symbol] = time.monotonic()

        return result

    def analyze(self, symbol: str, df: pd.DataFrame) -> Dict:
        """Full Lévy analysis for a symbol."""
        import time
        now = time.monotonic()
        with self._lock:
            cached = self._cache.get(symbol)
            if cached and (now - self._cache_ts.get(symbol, 0)) < self._cache_ttl:
                cached = dict(cached)
            else:
                cached = None

        if df is None or len(df) < 30:
            return {"symbol": symbol, "fitted": False}

        returns = df["close"].pct_change().dropna().values.astype(float)

        if cached is None:
            cached = self.fit(symbol, returns)

        # Current return
        current_ret = float(returns[-1]) if len(returns) > 0 else 0.0

        # Rolling sigma (last 20 bars)
        roll_sig = float(np.std(returns[-20:])) if len(returns) >= 20 else float(np.std(returns))

        # Jump detection for current bar
        jump_result = self._detector.is_jump(current_ret, roll_sig)

        # VaR estimates from multiple models
        gaussian_var = float(stats.norm.ppf(0.01) * roll_sig) if _SCIPY else -roll_sig * 2.33
        merton_var   = self._merton.var(0.99) if self._merton._fitted else gaussian_var
        nig_var      = self._nig.var(0.99)    if self._nig._fitted    else gaussian_var

        # Jump-adjusted position scale
        # If jump variance fraction is high → reduce position
        jump_var_frac   = cached.get("jump_var_frac", 0.3)
        position_scale  = float(1.0 - jump_var_frac * 0.5)  # max 50% reduction

        # Stop loss suggestion: use NIG VaR (fatter tails than Gaussian)
        sl_suggestion = min(gaussian_var, nig_var) * 2.0  # 2× VaR for SL

        return {
            "symbol":           symbol,
            "fitted":           True,
            "current_return":   current_ret,
            "is_jump":          jump_result["is_jump"],
            "jump_probability": jump_result["combined_prob"],
            "jump_z_score":     jump_result["z_score"],
            "jump_type":        jump_result["jump_type"],
            "gaussian_var_99":  float(abs(gaussian_var)),
            "merton_var_99":    float(abs(merton_var)),
            "nig_var_99":       float(abs(nig_var)),
            "var_ratio":        float(abs(nig_var) / max(abs(gaussian_var), 1e-8)),
            "jump_var_frac":    float(jump_var_frac),
            "position_scale":   float(position_scale),
            "sl_suggestion_pct": float(abs(sl_suggestion) * 100),
            "jump_rate":        float(self._merton.lam),
            "mean_jump_size":   float(self._merton.mu_j),
            "interpretation": (
                f"Jump detected! z={jump_result['z_score']:.1f}σ ({jump_result['jump_type']}). "
                f"NIG VaR={abs(nig_var)*100:.2f}% vs Gaussian={abs(gaussian_var)*100:.2f}%"
                if jump_result["is_jump"] else
                f"Normal diffusion. VaR ratio={abs(nig_var)/max(abs(gaussian_var),1e-8):.2f}× "
                f"(jump risk: {jump_var_frac*100:.0f}% of variance)"
            ),
        }

    def get_jump_adjusted_sl(self, entry_price: float, direction: int,
                              symbol: str, df: pd.DataFrame) -> float:
        """
        Compute stop-loss distance adjusted for Lévy jump risk.
        Wider than normal Gaussian-based SL to survive jumps.
        """
        analysis = self.analyze(symbol, df)
        if not analysis.get("fitted"):
            return entry_price * 0.02   # default 2%

        # Use NIG VaR as SL distance (fatter tails = wider stop)
        var_99    = analysis.get("nig_var_99", 0.02)
        sl_pct    = float(np.clip(var_99 * 2.5, 0.01, 0.15))  # 1-15% range

        if direction == 1:
            return entry_price * (1 - sl_pct)
        else:
            return entry_price * (1 + sl_pct)


# ── Module singleton ──────────────────────────────────────────────────────────

_levy_model: Optional[LevyRiskModel] = None
_levy_lock  = threading.Lock()


def get_levy_model() -> LevyRiskModel:
    global _levy_model
    with _levy_lock:
        if _levy_model is None:
            _levy_model = LevyRiskModel()
    return _levy_model
