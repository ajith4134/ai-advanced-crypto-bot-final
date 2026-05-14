"""
Hawkes Process — Self-Exciting Order Flow Model
================================================
Based on: arXiv:2312.16190 "Hawkes-based Cryptocurrency Forecasting via LOB data"
          arXiv:2503.14814 "Hawkes Processes in High-Frequency Trading" (2025)
          Oxford Mathematics: "Hawkes Process-Driven Models for LOB Dynamics"

WHAT IS A HAWKES PROCESS?
──────────────────────────
A Poisson process assumes trade arrivals are INDEPENDENT — each trade has
no influence on the next. Real markets are very different.

In real crypto markets: a large buy trade → price moves up → TRIGGERS more
buy trades (momentum chasers) → which trigger more trades → self-excitation.

The Hawkes process models this explicitly:

    λ(t) = μ + Σ_{t_i < t}  α · exp(-β · (t - t_i))

    μ : baseline trade rate (exogenous / news-driven)
    α : excitation coefficient (how much each trade excites future trades)
    β : decay rate (how fast the excitement dies out)

KEY METRIC — BRANCHING RATIO:  n = α / β
    n < 0.5 : exogenous market — each trade causes <1 more on average = STABLE
    n ≈ 0.5 : balanced exogenous/endogenous
    n > 0.8 : endogenous market — trades self-reinforce = FRAGILE
    n > 0.95: CRITICAL — any shock will cascade into explosive volume spike

TRADING SIGNALS FROM HAWKES:
──────────────────────────────
1. High branching ratio + directional trade imbalance → imminent breakout
2. High branching ratio (endogenous) → fragile order book → stop-hunt risk
3. Sudden λ(t) spike → momentum trade: market is accelerating
4. λ(t) drop after spike → exhaustion: momentum reversal likely

VALIDATED ON:
  Bitcoin LOB data (Mt. Gox, Coinbase Pro)
  Ethereum, Tether, Litecoin intraday data
  Consistently outperforms Poisson baseline

IMPLEMENTATION
───────────────
We approximate Hawkes on OHLCV bars (not tick data):
  - Treat each bar's volume as the "event count" in that interval
  - Estimate α, β, μ via MLE (log-likelihood maximisation) over rolling 60-bar window
  - Compute branching ratio n = α/β
  - Compute current intensity λ(T) = forecast for next bar

Pure NumPy/SciPy implementation. No external hawkes library required.

OUTPUT (5 features):
    hawkes_mu          : baseline rate (exogenous demand)
    hawkes_branching   : branching ratio n = α/β  [0,1] MAIN SIGNAL
    hawkes_intensity   : current λ(T) / μ (intensity above baseline)
    hawkes_endogenous  : 1 if branching > 0.7 (fragile/endogenous market)
    hawkes_momentum    : intensity velocity (dλ/dt > 0 = accelerating)

DATA FLOW
──────────
Source: OHLCV volumes (rolling 60-bar window, any timeframe)
Output: 5 features → ml/features.py feature vector
        hawkes_branching also feeds into HMM regime detection
        hawkes_endogenous feeds into risk_manager as fragility flag
Cache : 15-minute per-symbol cache
"""
import numpy as np
from typing import Dict, Optional, Tuple
import threading
import time

from core.logger import get_logger

log = get_logger("hawkes")

_cache: Dict[str, Dict] = {}
_cache_ts: Dict[str, float] = {}
_CACHE_TTL = 900.0   # 15 minutes
_lock = threading.Lock()


# ── Parameter Estimation via MLE ──────────────────────────────────────────────

def _hawkes_log_likelihood(params: np.ndarray,
                             events: np.ndarray,
                             T: float) -> float:
    """
    Log-likelihood of Hawkes process given event times and parameters.

    params : [log_mu, log_alpha, log_beta]  (log for positivity constraint)
    events : (N,) array of event times in [0, T]
    T      : observation window end time
    """
    mu    = np.exp(params[0])
    alpha = np.exp(params[1])
    beta  = np.exp(params[2])

    if beta <= 0 or mu <= 0 or alpha <= 0:
        return -1e10

    N = len(events)
    # Compensator: integral of λ(t) from 0 to T
    A = np.zeros(N)
    if N > 0:
        for i in range(1, N):
            A[i] = np.exp(-beta * (events[i] - events[i-1])) * (1 + A[i-1])

    # Log-likelihood = Σ log λ(t_i) - integral λ(t) dt
    intensities = mu + alpha * A
    intensities = np.maximum(intensities, 1e-10)
    log_lik     = np.sum(np.log(intensities))

    # Compensator integral (closed form for Hawkes)
    if N > 0:
        compensator = (mu * T +
                       (alpha / beta) * np.sum(1 - np.exp(-beta * (T - events))))
    else:
        compensator = mu * T

    return log_lik - compensator


def fit_hawkes(volumes: np.ndarray,
               dt: float = 1.0) -> Tuple[float, float, float]:
    """
    Fit Hawkes process parameters to OHLCV volume series.

    We treat each bar's volume as the count of arrivals in interval dt.
    Convert to pseudo-event times by interpolating within each bar.

    Returns (mu, alpha, beta) — the three Hawkes parameters.
    """
    try:
        from scipy.optimize import minimize
    except ImportError:
        # Fallback: simple moment-matching estimates
        vol_mean = volumes.mean() + 1e-10
        vol_std  = volumes.std()  + 1e-10
        mu    = vol_mean * 0.5
        alpha = vol_std  / vol_mean * 0.3
        beta  = 1.0 / dt
        return mu, alpha, beta

    N  = len(volumes)
    T  = N * dt

    # Build pseudo-event times: one event per bar (at bar midpoint)
    # Weight by volume (high volume = multiple events, evenly spaced within bar)
    events = []
    for i, v in enumerate(volumes):
        n_events = max(1, int(v / (volumes.mean() + 1e-10) * 3))
        for j in range(n_events):
            t = (i + (j + 0.5) / n_events) * dt
            events.append(t)
    events = np.array(sorted(events))

    if len(events) < 5:
        return float(volumes.mean()), 0.1, 1.0

    # Initial guess: μ ≈ mean rate, α/β ≈ 0.3 (light excitation)
    rate_guess = len(events) / T
    x0 = np.log([max(rate_guess * 0.7, 0.01),
                  max(rate_guess * 0.3, 0.01),
                  max(1.0 / dt, 0.1)])

    def neg_ll(params):
        ll = _hawkes_log_likelihood(params, events, T)
        return -ll if np.isfinite(ll) else 1e10

    result = minimize(neg_ll, x0, method="Nelder-Mead",
                       options={"maxiter": 200, "xatol": 1e-4, "fatol": 1e-4})

    if result.success or result.fun < 1e9:
        mu, alpha, beta = np.exp(result.x)
        # Sanity checks
        mu    = float(np.clip(mu,    1e-6, volumes.mean() * 10))
        alpha = float(np.clip(alpha, 1e-6, mu * 5))
        beta  = float(np.clip(beta,  0.01, 100.0))
        return mu, alpha, beta
    else:
        return float(volumes.mean()), 0.1, 1.0


def current_intensity(events: np.ndarray, mu: float, alpha: float,
                       beta: float, T: float) -> float:
    """
    Compute λ(T) = μ + Σ_{t_i < T} α · exp(-β(T - t_i))
    """
    if len(events) == 0:
        return mu
    excitation = alpha * np.sum(np.exp(-beta * (T - events)))
    return float(mu + excitation)


# ── Main Feature Computation ──────────────────────────────────────────────────

def compute_hawkes_features(symbol: str, df,
                              window: int = 60) -> Dict[str, float]:
    """
    Compute Hawkes process features for a symbol from its OHLCV DataFrame.

    Returns 5 features in dict.
    """
    now = time.monotonic()
    with _lock:
        if (symbol in _cache and
                now - _cache_ts.get(symbol, 0) < _CACHE_TTL):
            return dict(_cache[symbol])

    try:
        if df is None or len(df) < 20:
            return _zeros()

        volumes = df["volume"].values.astype(float)[-window:]
        n = len(volumes)

        # Fit Hawkes
        mu, alpha, beta = fit_hawkes(volumes, dt=1.0)

        # Branching ratio: n = α/β
        branching = float(np.clip(alpha / (beta + 1e-10), 0.0, 1.0))

        # Current intensity at end of window
        # Approximate event times from volume-weighted positions
        events_t = np.array([i + 0.5 for i in range(n)
                              for _ in range(max(1, int(volumes[i] /
                                (volumes.mean() + 1e-10) * 2)))],
                              dtype=float)
        events_t = events_t[events_t < n]

        lambda_T   = current_intensity(events_t, mu, alpha, beta, float(n))
        intensity  = float(np.clip(lambda_T / (mu + 1e-10) - 1, -1, 5))

        # Momentum: compare intensity in last 10 bars vs first 10 bars
        if n >= 20:
            lambda_early = mu + alpha * np.sum(np.exp(-beta * np.arange(1, 11)))
            lambda_late  = lambda_T
            momentum     = float(np.clip((lambda_late - lambda_early) /
                                          (lambda_early + 1e-10), -2, 2))
        else:
            momentum = 0.0

        result = {
            "hawkes_mu":         float(np.tanh(mu / (volumes.mean() + 1e-10))),
            "hawkes_branching":  branching,
            "hawkes_intensity":  float(np.tanh(intensity * 0.5)),
            "hawkes_endogenous": float(branching > 0.70),
            "hawkes_momentum":   float(np.tanh(momentum)),
        }

        if branching > 0.85:
            log.info(f"[Hawkes] {symbol} ENDOGENOUS — branching={branching:.3f} "
                     f"(fragile order book, stop-hunt risk elevated)")

        with _lock:
            _cache[symbol]    = result
            _cache_ts[symbol] = now

        return result

    except Exception as _e:
        log.debug(f"[hawkes] {symbol}: {_e}")
        return _zeros()


def _zeros() -> Dict[str, float]:
    return {
        "hawkes_mu":         0.0,
        "hawkes_branching":  0.0,
        "hawkes_intensity":  0.0,
        "hawkes_endogenous": 0.0,
        "hawkes_momentum":   0.0,
    }


def get_hawkes_features(symbol: str, df) -> Dict[str, float]:
    """Module-level shortcut for ml/features.py."""
    return compute_hawkes_features(symbol, df)
