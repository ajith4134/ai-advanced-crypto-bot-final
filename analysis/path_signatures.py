"""
Path Signature Features — Rough Path Theory
============================================
Based on: Lyons et al. (Oxford Mathematics) — "A Primer on the Signature Method"
          arXiv:2308.15135 "Signature Trading: Path-Dependent Extension of MV Framework"
          arXiv:2505.05332 "Signature Decomposition for Pair Trading" (2025)

WHAT IS A PATH SIGNATURE?
──────────────────────────
The signature of a path X : [0,T] → ℝᵈ is the sequence of all iterated integrals:

    S(X) = (1, S¹(X), S²(X), S³(X), ...)

where:
    S¹_i(X)   = ∫ dX^i                                   (1st order: total displacement)
    S²_{ij}(X) = ∫∫_{s<t} dX^i_s dX^j_t                 (2nd order: area between paths)
    S³_{ijk}(X) = ∫∫∫ dX^i_s dX^j_t dX^k_u              (3rd order: joint dynamics)

Key theorem (Chen, 1957; Lyons, 1998): The truncated signature at order N
UNIQUELY CHARACTERISES the path up to "tree-like" equivalence. It is a
UNIVERSAL FUNCTION APPROXIMATOR for any continuous functional of the path.

WHY SIGNATURES FOR CRYPTO TRADING?
────────────────────────────────────
Standard features (RSI, MACD, bollinger) capture single-point statistics.
They don't capture HOW price moved to get there — the ORDER matters.

Example:
  Path A: price goes up slowly, then spikes
  Path B: price spikes, then slowly drifts back to same level

Both paths end at the same price. Standard features are identical.
But Path A is a BREAKOUT (buy signal), Path B is a REVERSAL (sell signal).

Signatures differentiate them via the 2nd-order terms S²_{price,time}
which capture the AREA swept under the path — completely different.

IMPLEMENTATION (no external esig library needed)
──────────────────────────────────────────────────
Pure NumPy implementation of truncated log-signature at order 3.
Input: multivariate path of (price, volume, OFI) over rolling window.
Output: log-signature vector of dimension d + d² + d³ (flattened).

For d=3 channels (price, volume, OFI) and order N=3:
    Dimension = 3 + 9 + 27 = 39 features

Time-augmentation: prepend a time channel (standard in signature literature).
So effectively d=4 channels:
    Dimension = 4 + 16 + 64 = 84 features (too many)
    Truncate to order 2: 4 + 16 = 20 features

We use:
    Channels: [time, log_price, log_volume, OFI]
    Order   : 2  (20 features, stable)
    Window  : 30 bars

The 20 features capture:
    4 × 1st order: total displacement of each channel
    16 × 2nd order: joint interactions (price×volume, price×OFI, etc.)
    → Cross-channel, path-order-dependent correlations

DATA FLOW
──────────
Source: primary OHLCV df (rolling 30-bar window)
Output: 20 signature features → ml/features.py feature vector
Cache : 1-minute per-symbol (signatures change each bar)
"""
import numpy as np
from typing import Dict, Optional, List, Tuple
import threading
import time

from core.logger import get_logger

log = get_logger("path_signatures")

_cache: Dict[str, Dict] = {}
_cache_ts: Dict[str, float] = {}
_CACHE_TTL = 60.0   # 1 minute: signatures should update each bar
_lock = threading.Lock()


# ── Core Signature Math ───────────────────────────────────────────────────────

def _increments(path: np.ndarray) -> np.ndarray:
    """Compute increments dX = X[t+1] - X[t]. Shape: (T-1, d)."""
    return np.diff(path, axis=0)


def _sig_order1(path: np.ndarray) -> np.ndarray:
    """
    1st-order signature: S¹_i = ∫ dX^i = X^i_T - X^i_0
    Shape: (d,) — just the total displacement of each channel.
    """
    return path[-1] - path[0]


def _sig_order2(path: np.ndarray) -> np.ndarray:
    """
    2nd-order signature: S²_{ij} = ∫∫_{s<t} dX^i_s dX^j_t
    Shape: (d, d) — cumulative outer product of increments.

    Efficient computation via cumulative sum:
        S²_{ij} = Σ_t  dX^i_t · (Σ_{s<t} dX^j_s)
                = Σ_t  dX^i_t · (X^j_{t-1} - X^j_0)
    """
    d  = path.shape[1]
    T  = path.shape[0]
    dx = _increments(path)    # (T-1, d)

    # Accumulated path up to t-1 (relative to start)
    cum = np.cumsum(dx, axis=0)   # (T-1, d)  cumsum[t] = X_{t+1} - X_0
    # Shift: at time t we need X_t - X_0 = cum[t-1] (or 0 at t=0)
    shifted = np.zeros_like(cum)
    shifted[1:] = cum[:-1]

    # S²_{ij} = Σ_t dx_t^i * shifted_t^j
    sig2 = dx.T @ shifted   # (d, d)
    return sig2


def _log_sig_order2(path: np.ndarray) -> np.ndarray:
    """
    Log-signature order 2 (removes redundancy of signature).
    For order 2, log_sig_{ij} = S^2_{ij} - S^2_{ji}  (anti-symmetric part only).

    This eliminates symmetric redundancy: log_sig has d(d-1)/2 unique off-diagonal terms
    plus d diagonal terms = d² / 2 + d/2 unique values.

    For simplicity we return the FULL 2nd-order tensor flattened (d²) which includes
    the anti-symmetric information the models need.
    """
    sig2 = _sig_order2(path)
    return sig2.flatten()


def _build_path(df, window: int = 30) -> Optional[np.ndarray]:
    """
    Build the 4-channel path [time, log_price, log_volume, ofi].
    Returns (window, 4) float32 array or None.
    """
    if df is None or len(df) < window + 2:
        return None

    tail = df.iloc[-window:]

    close  = tail["close"].values.astype(float)
    volume = tail["volume"].values.astype(float)
    opens  = tail["open"].values.astype(float) if "open" in tail.columns else close

    # Log-normalise channels (reduces scaling issues)
    log_price  = np.log(close / (close[0] + 1e-10) + 1e-10)
    log_vol    = np.log(volume / (volume.mean() + 1e-10) + 1e-10)

    # OFI: order flow imbalance (close vs open direction)
    ofi        = np.sign(close - opens) * (np.abs(close - opens) /
                   (tail["high"].values - tail["low"].values + 1e-10))

    # Time channel (normalised 0→1 over window)
    t_channel  = np.linspace(0.0, 1.0, window)

    # Stack: (window, 4)
    path = np.column_stack([t_channel, log_price, log_vol, ofi])
    return np.nan_to_num(path, 0.0).astype(np.float32)


# ── Main Feature Computation ──────────────────────────────────────────────────

def compute_signature_features(symbol: str, df,
                                 window: int = 30) -> Dict[str, float]:
    """
    Compute truncated log-signature features for a symbol.

    Returns dict with 20 features:
        sig_1_0..sig_1_3     : 4 first-order terms (total displacement per channel)
        sig_2_00..sig_2_33   : 16 second-order terms (joint cross-channel dynamics)
        sig_norm             : L2 norm of full signature vector (overall path complexity)

    All features normalised to approximately [-1, 1].
    """
    now = time.monotonic()
    with _lock:
        if (symbol in _cache and
                now - _cache_ts.get(symbol, 0) < _CACHE_TTL):
            return dict(_cache[symbol])

    try:
        path = _build_path(df, window=window)
        if path is None:
            return _zeros()

        # 1st-order signature: (4,)
        s1 = _sig_order1(path)

        # 2nd-order signature: (16,) flattened
        s2 = _log_sig_order2(path)

        # Concatenate all terms: 4 + 16 = 20
        sig_vec = np.concatenate([s1, s2])

        # Normalise with tanh (maps arbitrary values to [-1, 1])
        sig_norm = np.tanh(sig_vec / (np.abs(sig_vec).max() + 1e-10))
        path_complexity = float(np.linalg.norm(sig_vec))

        result: Dict[str, float] = {}

        # Label 1st-order terms
        chan_names = ["t", "lp", "lv", "ofi"]
        for i, name in enumerate(chan_names):
            result[f"sig_1_{name}"] = float(np.tanh(s1[i]))

        # Label 2nd-order terms (d × d = 4 × 4 = 16)
        for i, ni in enumerate(chan_names):
            for j, nj in enumerate(chan_names):
                idx = i * 4 + j
                result[f"sig_2_{ni}{nj}"] = float(np.tanh(s2[idx] * 5))

        result["sig_complexity"] = float(np.tanh(path_complexity))

        with _lock:
            _cache[symbol]    = result
            _cache_ts[symbol] = now

        return result

    except Exception as _e:
        log.debug(f"[path_signatures] {symbol}: {_e}")
        return _zeros()


def _zeros() -> Dict[str, float]:
    d = {}
    for name in ["t", "lp", "lv", "ofi"]:
        d[f"sig_1_{name}"] = 0.0
    for ni in ["t", "lp", "lv", "ofi"]:
        for nj in ["t", "lp", "lv", "ofi"]:
            d[f"sig_2_{ni}{nj}"] = 0.0
    d["sig_complexity"] = 0.0
    return d


def get_signature_features(symbol: str, df,
                             window: int = 30) -> Dict[str, float]:
    """Module-level shortcut for ml/features.py."""
    return compute_signature_features(symbol, df, window=window)
