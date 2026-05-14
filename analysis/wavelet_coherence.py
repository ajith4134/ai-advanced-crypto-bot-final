"""
Wavelet Coherence — BTC / Altcoin Multi-Scale Lead-Lag Analysis
================================================================
Based on: Grinsted, Moore & Jevrejeva (2004) — Cross-wavelet toolbox
Applied:  Multiple academic papers on BTC-altcoin dynamics (2021-2024)

WHAT IS WAVELET COHERENCE?
───────────────────────────
Standard correlation measures a SINGLE number for the relationship between two
price series. It can't tell you:
  - Does BTC lead ETH by 15 minutes at the 1h frequency?
  - Does ETH lead BTC by 30 minutes at the 4h frequency?
  - Is the relationship strong now vs. 2 hours ago?

Wavelet coherence answers all three simultaneously. It decomposes the
CROSS-CORRELATION of two series across MULTIPLE FREQUENCY BANDS and TIME WINDOWS:

    W_XY(a,b) = W_X(a,b) · conj(W_Y(a,b))          (cross-wavelet transform)

    WCO²(a,b) = |S(W_XY)|² / [S(|W_X|²) · S(|W_Y|²)]   (squared coherence)
               ∈ [0, 1]   (0=no relationship, 1=perfect co-movement)

The PHASE ANGLE of W_XY tells you who leads:
    φ(a,b) = arctan(Im(W_XY) / Re(W_XY))
    φ > 0 → X leads Y (BTC moves first, altcoin follows)
    φ < 0 → Y leads X (altcoin leads BTC at this scale/time)

WHY THIS MATTERS FOR CRYPTO TRADING
──────────────────────────────────────
When BTC is about to make a big move, altcoins follow — but with a LAG.
If we can detect that BTC is leading ETHUSDT by 20 minutes at the 1h scale,
and BTC just moved up, we can predict ETH will follow.

Also captures REGIME CHANGES:
- In trending markets: BTC leads strongly at 4h scale
- In ranging markets: individual altcoins lead at 15min scale
- During ETH-driven rallies (common in 2024): ETH leads BTC

IMPLEMENTATION
───────────────
Pure NumPy/SciPy. Uses Morlet mother wavelet (standard for financial data).
Analyses 4 frequency bands: 15min, 1h, 4h, 1d equivalent.
Results cached per symbol pair for 30 minutes.

OUTPUT (7 features per altcoin):
    btc_coherence_1h    : BTC-altcoin coherence at 1h scale [0,1]
    btc_coherence_4h    : BTC-altcoin coherence at 4h scale [0,1]
    btc_phase_1h        : phase angle at 1h (positive=BTC leads)
    btc_phase_4h        : phase angle at 4h
    btc_lead_lag_1h     : +1 BTC leads, -1 altcoin leads, 0 neutral
    btc_lead_lag_4h     : same for 4h scale
    btc_coherence_avg   : average coherence across all scales

DATA FLOW
──────────
Source  : get_ohlcv(symbol) + get_ohlcv("BTCUSDT") — hourly bars, 168 bars (1 week)
Output  : 7 features per symbol → ml/features.py feature vector
Cache   : 30-minute per-symbol cache (wavelet is computationally heavy)
"""
import numpy as np
from typing import Dict, Optional, Tuple
import threading
import time

from core.logger import get_logger

log = get_logger("wavelet_coherence")

# ── Cache ─────────────────────────────────────────────────────────────────────
_cache: Dict[str, Dict] = {}
_cache_ts: Dict[str, float] = {}
_CACHE_TTL = 1800.0   # 30 minutes
_lock = threading.Lock()


# ── Morlet Wavelet ────────────────────────────────────────────────────────────

def _morlet(eta: np.ndarray, omega0: float = 6.0) -> np.ndarray:
    """Morlet mother wavelet in frequency domain."""
    return (np.pi ** -0.25) * np.exp(-0.5 * (eta - omega0) ** 2)


def _cwt(x: np.ndarray, scales: np.ndarray, dt: float = 1.0,
          omega0: float = 6.0) -> np.ndarray:
    """
    Continuous Wavelet Transform using Morlet wavelet.
    Convolution via FFT (O(N log N) per scale).

    x      : (N,) real signal
    scales : (S,) array of scales (large scale = low frequency)
    dt     : sampling interval in hours

    Returns: W: (S, N) complex wavelet coefficients
    """
    N = len(x)
    xf = np.fft.fft(x - x.mean())   # zero-mean, FFT
    omega = (2 * np.pi / (N * dt)) * np.concatenate([
        np.arange(0, N // 2 + 1),
        np.arange(-(N // 2) + 1, 0)
    ])

    W = np.zeros((len(scales), N), dtype=complex)
    for i, s in enumerate(scales):
        psi_hat = np.sqrt(2 * np.pi * s / dt) * _morlet(omega * s, omega0)
        W[i] = np.fft.ifft(xf * np.conj(psi_hat))
    return W


def _smooth(W: np.ndarray, scales: np.ndarray, dt: float = 1.0) -> np.ndarray:
    """
    Scale-time smoothing operator S{·} for coherence calculation.
    Simple Gaussian smoothing in time + boxcar in scale.
    """
    S = np.zeros_like(W, dtype=complex)
    for i in range(len(scales)):
        sigma_t = max(1, int(scales[i] / dt))
        kernel  = np.exp(-0.5 * np.arange(-2*sigma_t, 2*sigma_t+1)**2 / sigma_t**2)
        kernel /= kernel.sum()
        real_s   = np.convolve(W[i].real, kernel, mode="same")
        imag_s   = np.convolve(W[i].imag, kernel, mode="same")
        S[i]     = real_s + 1j * imag_s
    # Scale smoothing: boxcar of width 3
    S2 = np.zeros_like(S)
    for i in range(len(scales)):
        lo  = max(0, i - 1)
        hi  = min(len(scales), i + 2)
        S2[i] = S[lo:hi].mean(axis=0)
    return S2


def compute_wavelet_coherence(x: np.ndarray, y: np.ndarray,
                               dt: float = 1.0,
                               scales: Optional[np.ndarray] = None
                               ) -> Dict[str, np.ndarray]:
    """
    Compute squared wavelet coherence and phase between two time series x, y.

    x, y   : (N,) real arrays (e.g. log returns, same length)
    dt     : sampling interval in hours (1.0 = hourly bars)
    scales : array of scales to analyse; default = [2, 8, 32, 128] hours

    Returns dict:
        coherence : (S, N) squared coherence [0,1]
        phase     : (S, N) phase angle in radians (+= x leads y)
        scales    : (S,) the scale array used
    """
    N = len(x)
    if N < 20:
        return {}

    if scales is None:
        # Scales corresponding to: ~15min(0.25h), 1h, 4h, 1d(24h) in hourly bars
        scales = np.array([0.5, 2.0, 8.0, 24.0]) / dt

    # CWT of each series
    Wx = _cwt(x, scales, dt)
    Wy = _cwt(y, scales, dt)

    # Cross-wavelet transform
    Wxy = Wx * np.conj(Wy)

    # Smooth
    S_Wxy  = _smooth(Wxy, scales, dt)
    S_Wx2  = _smooth(np.abs(Wx) ** 2, scales, dt)
    S_Wy2  = _smooth(np.abs(Wy) ** 2, scales, dt)

    # Squared coherence
    coherence = (np.abs(S_Wxy) ** 2 /
                  (S_Wx2.real + 1e-10) /
                  (S_Wy2.real + 1e-10))
    coherence  = np.clip(coherence.real, 0.0, 1.0)

    # Phase angle
    phase = np.angle(S_Wxy)

    return {"coherence": coherence, "phase": phase, "scales": scales}


# ── Per-symbol computation ────────────────────────────────────────────────────

def compute_btc_coherence_features(symbol: str,
                                    alt_df, btc_df) -> Dict[str, float]:
    """
    Compute BTC-altcoin wavelet coherence features for the LATEST bar.

    alt_df, btc_df : OHLCV DataFrames with matching length (~168 hourly bars).
    Returns 7 float features.
    """
    now = time.monotonic()
    with _lock:
        if (symbol in _cache and
                now - _cache_ts.get(symbol, 0) < _CACHE_TTL):
            return dict(_cache[symbol])

    try:
        if alt_df is None or btc_df is None:
            return _zeros()

        # Align on minimum length
        n   = min(len(alt_df), len(btc_df))
        if n < 30:
            return _zeros()

        alt_ret = np.log(alt_df["close"].values[-n:] + 1e-10)
        btc_ret = np.log(btc_df["close"].values[-n:] + 1e-10)

        # Hourly bars, analyse at 1h (scale=1) and 4h (scale=4)
        wco = compute_wavelet_coherence(btc_ret, alt_ret, dt=1.0,
                                         scales=np.array([1.0, 4.0, 16.0]))
        if not wco:
            return _zeros()

        coh    = wco["coherence"]    # (3, N)
        phase  = wco["phase"]        # (3, N)

        # Take last 12 bars (recent) average
        tail = max(1, min(12, coh.shape[1]))

        coh_1h  = float(coh[0, -tail:].mean())
        coh_4h  = float(coh[1, -tail:].mean())
        coh_avg = float(coh[:, -tail:].mean())

        ph_1h   = float(phase[0, -tail:].mean())   # radians; + → BTC leads
        ph_4h   = float(phase[1, -tail:].mean())

        # Lead-lag: +1 = BTC leads alt, -1 = alt leads BTC, 0 neutral
        def _lead_lag(ph):
            if ph > 0.2:   return 1.0    # BTC clearly leads
            elif ph < -0.2: return -1.0  # altcoin leads
            else:           return 0.0

        result = {
            "btc_coherence_1h":  coh_1h,
            "btc_coherence_4h":  coh_4h,
            "btc_coherence_avg": coh_avg,
            "btc_phase_1h":      float(np.clip(ph_1h,  -np.pi, np.pi)) / np.pi,
            "btc_phase_4h":      float(np.clip(ph_4h,  -np.pi, np.pi)) / np.pi,
            "btc_lead_lag_1h":   _lead_lag(ph_1h),
            "btc_lead_lag_4h":   _lead_lag(ph_4h),
        }

        with _lock:
            _cache[symbol]    = result
            _cache_ts[symbol] = now

        return result

    except Exception as _e:
        log.debug(f"[wavelet_coherence] {symbol}: {_e}")
        return _zeros()


def _zeros() -> Dict[str, float]:
    return {
        "btc_coherence_1h":  0.0,
        "btc_coherence_4h":  0.0,
        "btc_coherence_avg": 0.0,
        "btc_phase_1h":      0.0,
        "btc_phase_4h":      0.0,
        "btc_lead_lag_1h":   0.0,
        "btc_lead_lag_4h":   0.0,
    }


def get_wavelet_features(symbol: str, alt_df,
                          btc_df=None) -> Dict[str, float]:
    """
    Module-level shortcut used by ml/features.py.
    Fetches BTC OHLCV if btc_df not provided.
    """
    if symbol == "BTCUSDT":
        return _zeros()   # no self-coherence needed

    if btc_df is None:
        try:
            from data.market_data import get_ohlcv
            btc_df = get_ohlcv("BTCUSDT", "1h", limit=168)
        except Exception:
            return _zeros()

    return compute_btc_coherence_features(symbol, alt_df, btc_df)
