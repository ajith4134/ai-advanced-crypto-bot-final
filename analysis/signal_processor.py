"""
Advanced mathematical signal processing:
 - Kalman Filter (adaptive price smoothing + spread estimation)
 - Wavelet Transform (multi-scale noise removal + feature extraction)
 - Fourier Transform (dominant cycle detection)
 - Hidden Markov Model (4-state market regime detection)
 - Recurrence Quantification Analysis (non-linear dynamics)
 - Gaussian Process regression (probabilistic price forecast)
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple

import pywt
from scipy.fft import fft, fftfreq
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d
from hmmlearn.hmm import GaussianHMM
from filterpy.kalman import KalmanFilter
from sklearn.preprocessing import StandardScaler

from core.logger import get_logger

log = get_logger("signal_processor")


# ── Kalman Filter ──────────────────────────────────────────────────────────────

class PriceKalmanFilter:
    """
    Kalman filter for adaptive price smoothing and trend estimation.
    State = [price, velocity]. Observation = close price.
    """

    def __init__(self, process_noise: float = 1e-3, obs_noise: float = 1e-1):
        self.kf = KalmanFilter(dim_x=2, dim_z=1)
        self.kf.x = np.array([[0.], [0.]])          # state: [price, velocity]
        self.kf.F = np.array([[1., 1.], [0., 1.]])  # state transition
        self.kf.H = np.array([[1., 0.]])             # observation matrix
        self.kf.P *= 1000.
        self.kf.R = np.array([[obs_noise]])
        self.kf.Q = np.array([[process_noise, 0.],
                               [0., process_noise * 0.1]])
        self._initialized = False

    def filter_series(self, prices: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Returns (filtered_prices, velocities)."""
        filtered = np.zeros_like(prices)
        velocities = np.zeros_like(prices)

        for i, p in enumerate(prices):
            if not self._initialized:
                self.kf.x = np.array([[p], [0.]])
                self._initialized = True

            self.kf.predict()
            self.kf.update(np.array([[p]]))
            filtered[i]   = self.kf.x[0, 0]
            velocities[i] = self.kf.x[1, 0]

        return filtered, velocities

    def filter_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        filtered, vel = self.filter_series(df["close"].values.astype(float))
        df["kalman_price"]    = filtered
        df["kalman_velocity"] = vel
        df["kalman_signal"]   = np.sign(vel)  # 1=trending up, -1=trending down
        return df


def kalman_spread(series1: np.ndarray, series2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Estimate time-varying hedge ratio and spread using Kalman filter.
    Used in pairs trading / statistical arbitrage.
    """
    n = len(series1)
    hedge = np.zeros(n)
    spread = np.zeros(n)
    P = np.ones((2, 2))
    beta = np.array([1.0, 0.0])
    Q = np.eye(2) * 1e-5
    R = 1e-2

    for i in range(1, n):
        x = np.array([series2[i], 1.0])
        P = P + Q
        S = float(x @ P @ x.T + R)
        K = (P @ x) / S
        y_hat = float(x @ beta)
        err = series1[i] - y_hat
        beta = beta + K * err
        P = (np.eye(2) - np.outer(K, x)) @ P
        hedge[i]  = beta[0]
        spread[i] = series1[i] - beta[0] * series2[i] - beta[1]

    return hedge, spread


# ── Wavelet Transform ──────────────────────────────────────────────────────────

def wavelet_denoise(prices: np.ndarray, wavelet: str = "db4",
                    levels: int = 5, threshold_mode: str = "soft") -> np.ndarray:
    """Remove noise from price series using wavelet decomposition."""
    coeffs = pywt.wavedec(prices, wavelet, level=levels)
    # Universal threshold
    sigma = np.median(np.abs(coeffs[-1])) / 0.6745
    threshold = sigma * np.sqrt(2 * np.log(len(prices)))
    coeffs_thresh = [coeffs[0]] + [
        pywt.threshold(c, threshold, mode=threshold_mode) for c in coeffs[1:]
    ]
    return pywt.waverec(coeffs_thresh, wavelet)[:len(prices)]


def wavelet_features(prices: np.ndarray, wavelet: str = "db4",
                     levels: int = 5) -> Dict[str, np.ndarray]:
    """
    Extract multi-scale features via wavelet decomposition.
    Returns energy at each scale + trend/detail components.
    """
    if len(prices) < 2 ** levels:
        return {}

    coeffs = pywt.wavedec(prices, wavelet, level=levels)
    features = {}

    # Energy at each decomposition level
    for i, c in enumerate(coeffs):
        level_name = "approx" if i == 0 else f"detail_L{levels - i + 1}"
        energy = np.sum(c ** 2)
        features[f"wavelet_energy_{level_name}"] = energy

        # Reconstruct partial signal at this level
        rec_coeffs = [np.zeros_like(cc) for cc in coeffs]
        rec_coeffs[i] = coeffs[i]
        partial = pywt.waverec(rec_coeffs, wavelet)[:len(prices)]
        features[f"wavelet_component_{level_name}"] = partial

    # Trend component (approximation)
    trend_coeffs = [coeffs[0]] + [np.zeros_like(c) for c in coeffs[1:]]
    features["wavelet_trend"] = pywt.waverec(trend_coeffs, wavelet)[:len(prices)]

    # Noise component (finest detail)
    noise_coeffs = [np.zeros_like(c) for c in coeffs[:-1]] + [coeffs[-1]]
    features["wavelet_noise"] = pywt.waverec(noise_coeffs, wavelet)[:len(prices)]

    # Wavelet-based volatility: std of detail coefficients
    features["wavelet_volatility"] = float(np.std(coeffs[-1]))

    return features


def add_wavelet_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add wavelet-derived columns to a DataFrame."""
    df = df.copy()
    prices = df["close"].values.astype(float)
    if len(prices) < 64:
        return df

    df["wavelet_denoised"] = wavelet_denoise(prices)
    df["wavelet_residual"] = prices - df["wavelet_denoised"].values

    wf = wavelet_features(prices)
    if "wavelet_trend" in wf:
        df["wavelet_trend"]      = wf["wavelet_trend"]
        df["wavelet_volatility"] = wf.get("wavelet_volatility", 0)

    return df


# ── Fourier Transform ──────────────────────────────────────────────────────────

def detect_dominant_cycles(prices: np.ndarray,
                            top_n: int = 3) -> List[Dict]:
    """
    Identify dominant price cycles using FFT.
    Returns list of {period_bars, amplitude, phase} for top N cycles.
    """
    if len(prices) < 32:
        return []

    detrended = prices - np.linspace(prices[0], prices[-1], len(prices))
    yf = np.abs(fft(detrended))
    xf = fftfreq(len(detrended))

    # Only positive frequencies, exclude DC component
    pos_mask = xf > 0
    freqs = xf[pos_mask]
    amps  = yf[pos_mask]

    peak_indices, props = find_peaks(amps, height=np.mean(amps))
    if len(peak_indices) == 0:
        return []

    sorted_idx = np.argsort(amps[peak_indices])[::-1][:top_n]
    cycles = []
    for idx in sorted_idx:
        pi = peak_indices[idx]
        period = 1.0 / freqs[pi] if freqs[pi] > 0 else 0
        phase  = np.angle(fft(detrended)[pi])
        cycles.append({
            "period_bars": round(period, 1),
            "amplitude":   float(amps[pi]),
            "phase_rad":   float(phase),
        })

    return cycles


def fourier_extrapolate(prices: np.ndarray, periods_ahead: int = 10,
                         n_harmonics: int = 5) -> np.ndarray:
    """
    Project price forward using the top N dominant Fourier harmonics.
    Simple cycle-based extrapolation (NOT a replacement for ML models).
    """
    n = len(prices)
    t = np.arange(n)
    t_future = np.arange(n, n + periods_ahead)

    detrended = prices - np.linspace(prices[0], prices[-1], n)
    yf = fft(detrended)

    # Keep only top harmonics
    filtered_yf = np.zeros_like(yf)
    amps = np.abs(yf)
    top_idx = np.argsort(amps)[-n_harmonics * 2:]
    filtered_yf[top_idx] = yf[top_idx]

    freqs = fftfreq(n)
    projection = np.zeros(periods_ahead, dtype=complex)
    for k, freq in enumerate(freqs):
        if filtered_yf[k] != 0:
            projection += filtered_yf[k] * np.exp(2j * np.pi * freq * t_future)
    projection = np.real(projection) / n

    # Add trend
    trend_slope = (prices[-1] - prices[0]) / n
    trend = prices[-1] + trend_slope * np.arange(1, periods_ahead + 1)
    return trend + projection


# ── Hidden Markov Model — Market Regime Detection ──────────────────────────────

class MarketRegimeHMM:
    """
    4-state Gaussian HMM for market regime detection:
      State 0: Bull (trending up, low volatility)
      State 1: Bear (trending down, low volatility)
      State 2: High Volatility (large moves, uncertain direction)
      State 3: Ranging (low trend, low volatility)
    """

    REGIME_NAMES = {0: "bull", 1: "bear", 2: "high_volatility", 3: "ranging"}

    def __init__(self, n_states: int = 4, n_iter: int = 200):
        self.n_states = n_states
        self.model = GaussianHMM(
            n_components=n_states,
            covariance_type="full",
            n_iter=n_iter,
            random_state=42,
            tol=1e-4,
        )
        self.scaler = StandardScaler()
        self.is_trained = False
        self._state_map: Dict[int, str] = {}

    def _build_features(self, df: pd.DataFrame) -> np.ndarray:
        c = df["close"].values.astype(float)
        v = df["volume"].values.astype(float)

        returns     = np.diff(np.log(c + 1e-10))
        rolling_vol = pd.Series(returns).rolling(10).std().fillna(0).values
        rolling_ret = pd.Series(returns).rolling(10).mean().fillna(0).values
        rel_vol     = v[1:] / (pd.Series(v[1:]).rolling(20).mean().fillna(1).values + 1e-10)

        feats = np.column_stack([
            returns,
            rolling_vol,
            rolling_ret,
            rel_vol[:len(returns)],
        ])
        return np.nan_to_num(feats)

    _SAVE_PATH = "storage/models/hmm_regime.pkl"

    def fit(self, df: pd.DataFrame) -> "MarketRegimeHMM":
        if len(df) < 100:
            return self
        feats = self._build_features(df)
        scaled = self.scaler.fit_transform(feats)
        try:
            self.model.fit(scaled)
            self.is_trained = True
            self._assign_state_labels(df)
            log.info(f"HMM trained on {len(feats)} samples, {self.n_states} states")
            self.save()   # persist immediately after training
        except Exception as e:
            log.error(f"HMM training failed: {e}")
        return self

    def save(self) -> None:
        """Persist HMM to disk so regime survives bot restarts."""
        try:
            import joblib
            from pathlib import Path
            Path(self._SAVE_PATH).parent.mkdir(parents=True, exist_ok=True)
            joblib.dump({
                "model":      self.model,
                "scaler":     self.scaler,
                "state_map":  self._state_map,
                "is_trained": self.is_trained,
                "n_states":   self.n_states,
            }, self._SAVE_PATH)
        except Exception as _e:
            log.debug(f"HMM save error: {_e}")

    def load(self) -> bool:
        """Restore HMM from disk."""
        try:
            import joblib
            from pathlib import Path
            if not Path(self._SAVE_PATH).exists():
                return False
            data = joblib.load(self._SAVE_PATH)
            self.model      = data["model"]
            self.scaler     = data["scaler"]
            self._state_map = data["state_map"]
            self.is_trained = data["is_trained"]
            self.n_states   = data.get("n_states", self.n_states)
            log.info(f"HMM loaded from disk — is_trained={self.is_trained}, "
                     f"states={self._state_map}")
            return True
        except Exception as _e:
            log.debug(f"HMM load error: {_e}")
            return False

    def ensure_trained(self, symbol: str = "BTCUSDT",
                        timeframe: str = "1h",
                        limit: int = 500) -> bool:
        """
        Auto-train if not already trained. Called at bot startup and before
        every regime prediction so 'unknown' is never returned unnecessarily.
        Loads from disk first; fetches fresh data if disk model not available.
        """
        if self.is_trained:
            return True
        if self.load():
            return True
        # Train from scratch
        try:
            from data.market_data import get_ohlcv
            df = get_ohlcv(symbol, timeframe, limit=limit)
            if df is not None and len(df) >= 100:
                self.fit(df)
                return self.is_trained
        except Exception as _e:
            log.debug(f"HMM ensure_trained error: {_e}")
        return False

    def _assign_state_labels(self, df: pd.DataFrame) -> None:
        """Map HMM states to meaningful regime names based on their statistics."""
        feats  = self._build_features(df)
        scaled = self.scaler.transform(feats)
        states = self.model.predict(scaled)

        state_stats = {}
        returns = feats[:, 0]
        vols    = feats[:, 1]
        for s in range(self.n_states):
            mask = states == s
            if mask.sum() == 0:
                state_stats[s] = {"mean_ret": 0, "mean_vol": 0}
            else:
                state_stats[s] = {
                    "mean_ret": float(np.mean(returns[mask])),
                    "mean_vol": float(np.mean(vols[mask])),
                }

        # Sort by mean_ret to assign: highest return = bull, lowest = bear
        sorted_by_ret = sorted(state_stats.items(), key=lambda x: x[1]["mean_ret"])
        sorted_by_vol = sorted(state_stats.items(), key=lambda x: x[1]["mean_vol"])

        self._state_map[sorted_by_ret[-1][0]] = "bull"
        self._state_map[sorted_by_ret[0][0]]  = "bear"
        self._state_map[sorted_by_vol[-1][0]] = "high_volatility"
        # Remaining state = ranging
        for s in range(self.n_states):
            if s not in self._state_map:
                self._state_map[s] = "ranging"

    def predict(self, df: pd.DataFrame) -> Tuple[str, float]:
        """
        Returns (regime_name, confidence_probability).
        Auto-trains from disk or BTC data if not already trained,
        so 'unknown' is returned only when truly no data is available.
        """
        if not self.is_trained:
            self.ensure_trained()   # try disk → fresh fit
        if not self.is_trained or len(df) < 20:
            return "unknown", 0.0
        try:
            feats  = self._build_features(df.tail(50))
            scaled = self.scaler.transform(feats)
            state  = self.model.predict(scaled)[-1]
            proba  = self.model.predict_proba(scaled)[-1]
            regime = self._state_map.get(state, "unknown")
            return regime, float(np.max(proba))
        except Exception as e:
            log.warning(f"HMM predict failed: {e}")
            return "unknown", 0.0

    def predict_series(self, df: pd.DataFrame) -> pd.Series:
        """Return regime label for every bar in df."""
        if not self.is_trained or len(df) < 20:
            return pd.Series(["unknown"] * len(df), index=df.index)
        try:
            feats  = self._build_features(df)
            scaled = self.scaler.transform(feats)
            states = self.model.predict(scaled)
            regimes = [self._state_map.get(s, "unknown") for s in states]
            return pd.Series(["unknown"] + regimes, index=df.index[:len(regimes) + 1])
        except Exception:
            return pd.Series(["unknown"] * len(df), index=df.index)


# ── Recurrence Quantification Analysis ────────────────────────────────────────

def recurrence_quantification(prices: np.ndarray, eps: float = None,
                               dim: int = 3, tau: int = 1) -> Dict[str, float]:
    """
    RQA measures non-linear dynamics in price series.
    Returns: RR (recurrence rate), DET (determinism), LAM (laminarity), TT (trapping time).
    """
    if len(prices) < 20:
        return {"rr": 0, "det": 0, "lam": 0, "tt": 0}

    prices = (prices - prices.mean()) / (prices.std() + 1e-10)
    n = len(prices) - (dim - 1) * tau
    if n < 5:
        return {"rr": 0, "det": 0, "lam": 0, "tt": 0}

    # Build embedded trajectory
    traj = np.array([prices[i:i + dim * tau:tau] for i in range(n)])

    # Distance matrix
    diff = traj[:, np.newaxis, :] - traj[np.newaxis, :, :]
    dist = np.sqrt((diff ** 2).sum(axis=2))

    if eps is None:
        eps = np.percentile(dist, 10)

    R = (dist <= eps).astype(int)
    np.fill_diagonal(R, 0)

    N = R.shape[0]
    rr = R.sum() / (N * (N - 1))

    # Diagonal lines (determinism)
    diag_lengths = []
    for k in range(1, N):
        diag = np.diag(R, k)
        runs = _run_lengths(diag)
        diag_lengths.extend(runs)
    diag_lengths = [l for l in diag_lengths if l >= 2]
    total_diag = sum(diag_lengths)
    det = total_diag / max(R.sum(), 1)

    # Vertical lines (laminarity)
    vert_lengths = []
    for col in range(N):
        runs = _run_lengths(R[:, col])
        vert_lengths.extend(runs)
    vert_lengths = [l for l in vert_lengths if l >= 2]
    total_vert = sum(vert_lengths)
    lam = total_vert / max(R.sum(), 1)
    tt  = np.mean(vert_lengths) if vert_lengths else 0.0

    return {"rr": float(rr), "det": float(det), "lam": float(lam), "tt": float(tt)}


def _run_lengths(arr: np.ndarray) -> List[int]:
    runs = []
    count = 0
    for val in arr:
        if val == 1:
            count += 1
        else:
            if count > 0:
                runs.append(count)
            count = 0
    if count > 0:
        runs.append(count)
    return runs


# ── Composite signal processor ─────────────────────────────────────────────────

_global_hmm: Optional[MarketRegimeHMM] = None
_kalman: Optional[PriceKalmanFilter] = None


def get_hmm() -> MarketRegimeHMM:
    global _global_hmm
    if _global_hmm is None:
        _global_hmm = MarketRegimeHMM()
        # Try loading persisted model first so regime is never 'unknown' at startup
        _global_hmm.load()
        if not _global_hmm.is_trained:
            # Background auto-train so it doesn't block startup
            import threading
            threading.Thread(
                target=_global_hmm.ensure_trained,
                kwargs={"symbol": "BTCUSDT", "timeframe": "1h", "limit": 500},
                daemon=True, name="hmm-auto-train"
            ).start()
    return _global_hmm


def get_kalman() -> PriceKalmanFilter:
    global _kalman
    if _kalman is None:
        _kalman = PriceKalmanFilter()
    return _kalman


def enrich_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Add all signal processing features to a DataFrame."""
    if len(df) < 64:
        return df

    df = get_kalman().filter_dataframe(df)
    df = add_wavelet_features(df)

    prices = df["close"].values.astype(float)
    cycles = detect_dominant_cycles(prices, top_n=3)
    for i, cyc in enumerate(cycles):
        df[f"cycle_{i+1}_period"] = cyc["period_bars"]
        df[f"cycle_{i+1}_amp"]    = cyc["amplitude"]

    rqa = recurrence_quantification(prices[-60:] if len(prices) >= 60 else prices)
    df["rqa_det"] = rqa["det"]
    df["rqa_lam"] = rqa["lam"]

    return df
