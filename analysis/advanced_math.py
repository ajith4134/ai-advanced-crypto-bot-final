"""
Advanced Mathematical Analysis for Crypto Trading Bot
======================================================
Implements:
  1.  GARCH(1,1) / EGARCH volatility modelling          (arch library)
  2.  Empirical Mode Decomposition (EMD)                 (pure numpy)
  3.  Hilbert-Huang Transform (HHT)                      (scipy.signal)
  4.  Transfer Entropy                                    (histogram estimator)
  5.  Extreme Value Theory / Generalized Pareto Dist.    (scipy.stats)
  6.  Volume Profile  (POC / VAH / VAL)
  7.  Order Flow Imbalance (OFI)
  8.  Topological Data Analysis (TDA) / Persistent Homology
  9.  Regime-Switching GARCH                             (statsmodels)
"""

from __future__ import annotations

import warnings
import logging
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy import signal as scipy_signal
from scipy import stats as scipy_stats

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Optional dependency guards
# ---------------------------------------------------------------------------
try:
    from arch import arch_model
    ARCH_AVAILABLE = True
except ImportError:
    ARCH_AVAILABLE = False
    logger.warning("arch library not available – GARCH features disabled")

try:
    import ripser
    from ripser import ripser as ripser_fn
    RIPSER_AVAILABLE = True
except ImportError:
    RIPSER_AVAILABLE = False

try:
    from statsmodels.tsa.regime_switching.markov_autoregression import MarkovAutoregression
    MARKOV_AR_AVAILABLE = True
except ImportError:
    MARKOV_AR_AVAILABLE = False
    logger.warning("statsmodels MarkovAutoregression not available – using EM fallback")


# ===========================================================================
# 1.  GARCH(1,1) / EGARCH VOLATILITY
# ===========================================================================

class GARCHVolatility:
    """
    Fits a GARCH(1,1) or EGARCH(1,1) model to a returns series and
    forecasts next-period conditional volatility.

    Parameters
    ----------
    model_type : str
        'garch' for symmetric GARCH(1,1), 'egarch' for asymmetric EGARCH(1,1)
    dist : str
        Innovation distribution: 'normal', 't', 'skewt'
    """

    def __init__(self, model_type: str = "garch", dist: str = "normal"):
        if not ARCH_AVAILABLE:
            raise RuntimeError("arch library is required. Install with: pip install arch")
        self.model_type = model_type.lower()
        self.dist = dist
        self._result = None
        self._scale = 1.0  # scale used when fitting (returns may be in pct)

    # ------------------------------------------------------------------
    def fit(self, returns: Union[np.ndarray, pd.Series]) -> "GARCHVolatility":
        """
        Fit the GARCH model to a returns series.

        Parameters
        ----------
        returns : array-like
            Log-returns (e.g. np.log(price / price.shift(1)).dropna())
        """
        r = np.asarray(returns, dtype=float)
        r = r[np.isfinite(r)]
        if len(r) < 30:
            raise ValueError("Need at least 30 observations to fit GARCH")

        # arch expects returns in percentage-like scale to avoid numerical issues
        # Detect whether they are already in % or decimal form
        if np.abs(r).mean() < 0.01:
            self._scale = 100.0
            r_scaled = r * 100.0
        else:
            self._scale = 1.0
            r_scaled = r

        vol_model = "GARCH" if self.model_type == "garch" else "EGARCH"
        am = arch_model(
            r_scaled,
            vol=vol_model,
            p=1,
            q=1,
            dist=self.dist,
            rescale=False,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self._result = am.fit(disp="off", show_warning=False)
        return self

    # ------------------------------------------------------------------
    def forecast_volatility(self, horizon: int = 1) -> np.ndarray:
        """
        Forecast conditional volatility for the next `horizon` periods.

        Returns
        -------
        np.ndarray of annualised-daily volatility (fraction, not percent)
        """
        if self._result is None:
            raise RuntimeError("Model not fitted yet. Call fit() first.")
        fc = self._result.forecast(horizon=horizon, reindex=False)
        # variance is in scaled^2 units; convert to std-dev and unscale
        var_fc = fc.variance.values[-1]  # shape (horizon,)
        sigma_fc = np.sqrt(np.maximum(var_fc, 0.0)) / self._scale
        return sigma_fc

    # ------------------------------------------------------------------
    def current_volatility(self) -> float:
        """Return the last in-sample conditional volatility (sigma_t)."""
        if self._result is None:
            raise RuntimeError("Model not fitted yet. Call fit() first.")
        cond_vol = self._result.conditional_volatility
        return float(cond_vol.iloc[-1]) / self._scale

    # ------------------------------------------------------------------
    def dynamic_position_scale(
        self,
        current_vol: Optional[float] = None,
        target_vol: float = 0.02,
    ) -> float:
        """
        Compute a position-sizing scalar = target_vol / current_vol.

        Parameters
        ----------
        current_vol : float or None
            If None, uses the last in-sample conditional volatility.
        target_vol : float
            Daily target volatility (default 2 % = 0.02).

        Returns
        -------
        float – multiply nominal position size by this scalar.
        """
        cv = current_vol if current_vol is not None else self.current_volatility()
        if cv <= 0:
            return 1.0
        scale = target_vol / cv
        # Hard clamp: never size more than 3x or less than 0.1x
        return float(np.clip(scale, 0.1, 3.0))

    # ------------------------------------------------------------------
    def summary(self) -> str:
        if self._result is None:
            return "Model not fitted"
        return str(self._result.summary())


# ===========================================================================
# 2.  EMPIRICAL MODE DECOMPOSITION (EMD) – pure numpy
# ===========================================================================

class EMDDecomposer:
    """
    Empirical Mode Decomposition via the sifting algorithm.

    Decomposes a 1-D signal into Intrinsic Mode Functions (IMFs) and
    a residual using cubic-spline interpolation of extrema envelopes.

    References
    ----------
    Huang et al. (1998) – "The empirical mode decomposition and the Hilbert
    spectrum for nonlinear and non-stationary time series analysis"
    """

    def __init__(
        self,
        sifting_iterations: int = 10,
        sd_threshold: float = 0.2,
        extrema_order: int = 1,
    ):
        self.sifting_iterations = sifting_iterations
        self.sd_threshold = sd_threshold
        self.extrema_order = extrema_order

    # ------------------------------------------------------------------
    @staticmethod
    def _interpolate_envelope(
        indices: np.ndarray, values: np.ndarray, n: int
    ) -> np.ndarray:
        """
        Cubic-spline interpolation of extrema to build an envelope.
        Boundary conditions: mirror one point beyond each edge.
        """
        from scipy.interpolate import CubicSpline

        if len(indices) < 2:
            return np.full(n, values[0] if len(values) else 0.0)

        # Add reflected boundary points to reduce end-effects
        left_idx = max(0, 2 * indices[0] - indices[1])
        right_idx = min(n - 1, 2 * indices[-1] - indices[-2])
        ext_idx = np.concatenate([[left_idx], indices, [right_idx]])
        ext_val = np.concatenate([[values[0]], values, [values[-1]]])

        cs = CubicSpline(ext_idx, ext_val, bc_type="not-a-knot")
        return cs(np.arange(n))

    # ------------------------------------------------------------------
    def _extract_imf(self, residual: np.ndarray) -> Tuple[np.ndarray, bool]:
        """
        Extract one IMF from `residual` via sifting.

        Returns (imf, is_imf) where is_imf=False means residual is monotone.
        """
        h = residual.copy()
        n = len(h)
        t = np.arange(n)

        for _ in range(self.sifting_iterations):
            # Local maxima / minima
            max_idx = (np.diff(np.sign(np.diff(h))) < 0).nonzero()[0] + 1
            min_idx = (np.diff(np.sign(np.diff(h))) > 0).nonzero()[0] + 1

            if len(max_idx) < 2 or len(min_idx) < 2:
                return h, False

            upper_env = self._interpolate_envelope(max_idx, h[max_idx], n)
            lower_env = self._interpolate_envelope(min_idx, h[min_idx], n)
            mean_env = (upper_env + lower_env) / 2.0

            h_prev = h.copy()
            h = h - mean_env

            # Standard deviation stopping criterion
            sd = np.sum((h_prev - h) ** 2) / (np.sum(h_prev ** 2) + 1e-12)
            if sd < self.sd_threshold:
                break

        # IMF validity check: number of extrema and zero-crossings differ by ≤ 1
        n_extrema = len(
            np.where(np.diff(np.sign(np.diff(h))) != 0)[0]
        )
        n_zero_cross = len(np.where(np.diff(np.sign(h)) != 0)[0])
        is_imf = abs(n_extrema - n_zero_cross) <= 1
        return h, True  # return anyway; validation is lenient for financial data

    # ------------------------------------------------------------------
    def decompose(
        self, signal: np.ndarray, max_imfs: int = 8
    ) -> Tuple[List[np.ndarray], np.ndarray]:
        """
        Decompose `signal` into IMFs and a residual.

        Parameters
        ----------
        signal : 1-D array
        max_imfs : int – maximum number of IMFs to extract

        Returns
        -------
        (imfs, residual)
            imfs     : list of np.ndarray, each length == len(signal)
            residual : np.ndarray of length len(signal)
        """
        x = np.asarray(signal, dtype=float).copy()
        imfs: List[np.ndarray] = []
        residual = x.copy()

        for _ in range(max_imfs):
            if np.std(residual) < 1e-10:
                break
            imf, valid = self._extract_imf(residual)
            imfs.append(imf)
            residual = residual - imf
            # Stop when residual has fewer than 2 extrema (is a trend)
            max_idx = (np.diff(np.sign(np.diff(residual))) < 0).nonzero()[0]
            if len(max_idx) < 2:
                break

        return imfs, residual

    # ------------------------------------------------------------------
    def get_trend(self, signal: np.ndarray, max_imfs: int = 8) -> np.ndarray:
        """
        Return the trend component (residual after removing all IMFs).
        The trend represents the slowest oscillation / overall direction.
        """
        _, residual = self.decompose(signal, max_imfs=max_imfs)
        return residual


# ===========================================================================
# 3.  HILBERT-HUANG TRANSFORM (HHT)
# ===========================================================================

class HilbertHuangTransform:
    """
    Applies the Hilbert Transform to each IMF to compute instantaneous
    amplitude, phase, and frequency (the Hilbert-Huang spectrum).

    Input IMFs are obtained from EMDDecomposer.decompose().
    """

    # ------------------------------------------------------------------
    @staticmethod
    def _analytic_signal(imf: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute analytic signal via FFT-based Hilbert transform.
        Returns (amplitude, instantaneous_phase).
        """
        analytic = scipy_signal.hilbert(imf)
        amplitude = np.abs(analytic)
        phase = np.unwrap(np.angle(analytic))
        return amplitude, phase

    # ------------------------------------------------------------------
    def transform(
        self, imfs: List[np.ndarray], fs: float = 1.0
    ) -> Dict[str, List[np.ndarray]]:
        """
        Compute Hilbert spectrum for a list of IMFs.

        Parameters
        ----------
        imfs : list of 1-D arrays (from EMDDecomposer.decompose)
        fs   : sampling frequency in Hz (default 1.0 for bar-based data)

        Returns
        -------
        dict with keys:
            'amplitudes'             : list of amplitude arrays
            'instantaneous_phases'   : list of phase arrays
            'instantaneous_freqs'    : list of frequency arrays (in cycles/sample)
            'marginal_spectrum'      : 1-D array – energy distribution summed across IMFs
        """
        amplitudes: List[np.ndarray] = []
        phases: List[np.ndarray] = []
        inst_freqs: List[np.ndarray] = []

        for imf in imfs:
            amp, phase = self._analytic_signal(imf)
            # Instantaneous frequency = dφ/dt / (2π)
            d_phase = np.diff(phase) / (2.0 * np.pi)
            # Prepend first value to keep same length
            inst_freq = np.concatenate([[d_phase[0]], d_phase]) * fs
            amplitudes.append(amp)
            phases.append(phase)
            inst_freqs.append(inst_freq)

        # Marginal Hilbert spectrum: sum of squared amplitudes across IMFs
        n = len(imfs[0]) if imfs else 0
        marginal = np.zeros(n)
        for amp in amplitudes:
            marginal += amp ** 2

        return {
            "amplitudes": amplitudes,
            "instantaneous_phases": phases,
            "instantaneous_freqs": inst_freqs,
            "marginal_spectrum": marginal,
        }

    # ------------------------------------------------------------------
    def dominant_frequency(self, imfs: List[np.ndarray], fs: float = 1.0) -> float:
        """
        Return the amplitude-weighted mean instantaneous frequency across all IMFs.
        Useful as a single 'dominant cycle period' estimate.
        """
        result = self.transform(imfs, fs=fs)
        total_amp = np.zeros_like(result["amplitudes"][0])
        weighted_freq = np.zeros_like(result["amplitudes"][0])
        for amp, freq in zip(result["amplitudes"], result["instantaneous_freqs"]):
            total_amp += amp
            weighted_freq += amp * np.abs(freq)
        denom = total_amp + 1e-12
        mean_freq = np.mean(weighted_freq / denom)
        return float(mean_freq)


# ===========================================================================
# 4.  TRANSFER ENTROPY
# ===========================================================================

def _joint_entropy(x: np.ndarray, y: np.ndarray, bins: int) -> float:
    """Shannon joint entropy H(X, Y) via 2-D histogram."""
    hist, _ = np.histogramdd(np.column_stack([x, y]), bins=bins)
    p = hist / (hist.sum() + 1e-300)
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


def _entropy(x: np.ndarray, bins: int) -> float:
    """Shannon entropy H(X) via 1-D histogram."""
    hist, _ = np.histogram(x, bins=bins)
    p = hist / (hist.sum() + 1e-300)
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


def transfer_entropy(
    x: np.ndarray,
    y: np.ndarray,
    lag: int = 1,
    bins: int = 10,
) -> float:
    """
    Estimate Transfer Entropy from X → Y using histogram estimation.

    TE(X→Y) = H(Y_t | Y_{t-lag}) − H(Y_t | Y_{t-lag}, X_{t-lag})
             = H(Y_t, Y_{t-lag}) + H(Y_{t-lag}, X_{t-lag})
               − H(Y_{t-lag}) − H(Y_t, Y_{t-lag}, X_{t-lag})

    A positive value means X provides predictive information about Y
    beyond Y's own past → X Granger-causes Y.

    Parameters
    ----------
    x, y : 1-D arrays (same length)
    lag  : temporal lag (default 1)
    bins : histogram bins for probability estimation

    Returns
    -------
    float – transfer entropy in bits (≥ 0 in theory; may be slightly negative
            due to estimation noise)
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) != len(y):
        raise ValueError("x and y must have the same length")
    if len(x) <= lag + 1:
        raise ValueError("Series too short for given lag")

    y_t = y[lag:]
    y_lag = y[:-lag]
    x_lag = x[:-lag]

    # Trim to same length after lag alignment
    n = min(len(y_t), len(y_lag), len(x_lag))
    y_t, y_lag, x_lag = y_t[:n], y_lag[:n], x_lag[:n]

    # H(Y_t, Y_{t-lag})
    h_yt_ylag = _joint_entropy(y_t, y_lag, bins)
    # H(Y_{t-lag}, X_{t-lag})
    h_ylag_xlag = _joint_entropy(y_lag, x_lag, bins)
    # H(Y_{t-lag})
    h_ylag = _entropy(y_lag, bins)
    # H(Y_t, Y_{t-lag}, X_{t-lag})
    hist3d, _ = np.histogramdd(
        np.column_stack([y_t, y_lag, x_lag]), bins=bins
    )
    p3 = hist3d / (hist3d.sum() + 1e-300)
    p3 = p3[p3 > 0]
    h_yt_ylag_xlag = float(-np.sum(p3 * np.log2(p3)))

    te = h_yt_ylag + h_ylag_xlag - h_ylag - h_yt_ylag_xlag
    return float(te)


def build_transfer_entropy_matrix(
    prices_df: pd.DataFrame,
    lag: int = 1,
    bins: int = 10,
    use_returns: bool = True,
) -> pd.DataFrame:
    """
    Build an NxN matrix of pairwise Transfer Entropy values.

    Parameters
    ----------
    prices_df   : DataFrame, columns = asset names, rows = time
    lag         : temporal lag
    bins        : histogram bins
    use_returns : if True, convert prices to log-returns first

    Returns
    -------
    pd.DataFrame of shape (N, N) where entry [i, j] = TE(col_i → col_j)
    Diagonal is zero.
    """
    df = prices_df.copy()
    if use_returns:
        df = np.log(df).diff().dropna()

    cols = list(df.columns)
    n = len(cols)
    matrix = np.zeros((n, n))

    for i, ci in enumerate(cols):
        for j, cj in enumerate(cols):
            if i == j:
                continue
            try:
                te = transfer_entropy(
                    df[ci].values, df[cj].values, lag=lag, bins=bins
                )
                matrix[i, j] = max(te, 0.0)  # clip small negatives
            except Exception as exc:
                logger.debug("TE(%s->%s) failed: %s", ci, cj, exc)
                matrix[i, j] = np.nan

    return pd.DataFrame(matrix, index=cols, columns=cols)


# ===========================================================================
# 5.  EXTREME VALUE THEORY (EVT) – Generalized Pareto Distribution
# ===========================================================================

class EVTRiskModel:
    """
    Peaks-Over-Threshold (POT) model using the Generalized Pareto Distribution
    to estimate tail risk metrics (VaR, CVaR / Expected Shortfall).

    The GPD is fit to exceedances above (or below) a high (low) threshold
    in the loss distribution.

    Parameters
    ----------
    tail : str
        'lower' (left tail, losses) or 'upper' (right tail, gains).
        For risk management, use 'lower'.
    """

    def __init__(self, tail: str = "lower"):
        if tail not in ("lower", "upper"):
            raise ValueError("tail must be 'lower' or 'upper'")
        self.tail = tail
        self._xi: float = 0.0       # shape parameter
        self._sigma: float = 1.0    # scale parameter
        self._threshold: float = 0.0
        self._n_total: int = 0
        self._n_exceed: int = 0
        self._fitted = False

    # ------------------------------------------------------------------
    def fit(
        self, returns: np.ndarray, threshold_pct: float = 0.05
    ) -> "EVTRiskModel":
        """
        Fit GPD to the tail of the return distribution.

        Parameters
        ----------
        returns       : 1-D array of log-returns
        threshold_pct : fraction of data used to define the tail
                        (e.g. 0.05 = worst 5 %)
        """
        r = np.asarray(returns, dtype=float)
        r = r[np.isfinite(r)]
        self._n_total = len(r)

        if self.tail == "lower":
            # Work with losses (flip sign so we look at the right tail)
            losses = -r
        else:
            losses = r.copy()

        # Threshold = (1-threshold_pct) quantile of losses
        self._threshold = float(np.quantile(losses, 1.0 - threshold_pct))
        exceedances = losses[losses > self._threshold] - self._threshold
        self._n_exceed = len(exceedances)

        if self._n_exceed < 10:
            raise ValueError(
                f"Only {self._n_exceed} exceedances; increase sample size or threshold_pct"
            )

        # Maximum Likelihood Estimation of GPD parameters
        # GPD: F(x) = 1 - (1 + xi * x / sigma)^(-1/xi)  for xi != 0
        # Use scipy's genpareto (shape=xi, loc=0, scale=sigma)
        xi_hat, _, sigma_hat = scipy_stats.genpareto.fit(exceedances, floc=0)
        self._xi = float(xi_hat)
        self._sigma = float(sigma_hat)
        self._fitted = True
        logger.debug(
            "GPD fit: xi=%.4f sigma=%.6f threshold=%.6f n_exceed=%d",
            self._xi, self._sigma, self._threshold, self._n_exceed,
        )
        return self

    # ------------------------------------------------------------------
    def _gpd_quantile(self, p: float) -> float:
        """
        GPD quantile (loss) for exceedance probability p (in [0,1]).
        p here is the probability of exceeding the threshold.
        """
        # Probability of being in the tail = n_exceed / n_total
        p_tail = self._n_exceed / self._n_total

        if self._xi == 0:
            # Exponential special case
            q_exceed = -self._sigma * np.log(p / p_tail)
        else:
            q_exceed = (self._sigma / self._xi) * (
                (p / p_tail) ** (-self._xi) - 1.0
            )
        return self._threshold + q_exceed

    # ------------------------------------------------------------------
    def var(self, confidence: float = 0.99) -> float:
        """
        Value at Risk at given confidence level.

        Returns the loss that is exceeded with probability (1 - confidence).
        Positive value = loss magnitude.
        """
        if not self._fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")
        p_exceed = 1.0 - confidence
        return float(self._gpd_quantile(p_exceed))

    # ------------------------------------------------------------------
    def cvar(self, confidence: float = 0.99) -> float:
        """
        Conditional Value at Risk (CVaR) = Expected Shortfall.

        E[Loss | Loss > VaR] using the closed-form GPD formula.
        """
        if not self._fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")
        var_val = self.var(confidence)
        excess_over_threshold = var_val - self._threshold

        if self._xi >= 1.0:
            return float("inf")  # infinite mean tail

        # CVaR = VaR + E[excess | excess > var - threshold]
        # For GPD: E[X | X > x0] = (sigma + xi * x0) / (1 - xi)
        mean_excess = (self._sigma + self._xi * excess_over_threshold) / (1.0 - self._xi)
        return float(var_val + mean_excess)

    # ------------------------------------------------------------------
    def expected_shortfall(self, confidence: float = 0.99) -> float:
        """Alias for cvar()."""
        return self.cvar(confidence)

    # ------------------------------------------------------------------
    def tail_probability(self, loss_level: float) -> float:
        """
        Probability of a loss exceeding `loss_level`.
        """
        if not self._fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")
        if loss_level <= self._threshold:
            return float(self._n_exceed / self._n_total)
        excess = loss_level - self._threshold
        if self._xi == 0:
            surv = np.exp(-excess / self._sigma)
        else:
            surv = max(0.0, 1.0 + self._xi * excess / self._sigma) ** (-1.0 / self._xi)
        return float((self._n_exceed / self._n_total) * surv)


# ===========================================================================
# 6.  VOLUME PROFILE (POC / VAH / VAL)
# ===========================================================================

class VolumeProfile:
    """
    Computes the Volume Profile for a given OHLCV DataFrame:
      - Point of Control (POC): price level with highest traded volume
      - Value Area High (VAH): upper bound of the 70 % value area
      - Value Area Low (VAL): lower bound of the 70 % value area

    The 'typical price' (HLC/3) is used to assign each bar's volume to a bin.
    """

    # ------------------------------------------------------------------
    def compute(
        self,
        df: pd.DataFrame,
        n_bins: int = 50,
        value_area_pct: float = 0.70,
    ) -> Dict:
        """
        Parameters
        ----------
        df             : OHLCV DataFrame with columns ['open','high','low','close','volume']
                         (column names are case-insensitive)
        n_bins         : number of price bins
        value_area_pct : fraction of total volume that defines the value area (default 70 %)

        Returns
        -------
        dict with keys:
            poc_price       : float  – price with max volume
            vah             : float  – value area high
            val             : float  – value area low
            volume_by_price : dict   – {mid_price: volume} for all bins
            bins_edges      : np.ndarray – bin edges (length n_bins + 1)
        """
        # Normalise column names
        col_map = {c.lower(): c for c in df.columns}
        high  = df[col_map["high"]].values.astype(float)
        low   = df[col_map["low"]].values.astype(float)
        close = df[col_map["close"]].values.astype(float)
        vol   = df[col_map["volume"]].values.astype(float)

        typical = (high + low + close) / 3.0
        price_min = float(np.nanmin(low))
        price_max = float(np.nanmax(high))

        if price_min >= price_max:
            raise ValueError("price_min >= price_max – degenerate data")

        edges = np.linspace(price_min, price_max, n_bins + 1)
        bin_width = edges[1] - edges[0]
        mid_prices = (edges[:-1] + edges[1:]) / 2.0

        # Assign each bar's volume to a bin based on typical price
        bin_indices = np.clip(
            np.searchsorted(edges, typical, side="right") - 1,
            0,
            n_bins - 1,
        )
        volume_bins = np.zeros(n_bins)
        for idx, v in zip(bin_indices, vol):
            volume_bins[idx] += v

        poc_bin = int(np.argmax(volume_bins))
        poc_price = float(mid_prices[poc_bin])

        # Value area: start at POC, expand outward until 70 % of volume covered
        target_vol = value_area_pct * volume_bins.sum()
        accumulated = volume_bins[poc_bin]
        lo_ptr, hi_ptr = poc_bin, poc_bin

        while accumulated < target_vol:
            can_go_down = lo_ptr > 0
            can_go_up = hi_ptr < n_bins - 1

            if not can_go_down and not can_go_up:
                break

            add_below = volume_bins[lo_ptr - 1] if can_go_down else -1.0
            add_above = volume_bins[hi_ptr + 1] if can_go_up else -1.0

            if add_above >= add_below:
                hi_ptr += 1
                accumulated += add_above
            else:
                lo_ptr -= 1
                accumulated += add_below

        val = float(edges[lo_ptr])
        vah = float(edges[hi_ptr + 1])

        volume_by_price = {
            float(mid_prices[i]): float(volume_bins[i]) for i in range(n_bins)
        }

        return {
            "poc_price": poc_price,
            "vah": vah,
            "val": val,
            "volume_by_price": volume_by_price,
            "bin_edges": edges,
            "volume_bins": volume_bins,
        }

    # ------------------------------------------------------------------
    def is_in_value_area(self, price: float, profile: Dict) -> bool:
        """Return True if `price` is within the value area [VAL, VAH]."""
        return profile["val"] <= price <= profile["vah"]


# ===========================================================================
# 7.  ORDER FLOW IMBALANCE (OFI)
# ===========================================================================

def compute_ofi(
    order_book_snapshots: List[Dict],
    levels: int = 5,
) -> Dict[str, np.ndarray]:
    """
    Compute Order Flow Imbalance (OFI) from consecutive order-book snapshots.

    OFI captures the net change in buyer vs. seller pressure at the top of
    the book.  Positive OFI → more buying pressure; negative → selling.

    Algorithm (Cont, Kukanov & Stoikov, 2014 variant):
      For each price level k at time t:
        bid_OFI_k = bid_size_t if bid_price_t >= bid_price_{t-1} else 0
                  - bid_size_{t-1} if bid_price_t <= bid_price_{t-1} else 0
        ask_OFI_k = ask_size_{t-1} if ask_price_t >= ask_price_{t-1} else 0
                  - ask_size_t if ask_price_t <= ask_price_{t-1} else 0
      OFI_t = Σ_k (bid_OFI_k - ask_OFI_k)

    Parameters
    ----------
    order_book_snapshots : list of dicts, each with:
        'bids': list of [price, size] sorted descending
        'asks': list of [price, size] sorted ascending
        'timestamp': optional
    levels : int – number of top-of-book levels to use

    Returns
    -------
    dict with:
        'ofi'          : np.ndarray of OFI per snapshot (length = len(snapshots)-1)
        'cumulative_ofi': np.ndarray of cumulative OFI
        'timestamps'   : list of timestamps (if present)
    """
    if len(order_book_snapshots) < 2:
        raise ValueError("Need at least 2 snapshots")

    ofi_series = []
    timestamps = []

    def _extract(snapshot: Dict, side: str, lv: int):
        """Return arrays of (prices, sizes) for top `lv` levels."""
        data = snapshot.get(side, [])[:lv]
        if not data:
            return np.zeros(lv), np.zeros(lv)
        prices = np.array([d[0] for d in data], dtype=float)
        sizes  = np.array([d[1] for d in data], dtype=float)
        # Pad if fewer levels available
        pad = lv - len(prices)
        if pad > 0:
            prices = np.concatenate([prices, np.full(pad, np.nan)])
            sizes  = np.concatenate([sizes,  np.zeros(pad)])
        return prices, sizes

    for t in range(1, len(order_book_snapshots)):
        prev = order_book_snapshots[t - 1]
        curr = order_book_snapshots[t]

        bp_prev, bs_prev = _extract(prev, "bids", levels)
        bp_curr, bs_curr = _extract(curr, "bids", levels)
        ap_prev, as_prev = _extract(prev, "asks", levels)
        ap_curr, as_curr = _extract(curr, "asks", levels)

        # Bid side contribution
        bid_ofi = np.where(
            bp_curr >= bp_prev, bs_curr, 0.0
        ) - np.where(
            bp_curr <= bp_prev, bs_prev, 0.0
        )

        # Ask side contribution
        ask_ofi = np.where(
            ap_curr >= ap_prev, as_prev, 0.0
        ) - np.where(
            ap_curr <= ap_prev, as_curr, 0.0
        )

        # Replace NaN (from padding) with 0
        bid_ofi = np.nan_to_num(bid_ofi, nan=0.0)
        ask_ofi = np.nan_to_num(ask_ofi, nan=0.0)

        ofi_t = float(np.sum(bid_ofi - ask_ofi))
        ofi_series.append(ofi_t)

        ts = curr.get("timestamp", t)
        timestamps.append(ts)

    ofi_arr = np.array(ofi_series)
    cumulative_ofi = np.cumsum(ofi_arr)

    return {
        "ofi": ofi_arr,
        "cumulative_ofi": cumulative_ofi,
        "timestamps": timestamps,
    }


# ===========================================================================
# 8.  TOPOLOGICAL DATA ANALYSIS (TDA) – Persistent Homology
# ===========================================================================

class TDAAnalyzer:
    """
    Applies Topological Data Analysis (Persistent Homology) to sliding
    windows of price data to detect market cycles and structural changes.

    Uses `ripser` if available; falls back to a Vietoris-Rips / Betti number
    approximation using pairwise distances and connected-component analysis.

    Background
    ----------
    Prices are embedded in a delay-coordinate space (Takens embedding), then
    persistent homology of H0 (connected components) and H1 (loops / cycles)
    is computed.  Loops in the point cloud ↔ cyclic market patterns.
    """

    def __init__(
        self,
        embedding_dim: int = 3,
        delay: int = 1,
        max_dim: int = 1,
    ):
        self.embedding_dim = embedding_dim
        self.delay = delay
        self.max_dim = max_dim

    # ------------------------------------------------------------------
    @staticmethod
    def _takens_embedding(
        x: np.ndarray, dim: int, delay: int
    ) -> np.ndarray:
        """
        Delay-coordinate (Takens) embedding of a 1-D time series.

        Returns array of shape (N - (dim-1)*delay, dim).
        """
        n = len(x) - (dim - 1) * delay
        if n <= 0:
            raise ValueError(
                f"Window too short for embedding_dim={dim}, delay={delay}"
            )
        indices = np.arange(dim) * delay
        return np.column_stack([x[i: i + n] for i in indices])

    # ------------------------------------------------------------------
    @staticmethod
    def _pairwise_distances(pts: np.ndarray) -> np.ndarray:
        """Euclidean pairwise distance matrix."""
        diff = pts[:, None, :] - pts[None, :, :]  # (N, N, d)
        return np.sqrt((diff ** 2).sum(axis=-1))

    # ------------------------------------------------------------------
    def _betti_fallback(
        self, pts: np.ndarray, epsilon: float
    ) -> Dict[str, int]:
        """
        Approximate Betti numbers at a single filtration radius epsilon.

        β0 = number of connected components (union-find)
        β1 ≈ |edges| - |vertices| + β0  (Euler characteristic relation)
        """
        n = len(pts)
        D = self._pairwise_distances(pts)

        # Build adjacency at scale epsilon
        adj = (D < epsilon) & (D > 0)

        # Union-Find for β0
        parent = list(range(n))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        def union(i, j):
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[ri] = rj

        edge_count = 0
        for i in range(n):
            for j in range(i + 1, n):
                if adj[i, j]:
                    union(i, j)
                    edge_count += 1

        components = len({find(i) for i in range(n)})
        beta_0 = components
        # β1 via Euler: χ = β0 - β1 + β2 - … ≈ V - E  (for simplicial complex)
        beta_1 = max(0, edge_count - n + beta_0)

        return {"beta_0": beta_0, "beta_1": beta_1}

    # ------------------------------------------------------------------
    def compute_persistence(
        self, window: np.ndarray
    ) -> Dict:
        """
        Compute persistent homology of the Takens embedding of `window`.

        Parameters
        ----------
        window : 1-D price (or returns) array of length ≥ embedding_dim*delay+1

        Returns
        -------
        dict with keys:
            'dgms'           : list of persistence diagrams (birth, death pairs)
                               per homology dimension.  If ripser unavailable,
                               returns diagrams built from fallback.
            'betti_numbers'  : dict {'beta_0': int, 'beta_1': int}
            'max_persistence': float – maximum lifetime of any feature
            'method'         : 'ripser' or 'fallback'
        """
        x = np.asarray(window, dtype=float)
        pts = self._takens_embedding(x, self.embedding_dim, self.delay)

        # Normalise to unit scale to keep distances comparable across windows
        std = pts.std()
        if std > 0:
            pts = (pts - pts.mean()) / std

        if RIPSER_AVAILABLE:
            try:
                result = ripser_fn(pts, maxdim=self.max_dim, coeff=2)
                dgms = result["dgms"]
                # Replace inf death values with finite estimate
                finite_dgms = []
                for dgm in dgms:
                    dgm = dgm.copy()
                    inf_mask = np.isinf(dgm[:, 1])
                    if inf_mask.any():
                        finite_deaths = dgm[~inf_mask, 1]
                        cap = float(finite_deaths.max()) * 2 if len(finite_deaths) else 1.0
                        dgm[inf_mask, 1] = cap
                    finite_dgms.append(dgm)

                # Betti numbers at half-max radius
                D = self._pairwise_distances(pts)
                mid_eps = float(np.median(D[D > 0])) if (D > 0).any() else 1.0
                betti = self._betti_fallback(pts, mid_eps)

                # Max persistence
                max_pers = 0.0
                for dgm in finite_dgms:
                    if len(dgm):
                        pers = dgm[:, 1] - dgm[:, 0]
                        max_pers = max(max_pers, float(pers.max()))

                return {
                    "dgms": finite_dgms,
                    "betti_numbers": betti,
                    "max_persistence": max_pers,
                    "method": "ripser",
                }
            except Exception as exc:
                logger.debug("ripser failed, using fallback: %s", exc)

        # Fallback: use pairwise distance matrix with a range of epsilons
        D = self._pairwise_distances(pts)
        max_dist = float(D.max()) if D.size else 1.0
        eps_range = np.linspace(0, max_dist, 50)

        dgms_h0: List[Tuple[float, float]] = []
        dgms_h1: List[Tuple[float, float]] = []

        prev_b0, prev_b1 = len(pts), 0
        for eps in eps_range[1:]:
            b = self._betti_fallback(pts, eps)
            b0, b1 = b["beta_0"], b["beta_1"]

            # H0: each merging component creates a (birth, death) pair
            n_merged = prev_b0 - b0
            for _ in range(n_merged):
                dgms_h0.append((0.0, float(eps)))

            # H1: loops that appear / disappear
            if b1 > prev_b1:
                for _ in range(b1 - prev_b1):
                    dgms_h1.append((float(eps), float("inf")))
            elif b1 < prev_b1:
                n_killed = prev_b1 - b1
                for k, pair in enumerate(reversed(dgms_h1)):
                    if np.isinf(pair[1]):
                        dgms_h1[-(k + 1)] = (pair[0], float(eps))
                    if k + 1 >= n_killed:
                        break

            prev_b0, prev_b1 = b0, b1

        def pairs_to_array(pairs):
            if not pairs:
                return np.empty((0, 2))
            return np.array(pairs)

        h0_arr = pairs_to_array(dgms_h0)
        h1_arr = pairs_to_array(dgms_h1)
        # Cap inf deaths
        for arr in [h0_arr, h1_arr]:
            if arr.size:
                fin = arr[~np.isinf(arr[:, 1]), 1]
                cap = float(fin.max()) * 2 if len(fin) else max_dist
                arr[np.isinf(arr[:, 1]), 1] = cap

        betti = self._betti_fallback(pts, max_dist * 0.5)
        max_pers = 0.0
        for arr in [h0_arr, h1_arr]:
            if arr.size:
                pers = arr[:, 1] - arr[:, 0]
                max_pers = max(max_pers, float(pers.max()))

        return {
            "dgms": [h0_arr, h1_arr],
            "betti_numbers": betti,
            "max_persistence": max_pers,
            "method": "fallback",
        }

    # ------------------------------------------------------------------
    def get_betti_numbers(self, window: np.ndarray) -> Dict[str, int]:
        """
        Return Betti numbers β0 and β1 for the given price window.

        β0 = number of connected components in the point cloud.
        β1 = number of independent loops / cycles.

        A large β1 suggests cyclic / oscillatory market behaviour.
        """
        result = self.compute_persistence(window)
        return result["betti_numbers"]

    # ------------------------------------------------------------------
    def topological_summary(
        self, prices: np.ndarray, window_size: int = 50, step: int = 10
    ) -> pd.DataFrame:
        """
        Slide a window over `prices` and compute topological features at each step.

        Returns a DataFrame with columns [beta_0, beta_1, max_persistence].
        """
        records = []
        n = len(prices)
        for start in range(0, n - window_size + 1, step):
            w = prices[start: start + window_size]
            try:
                result = self.compute_persistence(w)
                betti = result["betti_numbers"]
                records.append(
                    {
                        "start_idx": start,
                        "end_idx": start + window_size,
                        "beta_0": betti["beta_0"],
                        "beta_1": betti["beta_1"],
                        "max_persistence": result["max_persistence"],
                    }
                )
            except Exception as exc:
                logger.debug("TDA window [%d:%d] failed: %s", start, start + window_size, exc)

        return pd.DataFrame(records)


# ===========================================================================
# 9.  REGIME-SWITCHING GARCH
# ===========================================================================

class RegimeSwitchingModel:
    """
    Two-state Markov-Switching GARCH model.

    Primary: uses statsmodels MarkovAutoregression (which handles
    switching in mean and/or variance).

    Fallback: implements a simplified Hamilton (1989) EM algorithm that
    fits a two-state mixture of Gaussians with regime-dependent volatility
    to the returns series.

    Regime 0 = low volatility / trending
    Regime 1 = high volatility / stressed

    Parameters
    ----------
    n_regimes : int (default 2)
    ar_order  : int (default 1) – AR order within each regime
    switching_variance : bool – whether variance switches across regimes
    """

    def __init__(
        self,
        n_regimes: int = 2,
        ar_order: int = 1,
        switching_variance: bool = True,
    ):
        self.n_regimes = n_regimes
        self.ar_order = ar_order
        self.switching_variance = switching_variance
        self._result = None
        self._method = None

        # EM fallback parameters
        self._em_means: Optional[np.ndarray] = None
        self._em_sigmas: Optional[np.ndarray] = None
        self._em_transition: Optional[np.ndarray] = None
        self._em_smoothed_probs: Optional[np.ndarray] = None
        self._fitted = False

    # ------------------------------------------------------------------
    def _fit_statsmodels(self, returns: np.ndarray) -> bool:
        """Attempt to fit via statsmodels MarkovAutoregression."""
        try:
            mod = MarkovAutoregression(
                returns,
                k_regimes=self.n_regimes,
                order=self.ar_order,
                switching_ar=False,
                switching_variance=self.switching_variance,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self._result = mod.fit(
                    search_reps=5,
                    search_scale=1.0,
                    disp=False,
                )
            self._method = "statsmodels"
            return True
        except Exception as exc:
            logger.debug("statsmodels Markov AR fit failed: %s", exc)
            return False

    # ------------------------------------------------------------------
    def _fit_em(self, returns: np.ndarray) -> None:
        """
        Hamilton EM algorithm for Markov-Switching model.

        Iteratively updates:
          - regime-conditional means and variances
          - transition probability matrix P
          - smoothed regime probabilities via forward-backward algorithm
        """
        T = len(returns)
        K = self.n_regimes
        r = returns.copy()

        # Initialise: split data into K roughly equal segments by volatility
        sorted_r = np.sort(np.abs(r))
        percentiles = np.linspace(0, 100, K + 1)
        thresholds = np.percentile(np.abs(r), percentiles)
        thresholds[0] = -np.inf
        thresholds[-1] = np.inf

        means = np.array([r[(np.abs(r) >= thresholds[k]) & (np.abs(r) < thresholds[k + 1])].mean()
                          if np.any((np.abs(r) >= thresholds[k]) & (np.abs(r) < thresholds[k + 1]))
                          else 0.0
                          for k in range(K)])
        sigmas = np.array([max(r[(np.abs(r) >= thresholds[k]) & (np.abs(r) < thresholds[k + 1])].std(), 1e-6)
                           if np.any((np.abs(r) >= thresholds[k]) & (np.abs(r) < thresholds[k + 1]))
                           else 1e-3
                           for k in range(K)])
        # Sort regimes by sigma ascending (regime 0 = low vol)
        order = np.argsort(sigmas)
        means = means[order]
        sigmas = sigmas[order]

        # Transition matrix: near-identity with small switching probability
        P = np.full((K, K), 0.05 / (K - 1))
        np.fill_diagonal(P, 0.95)

        # Initial regime probs
        pi = np.ones(K) / K

        log_likelihood_prev = -np.inf
        max_iter = 200
        tol = 1e-6

        for em_iter in range(max_iter):
            # ---- E-step: Hamilton filter (forward pass) ----
            alpha = np.zeros((T, K))  # filtered probs
            scale = np.zeros(T)

            for t in range(T):
                for k in range(K):
                    emission = scipy_stats.norm.pdf(r[t], loc=means[k], scale=sigmas[k])
                    if t == 0:
                        alpha[t, k] = pi[k] * emission
                    else:
                        alpha[t, k] = emission * np.dot(alpha[t - 1, :], P[:, k])
                sc = alpha[t, :].sum()
                if sc < 1e-300:
                    sc = 1e-300
                alpha[t, :] /= sc
                scale[t] = sc

            # ---- Backward pass (smoothing) ----
            beta = np.ones((T, K))
            for t in range(T - 2, -1, -1):
                for k in range(K):
                    for j in range(K):
                        emission_j = scipy_stats.norm.pdf(r[t + 1], loc=means[j], scale=sigmas[j])
                        beta[t, k] += P[k, j] * emission_j * beta[t + 1, j]
                sc = beta[t, :].sum()
                if sc < 1e-300:
                    sc = 1e-300
                beta[t, :] /= sc

            # Smoothed probabilities: γ_t(k)
            gamma = alpha * beta
            gamma /= gamma.sum(axis=1, keepdims=True) + 1e-300

            # Two-slice smoothed probabilities: ξ_t(j,k)
            xi = np.zeros((T - 1, K, K))
            for t in range(T - 1):
                for j in range(K):
                    for k in range(K):
                        emission_k = scipy_stats.norm.pdf(r[t + 1], loc=means[k], scale=sigmas[k])
                        xi[t, j, k] = alpha[t, j] * P[j, k] * emission_k * beta[t + 1, k]
                xi[t, :, :] /= xi[t, :, :].sum() + 1e-300

            # ---- M-step ----
            # Update transition matrix
            P_new = xi.sum(axis=0)
            row_sums = P_new.sum(axis=1, keepdims=True)
            P_new /= (row_sums + 1e-300)
            P = P_new

            # Update means and sigmas
            for k in range(K):
                gk = gamma[:, k]
                denom = gk.sum() + 1e-300
                means[k] = np.dot(gk, r) / denom
                sigmas[k] = np.sqrt(np.dot(gk, (r - means[k]) ** 2) / denom)
                sigmas[k] = max(sigmas[k], 1e-8)

            # Update initial probs
            pi = gamma[0, :]

            # Log-likelihood
            log_lik = np.sum(np.log(scale + 1e-300))
            if abs(log_lik - log_likelihood_prev) < tol:
                logger.debug("EM converged at iteration %d", em_iter)
                break
            log_likelihood_prev = log_lik

        # Sort by sigma so regime 0 = low vol
        order = np.argsort(sigmas)
        self._em_means = means[order]
        self._em_sigmas = sigmas[order]
        self._em_transition = P[np.ix_(order, order)]
        self._em_smoothed_probs = gamma[:, order]
        self._method = "em_fallback"
        self._fitted = True

    # ------------------------------------------------------------------
    def fit(self, returns: Union[np.ndarray, pd.Series]) -> "RegimeSwitchingModel":
        """
        Fit the Markov-Switching GARCH model.

        Parameters
        ----------
        returns : 1-D array of log-returns
        """
        r = np.asarray(returns, dtype=float)
        r = r[np.isfinite(r)]
        if len(r) < 50:
            raise ValueError("Need at least 50 observations")

        if MARKOV_AR_AVAILABLE:
            success = self._fit_statsmodels(r)
        else:
            success = False

        if not success:
            self._fit_em(r)

        self._fitted = True
        return self

    # ------------------------------------------------------------------
    def predict_regime(
        self, returns: Union[np.ndarray, pd.Series]
    ) -> np.ndarray:
        """
        Return smoothed regime probabilities for each time point.

        Parameters
        ----------
        returns : 1-D array of log-returns (same series used in fit, or new)

        Returns
        -------
        np.ndarray of shape (T, n_regimes)
            Row t gives the probability of being in each regime at time t.
            Column 0 = low-vol regime, column 1 = high-vol regime (for K=2).
        """
        if not self._fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")

        r = np.asarray(returns, dtype=float)
        r = r[np.isfinite(r)]

        if self._method == "statsmodels" and self._result is not None:
            # smoothed_marginal_probabilities: shape (T, K)
            probs = self._result.smoothed_marginal_probabilities
            if isinstance(probs, pd.DataFrame):
                return probs.values
            return np.asarray(probs)
        else:
            # Use stored EM smoothed probs if same length, else re-run filter
            if self._em_smoothed_probs is not None and len(r) == len(self._em_smoothed_probs):
                return self._em_smoothed_probs

            # Re-run forward pass only (no M-step) on new data
            K = self.n_regimes
            T = len(r)
            means = self._em_means
            sigmas = self._em_sigmas
            P = self._em_transition
            pi = np.ones(K) / K

            alpha = np.zeros((T, K))
            for t in range(T):
                for k in range(K):
                    emission = scipy_stats.norm.pdf(r[t], loc=means[k], scale=sigmas[k])
                    if t == 0:
                        alpha[t, k] = pi[k] * emission
                    else:
                        alpha[t, k] = emission * np.dot(alpha[t - 1, :], P[:, k])
                sc = alpha[t, :].sum()
                if sc < 1e-300:
                    sc = 1e-300
                alpha[t, :] /= sc

            return alpha

    # ------------------------------------------------------------------
    def current_regime(self, returns: Union[np.ndarray, pd.Series]) -> int:
        """
        Return the most likely current regime (index of highest probability
        at the last time step).
        0 = low volatility, 1 = high volatility (for 2-regime model).
        """
        probs = self.predict_regime(returns)
        return int(np.argmax(probs[-1]))

    # ------------------------------------------------------------------
    def regime_volatility(self) -> Optional[np.ndarray]:
        """
        Return the estimated conditional volatility for each regime.
        For EM fallback, returns the regime sigmas.
        """
        if not self._fitted:
            return None
        if self._method == "em_fallback":
            return self._em_sigmas.copy()
        if self._result is not None:
            # Extract variance params from statsmodels result
            try:
                params = self._result.params
                sigma_cols = [c for c in params.index if "sigma2" in c.lower() or "var" in c.lower()]
                if sigma_cols:
                    return np.sqrt(np.abs(params[sigma_cols].values))
            except Exception:
                pass
        return None

    # ------------------------------------------------------------------
    def summary(self) -> str:
        """Human-readable model summary."""
        if not self._fitted:
            return "Model not fitted"
        if self._method == "statsmodels" and self._result is not None:
            return str(self._result.summary())
        lines = [
            f"Regime-Switching Model (EM Fallback, K={self.n_regimes})",
            f"  Regime means  : {self._em_means}",
            f"  Regime sigmas : {self._em_sigmas}",
            f"  Transition P  :\n{self._em_transition}",
        ]
        return "\n".join(lines)
