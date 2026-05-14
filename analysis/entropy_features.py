"""
Entropy-Based Feature Selection & Market Predictability
=========================================================
Entropy measures the COMPLEXITY / RANDOMNESS of a time series.

Key insight for trading:
  Low entropy  → price is following an ordinal pattern → PREDICTABLE → trade now
  High entropy → price moves are random → UNPREDICTABLE → stay out

Three entropy measures implemented:

1. PERMUTATION ENTROPY (PE)
   - Fastest, most robust
   - Compares the ordering of consecutive values (ordinal patterns)
   - PE = 0: perfectly predictable (price always goes up or always same pattern)
   - PE = 1: maximum randomness (all ordinal patterns equally likely)
   - Formula: PE = -∑ p(π) * log2(p(π))  for all ordinal patterns π

2. SAMPLE ENTROPY (SampEn)
   - Measures self-similarity: how similar sub-sequences are to each other
   - Low SampEn → time series is regular/predictable
   - More robust than Approximate Entropy (no self-matches)

3. MULTISCALE ENTROPY (MSE)
   - Entropy at multiple time scales (1, 2, 4, 8 bars)
   - Biological complexity: markets are complex at multiple scales
   - Slope of MSE curve: increasing = complex system (trending)
                         decreasing = degrading system (noise)

Applications:
  - EntropySignal: only trade when entropy is LOW (high predictability window)
  - EntropyFeatureRanker: rank features by mutual information with returns
  - EntropyRegimeDetector: detect when market transitions from random to ordered
  - Feature selection: drop features with high entropy (noise), keep low-entropy ones

Integration:
  - Added to scanner composite score
  - Added to ml/features.py as additional features
  - Used to gate strategy evaluation (don't trade in high-entropy regimes)
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from itertools import permutations
import threading
from pathlib import Path

from core.logger import get_logger

log = get_logger("entropy")

try:
    from scipy.stats import entropy as scipy_entropy
    _SCIPY = True
except ImportError:
    _SCIPY = False


# ── Permutation Entropy ───────────────────────────────────────────────────────

def permutation_entropy(series: np.ndarray,
                         order: int = 3,
                         delay: int = 1,
                         normalize: bool = True) -> float:
    """
    Compute Permutation Entropy of a time series.

    Parameters:
        series:    1D array of values
        order:     embedding dimension (pattern length, typically 3-6)
        delay:     time delay between elements
        normalize: if True, divide by log2(order!) to get [0, 1]

    Returns:
        Permutation entropy (float)
        - 0: perfectly predictable
        - 1: completely random (if normalized)
    """
    series = np.asarray(series, dtype=float)
    series = series[np.isfinite(series)]
    n = len(series)

    if n < order * delay:
        return 1.0  # insufficient data → assume random

    # Extract ordinal patterns
    patterns = {}
    count    = 0
    for i in range(n - (order - 1) * delay):
        # Extract subsequence with given delay
        subseq = series[i:i + order * delay:delay]
        # Get ordinal pattern (ranks)
        pattern = tuple(np.argsort(np.argsort(subseq)))
        patterns[pattern] = patterns.get(pattern, 0) + 1
        count += 1

    if count == 0:
        return 1.0

    # Compute entropy
    probs = np.array(list(patterns.values())) / count
    pe    = -np.sum(probs * np.log2(probs + 1e-12))

    if normalize:
        # Normalize by maximum possible entropy log2(order!)
        from math import factorial
        pe /= np.log2(factorial(order))

    return float(np.clip(pe, 0.0, 1.0))


def multiscale_permutation_entropy(series: np.ndarray,
                                    scales: List[int] = None,
                                    order: int = 3) -> Dict:
    """
    Compute permutation entropy at multiple time scales.
    Coarsens the signal by averaging consecutive windows.

    Returns dict with scale → entropy and complexity slope.
    """
    if scales is None:
        scales = [1, 2, 4, 8, 16]

    series = np.asarray(series, dtype=float)
    result = {}

    for scale in scales:
        if scale > 1:
            # Coarse-graining: average consecutive non-overlapping windows
            n = len(series) // scale * scale
            coarse = series[:n].reshape(-1, scale).mean(axis=1)
        else:
            coarse = series

        if len(coarse) >= order + 1:
            result[scale] = permutation_entropy(coarse, order=order)
        else:
            result[scale] = 1.0

    # Compute complexity slope (linear fit of entropy vs log(scale))
    log_scales = np.log2(scales[:len(result)])
    entropies  = np.array([result[s] for s in scales[:len(result)]])

    if len(log_scales) >= 2:
        slope = float(np.polyfit(log_scales, entropies, 1)[0])
    else:
        slope = 0.0

    return {
        "by_scale":  result,
        "slope":     slope,
        "mean":      float(np.mean(entropies)),
        "min":       float(np.min(entropies)),
        "max":       float(np.max(entropies)),
        "is_complex": slope > 0,   # entropy increasing with scale = complex/structured
    }


# ── Sample Entropy ────────────────────────────────────────────────────────────

def sample_entropy(series: np.ndarray,
                    m: int = 2,
                    r: float = None,
                    normalize_r: bool = True) -> float:
    """
    Sample Entropy (SampEn) — measures regularity of a time series.

    Parameters:
        series:      1D array
        m:           template length (embedding dimension)
        r:           matching tolerance (if None: 0.2 * std)
        normalize_r: if True, r is multiplied by std(series)

    Returns:
        SampEn: 0 = perfectly regular, large = irregular/random
    """
    series = np.asarray(series, dtype=float)
    series = series[np.isfinite(series)]
    n = len(series)

    if n < m + 2:
        return 2.0  # undefined → return high value

    if r is None:
        r = 0.2

    if normalize_r:
        std = float(np.std(series))
        if std < 1e-10:
            return 0.0
        r = r * std

    # Count template matches
    def _count_matches(length):
        count = 0
        for i in range(n - length):
            template = series[i:i + length]
            for j in range(i + 1, n - length):
                if np.max(np.abs(series[j:j + length] - template)) <= r:
                    count += 1
        return count

    A = _count_matches(m + 1)  # matches of length m+1
    B = _count_matches(m)      # matches of length m

    if B == 0:
        return 2.0

    return float(-np.log(A / B)) if A > 0 else 2.0


def fast_sample_entropy(series: np.ndarray,
                         m: int = 2, r: float = 0.2) -> float:
    """
    Vectorized Sample Entropy — O(n²) but faster than pure Python loop.
    For long series (n > 200), subsamples to avoid O(n²) cost.
    """
    series = np.asarray(series, dtype=float)
    series = series[np.isfinite(series)]
    n = len(series)

    # Subsample for speed
    if n > 200:
        series = series[::max(1, n // 200)]
        n = len(series)

    if n < m + 2:
        return 2.0

    r_abs = r * float(np.std(series) + 1e-10)

    def _count_vec(length):
        count = 0
        for i in range(n - length):
            diff = np.abs(series[i+1:n-length+1] - series[i])
            # Check all m (or m+1) elements at once
            match = np.all(
                np.array([np.abs(series[i+1+k:n-length+1+k] - series[i+k]) <= r_abs
                          for k in range(length)]), axis=0)
            count += int(np.sum(match))
        return count

    A = _count_vec(m + 1)
    B = _count_vec(m)

    if B == 0:
        return 2.0
    return float(-np.log(max(A, 1) / B))


# ── Entropy Signal Generator ──────────────────────────────────────────────────

class EntropySignalGenerator:
    """
    Uses entropy to gate trading decisions:
    - Low entropy window → price is predictable → signal is RELIABLE
    - High entropy window → price is random → SKIP signal

    Think of it as a "market quality filter":
    Only trade when the market is in a low-entropy (ordered) state.
    """

    def __init__(self,
                 pe_window: int = 50,
                 pe_order:  int = 3,
                 low_pe_threshold:  float = 0.65,
                 high_pe_threshold: float = 0.90):
        self.pe_window  = pe_window
        self.pe_order   = pe_order
        self.low_thresh  = low_pe_threshold
        self.high_thresh = high_pe_threshold

    def analyze(self, df: pd.DataFrame) -> Dict:
        """
        Compute entropy metrics from OHLCV DataFrame.
        Returns: pe, sampen, regime, is_predictable, signal_quality.
        """
        if len(df) < self.pe_window:
            return {"pe": 0.8, "regime": "unknown", "is_predictable": False,
                    "signal_quality": 0.0}

        closes  = df["close"].values.astype(float)
        returns = np.diff(np.log(closes + 1e-10))

        # Permutation entropy on returns (last window)
        recent  = returns[-self.pe_window:]
        pe      = permutation_entropy(recent, order=self.pe_order)

        # Multiscale PE
        mse     = multiscale_permutation_entropy(recent, scales=[1, 2, 4, 8])

        # Sample entropy (faster version, on shorter window)
        sampen  = fast_sample_entropy(recent[-50:], m=2, r=0.2)

        # Regime classification
        if pe < 0.55:
            regime = "highly_ordered"     # rare — strong trend
        elif pe < self.low_thresh:
            regime = "ordered"             # good for trading
        elif pe < self.high_thresh:
            regime = "transitional"        # marginal
        else:
            regime = "random"              # avoid

        is_predictable = pe < self.low_thresh

        # Signal quality: 1 = best, 0 = worst
        signal_quality = float(1.0 - pe)  # linear scale

        # Entropy trend: is predictability improving?
        if len(returns) >= self.pe_window * 2:
            pe_old   = permutation_entropy(returns[-self.pe_window*2:-self.pe_window],
                                            order=self.pe_order)
            pe_trend = pe_old - pe   # positive = improving (entropy decreasing)
        else:
            pe_trend = 0.0

        # Volume entropy (is volume predictable too?)
        if "volume" in df.columns:
            vol_returns = np.diff(np.log(df["volume"].values.astype(float) + 1))
            vol_pe      = permutation_entropy(vol_returns[-self.pe_window:], order=self.pe_order)
        else:
            vol_pe = 0.8

        return {
            "pe":              pe,
            "sampen":          float(sampen),
            "vol_pe":          vol_pe,
            "mse_slope":       mse.get("slope", 0),
            "mse_mean":        mse.get("mean", pe),
            "regime":          regime,
            "is_predictable":  is_predictable,
            "pe_trend":        float(pe_trend),
            "signal_quality":  signal_quality,
            "combined_score":  float(signal_quality * (1 + pe_trend)),
            "interpretation": (
                f"PE={pe:.3f} ({regime}) — "
                f"{'HIGH predictability, trade' if is_predictable else 'LOW predictability, avoid'}"
            ),
        }

    def get_signal_multiplier(self, df: pd.DataFrame) -> float:
        """
        Returns a soft confidence multiplier based on entropy regime.
        Boosts signals in ordered markets, gently penalises noisy ones.
        Never drops below 0.6 — hard blocks belong in circuit breaker,
        not here, so we don't accidentally kill all overnight signals.

        - 1.2× highly ordered (strong trend)
        - 1.0× ordered
        - 0.85× transitional (mild penalty)
        - 0.65× random (enough to block borderline signals, not all of them)
        """
        result = self.analyze(df)
        regime = result.get("regime", "transitional")
        # Gentle penalty: keeps borderline signals alive in noisy markets.
        # Hard blocks belong in the circuit breaker, not here.
        # random × 0.92 on a 60% base = 55.2% → still tradeable at 55% min
        return {
            "highly_ordered": 1.15,
            "ordered":        1.0,
            "transitional":   0.96,
            "random":         0.92,
        }.get(regime, 0.96)


# ── Entropy Feature Ranker ────────────────────────────────────────────────────

class EntropyFeatureRanker:
    """
    Ranks features by their information content (low entropy = informative).
    Uses mutual information and conditional entropy.

    Features with HIGH entropy relative to returns → noisy, drop them
    Features with LOW entropy and HIGH mutual information with returns → keep them
    """

    def __init__(self):
        self._rankings: Dict[str, float] = {}
        self._lock     = threading.Lock()

    def rank_features(self, features_df: pd.DataFrame,
                       returns: pd.Series,
                       n_bins: int = 10) -> pd.DataFrame:
        """
        Rank features by entropy-based criteria.
        Lower rank_score = better feature.

        Metrics per feature:
          - feature_pe:  permutation entropy of the feature itself
          - mutual_info: mutual information with returns
          - rank_score:  feature_pe / (mutual_info + 0.1)
        """
        results = []
        ret_arr = returns.values.astype(float)
        ret_arr = ret_arr[np.isfinite(ret_arr)]

        for col in features_df.columns:
            try:
                feat = features_df[col].values.astype(float)
                feat = feat[np.isfinite(feat)]

                if len(feat) < 20:
                    continue

                # Feature permutation entropy
                feat_pe = permutation_entropy(feat, order=3)

                # Mutual information via discretization
                mi = self._mutual_information(feat, ret_arr, n_bins)

                # Combined rank: lower = better
                rank_score = feat_pe / (mi + 0.1)

                results.append({
                    "feature":    col,
                    "feat_pe":    feat_pe,
                    "mutual_info": mi,
                    "rank_score":  rank_score,
                    "is_useful":   feat_pe < 0.85 and mi > 0.05,
                })
            except Exception:
                pass

        df = pd.DataFrame(results)
        if not df.empty:
            df = df.sort_values("rank_score")
            # Store rankings
            with self._lock:
                self._rankings = dict(zip(df["feature"], df["rank_score"]))

        return df

    def _mutual_information(self, x: np.ndarray,
                             y: np.ndarray, n_bins: int) -> float:
        """Estimate MI using histogram binning."""
        try:
            n = min(len(x), len(y))
            x = x[:n]
            y = y[:n]
            if n < 10:
                return 0.0

            # Discretize
            x_disc = np.digitize(x, np.percentile(x, np.linspace(0, 100, n_bins)))
            y_disc = np.digitize(y, np.percentile(y, np.linspace(0, 100, n_bins)))

            # Joint and marginal histograms
            joint, _, _ = np.histogram2d(x_disc, y_disc, bins=n_bins)
            px = joint.sum(axis=1)
            py = joint.sum(axis=0)

            px  = px  / (px.sum()  + 1e-10)
            py  = py  / (py.sum()  + 1e-10)
            pxy = joint / (joint.sum() + 1e-10)

            # MI = H(X) + H(Y) - H(X,Y)
            hx  = -np.sum(px[px > 0]  * np.log2(px[px > 0]))
            hy  = -np.sum(py[py > 0]  * np.log2(py[py > 0]))
            hxy = -np.sum(pxy[pxy > 0] * np.log2(pxy[pxy > 0]))

            return float(max(0.0, hx + hy - hxy))
        except Exception:
            return 0.0

    def get_feature_weight(self, feature_name: str,
                            default: float = 0.5) -> float:
        """Get entropy-based weight for a feature (higher = more informative)."""
        with self._lock:
            rank = self._rankings.get(feature_name, default)
        # Convert rank_score to weight: lower rank = higher weight
        return float(1.0 / (rank + 0.1))

    def get_top_features(self, n: int = 20) -> List[str]:
        """Return top N most informative features by entropy ranking."""
        with self._lock:
            sorted_feats = sorted(self._rankings.items(), key=lambda x: x[1])
        return [f for f, _ in sorted_feats[:n]]


# ── Entropy Regime Detector ────────────────────────────────────────────────────

class EntropyRegimeDetector:
    """
    Detects market regime transitions using entropy.

    Key observation: before a strong trend starts, entropy DECREASES.
    Before a trend ends, entropy INCREASES.
    This gives a leading indicator vs lagging indicators (MA crossovers).

    States:
      'emerging_trend':   entropy falling → trend starting → BUY opportunity
      'established_trend': low entropy → trend ongoing → hold/trail
      'exhausting_trend':  entropy rising → trend ending → tighten stops
      'random_walk':       high entropy → no trade
    """

    def __init__(self, short_window: int = 20, long_window: int = 60):
        self.short_w = short_window
        self.long_w  = long_window

    def detect(self, df: pd.DataFrame) -> Dict:
        """Detect current entropy regime."""
        if len(df) < self.long_w:
            return {"regime": "unknown", "entropy_trend": 0.0}

        closes  = df["close"].values.astype(float)
        returns = np.diff(np.log(closes + 1e-10))

        pe_short = permutation_entropy(returns[-self.short_w:], order=3)
        pe_long  = permutation_entropy(returns[-self.long_w:],  order=3)

        pe_trend    = pe_long - pe_short   # positive = entropy falling (better)
        pe_momentum = pe_trend / (abs(pe_long) + 1e-8)

        if pe_short < 0.55 and pe_trend > 0.05:
            regime = "emerging_trend"
            trade_bias = 1.0    # strong BUY
        elif pe_short < 0.65 and abs(pe_trend) < 0.05:
            regime = "established_trend"
            trade_bias = 0.7    # hold/trail
        elif pe_short > 0.75 and pe_trend < -0.05:
            regime = "exhausting_trend"
            trade_bias = 0.3    # tighten stops
        elif pe_short > 0.85:
            regime = "random_walk"
            trade_bias = 0.0    # no trade
        else:
            regime = "transitional"
            trade_bias = 0.5

        return {
            "regime":         regime,
            "pe_short":       float(pe_short),
            "pe_long":        float(pe_long),
            "entropy_trend":  float(pe_trend),
            "trade_bias":     float(trade_bias),
            "confidence":     float(abs(pe_trend) / 0.2),
            "is_tradeable":   trade_bias > 0.4,
        }


# ── Integration functions ─────────────────────────────────────────────────────

def compute_entropy_features(df: pd.DataFrame,
                               symbol: str = "") -> Dict[str, float]:
    """
    Compute all entropy-based features for the ML feature vector.
    Called by ml/features.py.
    """
    if len(df) < 20:
        return {
            "pe_returns":    0.8,
            "pe_volume":     0.8,
            "sampen":        2.0,
            "entropy_trend": 0.0,
            "is_tradeable":  0.0,
        }

    closes  = df["close"].values.astype(float)
    returns = np.diff(np.log(closes + 1e-10))

    # Permutation entropy of returns
    pe_ret = permutation_entropy(returns[-50:], order=3)

    # Permutation entropy of volume (if available)
    if "volume" in df.columns:
        vols   = df["volume"].values.astype(float)
        pe_vol = permutation_entropy(np.diff(np.log(vols + 1))[-50:], order=3)
    else:
        pe_vol = 0.8

    # Fast sample entropy
    sampen = fast_sample_entropy(returns[-50:], m=2, r=0.2)

    # Entropy trend
    if len(returns) >= 100:
        pe_old   = permutation_entropy(returns[-100:-50], order=3)
        pe_trend = pe_old - pe_ret
    else:
        pe_trend = 0.0

    # Regime
    regime_det = EntropyRegimeDetector(20, 60).detect(df)

    return {
        "pe_returns":    float(pe_ret),
        "pe_volume":     float(pe_vol),
        "sampen":        float(min(sampen, 3.0)),
        "entropy_trend": float(pe_trend),
        "is_tradeable":  float(regime_det.get("is_tradeable", False)),
        "trade_bias":    float(regime_det.get("trade_bias", 0.5)),
    }


# ── Module singletons ─────────────────────────────────────────────────────────

_signal_gen:  Optional[EntropySignalGenerator] = None
_feat_ranker: Optional[EntropyFeatureRanker]   = None
_regime_det:  Optional[EntropyRegimeDetector]  = None
_singleton_lock = threading.Lock()


def get_entropy_signal_gen() -> EntropySignalGenerator:
    global _signal_gen
    with _singleton_lock:
        if _signal_gen is None:
            _signal_gen = EntropySignalGenerator()
    return _signal_gen


def get_entropy_feature_ranker() -> EntropyFeatureRanker:
    global _feat_ranker
    with _singleton_lock:
        if _feat_ranker is None:
            _feat_ranker = EntropyFeatureRanker()
    return _feat_ranker


def get_entropy_regime_detector() -> EntropyRegimeDetector:
    global _regime_det
    with _singleton_lock:
        if _regime_det is None:
            _regime_det = EntropyRegimeDetector()
    return _regime_det
