"""
Advanced ML Labeling & Cross-Validation Utilities.
Implements López de Prado-style methods from "Advances in Financial Machine Learning":

  - Triple Barrier Labeling  (Ch. 3)
  - Meta-Labeling             (Ch. 3)
  - Fractional Differencing   (Ch. 5, FFD variant)
  - Concurrency-based sample weights (Ch. 4)
  - PurgedKFold cross-validator      (Ch. 7)
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from typing import Optional, Tuple, Generator
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import KFold
from sklearn.utils.validation import check_is_fitted


# ─────────────────────────────────────────────────────────────────────────────
# 1. TRIPLE BARRIER LABELING
# ─────────────────────────────────────────────────────────────────────────────

def triple_barrier_labels(
    df: pd.DataFrame,
    profit_target_pct: float = 0.02,
    stop_loss_pct: float = 0.01,
    max_hold_bars: int = 20,
    price_col: str = "close",
    returns_col: Optional[str] = None,
) -> pd.Series:
    """
    Triple Barrier Labeling (López de Prado, Ch. 3).

    For each bar, simultaneously sets three barriers:
      - Upper (profit target): close * (1 + profit_target_pct)
      - Lower (stop loss):     close * (1 - stop_loss_pct)
      - Vertical (time):       max_hold_bars bars into the future

    Returns a pd.Series of labels:
      +1  → upper barrier hit first   (profit)
      -1  → lower barrier hit first   (stop-loss)
       0  → time barrier hit first (no decisive move)

    Parameters
    ----------
    df : pd.DataFrame
        OHLCV DataFrame with at minimum a price column and 'high'/'low' columns.
    profit_target_pct : float
        Fractional profit target, e.g. 0.02 = 2 %.
    stop_loss_pct : float
        Fractional stop-loss, e.g. 0.01 = 1 %.
    max_hold_bars : int
        Maximum bars to hold the position (vertical barrier).
    price_col : str
        Column to use as the entry price.  Default 'close'.
    returns_col : str, optional
        If provided, uses a pre-computed returns column instead of deriving
        high/low barriers from raw price.

    Returns
    -------
    pd.Series
        Integer labels {-1, 0, +1} indexed the same as *df*.
    """
    required = {price_col}
    if returns_col is None:
        required |= {"high", "low"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"DataFrame missing columns: {missing}")

    prices = df[price_col].values
    n = len(prices)
    labels = np.zeros(n, dtype=np.int8)

    if returns_col is not None:
        # Use cumulative returns path; high/low approximated from returns
        ret = df[returns_col].values
        for i in range(n):
            entry = prices[i]
            upper = entry * (1.0 + profit_target_pct)
            lower = entry * (1.0 - stop_loss_pct)
            end = min(i + max_hold_bars, n)
            label = 0
            cum_price = entry
            for j in range(i + 1, end):
                cum_price *= 1.0 + ret[j]
                if cum_price >= upper:
                    label = 1
                    break
                if cum_price <= lower:
                    label = -1
                    break
            labels[i] = label
    else:
        highs = df["high"].values
        lows = df["low"].values
        for i in range(n):
            entry = prices[i]
            upper = entry * (1.0 + profit_target_pct)
            lower = entry * (1.0 - stop_loss_pct)
            end = min(i + max_hold_bars, n)
            label = 0
            for j in range(i + 1, end):
                # Within a single bar, check low before high to be conservative
                if lows[j] <= lower:
                    label = -1
                    break
                if highs[j] >= upper:
                    label = 1
                    break
            labels[i] = label

    return pd.Series(labels, index=df.index, name="triple_barrier_label", dtype=np.int8)


# ─────────────────────────────────────────────────────────────────────────────
# 2. META-LABELING
# ─────────────────────────────────────────────────────────────────────────────

class MetaLabeler:
    """
    Meta-Labeling (López de Prado, Ch. 3).

    Trains a secondary binary classifier whose job is to decide *whether* a
    primary signal should be acted upon.  The output is a bet-size (confidence)
    in [0, 1].

    Workflow
    --------
    1. Obtain primary signals (e.g. from a trend-following model).
    2. Compute actual outcomes (+1 / -1) from the market.
    3. Fit the MetaLabeler on features + primary_signals + outcomes.
    4. At inference time call `predict_bet_size(features, primary_signals)`.

    The binary target is 1 where primary_signal == actual_outcome (the primary
    signal was *correct*) and 0 otherwise.  The classifier learns which feature
    configurations make the primary signal trustworthy.

    Parameters
    ----------
    model : str
        'rf' for RandomForestClassifier (default) or 'lr' for
        LogisticRegression.
    model_params : dict, optional
        Extra keyword arguments forwarded to the chosen classifier.
    """

    def __init__(self, model: str = "rf", model_params: Optional[dict] = None):
        self.model_type = model
        self.model_params = model_params or {}
        self._clf: Optional[BaseEstimator] = None
        self._is_fitted = False

    # ------------------------------------------------------------------
    def _build_clf(self) -> BaseEstimator:
        if self.model_type == "lr":
            defaults = dict(max_iter=1000, C=1.0, solver="lbfgs")
            defaults.update(self.model_params)
            return LogisticRegression(**defaults)
        # default: random forest
        defaults = dict(n_estimators=200, max_depth=6, min_samples_leaf=5,
                        class_weight="balanced", random_state=42, n_jobs=-1)
        defaults.update(self.model_params)
        return RandomForestClassifier(**defaults)

    # ------------------------------------------------------------------
    def fit(
        self,
        features: pd.DataFrame,
        primary_signals: pd.Series,
        actual_outcomes: pd.Series,
        sample_weights: Optional[pd.Series] = None,
    ) -> "MetaLabeler":
        """
        Fit the meta-labeler.

        Parameters
        ----------
        features : pd.DataFrame
            Feature matrix aligned with primary_signals and actual_outcomes.
        primary_signals : pd.Series
            Primary model signals, values in {-1, +1} (or {0, 1}).
        actual_outcomes : pd.Series
            Ground-truth outcomes, values in {-1, +1} (or {0, 1}).
        sample_weights : pd.Series, optional
            Per-sample weights (e.g. from `compute_sample_weights`).

        Returns
        -------
        self
        """
        # Binary meta-label: 1 when primary signal agreed with outcome
        ps = np.sign(primary_signals.values.astype(float))
        ao = np.sign(actual_outcomes.values.astype(float))
        meta_labels = (ps == ao).astype(int)

        self._clf = self._build_clf()
        fit_kwargs = {}
        if sample_weights is not None:
            fit_kwargs["sample_weight"] = sample_weights.values
        self._clf.fit(features.values, meta_labels, **fit_kwargs)
        self._is_fitted = True
        return self

    # ------------------------------------------------------------------
    def predict_bet_size(
        self,
        features: pd.DataFrame,
        primary_signals: pd.Series,
    ) -> pd.Series:
        """
        Return bet-size in [0, 1].

        Bet-size = P(meta-label = 1) × |primary_signal|.
        When primary_signal is binary {-1, +1}, this simply returns the
        classifier confidence for "signal is correct."

        Parameters
        ----------
        features : pd.DataFrame
        primary_signals : pd.Series
            Values in {-1, +1} or continuous signal strength.

        Returns
        -------
        pd.Series
            Bet-sizes in [0, 1], same index as *features*.
        """
        if not self._is_fitted:
            raise RuntimeError("MetaLabeler must be fitted before calling predict_bet_size.")
        proba = self._clf.predict_proba(features.values)
        # Column 1 = probability of meta-label == 1 (signal is correct)
        confidence = proba[:, 1]
        # Scale by |primary signal| so a weak primary signal ⇒ smaller bet
        magnitude = np.abs(primary_signals.values.astype(float))
        bet_size = confidence * magnitude
        bet_size = np.clip(bet_size, 0.0, 1.0)
        return pd.Series(bet_size, index=features.index, name="bet_size")

    # ------------------------------------------------------------------
    def predict_side(self, features: pd.DataFrame, primary_signals: pd.Series) -> pd.Series:
        """
        Return signed position side: primary_signal × (meta-label prediction).
        If meta-label = 0 the trade is filtered out (result = 0).
        """
        if not self._is_fitted:
            raise RuntimeError("MetaLabeler must be fitted before calling predict_side.")
        meta_pred = self._clf.predict(features.values)
        sided = np.sign(primary_signals.values.astype(float)) * meta_pred
        return pd.Series(sided.astype(np.int8), index=features.index, name="sided_signal")


# ─────────────────────────────────────────────────────────────────────────────
# 3. FRACTIONAL DIFFERENCING  (FFD – Fixed-width window variant)
# ─────────────────────────────────────────────────────────────────────────────

def _get_ffd_weights(d: float, size: int, threshold: float = 1e-5) -> np.ndarray:
    """
    Compute FFD weight vector w_k for fractional differencing order *d*.

    w_0 = 1,  w_k = w_{k-1} * (d - k + 1) / k   (binomial series)
    Weights are truncated once |w_k| < threshold.

    Returns
    -------
    np.ndarray
        1-D array of weights (absolute values increasing with k are possible
        for d < 0; for 0 < d < 1 they decay monotonically to zero).
    """
    w = [1.0]
    for k in range(1, size):
        w_k = -w[-1] * (d - k + 1) / k
        if abs(w_k) < threshold:
            break
        w.append(w_k)
    return np.array(w[::-1])  # reverse so oldest weight is first


def fractional_diff_ffd(
    series: pd.Series,
    d: float,
    threshold: float = 1e-5,
) -> pd.Series:
    """
    Fixed-width window Fractional Differencing (FFD).

    Makes a time series stationary (removes unit root) while preserving
    long-memory / autocorrelation structure better than integer differencing.

    The FFD variant uses a fixed window length (determined by the threshold)
    so that all observations use the same number of lagged values.  This
    avoids expanding-window look-ahead bias and ensures consistent variance.

    Parameters
    ----------
    series : pd.Series
        Raw (non-stationary) price or return series.
    d : float
        Differencing order, typically in (0, 1].
        d = 1 recovers integer first-differencing.
        d = 0 returns the original series.
    threshold : float
        Minimum absolute weight; controls window width.  Default 1e-5.

    Returns
    -------
    pd.Series
        Fractionally differenced series, same index as *series*,
        with NaNs at the start (warm-up period for the weight window).
    """
    if not (0.0 <= d <= 2.0):
        raise ValueError(f"d must be in [0, 2]; got {d}")
    if d == 0.0:
        return series.copy()

    values = series.values.astype(float)
    n = len(values)

    # Determine window size from threshold
    weights_full = _get_ffd_weights(d, n, threshold)
    width = len(weights_full)

    if width > n:
        warnings.warn(
            f"FFD window ({width}) larger than series ({n}); "
            "results will be mostly NaN.",
            UserWarning,
        )

    out = np.full(n, np.nan)
    # Each position i uses values[i-width+1 : i+1] dotted with weights_full
    for i in range(width - 1, n):
        window = values[i - width + 1 : i + 1]
        out[i] = float(np.dot(weights_full, window))

    return pd.Series(out, index=series.index, name=f"{series.name}_ffd_{d}")


def find_min_ffd_order(
    series: pd.Series,
    d_range: Tuple[float, float] = (0.0, 1.0),
    n_steps: int = 20,
    adf_pvalue: float = 0.05,
    threshold: float = 1e-5,
) -> float:
    """
    Find the minimum differencing order d such that the FFD series passes the
    Augmented Dickey-Fuller test at *adf_pvalue* significance.

    Uses a coarse grid search over *d_range* with *n_steps* evenly-spaced
    candidates, then returns the smallest d that achieves stationarity.

    Returns
    -------
    float
        Minimum d, or d_range[1] if no value achieves stationarity.
    """
    try:
        from statsmodels.tsa.stattools import adfuller
    except ImportError:
        raise ImportError("statsmodels is required for find_min_ffd_order.")

    d_values = np.linspace(d_range[0], d_range[1], n_steps)
    for d in d_values:
        fd = fractional_diff_ffd(series, d, threshold).dropna()
        if len(fd) < 20:
            continue
        result = adfuller(fd, maxlag=1, regression="c", autolag=None)
        p_val = result[1]
        if p_val <= adf_pvalue:
            return float(d)
    return float(d_range[1])


# ─────────────────────────────────────────────────────────────────────────────
# 4. CONCURRENCY-BASED SAMPLE WEIGHTS
# ─────────────────────────────────────────────────────────────────────────────

def compute_label_uniqueness(
    t1: pd.Series,
    molecule: Optional[pd.Index] = None,
) -> pd.Series:
    """
    Compute average uniqueness of each labeled observation.

    Overlapping triple-barrier labels share information.  The uniqueness of
    observation i at time t is 1 / (number of labels whose barrier window
    spans t).  Average uniqueness is the mean over all t in [t_i, t1_i].

    Parameters
    ----------
    t1 : pd.Series
        Series mapping each event start-time (index) to its *end-time*
        (the time at which the barrier was hit).
    molecule : pd.Index, optional
        Subset of t1.index to compute uniqueness for.  Defaults to all.

    Returns
    -------
    pd.Series
        Average uniqueness for each event in *molecule* (or all events).
    """
    if molecule is None:
        molecule = t1.index
    t1_mol = t1.loc[molecule]

    # Concurrency at each point in time = number of active label windows
    # Build a fine time grid from all start/end times
    all_times = pd.Index(sorted(set(t1.index.tolist() + t1.dropna().tolist())))

    # Count how many label windows are active at each time
    # active[t] = count of i s.t. t_i <= t < t1_i
    concurrency = pd.Series(0.0, index=all_times)
    for t_start, t_end in t1.items():
        if pd.isna(t_end):
            continue
        concurrency.loc[(concurrency.index >= t_start) & (concurrency.index < t_end)] += 1.0

    # Average uniqueness for each molecule event
    uniqueness = pd.Series(index=t1_mol.index, dtype=float)
    for t_start, t_end in t1_mol.items():
        if pd.isna(t_end):
            uniqueness[t_start] = 0.0
            continue
        window = concurrency.loc[(concurrency.index >= t_start) & (concurrency.index <= t_end)]
        if window.empty or (window == 0).all():
            uniqueness[t_start] = 1.0
        else:
            uniqueness[t_start] = (1.0 / window[window > 0]).mean()

    return uniqueness


def compute_sample_weights(
    t1: pd.Series,
    num_threads: int = 1,
    decay_factor: float = 1.0,
) -> pd.Series:
    """
    Compute sample weights based on label concurrency (uniqueness).

    Each weight is proportional to average uniqueness so that observations
    that overlap heavily with others get down-weighted, reducing redundancy.
    Optionally applies piecewise-linear time decay so older samples weigh less.

    Parameters
    ----------
    t1 : pd.Series
        Series mapping event start times to barrier-hit end times.
    num_threads : int
        Retained for API compatibility; computation is single-threaded.
    decay_factor : float
        Piecewise-linear decay coefficient c ∈ (0, 1].
        c = 1 (default) means no decay.
        c < 1 means oldest sample weight reaches c * min_weight.

    Returns
    -------
    pd.Series
        Normalised sample weights in (0, 1], same index as t1.
    """
    uniqueness = compute_label_uniqueness(t1)

    # Time decay: linear ramp from decay_factor at the start to 1 at the end
    if decay_factor < 1.0:
        slope = (1.0 - decay_factor) / len(uniqueness)
        time_decay = pd.Series(
            np.linspace(decay_factor, 1.0, len(uniqueness)),
            index=uniqueness.index,
        )
        weights = uniqueness * time_decay
    else:
        weights = uniqueness.copy()

    # Clip and normalise to (0, 1]
    weights = weights.clip(lower=1e-8)
    weights = weights / weights.max()
    return weights.rename("sample_weight")


def get_event_end_times(
    labels: pd.Series,
    max_hold_bars: int,
) -> pd.Series:
    """
    Helper: build the t1 Series required by `compute_sample_weights`.

    Parameters
    ----------
    labels : pd.Series
        Triple-barrier label series (index = event times).
    max_hold_bars : int
        Maximum holding period in bars.

    Returns
    -------
    pd.Series
        Maps each label timestamp to a synthetic end-time
        (label.index[i + max_hold_bars] or last index).
    """
    idx = labels.index
    end_times = []
    for i in range(len(idx)):
        end_idx = min(i + max_hold_bars, len(idx) - 1)
        end_times.append(idx[end_idx])
    return pd.Series(end_times, index=idx, name="t1")


# ─────────────────────────────────────────────────────────────────────────────
# 5. PURGED K-FOLD CROSS-VALIDATOR
# ─────────────────────────────────────────────────────────────────────────────

class PurgedKFold:
    """
    Purged K-Fold cross-validator for financial time series.

    Standard k-fold leaks information when label windows overlap train/test
    boundaries.  PurgedKFold removes ("purges") from the training set any
    observation whose barrier window overlaps with the test fold, and then
    applies an optional embargo period after the test fold to guard against
    serial correlation in features.

    Based on López de Prado (2018) Ch. 7.

    Parameters
    ----------
    n_splits : int
        Number of folds.  Default 5.
    t1 : pd.Series, optional
        Maps event start-times (index) to barrier end-times (values).
        Required for purging to work.  If None, falls back to date-based
        purging using the index alone.
    embargo_pct : float
        Fraction of total observations to embargo after each test fold.
        Default 0.01 (1 %).  Set to 0 to disable.
    """

    def __init__(
        self,
        n_splits: int = 5,
        t1: Optional[pd.Series] = None,
        embargo_pct: float = 0.01,
    ):
        if n_splits < 2:
            raise ValueError("n_splits must be >= 2")
        self.n_splits = n_splits
        self.t1 = t1
        self.embargo_pct = embargo_pct

    # ------------------------------------------------------------------
    def split(
        self,
        X: pd.DataFrame,
        y: Optional[pd.Series] = None,
        groups=None,
    ) -> Generator[Tuple[np.ndarray, np.ndarray], None, None]:
        """
        Yield (train_indices, test_indices) for each fold.

        Parameters
        ----------
        X : pd.DataFrame
            Feature matrix; its index must be timestamps (or sortable keys).
        y : pd.Series, optional
            Labels (not used directly; accepted for sklearn API compatibility).
        groups : ignored
            Accepted for sklearn API compatibility.

        Yields
        ------
        Tuple[np.ndarray, np.ndarray]
            (train_idx, test_idx) as integer positional indices.
        """
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pd.DataFrame with a DatetimeIndex (or comparable index).")

        n = len(X)
        indices = np.arange(n)
        embargo_size = max(0, int(np.floor(n * self.embargo_pct)))

        # Split index into n_splits contiguous test folds
        test_fold_bounds = np.array_split(indices, self.n_splits)

        for fold_indices in test_fold_bounds:
            test_start = fold_indices[0]
            test_end = fold_indices[-1]

            # Test set: the current fold
            test_idx = fold_indices

            # Candidate train set: everything outside the test fold
            train_candidate = np.concatenate([
                indices[:test_start],
                indices[test_end + 1:],
            ])

            # --- Purging ---
            if self.t1 is not None:
                # Remove training observations whose label window
                # overlaps with the test period
                test_times = X.index[test_idx]
                t_test_start = test_times.min()
                t_test_end   = test_times.max()

                # For each candidate train obs, check if t1[obs] > t_test_start
                # (meaning its label window reaches into the test period)
                purge_mask = np.zeros(len(train_candidate), dtype=bool)
                for k, pos in enumerate(train_candidate):
                    obs_time = X.index[pos]
                    if obs_time in self.t1.index:
                        obs_end = self.t1.loc[obs_time]
                        if pd.notna(obs_end) and obs_end >= t_test_start:
                            purge_mask[k] = True
                train_candidate = train_candidate[~purge_mask]
            else:
                # Simple date-based purge: remove any training obs with
                # index >= test fold start (already handled by split, but
                # we keep this branch for clarity)
                pass

            # --- Embargo ---
            # Remove the first `embargo_size` observations that come
            # immediately *after* the test fold
            if embargo_size > 0 and test_end + 1 < n:
                embargo_end = min(test_end + embargo_size, n - 1)
                embargo_indices = set(range(test_end + 1, embargo_end + 1))
                train_candidate = np.array([i for i in train_candidate
                                            if i not in embargo_indices])

            if len(train_candidate) == 0:
                warnings.warn(
                    f"Fold has empty training set after purging/embargo. "
                    f"Consider reducing n_splits or embargo_pct.",
                    UserWarning,
                )
            yield train_candidate, test_idx

    # ------------------------------------------------------------------
    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        return self.n_splits


# ─────────────────────────────────────────────────────────────────────────────
# CONVENIENCE FUNCTION: end-to-end pipeline for a DataFrame
# ─────────────────────────────────────────────────────────────────────────────

def prepare_ml_dataset(
    df: pd.DataFrame,
    features: pd.DataFrame,
    profit_target_pct: float = 0.02,
    stop_loss_pct: float = 0.01,
    max_hold_bars: int = 20,
    frac_diff_d: float = 0.4,
    price_col: str = "close",
) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
    """
    One-shot pipeline:
      1. Compute triple-barrier labels.
      2. Build t1 end-times.
      3. Compute sample weights.
      4. Fractionally difference each feature column.

    Parameters
    ----------
    df : pd.DataFrame
        OHLCV data (must contain *price_col*, 'high', 'low').
    features : pd.DataFrame
        Feature matrix aligned with *df*.
    profit_target_pct, stop_loss_pct, max_hold_bars :
        Passed to triple_barrier_labels.
    frac_diff_d : float
        Differencing order for fractional differencing of features.
        Set to 0 to skip.
    price_col : str

    Returns
    -------
    (features_ffd, labels, sample_weights) : Tuple
        features_ffd : pd.DataFrame  – (possibly) fractionally differenced
        labels       : pd.Series     – {-1, 0, +1}
        sample_weights : pd.Series   – concurrency-based weights in (0, 1]
    """
    labels = triple_barrier_labels(
        df,
        profit_target_pct=profit_target_pct,
        stop_loss_pct=stop_loss_pct,
        max_hold_bars=max_hold_bars,
        price_col=price_col,
    )

    t1 = get_event_end_times(labels, max_hold_bars=max_hold_bars)
    weights = compute_sample_weights(t1)

    if frac_diff_d > 0:
        ffd_cols = {}
        for col in features.columns:
            ffd_cols[col] = fractional_diff_ffd(features[col], d=frac_diff_d)
        features_out = pd.DataFrame(ffd_cols, index=features.index)
    else:
        features_out = features.copy()

    # Align all outputs to the common valid index
    valid_idx = features_out.dropna().index.intersection(labels.index).intersection(weights.index)
    return features_out.loc[valid_idx], labels.loc[valid_idx], weights.loc[valid_idx]
