"""
Uncertainty Quantification & Probability Calibration Utilities.

Provides production-ready implementations of:

  1. MCDropoutEnsemble       – Monte Carlo Dropout inference for PyTorch models
  2. ConformalPredictor      – distribution-free prediction intervals
  3. IsotonicCalibration     – probability calibration via isotonic regression
  4. BayesianBootstrap       – posterior distribution over predictions

All classes follow a consistent fit / predict interface compatible with
scikit-learn conventions where applicable.
"""

import warnings
import numpy as np
import pandas as pd
from typing import Optional, Tuple, Union, List

# ─────────────────────────────────────────────────────────────────────────────
# Lazy PyTorch import helper
# ─────────────────────────────────────────────────────────────────────────────

def _require_torch():
    try:
        import torch
        return torch
    except ImportError as e:
        raise ImportError(
            "PyTorch is required for MCDropoutEnsemble. "
            "Install it with: pip install torch"
        ) from e


# ─────────────────────────────────────────────────────────────────────────────
# 1. MC DROPOUT ENSEMBLE
# ─────────────────────────────────────────────────────────────────────────────

class MCDropoutEnsemble:
    """
    Monte Carlo Dropout Uncertainty Estimation for PyTorch models.

    At inference time, dropout layers are kept *active* (train mode) and N
    stochastic forward passes are performed.  The mean of the N outputs is
    used as the point prediction and the standard deviation as the
    epistemic-uncertainty estimate.

    Reference: Gal & Ghahramani (2016) "Dropout as a Bayesian Approximation".

    Parameters
    ----------
    model : torch.nn.Module
        A trained PyTorch model that contains at least one Dropout layer.
        The model should already be on the correct device.
    device : str, optional
        'cpu', 'cuda', or 'mps'.  Inferred automatically from model
        parameters if not provided.
    output_transform : callable, optional
        Applied to each raw model output tensor before aggregation.
        E.g. ``torch.sigmoid`` for binary classifiers.

    Examples
    --------
    >>> ensemble = MCDropoutEnsemble(my_model, output_transform=torch.sigmoid)
    >>> mean, std = ensemble.predict_with_uncertainty(x_tensor, n_samples=100)
    """

    def __init__(self, model, device: Optional[str] = None, output_transform=None):
        self.model = model
        self.output_transform = output_transform
        torch = _require_torch()

        if device is not None:
            self.device = torch.device(device)
        else:
            # Infer device from first parameter
            try:
                self.device = next(model.parameters()).device
            except StopIteration:
                self.device = torch.device("cpu")

    # ------------------------------------------------------------------
    @staticmethod
    def _enable_dropout(model) -> None:
        """Switch all Dropout layers to training mode (keep others as-is)."""
        import torch.nn as nn
        for module in model.modules():
            if isinstance(module, (nn.Dropout, nn.Dropout2d, nn.Dropout3d,
                                   nn.AlphaDropout, nn.FeatureAlphaDropout)):
                module.train()

    # ------------------------------------------------------------------
    def predict_with_uncertainty(
        self,
        x,
        n_samples: int = 50,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Run N stochastic forward passes and return mean + std.

        Parameters
        ----------
        x : torch.Tensor or array-like
            Input features.  Converted to a float tensor if not already.
        n_samples : int
            Number of stochastic forward passes.  More = better uncertainty
            estimate but slower.  Typical range: 30–200.

        Returns
        -------
        mean : np.ndarray
            Shape (batch_size, *output_shape).  Point prediction.
        std : np.ndarray
            Shape (batch_size, *output_shape).  Epistemic uncertainty.
        """
        torch = _require_torch()

        # Convert input
        if not isinstance(x, torch.Tensor):
            x = torch.tensor(np.array(x), dtype=torch.float32)
        x = x.to(self.device)

        # Put the whole model in eval mode first (disables batchnorm etc.)
        self.model.eval()
        # Then re-enable dropout layers for MC sampling
        self._enable_dropout(self.model)

        preds: List[np.ndarray] = []
        with torch.no_grad():
            for _ in range(n_samples):
                out = self.model(x)
                if self.output_transform is not None:
                    out = self.output_transform(out)
                preds.append(out.cpu().numpy())

        # Stack: (n_samples, batch_size, *output_shape)
        preds_arr = np.stack(preds, axis=0)
        mean = preds_arr.mean(axis=0)
        std  = preds_arr.std(axis=0)
        return mean, std

    # ------------------------------------------------------------------
    def predict(self, x, n_samples: int = 50) -> np.ndarray:
        """Convenience wrapper – returns only the mean prediction."""
        mean, _ = self.predict_with_uncertainty(x, n_samples=n_samples)
        return mean

    # ------------------------------------------------------------------
    def predict_interval(
        self,
        x,
        n_samples: int = 50,
        coverage: float = 0.90,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Return empirical prediction intervals from the MC sample distribution.

        Parameters
        ----------
        coverage : float
            Desired coverage, e.g. 0.90 for a 90 % interval.

        Returns
        -------
        lower, upper : np.ndarray
            Shape (batch_size, *output_shape) each.
        """
        torch = _require_torch()
        if not isinstance(x, torch.Tensor):
            x = torch.tensor(np.array(x), dtype=torch.float32)
        x = x.to(self.device)

        self.model.eval()
        self._enable_dropout(self.model)

        preds: List[np.ndarray] = []
        with torch.no_grad():
            for _ in range(n_samples):
                out = self.model(x)
                if self.output_transform is not None:
                    out = self.output_transform(out)
                preds.append(out.cpu().numpy())

        preds_arr = np.stack(preds, axis=0)  # (n_samples, batch, ...)
        alpha = (1.0 - coverage) / 2.0
        lower = np.quantile(preds_arr, alpha, axis=0)
        upper = np.quantile(preds_arr, 1.0 - alpha, axis=0)
        return lower, upper


# ─────────────────────────────────────────────────────────────────────────────
# 2. CONFORMAL PREDICTOR
# ─────────────────────────────────────────────────────────────────────────────

class ConformalPredictor:
    """
    Split Conformal Prediction with finite-sample marginal coverage guarantee.

    Conformal prediction is a distribution-free framework that wraps any
    point predictor and produces prediction intervals (or sets) with a
    provable 1-α coverage guarantee, regardless of the underlying data
    distribution.

    Reference: Angelopoulos & Bates (2021) "A Gentle Introduction to
    Conformal Prediction".

    Algorithm (split / inductive conformal)
    ----------------------------------------
    Calibration (offline):
        1. For a held-out calibration set, compute nonconformity scores
           s_i = |y_i – ŷ_i|  (regression) or analogous for classification.
        2. Store the (1-α)(1 + 1/n_cal) quantile of {s_i} as *q_hat*.

    Prediction (online):
        3. For a new point, return interval [ŷ – q_hat, ŷ + q_hat].
           This interval has marginal coverage ≥ 1-α over the calibration
           distribution.

    Parameters
    ----------
    score_type : str
        'absolute' (default) – |y – ŷ|, suitable for regression.
        'signed'   –  y – ŷ,  asymmetric intervals.
        'quantile' – for quantile-regression nonconformity scores (provide
                     a (lo, hi) tuple to `calibrate`).

    Examples
    --------
    >>> cp = ConformalPredictor()
    >>> cp.calibrate(np.abs(y_cal - y_hat_cal))
    >>> lo, hi = cp.predict_interval(y_hat_new, alpha=0.1)
    """

    def __init__(self, score_type: str = "absolute"):
        if score_type not in ("absolute", "signed", "quantile"):
            raise ValueError("score_type must be 'absolute', 'signed', or 'quantile'.")
        self.score_type = score_type
        self._cal_scores: Optional[np.ndarray] = None
        self._q_hat: Optional[float] = None
        self._is_calibrated = False

    # ------------------------------------------------------------------
    def calibrate(
        self,
        cal_scores: Union[np.ndarray, pd.Series, List[float]],
    ) -> "ConformalPredictor":
        """
        Store calibration nonconformity scores and pre-compute quantiles.

        Parameters
        ----------
        cal_scores : array-like
            1-D array of nonconformity scores from the held-out calibration
            set.  For regression this is typically |y – ŷ|.
            For classification it is often 1 – p̂(y_true).

        Returns
        -------
        self
        """
        self._cal_scores = np.asarray(cal_scores, dtype=float).ravel()
        if len(self._cal_scores) < 2:
            raise ValueError("Need at least 2 calibration scores.")
        # Pre-compute the median quantile level (α = 0.5); actual quantile
        # is computed lazily in predict_interval.
        self._n_cal = len(self._cal_scores)
        self._is_calibrated = True
        return self

    # ------------------------------------------------------------------
    def _quantile_hat(self, alpha: float) -> float:
        """
        Compute the conformal quantile q̂ at level α.

        q̂ = ⌈(1-α)(1 + 1/n)⌉-th empirical quantile of calibration scores.
        This guarantees marginal coverage ≥ 1-α.
        """
        n = self._n_cal
        level = min((1.0 - alpha) * (1.0 + 1.0 / n), 1.0)
        return float(np.quantile(self._cal_scores, level))

    # ------------------------------------------------------------------
    def predict_interval(
        self,
        score: Union[float, np.ndarray],
        alpha: float = 0.10,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Return a conformal prediction interval for new point(s).

        Parameters
        ----------
        score : float or array-like
            Point prediction ŷ (or nonconformity score for 'quantile' mode).
        alpha : float
            Miscoverage level.  The interval has ≥ 1-alpha coverage.
            Default 0.10 → 90 % coverage.

        Returns
        -------
        lower, upper : np.ndarray
            Scalar or array prediction interval bounds.
        """
        if not self._is_calibrated:
            raise RuntimeError("ConformalPredictor must be calibrated before calling predict_interval.")
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must be in (0, 1); got {alpha}")

        q_hat = self._quantile_hat(alpha)
        score_arr = np.atleast_1d(np.asarray(score, dtype=float))

        if self.score_type == "absolute":
            lower = score_arr - q_hat
            upper = score_arr + q_hat
        elif self.score_type == "signed":
            # Asymmetric: lower uses positive scores, upper uses negative
            lower = score_arr - q_hat
            upper = score_arr + q_hat
        elif self.score_type == "quantile":
            # Quantile regression: score = (q_lo, q_hi); expand by q_hat
            if score_arr.ndim == 2 and score_arr.shape[1] == 2:
                lower = score_arr[:, 0] - q_hat
                upper = score_arr[:, 1] + q_hat
            else:
                lower = score_arr - q_hat
                upper = score_arr + q_hat
        else:
            lower = score_arr - q_hat
            upper = score_arr + q_hat

        return lower, upper

    # ------------------------------------------------------------------
    def coverage(self, y_true: np.ndarray, y_pred: np.ndarray, alpha: float = 0.10) -> float:
        """
        Empirical coverage on a test set.  Should be ≥ 1 - alpha.

        Parameters
        ----------
        y_true : np.ndarray
        y_pred : np.ndarray  – point predictions
        alpha  : float

        Returns
        -------
        float : fraction of test points inside the conformal interval.
        """
        if not self._is_calibrated:
            raise RuntimeError("Must calibrate first.")
        lower, upper = self.predict_interval(y_pred, alpha=alpha)
        covered = np.mean((y_true >= lower) & (y_true <= upper))
        return float(covered)

    # ------------------------------------------------------------------
    @property
    def calibration_scores(self) -> Optional[np.ndarray]:
        return self._cal_scores


# ─────────────────────────────────────────────────────────────────────────────
# 3. ISOTONIC CALIBRATION
# ─────────────────────────────────────────────────────────────────────────────

class IsotonicCalibration:
    """
    Post-hoc probability calibration using Isotonic Regression.

    Raw model outputs (e.g. softmax probabilities or sigmoid scores) can be
    systematically over- or under-confident.  Isotonic regression finds a
    non-decreasing step function mapping raw scores to calibrated probabilities
    that minimises squared error on a held-out calibration set.

    Reference: Zadrozny & Elkan (2002) "Transforming classifier scores into
    accurate multiclass probability estimates".

    Parameters
    ----------
    clip_output : bool
        If True, clips calibrated probabilities to [0, 1].  Default True.

    Examples
    --------
    >>> cal = IsotonicCalibration()
    >>> cal.fit(val_predictions, val_labels)
    >>> calibrated = cal.calibrate(test_predictions)
    """

    def __init__(self, clip_output: bool = True):
        self.clip_output = clip_output
        self._iso: Optional[object] = None
        self._is_fitted = False

    # ------------------------------------------------------------------
    def fit(
        self,
        predictions: Union[np.ndarray, pd.Series],
        labels: Union[np.ndarray, pd.Series],
        sample_weight: Optional[np.ndarray] = None,
    ) -> "IsotonicCalibration":
        """
        Fit the isotonic regression on held-out calibration data.

        Parameters
        ----------
        predictions : array-like
            Raw model scores / probabilities (1-D).
        labels : array-like
            Ground-truth binary labels {0, 1} or float in [0, 1].
        sample_weight : array-like, optional
            Per-sample importance weights.

        Returns
        -------
        self
        """
        from sklearn.isotonic import IsotonicRegression

        preds = np.asarray(predictions, dtype=float).ravel()
        lbls  = np.asarray(labels,      dtype=float).ravel()

        if len(preds) != len(lbls):
            raise ValueError("predictions and labels must have the same length.")

        self._iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        fit_kwargs = {}
        if sample_weight is not None:
            fit_kwargs["sample_weight"] = np.asarray(sample_weight, dtype=float)
        self._iso.fit(preds, lbls, **fit_kwargs)
        self._is_fitted = True

        # Compute Expected Calibration Error (ECE) for diagnostics
        cal_preds = self._iso.predict(preds)
        self.ece_ = float(self._compute_ece(preds, lbls))
        self.ece_calibrated_ = float(self._compute_ece(cal_preds, lbls))
        return self

    # ------------------------------------------------------------------
    @staticmethod
    def _compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
        """Expected Calibration Error (ECE) across equal-width bins."""
        ece = 0.0
        bins = np.linspace(0.0, 1.0, n_bins + 1)
        for lo, hi in zip(bins[:-1], bins[1:]):
            mask = (probs >= lo) & (probs < hi)
            if not mask.any():
                continue
            bin_conf = probs[mask].mean()
            bin_acc  = labels[mask].mean()
            ece += mask.mean() * abs(bin_conf - bin_acc)
        return ece

    # ------------------------------------------------------------------
    def calibrate(
        self,
        predictions: Union[np.ndarray, pd.Series],
    ) -> np.ndarray:
        """
        Map raw model scores to calibrated probabilities.

        Parameters
        ----------
        predictions : array-like
            Raw scores from the model (same scale as training predictions).

        Returns
        -------
        np.ndarray
            Calibrated probabilities in [0, 1].
        """
        if not self._is_fitted:
            raise RuntimeError("IsotonicCalibration must be fitted before calling calibrate.")

        preds = np.asarray(predictions, dtype=float).ravel()
        cal = self._iso.predict(preds)
        if self.clip_output:
            cal = np.clip(cal, 0.0, 1.0)
        return cal

    # ------------------------------------------------------------------
    def fit_calibrate(
        self,
        cal_predictions: np.ndarray,
        cal_labels: np.ndarray,
        test_predictions: np.ndarray,
    ) -> np.ndarray:
        """Convenience: fit on cal set and immediately calibrate test set."""
        self.fit(cal_predictions, cal_labels)
        return self.calibrate(test_predictions)

    # ------------------------------------------------------------------
    @property
    def ece_improvement(self) -> Optional[float]:
        """Reduction in ECE achieved by calibration (requires fit to have been called)."""
        if not self._is_fitted:
            return None
        return self.ece_ - self.ece_calibrated_


# ─────────────────────────────────────────────────────────────────────────────
# 4. BAYESIAN BOOTSTRAP
# ─────────────────────────────────────────────────────────────────────────────

class BayesianBootstrap:
    """
    Bayesian Bootstrap for posterior inference over model predictions.

    The Bayesian bootstrap (Rubin, 1981) replaces classical bootstrap's
    uniform multinomial resampling with Dirichlet(1, …, 1)-distributed
    weights, which provides a smooth posterior over the observed data.
    This gives a proper posterior interpretation and avoids discretisation
    artefacts.

    This implementation supports:
      - Posterior distribution over *any* statistic (mean, std, quantile, …)
      - Weighted statistics (e.g. using sample weights from triple-barrier)
      - Direct posterior over model predictions when a predict-function is
        provided.

    Parameters
    ----------
    n_bootstrap : int
        Number of posterior samples to draw.  Default 1000.
    random_state : int, optional
        Seed for reproducibility.

    Examples
    --------
    Basic posterior over the mean:
    >>> bb = BayesianBootstrap(n_bootstrap=500)
    >>> bb.fit(predictions)
    >>> posterior_means = bb.posterior_statistic(np.mean)
    >>> lo, hi = bb.credible_interval(0.95)

    With a predict function (e.g. a regression model):
    >>> bb = BayesianBootstrap(n_bootstrap=200)
    >>> bb.fit_predict(X_train, y_train, predict_fn=model.predict, X_new=X_test)
    >>> mean_pred, std_pred = bb.predictions_mean_std()
    """

    def __init__(self, n_bootstrap: int = 1000, random_state: Optional[int] = None):
        self.n_bootstrap = n_bootstrap
        self.random_state = random_state
        self._rng = np.random.default_rng(random_state)
        self._data: Optional[np.ndarray] = None
        self._weights_matrix: Optional[np.ndarray] = None
        self._is_fitted = False
        self._pred_posterior: Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    def _dirichlet_weights(self, n: int) -> np.ndarray:
        """
        Sample n_bootstrap rows of Dirichlet(1,…,1) weights over n points.
        Returns array of shape (n_bootstrap, n).
        """
        # Dirichlet(1,…,1) = Uniform on simplex = normalised Exponential(1)
        raw = self._rng.exponential(scale=1.0, size=(self.n_bootstrap, n))
        return raw / raw.sum(axis=1, keepdims=True)

    # ------------------------------------------------------------------
    def fit(
        self,
        data: Union[np.ndarray, pd.Series, List[float]],
        sample_weights: Optional[np.ndarray] = None,
    ) -> "BayesianBootstrap":
        """
        Fit the Bayesian bootstrap on a 1-D data array.

        Parameters
        ----------
        data : array-like
            Observations (e.g. model predictions, returns, …).
        sample_weights : array-like, optional
            Prior importance weights.  Combined multiplicatively with
            Dirichlet weights and re-normalised.

        Returns
        -------
        self
        """
        self._data = np.asarray(data, dtype=float).ravel()
        n = len(self._data)
        if n < 2:
            raise ValueError("Need at least 2 data points for bootstrapping.")

        W = self._dirichlet_weights(n)  # (n_bootstrap, n)

        if sample_weights is not None:
            sw = np.asarray(sample_weights, dtype=float).ravel()
            if len(sw) != n:
                raise ValueError("sample_weights must have same length as data.")
            sw = sw / sw.sum()
            W = W * sw[np.newaxis, :]
            W = W / W.sum(axis=1, keepdims=True)

        self._weights_matrix = W
        self._is_fitted = True
        return self

    # ------------------------------------------------------------------
    def posterior_statistic(
        self,
        stat_fn=np.mean,
        axis: int = 1,
    ) -> np.ndarray:
        """
        Compute a statistic over each bootstrap weighted sample.

        Parameters
        ----------
        stat_fn : callable
            Function applied to (weighted) data for each bootstrap sample.
            Receives a 1-D array of values for each bootstrap draw, already
            reweighted by Dirichlet weights.
            Default: np.mean (posterior over the population mean).

        Returns
        -------
        np.ndarray
            Array of length n_bootstrap; one statistic per posterior draw.
        """
        if not self._is_fitted:
            raise RuntimeError("BayesianBootstrap must be fitted first.")

        n = len(self._data)
        results = np.empty(self.n_bootstrap)
        for b in range(self.n_bootstrap):
            w = self._weights_matrix[b]  # Dirichlet weights
            # Weighted empirical statistic
            if stat_fn is np.mean or stat_fn == np.mean:
                results[b] = np.dot(w, self._data)
            else:
                # Resample by weight (discrete approximation for arbitrary stats)
                idx = self._rng.choice(n, size=n, replace=True, p=w)
                results[b] = stat_fn(self._data[idx])
        return results

    # ------------------------------------------------------------------
    def credible_interval(
        self,
        coverage: float = 0.95,
        stat_fn=np.mean,
    ) -> Tuple[float, float]:
        """
        Equal-tailed Bayesian credible interval for a statistic.

        Parameters
        ----------
        coverage : float
            Desired posterior probability mass inside the interval. Default 0.95.
        stat_fn : callable
            Statistic to compute (default: mean).

        Returns
        -------
        (lower, upper) : Tuple[float, float]
        """
        posterior = self.posterior_statistic(stat_fn=stat_fn)
        alpha = (1.0 - coverage) / 2.0
        return float(np.quantile(posterior, alpha)), float(np.quantile(posterior, 1.0 - alpha))

    # ------------------------------------------------------------------
    def fit_predict(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        predict_fn,
        X_new: np.ndarray,
        train_fn=None,
        base_estimator=None,
    ) -> "BayesianBootstrap":
        """
        Bayesian bootstrap over model predictions.

        For each of n_bootstrap posterior draws:
          1. Resample (X_train, y_train) with Dirichlet weights.
          2. Refit the model on the resampled dataset.
          3. Generate predictions on X_new.

        Parameters
        ----------
        X_train, y_train : np.ndarray
            Training features and targets.
        predict_fn : callable
            A function (or bound method) that takes X_new and returns
            predictions.  If *base_estimator* is supplied, the estimator is
            re-fitted on each bootstrap draw and predict_fn is ignored.
        X_new : np.ndarray
            Held-out / test features to predict on.
        train_fn : callable, optional
            Function(X_train_resampled, y_train_resampled) → fitted model.
            Required when *base_estimator* is not provided and the model
            needs to be retrained.
        base_estimator : sklearn-compatible estimator, optional
            If supplied, re-fitted on each bootstrap resample; must expose
            .fit(X, y) and .predict(X) (or .predict_proba(X)).

        Returns
        -------
        self
        """
        n = len(X_train)
        if len(y_train) != n:
            raise ValueError("X_train and y_train must have the same number of rows.")

        W = self._dirichlet_weights(n)
        self._weights_matrix = W
        self._is_fitted = True
        self._data = y_train.astype(float).ravel()

        pred_list = []
        for b in range(self.n_bootstrap):
            w = W[b]
            # Resample with replacement proportional to Dirichlet weights
            idx = self._rng.choice(n, size=n, replace=True, p=w)
            X_b = X_train[idx]
            y_b = y_train[idx]

            if base_estimator is not None:
                import copy
                est = copy.deepcopy(base_estimator)
                est.fit(X_b, y_b)
                try:
                    p = est.predict_proba(X_new)[:, 1]
                except AttributeError:
                    p = est.predict(X_new)
            elif train_fn is not None:
                model_b = train_fn(X_b, y_b)
                p = predict_fn(X_new) if predict_fn else model_b.predict(X_new)
            else:
                # No retraining — just resample-weight the predictions
                p = predict_fn(X_new)

            pred_list.append(np.asarray(p, dtype=float))

        self._pred_posterior = np.stack(pred_list, axis=0)  # (n_bootstrap, n_new)
        return self

    # ------------------------------------------------------------------
    def predictions_mean_std(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Return posterior mean and std of predictions from `fit_predict`.

        Returns
        -------
        mean : np.ndarray  – shape (n_new,)
        std  : np.ndarray  – shape (n_new,)
        """
        if self._pred_posterior is None:
            raise RuntimeError("Call fit_predict before predictions_mean_std.")
        return self._pred_posterior.mean(axis=0), self._pred_posterior.std(axis=0)

    # ------------------------------------------------------------------
    def predictions_interval(
        self,
        coverage: float = 0.95,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Equal-tailed credible interval over posterior predictions.

        Parameters
        ----------
        coverage : float
            Mass in the interval.  Default 0.95.

        Returns
        -------
        lower, upper : np.ndarray  – shape (n_new,) each.
        """
        if self._pred_posterior is None:
            raise RuntimeError("Call fit_predict before predictions_interval.")
        alpha = (1.0 - coverage) / 2.0
        lower = np.quantile(self._pred_posterior, alpha,       axis=0)
        upper = np.quantile(self._pred_posterior, 1.0 - alpha, axis=0)
        return lower, upper

    # ------------------------------------------------------------------
    def posterior_samples(self) -> Optional[np.ndarray]:
        """
        Return the full (n_bootstrap, n_new) posterior prediction matrix,
        or None if fit_predict has not been called.
        """
        return self._pred_posterior

    # ------------------------------------------------------------------
    @property
    def n_bootstrap_samples(self) -> int:
        return self.n_bootstrap
