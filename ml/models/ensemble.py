"""
Master Ensemble Model.
Combines predictions from ALL models:
  - LSTM (standard + bidirectional)
  - CNN-BiLSTM-Attention
  - XGBoost/LightGBM/CatBoost tree ensemble
  - PPO / DQN RL agents
  - (TFT / N-BEATS if trained)

Uses weighted voting with dynamic weight adjustment based on recent accuracy.
Produces a single unified signal with confidence score and SHAP explanation.
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
from pathlib import Path
from typing import Dict, Optional, List
import joblib

from ml.models.lstm_model import LSTMTrainer
from ml.models.cnn_bilstm_model import CNNBiLSTMTrainer
from ml.models.xgboost_model import TreeEnsembleModel
from core.logger import get_logger
from core import config_manager as cfg

log = get_logger("ensemble")

_WEIGHTS_PATH = Path("storage/models/ensemble_weights.pkl")


class MasterEnsemble:
    """
    Orchestrates all models, aggregates their predictions, and returns
    a unified trade signal with confidence score, direction, magnitude,
    expected MFE, and SHAP-based feature attribution.
    """

    def __init__(self, feature_dim: int = 200):
        self.feature_dim = feature_dim
        self.seq_len = 60  # default sequence length for LSTM/CNN models

        # Model instances
        self.lstm_bi    = LSTMTrainer(feature_dim, "lstm_bilstm",
                                       bidirectional=True, use_attention=True)
        self.gru        = LSTMTrainer(feature_dim, "gru_model",
                                       bidirectional=True, use_gru=True)
        self.cnn_bilstm = CNNBiLSTMTrainer(feature_dim, "cnn_bilstm")
        self.tree_ens   = TreeEnsembleModel("tree_ensemble")

        # Dynamic weights per model (updated after each evaluation).
        # TFT / PatchTST / N-BEATS removed — they were never trained and wasted
        # startup time and status display space.  NeuralODE stays as it actively trains.
        self._base_weights = {
            "lstm_bilstm": cfg.get("ml.ensemble_weights.lstm",      1.0),
            "gru_model":   cfg.get("ml.ensemble_weights.lstm",      0.8),
            "cnn_bilstm":  cfg.get("ml.ensemble_weights.cnn_bilstm", 1.3),
            "tree_ens":    cfg.get("ml.ensemble_weights.xgboost",    1.0),
            # Neural ODE: activated once background training completes
            "neural_ode":  0.0,
            # KAN: Kolmogorov-Arnold Network (MIT 2024) — starts at 1.0, auto-tuned
            "kan":         1.0,
            # Mamba SSM: selective state space model (2024) — long-sequence specialist
            "mamba":       1.0,
            # GNN: cross-asset correlation graph — starts at 0.5, grows with accuracy
            "gnn":         0.5,
        }
        self._dynamic_weights = dict(self._base_weights)

        # KAN predictor — flat feature vector model (activated once trained)
        self._kan = None
        try:
            from ml.models.kan_predictor import get_kan_trainer
            self._kan = get_kan_trainer()
        except Exception:
            pass

        # Mamba SSM predictor — sequence model for long windows (activated once trained)
        self._mamba = None
        try:
            from ml.models.mamba_predictor import get_mamba_trainer
            self._mamba = get_mamba_trainer()
        except Exception:
            pass

        # GNN predictor — cross-asset correlation graph (weight 0.5, grows with accuracy)
        # GNN requires a multi-symbol graph built externally. Predictions are cached
        # per symbol and refreshed by update_gnn_predictions() every 5 minutes.
        self._gnn = None
        self._gnn_pred_cache: Dict[str, Dict] = {}   # symbol → {direction, confidence, signal}
        self._gnn_cache_ts   = 0.0
        try:
            from ml.models.gnn_model import GNNTrainer
            _gnn_trainer = GNNTrainer()
            if _gnn_trainer.load():
                self._gnn = _gnn_trainer
                log.info("GNN cross-asset model loaded → active in ensemble")
        except Exception:
            pass

        # Recent accuracy tracking (last 50 predictions)
        self._accuracy_buffers: Dict[str, List[float]] = {k: [] for k in self._base_weights}
        self.is_trained = False

        # Last model votes — updated on every predict() call.
        # Dashboard reads this to show which model voted which direction.
        self._last_votes: Dict = {}
        self._last_symbol: str = ""

        # Neural ODE: populated by load_all() if background training completed
        self._neural_ode = None

        # Regime-Conditioned Direction Specialists: one lightweight XGBoost per regime
        # trained ONLY on trades from that regime. Votes with 2× weight when regime matches.
        # Stored in storage/models/regime_specialist_{regime}.pkl
        # Activates only when ≥ 30 trades exist for that regime.
        self._regime_specialists: Dict[str, object] = {}
        self._regime_specialist_trade_counts: Dict[str, int] = {}
        self._load_regime_specialists()

        # Regime-specific model registry: {regime_label: model_obj}
        self._regime_models: Dict[str, object] = {}

        # Calibrator (isotonic regression over confidence scores)
        self._calibrator = None

        # MetaLabeler (trained by MasterTrainer.incremental_update)
        self._meta_labeler = None
        try:
            _ml_path = Path("storage/models/meta_labeler.pkl")
            if _ml_path.exists():
                self._meta_labeler = joblib.load(_ml_path)
                log.info("MetaLabeler loaded from disk")
        except Exception:
            pass

        # Try loading all persisted weights
        self._load_weights()

    # ── Prediction ─────────────────────────────────────────────────────────────

    def predict(self, feature_vec: np.ndarray,
                sequence: Optional[np.ndarray] = None) -> Dict:
        """
        Main inference entry point.

        Args:
            feature_vec: (n_features,) array for tree models
            sequence:    (seq_len, n_features) array for LSTM/CNN models

        Returns dict with:
            direction (0-1 probability of long)
            confidence (0-100)
            magnitude (expected return %)
            mfe_ratio (expected MFE as ATR fraction)
            signal (-1, 0, 1)
            model_votes (per-model breakdown)
            shap_values (feature attribution from XGBoost)
        """
        votes: Dict[str, Dict] = {}
        available_weights = {}

        # Tree ensemble (always runs — only needs feature vector)
        if self.tree_ens.is_trained and feature_vec is not None:
            try:
                tp = self.tree_ens.predict_single(feature_vec)
                votes["tree_ens"] = {"direction": tp["direction"],
                                      "magnitude": tp["magnitude"]}
                available_weights["tree_ens"] = self._dynamic_weights.get("tree_ens", 1.0)
            except Exception as e:
                log.debug(f"Tree ensemble predict error: {e}")

        # Sequence models (standard + advanced temporal)
        if sequence is not None and len(sequence) >= 10:
            seq_models = [
                ("lstm_bilstm", self.lstm_bi),
                ("gru_model",   self.gru),
                ("cnn_bilstm",  self.cnn_bilstm),
            ]
            # Neural ODE prediction (continuous dynamics model)
            if self._neural_ode is not None and self._neural_ode.is_trained:
                try:
                    ode_pred = self._neural_ode.predict(sequence)
                    if ode_pred.get("signal", 0) != 0:
                        votes["neural_ode"] = {
                            "direction": 0.5 + (ode_pred["direction_prob"] - 0.5),
                            "magnitude": ode_pred.get("magnitude", 0),
                            "confidence": ode_pred.get("confidence", 0),
                        }
                        available_weights["neural_ode"] = (
                            self._dynamic_weights.get("neural_ode", 1.0) *
                            (1.0 - ode_pred.get("uncertainty", 0.5)))
                except Exception as e:
                    log.debug(f"NeuralODE predict error: {e}")

            # Neural ODE appended if trained (background training)
            if self._neural_ode is not None and getattr(self._neural_ode, "is_trained", False):
                seq_models.append(("neural_ode", self._neural_ode))

            for model_name, model_obj in seq_models:
                if model_obj.is_trained:
                    try:
                        pred = model_obj.predict_single(sequence)
                        votes[model_name] = pred
                        available_weights[model_name] = self._dynamic_weights.get(model_name, 1.0)
                    except Exception as e:
                        log.debug(f"{model_name} predict error: {e}")

        # ── Mamba SSM: 6th voter — long-sequence selective state space model ───────
        # Mamba processes the same sequence as LSTM but can use longer windows (up to
        # 500 bars) and selectively updates state based on input importance.
        if (self._mamba is not None
                and self._mamba.is_trained
                and sequence is not None):
            try:
                _mamba_pred = self._mamba.predict_single(sequence)
                votes["mamba"] = {
                    "direction": float(_mamba_pred["direction"]),
                    "magnitude": float(_mamba_pred["magnitude"]),
                }
                available_weights["mamba"] = self._dynamic_weights.get("mamba", 1.0)
            except Exception as _me:
                log.debug(f"Mamba predict error: {_me}")

        # ── KAN: Kolmogorov-Arnold Network (flat feature vector, 5th voter) ──────
        # KAN operates on the same flat feature vector as the tree ensemble.
        # Its learnable B-spline activations capture nonlinear feature interactions
        # that XGBoost's piecewise splits and LSTMs' gating miss.
        if (self._kan is not None
                and self._kan.is_trained
                and feature_vec is not None):
            try:
                _kan_pred = self._kan.predict(feature_vec)
                votes["kan"] = {
                    "direction": float(_kan_pred["direction"]),
                    "magnitude": float(_kan_pred["magnitude"]),
                }
                available_weights["kan"] = self._dynamic_weights.get("kan", 1.0)
            except Exception as _ke:
                log.debug(f"KAN predict error: {_ke}")

        # ── Regime Specialist: conditional 8th voter ──────────────────────────
        # Votes with 2× weight when current regime matches the specialist's regime.
        # Only activates when ≥ 30 trades exist for that regime.
        _regime_str = str(regime).lower() if regime else "unknown"
        if (_regime_str in self._REGIMES
                and _regime_str in self._regime_specialists
                and feature_vec is not None):
            _n_trades = self._regime_specialist_trade_counts.get(_regime_str, 0)
            if _n_trades >= self._SPECIALIST_MIN_N:
                try:
                    _spec  = self._regime_specialists[_regime_str]
                    _proba = _spec.predict_proba(feature_vec.reshape(1, -1))[0]
                    _long_prob = float(_proba[1]) if len(_proba) > 1 else 0.5
                    votes["regime_specialist"] = {
                        "direction": _long_prob,
                        "magnitude": abs(_long_prob - 0.5) * 2.0,
                    }
                    # 2× weight because specialist was trained only on this regime
                    available_weights["regime_specialist"] = 2.0
                    log.debug(f"[RegimeSpec] {_regime_str} specialist P(LONG)={_long_prob:.2f}")
                except Exception as _rse:
                    log.debug(f"RegimeSpecialist vote error: {_rse}")

        # ── GNN: 7th voter — cross-asset correlation graph ──────────────────────
        # Uses cached predictions refreshed every 5 minutes via update_gnn_predictions().
        # Captures cross-symbol correlation effects (e.g. BTC drop predicts SOL drop).
        if self._gnn is not None and self._gnn.is_trained and symbol:
            try:
                _gnn_cached = self._gnn_pred_cache.get(symbol)
                if _gnn_cached is not None:
                    _gnn_dir = float(_gnn_cached.get("direction", 0.5))
                    _gnn_mag = abs(_gnn_dir - 0.5) * 2.0  # magnitude from certainty
                    votes["gnn"] = {"direction": _gnn_dir, "magnitude": _gnn_mag}
                    available_weights["gnn"] = self._dynamic_weights.get("gnn", 0.5)
            except Exception as _ge:
                log.debug(f"GNN vote error: {_ge}")

        if not votes:
            return self._neutral_signal()

        # Weighted average of direction probabilities
        total_weight = sum(available_weights.values())
        if total_weight == 0:
            return self._neutral_signal()

        weighted_dir = sum(
            votes[k]["direction"] * available_weights[k]
            for k in votes if k in available_weights
        ) / total_weight

        weighted_mag = sum(
            votes[k].get("magnitude", 0) * available_weights[k]
            for k in votes if k in available_weights
        ) / total_weight

        mfe_votes = [votes[k].get("mfe_ratio", 0) for k in votes if "mfe_ratio" in votes.get(k, {})]
        avg_mfe = float(np.mean(mfe_votes)) if mfe_votes else 0.0

        # Agreement score: fraction of models agreeing on direction
        directions = [votes[k]["direction"] for k in votes]
        long_votes  = sum(1 for d in directions if d > 0.55)
        short_votes = sum(1 for d in directions if d < 0.45)
        agreement = max(long_votes, short_votes) / len(directions)

        # Confidence: weighted direction strength * agreement
        strength = abs(weighted_dir - 0.5) * 2  # 0-1
        raw_confidence = float(strength * 0.6 + agreement * 0.4)     # 0-1

        # ── F3: Confidence Reliability Score ─────────────────────────────────────
        # When ensemble models disagree strongly, the average confidence is
        # unreliable even if it's 70%. High std → reduce confidence.
        _dir_arr = np.array(directions)
        _dir_std = float(np.std(_dir_arr)) if len(_dir_arr) > 1 else 0.0
        # std > 0.20 = models diverging; cap penalty at 15% reduction
        _reliability_mult = max(0.85, 1.0 - (_dir_std / 0.20) * 0.15) if _dir_std > 0.10 else 1.0
        raw_confidence *= _reliability_mult

        # Apply isotonic calibration FIRST (correct pipeline order: raw → calibrated → meta)
        if self._calibrator is not None:
            try:
                raw_confidence = float(self._calibrator.predict(
                    np.array([[raw_confidence]])
                )[0])
            except Exception:
                pass
        confidence = raw_confidence * 100  # 0-100

        # ── MetaLabeler bet-size scaling (applied AFTER isotonic calibration) ─────
        # MetaLabeler predicts whether the current signal is likely to be correct.
        # Scales confidence down for signals the meta-labeler distrusts.
        if (feature_vec is not None
                and hasattr(self, "_meta_labeler")
                and self._meta_labeler is not None):
            try:
                import pandas as pd
                feat_df   = pd.DataFrame(feature_vec.reshape(1, -1))
                prim_dir  = 1 if weighted_dir > 0.5 else -1
                prim_sig  = pd.Series([prim_dir])
                bet_size  = self._meta_labeler.predict_bet_size(feat_df, prim_sig)
                meta_factor = float(bet_size.iloc[0])
                confidence = confidence * (0.40 + 0.60 * meta_factor)
            except Exception as _me:
                log.debug(f"MetaLabeler bet-size error: {_me}")

        # Final signal
        min_conf = cfg.get("trading.min_confidence_to_trade", 60.0)
        if weighted_dir > 0.55 and confidence >= min_conf:
            signal = 1
        elif weighted_dir < 0.45 and confidence >= min_conf:
            signal = -1
        else:
            signal = 0

        # SHAP values from tree model
        shap_vals = None
        if feature_vec is not None and self.tree_ens.is_trained:
            try:
                shap_vals = self.tree_ens.get_shap_values(feature_vec.reshape(1, -1))
            except Exception:
                pass

        feature_imp = self.tree_ens.get_feature_importance(top_k=10) if self.tree_ens.is_trained else {}

        # Feature importance drift detection: record top-10 SHAP rankings after
        # every 50th prediction. Compare to previous snapshot — if a top-5 feature
        # drops out of top-15, flag drift and feed to ConceptDrift monitor.
        try:
            if feature_imp and not hasattr(self, "_feat_imp_counter"):
                self._feat_imp_counter = 0
            if feature_imp:
                self._feat_imp_counter = getattr(self, "_feat_imp_counter", 0) + 1
                if self._feat_imp_counter % 50 == 0:
                    from ml.feature_drift import record_feature_importance
                    record_feature_importance(feature_imp)
        except Exception:
            pass

        result = {
            "signal":             signal,
            "direction":          float(weighted_dir),
            "confidence":         confidence,
            "magnitude":          float(weighted_mag),
            "mfe_ratio":          avg_mfe,
            "agreement":          float(agreement),
            "reliability_score":  round(_reliability_mult, 3),  # F3: ensemble divergence
            "model_votes":        {k: {"direction": v["direction"],
                                       "magnitude": v.get("magnitude", 0)}
                                   for k, v in votes.items()},
            "model_count":        len(votes),
            "shap_values":        shap_vals,
            "feature_importance": feature_imp,
        }
        # Cache last votes so dashboard can display them without extra calls
        self._last_votes = result["model_votes"]
        # Telemetry: record live prediction for IntelligenceOverseer "Active" check
        try:
            from meta_ai.telemetry import get_telemetry
            get_telemetry().record_prediction("EnsemblePrediction")
        except Exception:
            pass
        return result

    def predict_with_uncertainty(self, feature_vec: np.ndarray,
                                  sequence: Optional[np.ndarray] = None,
                                  n_samples: int = 8) -> Dict:
        """
        Estimate prediction uncertainty via input perturbation (jitter test).

        Runs n_samples forward passes with small Gaussian noise added to inputs.
        High standard deviation across predictions → high uncertainty → lower
        effective confidence when used in trading decisions.

        Returns the standard predict() dict augmented with:
            uncertainty   (float, 0-1 — higher = less confident)
            direction_std (raw std-dev of direction probabilities across samples)
        """
        base = self.predict(feature_vec, sequence)

        if not self.is_trained or n_samples < 2:
            base["uncertainty"]   = 0.0
            base["direction_std"] = 0.0
            return base

        try:
            directions = [base["direction"]]
            sigma = 0.025  # 2.5% relative perturbation to inputs

            rng = np.random.default_rng()
            for _ in range(n_samples - 1):
                noisy_fv  = (feature_vec + rng.normal(0, sigma, feature_vec.shape)
                             if feature_vec is not None else None)
                noisy_seq = (sequence + rng.normal(0, sigma, sequence.shape)
                             if sequence is not None else None)
                try:
                    p = self.predict(noisy_fv, noisy_seq)
                    directions.append(p["direction"])
                except Exception:
                    pass

            direction_std = float(np.std(directions)) if len(directions) > 1 else 0.0
            # Scale: std of 0.05 → uncertainty ≈ 0.25; std of 0.15 → uncertainty ≈ 0.75
            jitter_uncertainty = min(1.0, direction_std * 5.0)

            # ── Conformal Prediction uncertainty (ml/uncertainty.py) ──────────
            # Uses distribution-free nonconformity scores from the accuracy buffer
            # to produce calibrated prediction intervals. High interval width = high
            # uncertainty. Complements the jitter approach with a formal guarantee.
            conformal_uncertainty = 0.0
            try:
                from ml.uncertainty import ConformalPredictor
                _buf = self._accuracy_buffers.get("lstm_bilstm", [])
                if len(_buf) >= 20:
                    # Nonconformity score: error = 1 - accuracy for each past prediction
                    _scores = [1.0 - float(v) for v in _buf[-50:]]
                    _cp = ConformalPredictor(score_type="absolute")
                    _cp.calibrate(_scores)
                    # Current nonconformity = deviation from 0.5 (neutral direction)
                    _cur_score = abs(base["direction"] - 0.5) * 2
                    _lo, _hi = _cp.predict_interval(_cur_score, alpha=0.10)
                    _interval_width = float(max(0, _hi - _lo))
                    # Wide intervals mean uncertain — normalise: width>1.0→uncertainty=1.0
                    conformal_uncertainty = min(1.0, _interval_width)
            except Exception as _ce:
                log.debug(f"ConformalPredictor uncertainty error: {_ce}")

            # Blend: take the maximum of jitter and conformal uncertainty
            uncertainty = max(jitter_uncertainty, conformal_uncertainty * 0.5)
            base["uncertainty"]         = uncertainty
            base["direction_std"]       = direction_std
            base["conformal_uncertainty"] = conformal_uncertainty
        except Exception as e:
            log.debug(f"predict_with_uncertainty error: {e}")
            base["uncertainty"]   = 0.0
            base["direction_std"] = 0.0

        return base

    def calibrate_confidence(self) -> bool:
        """
        Fit an isotonic calibration curve so that confidence scores map to
        real win probabilities.

        Prefers clean (post-fix) trades when >= 30 available, to avoid
        fitting on the contaminated 90%-long-biased legacy data where the
        confidence → win_rate relationship was systematically wrong.
        Falls back to all trades when not enough clean data exists yet.
        """
        try:
            from ml.uncertainty import IsotonicCalibration
            from database.db_manager import get_closed_trades
            # Try clean-data-only first (post-fix session trades)
            _CLEAN_CUTOFF = "2026-05-09 06:10:00"
            all_trades = get_closed_trades(limit=500)
            clean_trades = [t for t in (all_trades or [])
                            if str(t.get("opened_at", "")) >= _CLEAN_CUTOFF]
            trades = clean_trades if len(clean_trades) >= 30 else all_trades
            if trades and len(clean_trades) >= 30:
                log.info(f"calibrate_confidence: using {len(clean_trades)} clean trades "
                         f"(post-fix, uncontaminated)")
            elif trades:
                log.info(f"calibrate_confidence: only {len(clean_trades)} clean trades, "
                         f"using all {len(all_trades)} (legacy+clean mixed)")
            if not trades or len(trades) < 30:
                log.warning("calibrate_confidence: not enough closed trades (need ≥30)")
                return False

            raw_confs, actuals = [], []
            for t in trades:
                # confidence_score stored 0-100 in Trade table
                conf = t.get("confidence_score")
                pnl  = t.get("pnl_usdt")
                if conf is None or pnl is None:
                    continue
                raw_confs.append(float(conf) / 100.0)   # normalise to [0,1]
                actuals.append(1 if float(pnl) > 0 else 0)

            if len(raw_confs) < 30:
                log.warning(f"calibrate_confidence: only {len(raw_confs)} labelled "
                            f"trades (need ≥30)")
                return False

            cal = IsotonicCalibration()
            cal.fit(np.array(raw_confs), np.array(actuals))
            self._calibrator = cal
            log.info(f"IsotonicCalibration fitted on {len(raw_confs)} closed trades")
            return True
        except Exception as e:
            log.warning(f"calibrate_confidence failed: {e}")
            return False

    def get_regime_prediction(self, feature_vec: np.ndarray,
                               sequence: Optional[np.ndarray],
                               regime: str) -> Dict:
        """
        Route the prediction request to the regime-specific model if one is
        registered for the given regime label; otherwise fall back to the
        general ensemble predict().

        regime: one of "bull", "bear", "ranging", "high_volatility"
        The regime-specific models are registered by MasterTrainer via
        ensemble._regime_models[regime] = fitted_model.
        """
        regime_model = self._regime_models.get(regime)
        if regime_model is not None and feature_vec is not None:
            try:
                result = regime_model.predict_single(feature_vec)
                result["regime_routed"] = True
                result["regime"]        = regime
                # Keep uncertainty fields if available
                result.setdefault("uncertainty",   0.0)
                result.setdefault("direction_std", 0.0)
                log.debug(f"Regime prediction routed to '{regime}' model: "
                          f"direction={result.get('direction', 0.5):.3f}")
                return result
            except Exception as e:
                log.debug(f"Regime model '{regime}' predict failed, "
                          f"falling back to general ensemble: {e}")

        result = self.predict(feature_vec, sequence)
        result["regime_routed"] = False
        result["regime"]        = regime
        return result

    def _neutral_signal(self) -> Dict:
        return {
            "signal": 0, "direction": 0.5, "confidence": 0.0,
            "magnitude": 0.0, "mfe_ratio": 0.0, "agreement": 0.0,
            "model_votes": {}, "model_count": 0,
            "shap_values": None, "feature_importance": {},
        }

    # ── Regime-Conditioned Direction Specialists ──────────────────────────────

    _REGIMES          = ("bull", "bear", "high_volatility", "ranging")
    _SPECIALIST_MIN_N = 30   # minimum trades per regime to activate specialist

    def _load_regime_specialists(self) -> None:
        """Load any pre-trained regime specialists from disk."""
        import joblib
        for regime in self._REGIMES:
            path = Path(f"storage/models/regime_specialist_{regime}.pkl")
            if path.exists():
                try:
                    data = joblib.load(path)
                    self._regime_specialists[regime]             = data["model"]
                    self._regime_specialist_trade_counts[regime] = data.get("n_trades", 0)
                    log.info(f"RegimeSpecialist '{regime}' loaded "
                             f"({data.get('n_trades', 0)} trades)")
                except Exception as e:
                    log.debug(f"RegimeSpecialist load error ({regime}): {e}")

    def train_regime_specialists(self, feature_vecs: "np.ndarray",
                                  directions: "np.ndarray",
                                  regimes:    "np.ndarray") -> None:
        """
        Train one XGBoost direction classifier per regime.
        Called by MasterTrainer after full training.

        feature_vecs : (N, F) float array
        directions   : (N,)  int array  {1=LONG, -1=SHORT}
        regimes      : (N,)  str array  regime label per trade
        """
        import joblib
        try:
            from xgboost import XGBClassifier
        except ImportError:
            log.warning("XGBoost not available — regime specialists skipped")
            return

        for regime in self._REGIMES:
            mask = np.array([r == regime for r in regimes])
            n    = int(mask.sum())
            if n < self._SPECIALIST_MIN_N:
                log.debug(f"RegimeSpecialist '{regime}': only {n} trades, need "
                          f"{self._SPECIALIST_MIN_N} — skipping")
                continue

            X = feature_vecs[mask]
            y = (directions[mask] == 1).astype(int)   # 1=LONG, 0=SHORT

            try:
                clf = XGBClassifier(
                    n_estimators=100,
                    max_depth=4,
                    learning_rate=0.1,
                    use_label_encoder=False,
                    eval_metric="logloss",
                    verbosity=0,
                )
                clf.fit(X, y)

                path = Path(f"storage/models/regime_specialist_{regime}.pkl")
                path.parent.mkdir(parents=True, exist_ok=True)
                joblib.dump({"model": clf, "n_trades": n}, path)

                self._regime_specialists[regime]             = clf
                self._regime_specialist_trade_counts[regime] = n
                log.info(f"RegimeSpecialist '{regime}' trained on {n} trades → saved")
            except Exception as e:
                log.warning(f"RegimeSpecialist training error ({regime}): {e}")

    # ── GNN cache refresh ─────────────────────────────────────────────────────

    def update_gnn_predictions(self, symbols: List[str],
                                prices_df: "pd.DataFrame") -> None:
        """
        Build the correlation graph from current price data and refresh the
        per-symbol GNN prediction cache. Called periodically by paper_trader
        (every ~5 minutes via the strategy loop, not on every bar).

        symbols:   list of active symbols (columns of prices_df)
        prices_df: pd.DataFrame with close prices, one column per symbol,
                   time-sorted rows (most recent last).
        """
        if self._gnn is None or not self._gnn.is_trained:
            return
        import time as _t
        if _t.time() - self._gnn_cache_ts < 300:   # refresh at most every 5 min
            return
        try:
            graph = self._gnn.build_graph(prices_df, threshold=0.6)
            pred  = self._gnn.predict(graph)
            dirs  = pred.get("direction", [])
            sigs  = pred.get("signal", [])
            confs = pred.get("confidence", [])
            sym_list = pred.get("symbols", symbols)
            cache: Dict[str, Dict] = {}
            for i, sym in enumerate(sym_list):
                if i < len(dirs):
                    cache[sym] = {
                        "direction":  float(dirs[i]),
                        "signal":     int(sigs[i]) if i < len(sigs) else 0,
                        "confidence": float(confs[i]) if i < len(confs) else 50.0,
                    }
            self._gnn_pred_cache = cache
            self._gnn_cache_ts   = _t.time()
            log.debug(f"[GNN] cache updated for {len(cache)} symbols")
        except Exception as e:
            log.debug(f"[GNN] update_gnn_predictions error: {e}")

    # ── Adversarial Signal Testing ────────────────────────────────────────────

    def predict_adversarial_check(
        self,
        feature_vec: Optional[np.ndarray],
        sequence:    Optional[np.ndarray] = None,
    ) -> float:
        """
        Test signal robustness via 3 Gaussian perturbations at σ = 1% of feature std.

        Returns a confidence multiplier:
          0.75 — fragile: direction flipped in any of the 3 samples
          1.05 — robust:  direction stayed consistent across all 3 samples
          1.00 — inconclusive or not enough data

        Called from paper_trader after the main ML prediction to scale confidence.
        Only runs when ensemble is trained (otherwise returns 1.0).
        """
        if not self.is_trained or feature_vec is None:
            return 1.0

        try:
            base_dir = float(self.predict(feature_vec, sequence).get("direction", 0.5))
            base_bin = 1 if base_dir > 0.5 else 0

            sigma = float(np.std(feature_vec)) * 0.01   # 1% of feature std
            if sigma < 1e-9:
                return 1.0

            rng    = np.random.default_rng()
            flipped = False
            n_consistent = 0

            for _ in range(3):
                noisy_fv  = feature_vec + rng.normal(0, sigma, feature_vec.shape)
                noisy_seq = (sequence + rng.normal(0, sigma, sequence.shape)
                             if sequence is not None else None)
                try:
                    noisy_dir = float(self.predict(noisy_fv, noisy_seq).get("direction", 0.5))
                    noisy_bin = 1 if noisy_dir > 0.5 else 0
                    if noisy_bin == base_bin:
                        n_consistent += 1
                    else:
                        flipped = True
                except Exception:
                    pass

            if flipped:
                log.debug("[AdversarialCheck] signal FRAGILE — direction flipped "
                          "under perturbation → conf ×0.75")
                return 0.75
            if n_consistent == 3:
                return 1.05   # all 3 samples consistent → small boost
            return 1.00
        except Exception:
            return 1.0

    # ── Dynamic weight adjustment ──────────────────────────────────────────────

    def record_outcome(self, model_name: str, predicted_direction: float,
                        actual_direction: int) -> None:
        """Call after each closed trade to update model accuracy tracking."""
        pred_bin = 1 if predicted_direction > 0.5 else 0
        correct = float(pred_bin == actual_direction)

        buf = self._accuracy_buffers[model_name]
        buf.append(correct)
        if len(buf) > 50:
            buf.pop(0)

        if len(buf) >= 10:
            recent_acc = float(np.mean(buf))
            base = self._base_weights.get(model_name, 1.0)
            # Scale weight by accuracy relative to random (50%)
            perf_factor = (recent_acc - 0.5) * 2  # -1 to 1
            self._dynamic_weights[model_name] = max(0.1, base * (1 + perf_factor * 0.5))

        self._save_weights()

    def _save_weights(self) -> None:
        try:
            _WEIGHTS_PATH.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump({
                "dynamic_weights": self._dynamic_weights,
                "accuracy_buffers": self._accuracy_buffers,
            }, _WEIGHTS_PATH)
        except Exception:
            pass

    def _load_weights(self) -> None:
        if _WEIGHTS_PATH.exists():
            try:
                data = joblib.load(_WEIGHTS_PATH)
                self._dynamic_weights  = data.get("dynamic_weights", self._base_weights)
                self._accuracy_buffers = data.get("accuracy_buffers", self._accuracy_buffers)
                log.info("Ensemble dynamic weights loaded")
            except Exception:
                pass

    # ── Load all persisted models ──────────────────────────────────────────────

    def load_all(self) -> None:
        loaded = 0
        for model in [self.lstm_bi, self.gru, self.cnn_bilstm]:
            if model.load():
                loaded += 1
        if self.tree_ens.load():
            loaded += 1

        # ── Neural ODE (background-trained continuous dynamics model) ─────────
        try:
            from ml.models.neural_ode import get_neural_ode_trainer
            ode = get_neural_ode_trainer(obs_dim=50)
            if ode.is_trained:
                self._neural_ode = ode
                configured = cfg.get("ml.ensemble_weights.neural_ode", 1.0)
                self._base_weights["neural_ode"]    = configured
                self._dynamic_weights["neural_ode"] = configured
                self._accuracy_buffers["neural_ode"] = []
                loaded += 1
                log.info(f"NeuralODE loaded (weight={configured})")
        except Exception as e:
            log.debug(f"NeuralODE load error: {e}")

        self.is_trained = loaded > 0
        log.info(f"Ensemble: {loaded} models loaded "
                 f"(base=4, advanced={loaded - min(loaded, 4)})")

    def get_status(self) -> Dict:
        def _m(trainer_obj, buf_key: str) -> Dict:
            trained  = getattr(trainer_obj, "is_trained", False)
            buf      = self._accuracy_buffers.get(buf_key, [])
            accuracy = float(np.mean(buf)) if buf else (0.5 if trained else 0.0)
            return {"trained": trained, "accuracy": accuracy}

        # Gather RL accuracy from accuracy_buffers if populated
        rl_buf  = self._accuracy_buffers.get("ppo_rl", [])
        rl_acc  = float(np.mean(rl_buf)) if rl_buf else 0.0

        # last_retrain from model version info
        last_retrain = None
        try:
            vp = Path("storage/models/model_version.json")
            if vp.exists():
                import json
                v = json.loads(vp.read_text())
                last_retrain = v.get("last_trained")
        except Exception:
            pass

        return {
            "models": {
                "lstm_bilstm":   _m(self.lstm_bi,    "lstm_bilstm"),
                "cnn_bilstm":    _m(self.cnn_bilstm, "cnn_bilstm"),
                "tree_ensemble": _m(self.tree_ens,   "tree_ens"),
                "rl_ensemble":   {"trained": False, "accuracy": rl_acc},
            },
            "last_retrain":     last_retrain,
            "is_trained":       self.is_trained,
            "dynamic_weights":  self._dynamic_weights,
            "accuracy_tracking": {
                k: float(np.mean(v)) if v else None
                for k, v in self._accuracy_buffers.items()
            },
        }
