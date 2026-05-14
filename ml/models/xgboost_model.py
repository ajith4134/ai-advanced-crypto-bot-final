"""
XGBoost + LightGBM + CatBoost ensemble model.
These tree-based models complement deep learning by:
  - Handling tabular features extremely well
  - Providing fast inference
  - Generating reliable SHAP explanations
  - Not requiring sequence data (work on single feature vectors)
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Optional, List, Tuple
import joblib
import shap

from xgboost import XGBClassifier, XGBRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

# ── sklearn >= 1.6 compatibility ────────────────────────────────────────────
# sklearn 1.6 renamed 'force_all_finite' → 'ensure_all_finite'.
# XGBoost/LightGBM import sklearn internally and bind the old function
# name at import time, so patching the module dict isn't enough.
# We patch both the module AND inject the kwarg wrapper globally.
try:
    import sklearn.utils.validation as _skv
    import inspect as _ins

    def _make_compat(fn):
        def _compat(*a, force_all_finite=None, **kw):
            if force_all_finite is not None:
                kw.setdefault("ensure_all_finite", force_all_finite)
            return fn(*a, **kw)
        _compat.__name__    = fn.__name__
        _compat.__doc__     = getattr(fn, "__doc__", "")
        _compat.__wrapped__ = fn
        return _compat

    for _fn_name in ("check_X_y", "check_array", "validate_data"):
        _orig = getattr(_skv, _fn_name, None)
        if _orig is None:
            continue
        _params = set(_ins.signature(_orig).parameters)
        if "ensure_all_finite" in _params and "force_all_finite" not in _params:
            _patched = _make_compat(_orig)
            setattr(_skv, _fn_name, _patched)
            # Also patch in the public sklearn.utils namespace
            import sklearn.utils as _sku
            if hasattr(_sku, _fn_name):
                setattr(_sku, _fn_name, _patched)

    # Patch the version seen by already-imported XGBoost/LightGBM
    import sys as _sys
    for _mod_name, _mod in list(_sys.modules.items()):
        if _mod is None:
            continue
        for _fn_name in ("check_X_y", "check_array"):
            if hasattr(_mod, _fn_name):
                _f = getattr(_mod, _fn_name)
                if callable(_f) and not getattr(_f, "__wrapped__", None):
                    _params = set()
                    try:
                        _params = set(_ins.signature(_f).parameters)
                    except Exception:
                        pass
                    if ("ensure_all_finite" in _params
                            and "force_all_finite" not in _params):
                        setattr(_mod, _fn_name, _make_compat(_f))
except Exception:
    pass

# ── LightGBM sklearn 1.6+ compat ────────────────────────────────────────────
# LightGBM captures check_X_y / check_array at import time as module-level names
# (_LGBMCheckXY, _LGBMCheckArray). Patching the sklearn module dict is not enough
# — we must replace the captured references in lightgbm.sklearn directly.
try:
    import lightgbm.sklearn as _lgbm_sk
    import sklearn.utils.validation as _skv2
    import inspect as _ins2

    def _make_lgbm_compat(fn):
        def _compat(*a, force_all_finite=None, **kw):
            if force_all_finite is not None:
                kw.setdefault("ensure_all_finite", force_all_finite)
            return fn(*a, **kw)
        _compat.__wrapped__ = fn
        return _compat

    for _lgbm_attr in ("_LGBMCheckXY", "_LGBMCheckArray"):
        _f = getattr(_lgbm_sk, _lgbm_attr, None)
        if _f is not None and not getattr(_f, "__wrapped__", None):
            try:
                _p = set(_ins2.signature(_f).parameters)
                if "ensure_all_finite" in _p and "force_all_finite" not in _p:
                    setattr(_lgbm_sk, _lgbm_attr, _make_lgbm_compat(_f))
            except Exception:
                pass
except Exception:
    pass

from core.logger import get_logger

log = get_logger("xgboost_model")

_MODEL_DIR = Path("storage/models")
_MODEL_DIR.mkdir(parents=True, exist_ok=True)


class TreeEnsembleModel:
    """
    Three-way ensemble: XGBoost + LightGBM + CatBoost.
    Each trained independently. Final prediction is weighted average.

    Tasks:
      - direction_cls: binary classification (long/short)
      - magnitude_reg: regression (expected return %)
      - mfe_reg: regression (expected max favorable excursion)
    """

    XGB_PARAMS = {
        "n_estimators":  800,
        "max_depth":     6,
        "learning_rate": 0.02,
        "subsample":     0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 3,
        "gamma":         0.1,
        "reg_alpha":     0.05,
        "reg_lambda":    1.0,
        "objective":     "binary:logistic",
        "eval_metric":   "logloss",
        "use_label_encoder": False,
        "tree_method":   "hist",
        "random_state":  42,
        "n_jobs":        -1,
    }

    LGBM_PARAMS = {
        "n_estimators":     800,
        "max_depth":        6,
        "learning_rate":    0.02,
        "num_leaves":       63,
        "min_child_samples": 20,
        "subsample":        0.8,
        "colsample_bytree": 0.8,
        "reg_alpha":        0.05,
        "reg_lambda":       1.0,
        "objective":        "binary",
        "metric":           "binary_logloss",
        "random_state":     42,
        "n_jobs":           -1,
        "verbose":          -1,
    }

    CATBOOST_PARAMS = {
        "iterations":       600,
        "depth":            6,
        "learning_rate":    0.03,
        "l2_leaf_reg":      3.0,
        "loss_function":    "Logloss",
        "eval_metric":      "AUC",
        "random_seed":      42,
        "verbose":          0,
        "bootstrap_type":   "Bernoulli",
        "subsample":        0.8,
    }

    def __init__(self, model_name: str = "tree_ensemble",
                 weights: Tuple[float, float, float] = (0.4, 0.35, 0.25)):
        self.model_name = model_name
        self.weights    = weights
        self.save_dir   = _MODEL_DIR / model_name
        self.save_dir.mkdir(parents=True, exist_ok=True)

        # Direction classifiers
        self.xgb_cls  = XGBClassifier(**self.XGB_PARAMS)
        self.lgbm_cls = LGBMClassifier(**self.LGBM_PARAMS)
        self.cat_cls  = CatBoostClassifier(**self.CATBOOST_PARAMS)

        # Magnitude regressors
        reg_xgb_p  = {**{k: v for k, v in self.XGB_PARAMS.items()
                          if k not in ("objective", "eval_metric", "use_label_encoder")},
                       "objective": "reg:squarederror", "eval_metric": "rmse"}
        reg_lgbm_p = {**{k: v for k, v in self.LGBM_PARAMS.items()
                          if k not in ("objective", "metric")},
                       "objective": "regression", "metric": "rmse"}
        reg_cat_p  = {**{k: v for k, v in self.CATBOOST_PARAMS.items()
                          if k not in ("loss_function", "eval_metric")},
                       "loss_function": "RMSE", "eval_metric": "RMSE"}

        self.xgb_reg  = XGBRegressor(**reg_xgb_p)
        self.lgbm_reg = LGBMRegressor(**reg_lgbm_p)
        self.cat_reg  = CatBoostRegressor(**reg_cat_p)

        self.is_trained   = False
        self.feature_names: List[str] = []
        self._shap_explainer = None

    def fit(self, X: np.ndarray, y_dir: np.ndarray, y_mag: np.ndarray,
            feature_names: Optional[List[str]] = None,
            eval_set_pct: float = 0.15,
            sample_weight: Optional[np.ndarray] = None) -> Dict:
        n = len(X)
        n_val = max(1, int(n * eval_set_pct))
        idx = np.random.permutation(n)
        tr, vl = idx[n_val:], idx[:n_val]

        Xtr, Xvl = X[tr], X[vl]
        ytr_d, yvl_d = y_dir[tr], y_dir[vl]
        ytr_m, yvl_m = y_mag[tr], y_mag[vl]
        # Propagate sample weights — guard against size mismatch to prevent IndexError crashes
        sw_tr, sw_vl = None, None
        if sample_weight is not None and len(sample_weight) >= n:
            sw_tr = sample_weight[tr]
            sw_vl = sample_weight[vl]

        if feature_names:
            self.feature_names = feature_names

        log.info(f"[{self.model_name}] Fitting on {len(Xtr)} samples...")

        def _fit_safe(model, X, y, X_val=None, y_val=None, **fit_kwargs):
            """Fit with sklearn/XGBoost/LightGBM compat fallbacks.
            Cascades: eval_set → no eval_set → plain fit → no kwargs."""
            # Attempt 1: eval_set + early stopping (XGBoost native, may fail for LightGBM)
            try:
                if X_val is not None:
                    model.fit(X, y, eval_set=[(X_val, y_val)],
                              early_stopping_rounds=50, verbose=False, **fit_kwargs)
                else:
                    model.fit(X, y, verbose=False, **fit_kwargs)
                return
            except Exception as _e1:
                _e1s = str(_e1)
                if not any(k in _e1s for k in ("force_all_finite", "ensure_all_finite",
                                                "early_stopping_rounds", "unexpected keyword")):
                    raise

            # Attempt 2: eval_set without early_stopping_rounds (LightGBM callback API)
            try:
                if X_val is not None:
                    model.fit(X, y, eval_set=[(X_val, y_val)], verbose=False, **fit_kwargs)
                else:
                    model.fit(X, y, verbose=False, **fit_kwargs)
                return
            except Exception as _e2:
                _e2s = str(_e2)
                if not any(k in _e2s for k in ("force_all_finite", "ensure_all_finite",
                                                "unexpected keyword")):
                    raise

            # Attempt 3: plain fit, no eval_set, no extra kwargs
            try:
                model.fit(X, y, verbose=False)
                return
            except Exception as _e3:
                _e3s = str(_e3)
                if not any(k in _e3s for k in ("force_all_finite", "ensure_all_finite",
                                                "unexpected keyword")):
                    raise

            # Attempt 4: absolute minimum — just X, y
            model.fit(X, y)

            # Attempt 3 (XGBoost only): bypass sklearn layer via DMatrix
            try:
                import xgboost as _xgb
                if hasattr(model, "get_xgb_params"):
                    dtrain = _xgb.DMatrix(X, label=y)
                    params = model.get_xgb_params()
                    params["eval_metric"] = "logloss" if "Classifier" in type(model).__name__ else "rmse"
                    n_est = getattr(model, "n_estimators", 100)
                    booster = _xgb.train(params, dtrain, num_boost_round=n_est, verbose_eval=False)
                    model._Booster = booster
                    model._le = None
                    model.n_features_in_ = X.shape[1]
                    return
            except Exception:
                pass

        def _fit_xgb(model, X, y, X_val, y_val):
            _fit_safe(model, X, y, X_val, y_val)

        def _fit_lgbm(model, X, y, X_val, y_val):
            _fit_safe(model, X, y, X_val, y_val)

        # XGBoost — pass sample weights for time-decay (clean data 10×, legacy 0.1-1×)
        try:
            _fit_safe(self.xgb_cls, Xtr, ytr_d, Xvl, yvl_d, sample_weight=sw_tr)
        except Exception:
            _fit_xgb(self.xgb_cls, Xtr, ytr_d, Xvl, yvl_d)
        try:
            _fit_safe(self.xgb_reg, Xtr, ytr_m, Xvl, yvl_m, sample_weight=sw_tr)
        except Exception:
            _fit_xgb(self.xgb_reg, Xtr, ytr_m, Xvl, yvl_m)

        # LightGBM — sample weights
        try:
            _fit_safe(self.lgbm_cls, Xtr, ytr_d, Xvl, yvl_d, sample_weight=sw_tr)
        except Exception:
            _fit_lgbm(self.lgbm_cls, Xtr, ytr_d, Xvl, yvl_d)
        try:
            _fit_safe(self.lgbm_reg, Xtr, ytr_m, Xvl, yvl_m, sample_weight=sw_tr)
        except Exception:
            _fit_lgbm(self.lgbm_reg, Xtr, ytr_m, Xvl, yvl_m)

        # CatBoost — sample weights
        try:
            self.cat_cls.fit(Xtr, ytr_d, eval_set=(Xvl, yvl_d),
                             sample_weight=sw_tr, use_best_model=True)
            self.cat_reg.fit(Xtr, ytr_m, eval_set=(Xvl, yvl_m),
                             sample_weight=sw_tr, use_best_model=True)
        except Exception:
            self.cat_cls.fit(Xtr, ytr_d, eval_set=(Xvl, yvl_d), use_best_model=True)
            self.cat_reg.fit(Xtr, ytr_m, eval_set=(Xvl, yvl_m), use_best_model=True)

        # Evaluation
        pred_d = self.predict_direction_proba(Xvl)
        pred_b = (pred_d > 0.5).astype(int)
        acc  = float(accuracy_score(yvl_d, pred_b))
        auc  = float(roc_auc_score(yvl_d, pred_d))
        f1   = float(f1_score(yvl_d, pred_b))

        self.is_trained = True
        self.save()

        # Build SHAP explainer (for dashboard + trade reasoning)
        try:
            self._shap_explainer = shap.TreeExplainer(self.xgb_cls)
        except Exception:
            pass

        metrics = {"accuracy": acc, "auc": auc, "f1": f1, "n_train": len(Xtr)}
        log.info(f"[{self.model_name}] Trained. Acc={acc:.3f} AUC={auc:.3f} F1={f1:.3f}")
        return metrics

    def predict_direction_proba(self, X: np.ndarray) -> np.ndarray:
        """Weighted ensemble probability for direction (long)."""
        if not self.is_trained:
            return np.full(len(X), 0.5)
        p_xgb  = self.xgb_cls.predict_proba(X)[:, 1]
        p_lgbm = self.lgbm_cls.predict_proba(X)[:, 1]
        p_cat  = self.cat_cls.predict_proba(X)[:, 1]
        w = self.weights
        return w[0] * p_xgb + w[1] * p_lgbm + w[2] * p_cat

    def predict_magnitude(self, X: np.ndarray) -> np.ndarray:
        if not self.is_trained:
            return np.zeros(len(X))
        r_xgb  = self.xgb_reg.predict(X)
        r_lgbm = self.lgbm_reg.predict(X)
        r_cat  = self.cat_reg.predict(X)
        w = self.weights
        return w[0] * r_xgb + w[1] * r_lgbm + w[2] * r_cat

    def predict_single(self, x: np.ndarray) -> Dict:
        X = x.reshape(1, -1)
        return {
            "direction":  float(self.predict_direction_proba(X)[0]),
            "magnitude":  float(self.predict_magnitude(X)[0]),
        }

    def get_shap_values(self, X: np.ndarray) -> Optional[np.ndarray]:
        """Return SHAP explanation values for model predictions."""
        if self._shap_explainer is None:
            return None
        try:
            return self._shap_explainer.shap_values(X)
        except Exception:
            return None

    def get_feature_importance(self, top_k: int = 20) -> Dict[str, float]:
        if not self.is_trained:
            return {}
        try:
            imp = self.xgb_cls.feature_importances_
            names = self.feature_names if self.feature_names else [f"f{i}" for i in range(len(imp))]
            sorted_idx = np.argsort(imp)[::-1][:top_k]
            return {names[i]: float(imp[i]) for i in sorted_idx}
        except Exception:
            return {}

    def cross_validate(self, X: np.ndarray, y: np.ndarray, n_folds: int = 5) -> Dict:
        """5-fold CV to get unbiased performance estimate."""
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
        accs, aucs = [], []
        for fold, (tr_i, vl_i) in enumerate(skf.split(X, y)):
            xgb_tmp = XGBClassifier(**self.XGB_PARAMS)
            xgb_tmp.fit(X[tr_i], y[tr_i], verbose=False)
            proba = xgb_tmp.predict_proba(X[vl_i])[:, 1]
            pred  = (proba > 0.5).astype(int)
            accs.append(accuracy_score(y[vl_i], pred))
            aucs.append(roc_auc_score(y[vl_i], proba))
        return {
            "cv_accuracy_mean": float(np.mean(accs)),
            "cv_accuracy_std":  float(np.std(accs)),
            "cv_auc_mean":      float(np.mean(aucs)),
            "cv_auc_std":       float(np.std(aucs)),
        }

    def save(self) -> None:
        for name, obj in [
            ("xgb_cls", self.xgb_cls), ("lgbm_cls", self.lgbm_cls),
            ("cat_cls", self.cat_cls),  ("xgb_reg", self.xgb_reg),
            ("lgbm_reg", self.lgbm_reg),("cat_reg", self.cat_reg),
        ]:
            joblib.dump(obj, self.save_dir / f"{name}.pkl")
        joblib.dump(self.feature_names, self.save_dir / "feature_names.pkl")
        log.info(f"[{self.model_name}] Saved to {self.save_dir}")

    def load(self) -> bool:
        try:
            self.xgb_cls  = joblib.load(self.save_dir / "xgb_cls.pkl")
            self.lgbm_cls = joblib.load(self.save_dir / "lgbm_cls.pkl")
            self.cat_cls  = joblib.load(self.save_dir / "cat_cls.pkl")
            self.xgb_reg  = joblib.load(self.save_dir / "xgb_reg.pkl")
            self.lgbm_reg = joblib.load(self.save_dir / "lgbm_reg.pkl")
            self.cat_reg  = joblib.load(self.save_dir / "cat_reg.pkl")
            fn_path = self.save_dir / "feature_names.pkl"
            if fn_path.exists():
                self.feature_names = joblib.load(fn_path)
            self.is_trained = True
            try:
                self._shap_explainer = shap.TreeExplainer(self.xgb_cls)
            except Exception:
                pass
            log.info(f"[{self.model_name}] Loaded from {self.save_dir}")
            return True
        except Exception as e:
            log.warning(f"[{self.model_name}] Load failed: {e}")
            return False
