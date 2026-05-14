"""
TPOptimizer — Strategy-specific Take-Profit prediction model.

Trained on closed trade history. Predicts the optimal TP distance (as % from entry)
for any combination of (strategy, symbol, hour_utc, regime, atr_pct, confidence, direction).

Target variable: max_favorable_excursion (MFE) from the actual trade.
The MFE IS the theoretically perfect TP — it's how far price went in your favour
before reversing. By predicting MFE we set TP at the right distance.

The model self-improves with every trade: more data → more precise TP → fewer
time_exits → higher win rate → more data. A positive feedback loop.
"""
import warnings
warnings.filterwarnings("ignore")

import json
import numpy as np
from pathlib import Path
from typing import Dict, Optional
import joblib

from core.logger import get_logger

log = get_logger("tp_optimizer")

_MODEL_DIR  = Path("storage/models/tp_optimizer")
_MODEL_DIR.mkdir(parents=True, exist_ok=True)
_MODEL_PATH = _MODEL_DIR / "tp_opt_gbm.pkl"
_STATS_PATH = _MODEL_DIR / "tp_stats.json"

REGIME_MAP = {"unknown": 0, "bull": 1, "bear": 2, "ranging": 3, "high_volatility": 4}
N_FEATURES = 8


def _encode(strategy: str, symbol: str, hour_utc: int, regime: str,
            atr_pct: float, confidence: float, direction: int) -> np.ndarray:
    return np.array([
        (hash(strategy) % 1000) / 1000.0,   # strategy identity
        (hash(symbol)   % 1000) / 1000.0,   # symbol identity
        float(hour_utc) / 23.0,             # time of day (normalised)
        REGIME_MAP.get(regime, 0) / 4.0,    # regime
        min(float(atr_pct), 10.0) / 10.0,  # volatility
        float(confidence) / 100.0,          # signal confidence
        float(direction),                   # 1 long / -1 short
        1.0 if direction == 1 else 0.0,     # long bias dummy
    ], dtype=np.float32)


class TPOptimizer:
    """
    Gradient Boosting regressor that predicts optimal TP distance (%) from entry.

    Training:
      - Pulls closed trades from DB
      - Features: strategy, symbol, hour, regime, ATR%, confidence, direction
      - Target: max_favorable_excursion (MFE%) — what price actually did
      - Trained on both wins AND losses (losses show what small MFE looks like)

    Prediction:
      - Returns optimal TP as % from entry price
      - Minimum: 0.3% (always allow some profit)
      - Maximum: 8.0% (don't chase moon shots)
      - Applied to standard trades only; exploration trades use far TP
    """

    def __init__(self):
        self._model      = None
        self.is_trained  = False
        self._n_samples  = 0
        self._load()

    def _load(self) -> bool:
        if _MODEL_PATH.exists():
            try:
                data = joblib.load(_MODEL_PATH)
                self._model     = data["model"]
                self._n_samples = data.get("n_samples", 0)
                self.is_trained = True
                log.info(f"TPOptimizer loaded ({self._n_samples} training trades)")
                return True
            except Exception as e:
                log.debug(f"TPOptimizer load error: {e}")
        return False

    def save(self) -> None:
        try:
            joblib.dump({"model": self._model, "n_samples": self._n_samples}, _MODEL_PATH)
        except Exception:
            pass

    def train_from_db(self, min_trades: int = 30) -> bool:
        """
        Train on closed trade history. Target = max_favorable_excursion (MFE).
        Returns True if training succeeded.
        """
        try:
            from sklearn.ensemble import GradientBoostingRegressor
            from sklearn.model_selection import cross_val_score
            from database.db_manager import get_closed_trades
            from datetime import datetime

            trades = get_closed_trades(mode="paper", limit=5000)
            trades = [t for t in trades
                      if (t.get("mfe_ratio") or 0) > 0
                      and t.get("strategy")
                      and t.get("confidence_score")]

            if len(trades) < min_trades:
                log.info(f"TPOptimizer: need {min_trades} trades with MFE>0, "
                         f"have {len(trades)}")
                return False

            X, y = [], []
            for t in trades:
                mfe = float(t.get("mfe_ratio") or 0)
                if mfe <= 0:
                    continue

                # Extract hour from opened_at
                hour_utc = 12  # default
                try:
                    opened = t.get("opened_at", "")
                    if opened:
                        dt = datetime.fromisoformat(str(opened).replace("Z", "+00:00"))
                        hour_utc = dt.hour
                except Exception:
                    pass

                fv = _encode(
                    strategy   = str(t.get("strategy", "")),
                    symbol     = str(t.get("symbol", "")),
                    hour_utc   = hour_utc,
                    regime     = str(t.get("regime", "unknown")),
                    atr_pct    = float(t.get("atr_pct", 0.5) or 0.5),
                    confidence = float(t.get("confidence_score") or 60),
                    direction  = int(t.get("direction") or 1),
                )
                X.append(fv)
                y.append(float(mfe))   # MFE in % (already as float from DB)

            if len(X) < min_trades:
                return False

            X = np.array(X, dtype=np.float32)
            y = np.array(y, dtype=np.float32)

            # Clip extreme MFE values (outliers that would skew predictions)
            y = np.clip(y, 0.1, 15.0)

            model = GradientBoostingRegressor(
                n_estimators  = 300,
                max_depth     = 4,
                learning_rate = 0.05,
                subsample     = 0.8,
                min_samples_leaf = 3,
                random_state  = 42,
            )
            model.fit(X, y)

            # Cross-validate
            if len(X) >= 40:
                scores = cross_val_score(model, X, y, cv=min(5, len(X)//8),
                                         scoring="r2")
                log.info(f"TPOptimizer CV R²: {scores.mean():.3f} ±{scores.std():.3f}"
                         f" ({len(trades)} trades)")

            self._model     = model
            self.is_trained = True
            self._n_samples = len(trades)
            self.save()

            # Save stats for dashboard
            by_strategy: dict = {}
            for t, mfe_val in zip(trades, y):
                s = str(t.get("strategy", ""))
                by_strategy.setdefault(s, []).append(float(mfe_val))
            strategy_tp = {s: round(float(np.percentile(v, 60)), 2)
                           for s, v in by_strategy.items() if len(v) >= 3}
            try:
                _STATS_PATH.write_text(json.dumps({
                    "n_trades":   len(trades),
                    "strategy_tp": strategy_tp,
                }))
            except Exception:
                pass

            return True
        except Exception as e:
            log.error(f"TPOptimizer training error: {e}")
            return False

    def predict_tp_pct(
        self,
        strategy: str,
        symbol: str,
        hour_utc: int,
        regime: str,
        atr_pct: float,
        confidence: float,
        direction: int,
    ) -> float:
        """
        Predict optimal TP distance as % from entry price.
        Returns float in [0.3, 8.0].
        Falls back to 1.0% if model not trained.
        """
        if not self.is_trained or self._model is None:
            return 1.0   # default: 1% TP when no model

        try:
            fv = _encode(strategy, symbol, hour_utc, regime,
                         atr_pct, confidence, direction).reshape(1, -1)
            pred = float(self._model.predict(fv)[0])
            # Keep TP realistic: 0.3% min (covers fees), 8% max (prevents chasing)
            return float(np.clip(pred, 0.30, 8.0))
        except Exception as e:
            log.debug(f"TPOptimizer predict error: {e}")
            return 1.0

    def get_stats(self) -> Dict:
        try:
            if _STATS_PATH.exists():
                return json.loads(_STATS_PATH.read_text())
        except Exception:
            pass
        return {"n_trades": 0, "strategy_tp": {}}


# ── Module singleton ────────────────────────────────────────────────────────

_optimizer: Optional[TPOptimizer] = None


def get_tp_optimizer() -> TPOptimizer:
    global _optimizer
    if _optimizer is None:
        _optimizer = TPOptimizer()
    return _optimizer
