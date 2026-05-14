"""
Intraday Fourier Seasonality Model
=====================================
Harvey & Shephard (1993) structural time-series decomposition.
Validated on Bitcoin hourly data: strong intraday + day-of-week effects.

WHAT IT DOES
─────────────
Learns the historical average return profile across 24 hours and 7 days of the
week FROM YOUR OWN CLOSED TRADE HISTORY. As the bot accumulates more trades, the
model becomes more accurate about when the best and worst times to trade are.

MATH
────
Seasonal Fourier decomposition:
    y_t = Σ_{k=1}^{K} [ a_k·sin(2πk·h/24) + b_k·cos(2πk·h/24) ]
          + Σ_{j=1}^{J} [ c_j·sin(2πj·d/7)  + d_j·cos(2πj·d/7)  ]
          + ε_t

Where h = hour UTC (0-23), d = day of week (0-6).
Coefficients {a, b, c, d} are learned via OLS on closed trade P&L.

PRACTICAL SIGNAL
─────────────────
- seasonal_bias: expected P&L return for the current hour/day combo.
  Positive = historically good time to trade, negative = bad time.
- seasonal_confidence: how strong the seasonality is (R² of the fit).
- volume_season: expected volume ratio for this hour (high = more liquid).

DATA FLOW
──────────
Source  : database.db_manager.get_closed_trades()  (your actual trades)
Output  : 3 features into ml/features.py feature vector
          + seasonal_bias feeds into strategies/selector.py SL/TP multiplier
Retrain : automatically every 50 new closed trades (or at startup if 20+ exist)
"""
import numpy as np
import pandas as pd
from typing import Dict, Optional, Tuple
from pathlib import Path
from datetime import datetime, timezone
import threading
import joblib

from core.logger import get_logger

log = get_logger("seasonality")

_MODEL_PATH = Path("storage/models/seasonality_model.pkl")
_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)


class IntradaySeasonalityModel:
    """
    Fourier seasonality model trained on your bot's closed trade history.

    Learns: at which hours and days of the week does the bot make more money?
    Outputs: seasonal_bias (expected return), seasonal_confidence (R²), volume_season.
    """

    def __init__(self, n_hour_harmonics: int = 4, n_day_harmonics: int = 2):
        """
        n_hour_harmonics : number of Fourier pairs for hour-of-day (K).
                           K=4 captures ~6h, 4h, 3h, 2h cycles in a 24h day.
        n_day_harmonics  : number of Fourier pairs for day-of-week (J).
                           J=2 captures weekly + bi-weekly patterns.
        """
        self._K           = n_hour_harmonics
        self._J           = n_day_harmonics
        self._coeff_hour: Optional[np.ndarray] = None   # [a_1,b_1, a_2,b_2, ...]
        self._coeff_day:  Optional[np.ndarray] = None   # [c_1,d_1, c_2,d_2, ...]
        self._intercept:  float = 0.0
        self._r_squared:  float = 0.0
        self._vol_profile: np.ndarray = np.ones(24)     # expected volume by hour
        self._is_trained: bool = False
        self._n_trades:   int  = 0
        self._lock        = threading.Lock()

    # ── Training ──────────────────────────────────────────────────────────────

    def train(self, trades: list) -> bool:
        """
        Train on a list of closed trade dicts from get_closed_trades().

        Required fields per trade: opened_at (ISO string), pnl_pct (float).
        Optional: volume (float) for volume profile.

        Returns True if training succeeded.
        """
        if len(trades) < 20:
            log.info(f"Seasonality: need ≥20 trades to fit, have {len(trades)}")
            return False

        hours, days, returns = [], [], []

        for t in trades:
            try:
                opened = t.get("opened_at") or t.get("opened_at_str")
                if opened is None:
                    continue
                if hasattr(opened, "hour"):
                    dt = opened
                else:
                    dt = datetime.fromisoformat(str(opened).replace("Z", "+00:00"))
                h = dt.hour
                d = dt.weekday()   # 0=Monday … 6=Sunday
                r = float(t.get("pnl_pct", 0.0))
                hours.append(h)
                days.append(d)
                returns.append(r)
            except Exception:
                continue

        if len(returns) < 20:
            return False

        hours   = np.array(hours,   dtype=float)
        days    = np.array(days,    dtype=float)
        returns = np.array(returns, dtype=float)

        # Build Fourier design matrix
        X = self._build_design(hours, days)

        # OLS: θ = (XᵀX)⁻¹ Xᵀy
        try:
            theta, _, _, _ = np.linalg.lstsq(X, returns, rcond=None)
        except np.linalg.LinAlgError as e:
            log.warning(f"Seasonality OLS failed: {e}")
            return False

        # Unpack coefficients
        n_h = 2 * self._K
        n_d = 2 * self._J
        self._intercept   = float(theta[0])
        self._coeff_hour  = theta[1:1 + n_h]
        self._coeff_day   = theta[1 + n_h:1 + n_h + n_d]

        # R² of fit
        y_pred = X @ theta
        ss_res = np.sum((returns - y_pred) ** 2)
        ss_tot = np.sum((returns - returns.mean()) ** 2)
        self._r_squared = float(1.0 - ss_res / (ss_tot + 1e-10))

        # Volume profile: average trades count per hour
        vol_count = np.zeros(24)
        for h in hours:
            vol_count[int(h)] += 1
        total = vol_count.sum()
        if total > 0:
            self._vol_profile = vol_count / (total / 24)  # normalise to 1.0 average

        self._is_trained = True
        self._n_trades   = len(returns)
        log.info(f"Seasonality model trained on {self._n_trades} trades  "
                 f"R²={self._r_squared:.3f}  "
                 f"K={self._K} hour-harmonics  J={self._J} day-harmonics")
        return True

    # ── Prediction ────────────────────────────────────────────────────────────

    def predict(self, hour_utc: int, day_of_week: int) -> Dict[str, float]:
        """
        Predict the seasonal return bias for a given hour and day.

        Args:
            hour_utc    : 0-23 (UTC hour)
            day_of_week : 0=Monday … 6=Sunday

        Returns dict:
            seasonal_bias        : expected P&L % for this time slot
            seasonal_confidence  : R² of the Fourier fit (0=random, 1=perfect)
            volume_season        : expected volume ratio (>1 = busier than average)
        """
        if not self._is_trained:
            return {"seasonal_bias": 0.0, "seasonal_confidence": 0.0,
                    "volume_season": 1.0}

        h = np.array([float(hour_utc)])
        d = np.array([float(day_of_week)])
        X = self._build_design(h, d)

        theta = np.concatenate([[self._intercept],
                                  self._coeff_hour,
                                  self._coeff_day])
        bias = float(X @ theta)

        # Clamp to reasonable range (prevents outlier Fourier extrapolation)
        bias = float(np.clip(bias, -5.0, 5.0))

        vol_s = float(self._vol_profile[hour_utc % 24])

        return {
            "seasonal_bias":        bias,
            "seasonal_confidence":  float(np.clip(self._r_squared, 0.0, 1.0)),
            "volume_season":        float(np.clip(vol_s, 0.0, 5.0)),
        }

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _build_design(self, hours: np.ndarray, days: np.ndarray) -> np.ndarray:
        """Build Fourier design matrix: intercept + hour terms + day terms."""
        n = len(hours)
        cols = [np.ones(n)]  # intercept

        for k in range(1, self._K + 1):
            cols.append(np.sin(2 * np.pi * k * hours / 24.0))
            cols.append(np.cos(2 * np.pi * k * hours / 24.0))

        for j in range(1, self._J + 1):
            cols.append(np.sin(2 * np.pi * j * days / 7.0))
            cols.append(np.cos(2 * np.pi * j * days / 7.0))

        return np.column_stack(cols)

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self) -> None:
        try:
            joblib.dump({
                "K":           self._K,
                "J":           self._J,
                "intercept":   self._intercept,
                "coeff_hour":  self._coeff_hour,
                "coeff_day":   self._coeff_day,
                "r_squared":   self._r_squared,
                "vol_profile": self._vol_profile,
                "n_trades":    self._n_trades,
                "is_trained":  self._is_trained,
            }, _MODEL_PATH)
        except Exception as _e:
            log.debug(f"Seasonality save error: {_e}")

    def load(self) -> bool:
        try:
            if not _MODEL_PATH.exists():
                return False
            data = joblib.load(_MODEL_PATH)
            self._K           = data["K"]
            self._J           = data["J"]
            self._intercept   = data["intercept"]
            self._coeff_hour  = data["coeff_hour"]
            self._coeff_day   = data["coeff_day"]
            self._r_squared   = data["r_squared"]
            self._vol_profile = data["vol_profile"]
            self._n_trades    = data["n_trades"]
            self._is_trained  = data["is_trained"]
            log.info(f"Seasonality model loaded — {self._n_trades} trades, "
                     f"R²={self._r_squared:.3f}")
            return True
        except Exception as _e:
            log.debug(f"Seasonality load error: {_e}")
            return False


# ── Module singleton ──────────────────────────────────────────────────────────

_model: Optional[IntradaySeasonalityModel] = None
_model_lock = threading.Lock()
_last_n_trades = 0


def get_seasonality_model() -> IntradaySeasonalityModel:
    """Returns the singleton, loading from disk if available."""
    global _model
    with _model_lock:
        if _model is None:
            _model = IntradaySeasonalityModel()
            _model.load()
    return _model


def maybe_retrain(force: bool = False) -> None:
    """
    Retrain the seasonality model if ≥50 new trades are available.
    Called from trainer.py incremental_update() automatically.
    """
    global _last_n_trades
    try:
        from database.db_manager import get_closed_trades
        trades = get_closed_trades(mode="paper", limit=2000)
        n = len(trades)
        if n < 20:
            return
        if not force and n < _last_n_trades + 50:
            return   # not enough new trades to justify retraining

        m = get_seasonality_model()
        if m.train(trades):
            m.save()
            _last_n_trades = n
    except Exception as _e:
        log.debug(f"Seasonality retrain error: {_e}")


def get_current_season_features() -> Dict[str, float]:
    """
    Get seasonal features for RIGHT NOW (current UTC hour and day).
    Returns dict ready to merge into feature vector.
    """
    now = datetime.now(timezone.utc)
    return get_seasonality_model().predict(now.hour, now.weekday())
