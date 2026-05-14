"""
Peak Drawdown Advisor  (Fix 2-D1 through 2-D5)
===============================================
Learns from peak_profit_usdt / peak_loss_usdt together with mfe_ratio,
mae_ratio, confidence_score, capital_usdt, duration_minutes, and strategy
win rate to answer two questions for the exit engine:

  Q1 — "Given that this trade reached X% profit and has now pulled back Y%,
        how likely is recovery and how wide should the trailing stop be?"

  Q2 (ConfidenceDecayCurve) — "At what hold time does this confidence level
        statistically stop being predictive?" → improves the time-based exit.

Feature vector (12 dims — Fix 2-D1 + 2-D4):
  [0]  mfe_pct / 10              — normalised peak profit %
  [1]  drawdown_from_peak / 5    — how far it has pulled back
  [2]  drawdown_ratio            — drawdown as fraction of mfe
  [3]  current_pnl / 5           — current position %
  [4]  mae_pct / 5               — worst loss ever seen %
  [5]  confidence / 100          — entry confidence 0-1  (Fix 2-D2)
  [6]  log1p(bars_held) / 8      — time held (log-scaled)
  [7]  usdt_ratio / 10           — peak_profit_usdt / |peak_loss_usdt|
  [8]  in_profit_flag            — currently in profit (0 or 1)
  [9]  peak_profit / capital     — peak $ as fraction of capital (Fix 2-D1)
  [10] |peak_loss| / capital     — worst-loss $ as fraction of capital (Fix 2-D1)
  [11] strategy_win_rate         — historical win rate for this strategy (Fix 2-D4)

Trail width output (exit_engine.py section 3):
  recovery_prob >= 0.70  → 1.2% trail (wider — let it breathe)
  recovery_prob 0.45–0.70 → 0.8% trail (default)
  recovery_prob < 0.45   → 0.4% trail (tighter — protect gains)
  Always clamped: [0.3%, 1.5%]

ConfidenceDecayCurve (Fix 2-D5):
  Analyzes (confidence_bucket, duration_minutes, outcome) from closed trades.
  Returns max_hold_bars per confidence level for the exit engine's time exit.
"""
import threading
import numpy as np
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
from typing import Dict, List, Optional

from core.logger import get_logger

log = get_logger("peak_drawdown_advisor")

_MODEL_DIR  = Path("storage/models/peak_drawdown_advisor")
_MODEL_DIR.mkdir(parents=True, exist_ok=True)
_MODEL_PATH = _MODEL_DIR / "model.pkl"

_DEFAULT_TRAIL_PCT  = 0.8
_MIN_TRAIL_PCT      = 0.3
_MAX_TRAIL_PCT      = 1.5
_MIN_SAMPLES        = 20
_RETRAIN_EVERY      = 20
_TICKS_PER_MINUTE   = 30   # 2-second REST poller → 30 ticks per minute


# ── Confidence Decay Curve (Fix 2-D5) ────────────────────────────────────────

class ConfidenceDecayCurve:
    """
    Learns at what hold duration each confidence level stops being predictive.

    For each confidence bucket (50-60, 60-70, 70-80, 80-100):
      1. Collect all closed trades in that bucket.
      2. Find the median duration of WINNING trades.
      3. Recommend max_hold = median_win_duration × 1.5 (gives room beyond the
         typical win, but exits before the edge fully decays).

    The exit engine uses get_max_hold_bars(confidence) to override the fixed
    300-bar default with a data-driven per-confidence limit.
    """

    _BUCKETS = [
        (50,  60,  55),
        (60,  70,  65),
        (70,  80,  75),
        (80, 100,  90),
    ]

    def __init__(self):
        # confidence_mid → max_hold_minutes
        self._curve: Dict[int, int] = {}
        self.is_built = False

    def train(self, trades: List[Dict]) -> None:
        self._curve = {}
        for lo, hi, mid in self._BUCKETS:
            bucket = [
                t for t in trades
                if lo <= float(t.get("confidence_score", 60) or 60) < hi
                and (t.get("duration_minutes") or 0) > 0
            ]
            if len(bucket) < 5:
                continue

            wins = [
                int(t["duration_minutes"])
                for t in bucket
                if float(t.get("pnl_usdt", 0) or 0) > 0
            ]
            if not wins:
                continue

            median_win = float(np.median(wins))
            # 1.5× the median win duration — edge is likely gone beyond that
            max_hold_min = int(np.clip(median_win * 1.5, 15, 480))
            self._curve[mid] = max_hold_min
            log.debug(
                f"ConfidenceDecayCurve: conf={lo}-{hi}% "
                f"median_win={median_win:.0f}m → max_hold={max_hold_min}m"
            )

        self.is_built = len(self._curve) >= 2

    def get_max_hold_minutes(self, confidence: float) -> Optional[int]:
        """Returns recommended max hold minutes, or None if no data."""
        if not self.is_built:
            return None
        best_key = min(self._curve.keys(), key=lambda k: abs(k - confidence))
        return self._curve.get(best_key)

    def get_max_hold_bars(self, confidence: float) -> Optional[int]:
        """
        Converts the minute recommendation to price-tick bars.
        1 bar = 2 seconds on the REST poller → 30 bars per minute.
        Returns None to keep the existing default when no data available.
        """
        minutes = self.get_max_hold_minutes(confidence)
        if minutes is None:
            return None
        return int(minutes * _TICKS_PER_MINUTE)


# ── Peak Drawdown Advisor ─────────────────────────────────────────────────────

class PeakDrawdownAdvisor:
    """
    GradientBoostingClassifier trained on historical drawdown-from-peak
    patterns to predict recovery probability and recommend trailing widths.
    """

    def __init__(self):
        self._model            = None
        self._scaler           = None
        self.is_trained        = False
        self._trained_on       = 0
        self._last_report: Dict = {}
        self._strategy_wr: Dict[str, float] = {}   # strategy → win rate cache
        self.decay_curve       = ConfidenceDecayCurve()
        self._model_lock       = threading.Lock()   # guards model/scaler during retrain
        self._retraining       = False              # prevents duplicate retrain threads

    # ── Feature engineering ───────────────────────────────────────────────────

    def _build_features(
        self,
        mfe_pct:            float,
        drawdown_from_peak: float,
        mae_pct:            float,
        confidence:         float,
        bars_held:          int,
        peak_profit_usdt:   float = 0.0,
        peak_loss_usdt:     float = 0.0,
        capital_usdt:       float = 0.0,
        strategy:           str   = "",
    ) -> np.ndarray:
        """12-dimensional feature vector."""
        mfe_safe       = max(abs(mfe_pct), 0.01)
        drawdown_ratio = drawdown_from_peak / mfe_safe
        current_pnl    = mfe_pct - drawdown_from_peak
        capital_safe   = max(capital_usdt, 1.0)

        # Fix 2-D1: peak USDT normalized by deployed capital
        peak_profit_pct_of_cap = peak_profit_usdt / capital_safe
        peak_loss_pct_of_cap   = abs(peak_loss_usdt) / capital_safe

        # Fix 2-D3: usdt_ratio properly computed (peak profit vs worst loss)
        usdt_ratio = (
            peak_profit_usdt / max(abs(peak_loss_usdt), 0.01)
            if peak_loss_usdt < 0 and peak_profit_usdt > 0
            else (5.0 if peak_profit_usdt > 0 else 1.0)
        )

        # Fix 2-D4: strategy win rate from cache (defaults to 0.5 if unknown)
        strat_wr = self._strategy_wr.get(strategy, 0.5)

        return np.array([
            np.clip(mfe_pct / 10.0,              0,   5),   # [0]
            np.clip(drawdown_from_peak / 5.0,    0,   5),   # [1]
            np.clip(drawdown_ratio,              0,   2),   # [2]
            np.clip(current_pnl / 5.0,          -3,   3),   # [3]
            np.clip(mae_pct / 5.0,               0,   5),   # [4]
            np.clip(confidence / 100.0,          0,   1),   # [5] Fix 2-D2
            np.log1p(bars_held) / 8.0,                      # [6]
            np.clip(usdt_ratio / 10.0,           0,   3),   # [7]
            1.0 if current_pnl > 0 else 0.0,               # [8]
            np.clip(peak_profit_pct_of_cap,      0,   5),   # [9]  Fix 2-D1
            np.clip(peak_loss_pct_of_cap,        0,   5),   # [10] Fix 2-D1
            np.clip(strat_wr,                    0,   1),   # [11] Fix 2-D4
        ], dtype=np.float32)

    # ── Training ──────────────────────────────────────────────────────────────

    def train_from_closed_trades(self) -> bool:
        # Guard against concurrent training threads (race condition fix)
        with self._model_lock:
            if self._retraining:
                return False
            self._retraining = True
        try:
            return self._do_train()
        finally:
            with self._model_lock:
                self._retraining = False

    def _do_train(self) -> bool:
        try:
            from sklearn.ensemble import GradientBoostingClassifier
            from sklearn.preprocessing import StandardScaler
            from database.db_manager import get_closed_trades, get_strategy_performance

            trades = get_closed_trades(mode=None, limit=5000, exclude_restarts=True)
            trades = [t for t in trades if (t.get("mfe_ratio") or 0) > 0.1]

            if len(trades) < _MIN_SAMPLES:
                log.info(
                    f"PeakDrawdownAdvisor: need {_MIN_SAMPLES} trades "
                    f"with MFE data, have {len(trades)}"
                )
                return False

            # Fix 2-D4: build strategy win rate lookup
            perfs = get_strategy_performance(limit=200)
            self._strategy_wr = {
                p["strategy_name"]: float(p.get("win_rate", 0.5) or 0.5)
                for p in perfs
            }

            # Fix 2-D5: train confidence decay curve
            self.decay_curve.train(trades)

            X, y = [], []
            for t in trades:
                mfe_pct          = float(t.get("mfe_ratio",        0) or 0)
                mae_pct          = float(t.get("mae_ratio",        0) or 0)
                confidence       = float(t.get("confidence_score", 60) or 60)
                bars_held        = int(  t.get("duration_minutes", 30) or 30)
                pnl_usdt         = float(t.get("pnl_usdt",         0) or 0)
                peak_profit_usdt = float(t.get("peak_profit_usdt", 0) or 0)
                peak_loss_usdt   = float(t.get("peak_loss_usdt",   0) or 0)
                capital_usdt     = float(t.get("capital_usdt",     0) or 0)   # Fix 2-D1
                strategy         = str(  t.get("strategy",         "") or "")  # Fix 2-D4

                label = 1 if pnl_usdt > 0 else 0

                for dd_frac in [0.0, 0.25, 0.50, 0.75, 1.0, 1.25, 1.50]:
                    simulated_dd = mfe_pct * dd_frac
                    feat = self._build_features(
                        mfe_pct            = mfe_pct,
                        drawdown_from_peak = simulated_dd,
                        mae_pct            = mae_pct,
                        confidence         = confidence,
                        bars_held          = bars_held,
                        peak_profit_usdt   = peak_profit_usdt,
                        peak_loss_usdt     = peak_loss_usdt,
                        capital_usdt       = capital_usdt,
                        strategy           = strategy,
                    )
                    X.append(feat)
                    y.append(label)

            if len(X) < 10:
                return False

            X = np.array(X, dtype=np.float32)
            y = np.array(y, dtype=np.int32)

            # Train into local variables — never touch self._model mid-fit
            scaler = StandardScaler()
            X_s    = scaler.fit_transform(X)

            model = GradientBoostingClassifier(
                n_estimators     = 200,
                max_depth        = 4,
                learning_rate    = 0.05,
                subsample        = 0.8,
                min_samples_leaf = 3,
                random_state     = 42,
            )
            model.fit(X_s, y)
            acc = float(np.mean(model.predict(X_s) == y))

            # Atomically swap: predict threads either see the old model or the new one, never mid-fit
            with self._model_lock:
                self._scaler     = scaler
                self._model      = model
                self.is_trained  = True
                self._trained_on = len(trades)
            log.info(
                f"PeakDrawdownAdvisor trained: {len(trades)} trades "
                f"→ {len(X)} samples | acc={acc:.3f} | "
                f"decay_curve={'built' if self.decay_curve.is_built else 'insufficient data'}"
            )
            self._save()
            self._update_report(trades)
            return True

        except Exception as e:
            log.warning(f"PeakDrawdownAdvisor training failed: {e}")
            return False

    def maybe_retrain(self) -> None:
        """Called after every trade closes. Retrains every _RETRAIN_EVERY new trades."""
        try:
            from database.db_manager import get_closed_trades
            n = len(get_closed_trades(mode=None, limit=5000, exclude_restarts=True))
            if n >= _MIN_SAMPLES and n >= self._trained_on + _RETRAIN_EVERY:
                t = threading.Thread(
                    target=self.train_from_closed_trades,
                    daemon=True, name="peak-advisor-retrain",
                )
                t.start()
                log.debug(f"PeakDrawdownAdvisor: retraining triggered ({n} trades)")
        except Exception as _e:
            log.debug(f"PeakDrawdownAdvisor.maybe_retrain error: {_e}")

    # ── Prediction ────────────────────────────────────────────────────────────

    def predict_recovery_prob(
        self,
        mfe_pct:          float,
        current_pnl_pct:  float,
        mae_pct:          float,
        bars_held:        int,
        confidence:       float = 60.0,   # Fix 2-D2: real confidence now passed
        peak_profit_usdt: float = 0.0,
        peak_loss_usdt:   float = 0.0,
        capital_usdt:     float = 0.0,    # Fix 2-D1
        strategy:         str   = "",     # Fix 2-D4
    ) -> float:
        """
        Returns probability (0–1) that the trade will close profitably.
        Falls back to heuristic when not yet trained.
        """
        drawdown_from_peak = max(0.0, mfe_pct - current_pnl_pct)

        if not self.is_trained or self._model is None:
            if drawdown_from_peak < mfe_pct * 0.3:
                return 0.65
            return 0.50

        try:
            feat = self._build_features(
                mfe_pct            = mfe_pct,
                drawdown_from_peak = drawdown_from_peak,
                mae_pct            = mae_pct,
                confidence         = confidence,
                bars_held          = bars_held,
                peak_profit_usdt   = peak_profit_usdt,
                peak_loss_usdt     = peak_loss_usdt,
                capital_usdt       = capital_usdt,
                strategy           = strategy,
            ).reshape(1, -1)
            # Take a snapshot of model+scaler under lock — never read mid-retrain
            with self._model_lock:
                model  = self._model
                scaler = self._scaler
            if model is None or scaler is None:
                return 0.50
            feat_s = scaler.transform(feat)
            prob   = float(model.predict_proba(feat_s)[0][1])
            return float(np.clip(prob, 0.0, 1.0))
        except Exception as _e:
            log.debug(f"PeakDrawdownAdvisor.predict error: {_e}")
            return 0.50

    def recommend_trail_pct(
        self,
        mfe_pct:          float,
        current_pnl_pct:  float,
        mae_pct:          float,
        bars_held:        int,
        confidence:       float = 60.0,   # Fix 2-D2
        peak_profit_usdt: float = 0.0,    # Fix 2-D3
        peak_loss_usdt:   float = 0.0,    # Fix 2-D3
        capital_usdt:     float = 0.0,    # Fix 2-D1
        strategy:         str   = "",     # Fix 2-D4
    ) -> float:
        """
        Returns dynamic trailing stop distance as % of current price.
        Wider = AI believes recovery likely. Tighter = protect remaining profit.
        """
        if mfe_pct <= 0 or current_pnl_pct <= 0:
            return _DEFAULT_TRAIL_PCT

        try:
            from meta_ai.telemetry import get_telemetry
            get_telemetry().record_prediction("PeakAdvisorRecommend")
        except Exception:
            pass

        prob = self.predict_recovery_prob(
            mfe_pct          = mfe_pct,
            current_pnl_pct  = current_pnl_pct,
            mae_pct          = mae_pct,
            bars_held        = bars_held,
            confidence       = confidence,
            peak_profit_usdt = peak_profit_usdt,
            peak_loss_usdt   = peak_loss_usdt,
            capital_usdt     = capital_usdt,
            strategy         = strategy,
        )

        if prob >= 0.70:
            trail = _DEFAULT_TRAIL_PCT * 1.5
        elif prob >= 0.45:
            trail = _DEFAULT_TRAIL_PCT
        else:
            trail = _DEFAULT_TRAIL_PCT * 0.5

        return float(np.clip(trail, _MIN_TRAIL_PCT, _MAX_TRAIL_PCT))

    def get_max_hold_bars(self, confidence: float) -> Optional[int]:
        """
        Fix 2-D5: Returns max hold bars for standard trades from the
        ConfidenceDecayCurve. Returns None when insufficient data.
        """
        return self.decay_curve.get_max_hold_bars(confidence)

    # ── Status / persistence ──────────────────────────────────────────────────

    def get_status(self) -> Dict:
        return {
            "is_trained":      self.is_trained,
            "trained_on":      self._trained_on,
            "model":           "GradientBoostingClassifier" if self.is_trained else "untrained",
            "decay_curve":     "built" if self.decay_curve.is_built else "needs data",
            "decay_buckets":   self.decay_curve._curve,
            "strategies_seen": len(self._strategy_wr),
            **self._last_report,
        }

    def _update_report(self, trades: list) -> None:
        if not trades:
            return
        mfes = [float(t.get("mfe_ratio", 0) or 0) for t in trades]
        wins = sum(1 for t in trades if float(t.get("pnl_usdt", 0) or 0) > 0)
        self._last_report = {
            "avg_mfe_pct":  round(float(np.mean(mfes)), 3) if mfes else 0,
            "win_rate":     round(wins / len(trades), 3) if trades else 0,
            "total_trades": len(trades),
        }

    def _save(self) -> None:
        try:
            import joblib
            with self._model_lock:
                payload = {
                    "model":       self._model,
                    "scaler":      self._scaler,
                    "trained_on":  self._trained_on,
                    "strategy_wr": self._strategy_wr,
                    "decay_curve": self.decay_curve,
                }
            joblib.dump(payload, _MODEL_PATH)
        except Exception as _e:
            log.debug(f"PeakDrawdownAdvisor save error: {_e}")

    def load(self) -> bool:
        try:
            import joblib
            if _MODEL_PATH.exists():
                data = joblib.load(_MODEL_PATH)
                with self._model_lock:
                    self._model        = data["model"]
                    self._scaler       = data["scaler"]
                    self._trained_on   = data.get("trained_on", 0)
                    self._strategy_wr  = data.get("strategy_wr", {})
                    self.decay_curve   = data.get("decay_curve", ConfidenceDecayCurve())
                self.is_trained    = True
                log.info(
                    f"PeakDrawdownAdvisor loaded "
                    f"(trades={self._trained_on}, "
                    f"decay={'built' if self.decay_curve.is_built else 'no'})"
                )
                return True
        except Exception as _e:
            log.debug(f"PeakDrawdownAdvisor load error: {_e}")
        return False


# ── Singleton ─────────────────────────────────────────────────────────────────

_instance: Optional[PeakDrawdownAdvisor] = None


def get_peak_drawdown_advisor() -> PeakDrawdownAdvisor:
    global _instance
    if _instance is None:
        _instance = PeakDrawdownAdvisor()
        _instance.load()
        if not _instance.is_trained:
            _instance.train_from_closed_trades()
    return _instance
