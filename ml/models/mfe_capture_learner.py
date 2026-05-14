"""
MFE Capture Learner — learns from historical closed trades.

Core idea: every closed trade has two numbers:
  - mfe_pct : highest unrealized profit % ever reached during the trade
  - exit_pnl_pct : actual profit % at close

capture_ratio = exit_pnl_pct / mfe_pct
  1.0 = perfect exit (sold at exact peak)
  0.5 = left half the profit on the table
  0.0 = exited at breakeven despite having profit
  < 0 = took a loss despite the trade being in profit at some point

The AI learns: given current trade state → predict optimal exit point
so future trades maximize capture_ratio.
"""
import json
import numpy as np
import warnings
warnings.filterwarnings("ignore")

from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from core.logger import get_logger

log = get_logger("mfe_capture")

_DB_PATH    = Path("storage/mfe_capture_db.json")
_MODEL_PATH = Path("storage/models/mfe_capture")
_MODEL_PATH.mkdir(parents=True, exist_ok=True)


class MFECaptureDatabase:
    """
    Persistent store of every closed trade's MFE vs actual exit data.
    Keyed by (symbol, strategy) for per-asset, per-strategy learning.
    """

    def __init__(self, path: Path = _DB_PATH):
        self._path    = path
        self._records: List[Dict] = []       # all trades flat
        self._by_key:  Dict[str, List[Dict]] = defaultdict(list)  # (sym,strat) → trades
        self.load()

    def record_trade(
        self,
        symbol:        str,
        strategy:      str,
        entry_price:   float,
        exit_price:    float,
        mfe_pct:       float,
        mae_pct:       float,
        exit_pnl_pct:  float,
        bars_held:     int,
        exit_reason:   str,
        confidence:    float = 0.0,
        regime:        str   = "unknown",
        features_at_mfe: Optional[Dict] = None,
    ) -> None:
        """Record a closed trade's MFE vs actual exit."""
        # Compute capture quality metrics
        capture_ratio   = exit_pnl_pct / mfe_pct if abs(mfe_pct) > 0.05 else 0.0
        left_on_table   = max(0.0, mfe_pct - exit_pnl_pct)
        timing_score    = float(np.clip(capture_ratio, -1.0, 1.0))
        profit_per_bar  = exit_pnl_pct / max(bars_held, 1)

        record = {
            "symbol":          symbol,
            "strategy":        strategy,
            "entry_price":     entry_price,
            "exit_price":      exit_price,
            "mfe_pct":         mfe_pct,
            "mae_pct":         mae_pct,
            "exit_pnl_pct":    exit_pnl_pct,
            "bars_held":       bars_held,
            "exit_reason":     exit_reason,
            "confidence":      confidence,
            "regime":          regime,
            "capture_ratio":   capture_ratio,
            "left_on_table":   left_on_table,
            "timing_score":    timing_score,
            "profit_per_bar":  profit_per_bar,
            "timestamp":       datetime.now(timezone.utc).isoformat(),
        }
        if features_at_mfe:
            record["features_at_mfe"] = features_at_mfe

        self._records.append(record)
        key = f"{symbol}::{strategy}"
        self._by_key[key].append(record)
        self.save()

        log.info(
            f"MFE recorded: {symbol} | MFE={mfe_pct:.2f}% exit={exit_pnl_pct:.2f}% "
            f"capture={capture_ratio:.2f} left=${left_on_table:.2f}% bars={bars_held}"
        )

    def get_capture_stats(self, symbol: str = None, strategy: str = None) -> Dict:
        """Returns aggregated capture statistics."""
        if symbol and strategy:
            records = self._by_key.get(f"{symbol}::{strategy}", [])
        elif symbol:
            records = [r for r in self._records if r["symbol"] == symbol]
        elif strategy:
            records = [r for r in self._records if r["strategy"] == strategy]
        else:
            records = self._records

        if not records:
            return {"count": 0, "avg_capture_ratio": 0.5,
                    "median_mfe": 0.0, "avg_left_on_table": 0.0}

        capture_ratios = [r["capture_ratio"] for r in records]
        mfes           = [r["mfe_pct"]       for r in records]
        left           = [r["left_on_table"]  for r in records]
        bars           = [r["bars_held"]      for r in records]

        return {
            "count":             len(records),
            "avg_capture_ratio": float(np.mean(capture_ratios)),
            "median_capture":    float(np.median(capture_ratios)),
            "avg_mfe":           float(np.mean(mfes)),
            "median_mfe":        float(np.median(mfes)),
            "avg_left_on_table": float(np.mean(left)),
            "avg_bars_to_mfe":   float(np.mean(bars)),
            "p75_mfe":           float(np.percentile(mfes, 75)),
            "best_capture":      float(np.max(capture_ratios)),
            "worst_capture":     float(np.min(capture_ratios)),
        }

    def get_optimal_exit_threshold(
        self,
        symbol:          str,
        strategy:        str,
        current_mfe_pct: float,
        bars_held:       int,
    ) -> float:
        """
        Given current MFE%, at what % of MFE did similar past trades peak?
        Returns recommended exit threshold as % of current price gain.

        Uses 70th percentile of historical exit points for similar trades.
        """
        key = f"{symbol}::{strategy}"
        records = self._by_key.get(key, [])

        # Fallback to global if not enough per-symbol data
        if len(records) < 5:
            records = self._records

        if not records:
            return current_mfe_pct * 0.80  # default: exit at 80% of current MFE

        # Find trades with similar MFE magnitude
        similar = [
            r for r in records
            if abs(r["mfe_pct"] - current_mfe_pct) < current_mfe_pct * 0.5
            and abs(r["bars_held"] - bars_held) < 50
        ]
        if len(similar) < 3:
            similar = records

        # 70th percentile of actual exit PnL in similar trades
        exit_pnls = sorted([r["exit_pnl_pct"] for r in similar])
        p70_idx   = int(len(exit_pnls) * 0.70)
        threshold = exit_pnls[min(p70_idx, len(exit_pnls) - 1)]

        # Never recommend exiting below breakeven if currently profitable
        if current_mfe_pct > 0.5:
            threshold = max(threshold, 0.1)

        return float(threshold)

    def save(self) -> None:
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with open(self._path, "w") as f:
                json.dump(self._records, f, indent=2)
        except Exception as e:
            log.debug(f"MFECaptureDB save error: {e}")

    def load(self) -> None:
        try:
            if self._path.exists():
                with open(self._path) as f:
                    self._records = json.load(f)
                for r in self._records:
                    key = f"{r['symbol']}::{r['strategy']}"
                    self._by_key[key].append(r)
                log.debug(f"MFECaptureDB loaded {len(self._records)} records")
        except Exception as e:
            log.debug(f"MFECaptureDB load error: {e}")
            self._records = []


class MFECaptureLearner:
    """
    GradientBoosting model trained on historical (trade_state, capture_ratio) pairs.

    Learns: given current trade state → predict capture_ratio if exit NOW vs hold.
    Decision: if hold_capture > exit_capture → hold; else tighten/exit.
    """

    def __init__(self):
        self._model   = None
        self._scaler  = None
        self._db      = MFECaptureDatabase()
        self._is_trained = False
        self._min_samples = 20

    def build_features(self, trade_state: dict) -> np.ndarray:
        """12-dim feature vector from current trade state."""
        mfe_pct      = float(trade_state.get("mfe_pct", 0) or 0)
        exit_pnl_pct = float(trade_state.get("pnl_pct", 0) or 0)
        mae_pct      = float(trade_state.get("mae_pct", 0) or 0)
        bars_held    = float(trade_state.get("bars_held", 0) or 0)
        expected_mfe = float(trade_state.get("expected_mfe", max(mfe_pct, 1.0)) or 1.0)
        atr_pct      = float(trade_state.get("atr_pct", 0.02) or 0.02)
        vol_ratio    = float(trade_state.get("volume_ratio", 1.0) or 1.0)
        rsi          = float(trade_state.get("rsi", 50) or 50) / 100.0
        entry        = float(trade_state.get("entry_price", 1) or 1)
        current      = float(trade_state.get("current_price", entry) or entry)
        sl           = float(trade_state.get("stop_loss", entry * 0.99) or entry * 0.99)
        tp           = float(trade_state.get("take_profit", entry * 1.02) or entry * 1.02)

        capture_progress = exit_pnl_pct / max(abs(mfe_pct), 0.01)
        mfe_vs_expected  = mfe_pct / max(expected_mfe, 0.01)
        profit_per_bar   = exit_pnl_pct / max(bars_held, 1)
        sl_distance      = abs(current - sl) / max(current, 1e-8)
        tp_distance      = abs(tp - current) / max(current, 1e-8)
        mfe_mae_ratio    = mfe_pct / max(abs(mae_pct), 0.01)
        price_vs_mfe     = (current - entry) / max(abs(entry), 1e-8) / max(mfe_pct / 100, 0.001)

        return np.array([
            capture_progress,
            mfe_pct / 100.0,
            mae_pct / 100.0,
            np.log1p(bars_held) / 10.0,
            profit_per_bar / 100.0,
            np.clip(price_vs_mfe, -2, 2),
            mfe_vs_expected,
            sl_distance,
            tp_distance,
            atr_pct,
            np.clip(vol_ratio - 1.0, -1, 3),
            np.clip(mfe_mae_ratio, 0, 10),
        ], dtype=np.float32)

    def train(self, min_samples: int = None) -> bool:
        """Train from MFECaptureDatabase. Returns True if training succeeded."""
        from sklearn.ensemble import GradientBoostingRegressor
        from sklearn.preprocessing import StandardScaler
        from sklearn.model_selection import train_test_split

        min_s = min_samples or self._min_samples
        records = self._db._records

        if len(records) < min_s:
            log.info(f"MFECaptureLearner: need {min_s} records, have {len(records)}")
            return False

        # Build training data — multiple samples per trade at different progress points
        X, y = [], []
        for r in records:
            # Simulate trade state at different points
            mfe       = r["mfe_pct"]
            exit_pnl  = r["exit_pnl_pct"]
            mae       = r["mae_pct"]
            bars      = r["bars_held"]
            capture   = r["capture_ratio"]

            for frac in [0.25, 0.50, 0.75, 1.0]:
                simulated_pnl = exit_pnl * frac + mfe * (1 - frac) * 0.5
                state = {
                    "mfe_pct":       mfe * frac,
                    "pnl_pct":       simulated_pnl,
                    "mae_pct":       mae,
                    "bars_held":     int(bars * frac),
                    "expected_mfe":  max(mfe, 1.0),
                    "atr_pct":       0.02,
                    "volume_ratio":  1.0,
                    "rsi":           50.0,
                }
                try:
                    feat = self.build_features(state)
                    X.append(feat)
                    y.append(capture)  # label = eventual capture ratio
                except Exception:
                    pass

        if len(X) < 10:
            return False

        X = np.array(X, dtype=np.float32)
        y = np.array(y, dtype=np.float32)

        self._scaler = StandardScaler()
        X_scaled = self._scaler.fit_transform(X)

        self._model = GradientBoostingRegressor(
            n_estimators   = 200,
            max_depth      = 4,
            learning_rate  = 0.05,
            subsample      = 0.8,
            min_samples_leaf = 3,
            random_state   = 42,
        )
        self._model.fit(X_scaled, y)
        self._is_trained = True

        train_score = self._model.score(X_scaled, y)
        log.info(f"MFECaptureLearner trained: {len(X)} samples, R²={train_score:.3f}")
        self.save()
        return True

    def predict_capture_ratio(self, trade_state: dict) -> Dict:
        """
        Predicts expected capture ratio if exiting NOW vs holding.
        Returns recommended action and suggested exit threshold.
        """
        current_pnl = float(trade_state.get("pnl_pct", 0) or 0)
        mfe_pct     = float(trade_state.get("mfe_pct", 0) or 0)

        # Historical optimal threshold for this symbol/strategy
        optimal_threshold = self._db.get_optimal_exit_threshold(
            symbol       = str(trade_state.get("symbol", "")),
            strategy     = str(trade_state.get("strategy", "")),
            current_mfe_pct = mfe_pct,
            bars_held    = int(trade_state.get("bars_held", 0) or 0),
        )

        if not self._is_trained or self._model is None:
            # Heuristic fallback
            action = "hold"
            if current_pnl >= optimal_threshold * 0.9:
                action = "tighten"
            if current_pnl >= optimal_threshold:
                action = "exit"
            return {
                "action":             action,
                "capture_if_exit":    current_pnl / max(mfe_pct, 0.01),
                "optimal_threshold":  optimal_threshold,
                "confidence":         0.3,
                "source":             "heuristic",
                "reasoning":          f"Historical threshold: {optimal_threshold:.2f}%",
            }

        try:
            feat     = self.build_features(trade_state).reshape(1, -1)
            feat_s   = self._scaler.transform(feat)
            pred_cap = float(self._model.predict(feat_s)[0])

            # Compare: capture if exit now vs predicted future capture
            exit_now_capture  = current_pnl / max(abs(mfe_pct), 0.01)
            hold_capture_pred = pred_cap

            if hold_capture_pred > exit_now_capture + 0.15:
                action, confidence = "hold", min(0.9, hold_capture_pred - exit_now_capture)
            elif exit_now_capture >= 0.80:
                action, confidence = "exit", 0.85
            elif exit_now_capture >= 0.65 or current_pnl >= optimal_threshold:
                action, confidence = "tighten", 0.70
            else:
                action, confidence = "hold", 0.5

            stats = self._db.get_capture_stats(
                symbol   = str(trade_state.get("symbol", "")),
                strategy = str(trade_state.get("strategy", "")),
            )

            return {
                "action":             action,
                "capture_if_exit":    exit_now_capture,
                "predicted_capture":  hold_capture_pred,
                "optimal_threshold":  optimal_threshold,
                "confidence":         confidence,
                "avg_historical_capture": stats.get("avg_capture_ratio", 0.5),
                "source":             "ml",
                "reasoning": (
                    f"Exit-now capture={exit_now_capture:.2f} "
                    f"vs predicted={hold_capture_pred:.2f} | "
                    f"Hist avg={stats.get('avg_capture_ratio', 0):.2f}"
                ),
            }
        except Exception as e:
            log.debug(f"MFECaptureLearner predict error: {e}")
            return {"action": "hold", "confidence": 0.0, "source": "error"}

    def should_tighten_stop(self, trade_state: dict) -> Tuple[bool, float]:
        """
        Returns (should_tighten, new_stop_pct_from_entry).
        """
        result  = self.predict_capture_ratio(trade_state)
        action  = result.get("action", "hold")
        entry   = float(trade_state.get("entry_price", 1) or 1)
        current = float(trade_state.get("current_price", entry) or entry)
        current_pnl = float(trade_state.get("pnl_pct", 0) or 0)
        direction   = int(trade_state.get("direction", 1))

        if action in ("tighten", "exit"):
            # Set new stop to lock in 80% of current profit
            lock_ratio = 0.80 if action == "tighten" else 0.90
            locked_pnl = current_pnl * lock_ratio / 100.0
            new_stop_pct = locked_pnl  # as fraction of entry
            return True, float(new_stop_pct)

        return False, 0.0

    def save(self, path: Path = _MODEL_PATH) -> None:
        try:
            import joblib
            joblib.dump({"model": self._model, "scaler": self._scaler},
                        path / "mfe_capture_model.pkl")
        except Exception as e:
            log.debug(f"MFECaptureLearner save error: {e}")

    def load(self, path: Path = _MODEL_PATH) -> bool:
        try:
            import joblib
            p = path / "mfe_capture_model.pkl"
            if p.exists():
                data = joblib.load(p)
                self._model   = data["model"]
                self._scaler  = data["scaler"]
                self._is_trained = True
                log.info("MFECaptureLearner loaded")
                return True
        except Exception as e:
            log.debug(f"MFECaptureLearner load error: {e}")
        return False

    def get_insights(self) -> Dict:
        """Human-readable summary of exit quality from historical data."""
        stats  = self._db.get_capture_stats()
        total  = len(self._db._records)

        if total == 0:
            return {"message": "No closed trades recorded yet — accumulating data"}

        # Per-strategy breakdown
        strategies = list({r["strategy"] for r in self._db._records})
        by_strategy = {
            s: self._db.get_capture_stats(strategy=s)
            for s in strategies[:10]
        }

        best_strat  = max(by_strategy, key=lambda s: by_strategy[s].get("avg_capture_ratio", 0), default="N/A")
        worst_strat = min(by_strategy, key=lambda s: by_strategy[s].get("avg_capture_ratio", 1), default="N/A")

        total_left = sum(r["left_on_table"] for r in self._db._records)

        return {
            "total_trades":              total,
            "avg_capture_ratio":         stats.get("avg_capture_ratio", 0),
            "avg_mfe_pct":               stats.get("avg_mfe", 0),
            "avg_left_on_table_pct":     stats.get("avg_left_on_table", 0),
            "total_left_on_table_pct":   total_left,
            "improvement_potential":     f"{total_left / max(total, 1):.2f}% per trade avg",
            "best_exit_strategy":        best_strat,
            "worst_exit_strategy":       worst_strat,
            "model_trained":             self._is_trained,
            "by_strategy":               by_strategy,
            "recommendation": (
                f"Average exit captures {stats.get('avg_capture_ratio', 0)*100:.0f}% of MFE. "
                f"Avg {stats.get('avg_left_on_table', 0):.2f}% profit left per trade."
            ),
        }


class MFECaptureReporter:
    """Generates detailed reports on exit quality."""

    def __init__(self, db: MFECaptureDatabase):
        self._db = db

    def generate_report(self) -> Dict:
        records = self._db._records
        if not records:
            return {"message": "No closed trades to report on yet"}

        capture_ratios = [r["capture_ratio"]  for r in records]
        mfes           = [r["mfe_pct"]        for r in records]
        exits          = [r["exit_pnl_pct"]   for r in records]
        left           = [r["left_on_table"]   for r in records]

        # Sort for best/worst
        sorted_by_timing = sorted(records, key=lambda r: r["capture_ratio"], reverse=True)
        best_5  = sorted_by_timing[:5]
        worst_5 = sorted_by_timing[-5:]

        # Per-symbol stats
        symbols = list({r["symbol"] for r in records})
        by_symbol = {
            sym: self._db.get_capture_stats(symbol=sym)
            for sym in symbols[:20]
        }

        return {
            "total_trades":                   len(records),
            "avg_capture_ratio":              float(np.mean(capture_ratios)),
            "median_capture_ratio":           float(np.median(capture_ratios)),
            "total_profit_left_on_table_pct": float(sum(left)),
            "avg_left_on_table_pct":          float(np.mean(left)),
            "avg_mfe_pct":                    float(np.mean(mfes)),
            "avg_exit_pnl_pct":               float(np.mean(exits)),
            "improvement_potential_pct":      float(np.mean(left)),
            "best_exits":  [
                {"symbol": r["symbol"], "strategy": r["strategy"],
                 "mfe": r["mfe_pct"], "exit": r["exit_pnl_pct"],
                 "capture": r["capture_ratio"]}
                for r in best_5
            ],
            "worst_exits": [
                {"symbol": r["symbol"], "strategy": r["strategy"],
                 "mfe": r["mfe_pct"], "exit": r["exit_pnl_pct"],
                 "capture": r["capture_ratio"], "left": r["left_on_table"]}
                for r in worst_5
            ],
            "by_symbol": by_symbol,
        }


# ── Module-level singleton ─────────────────────────────────────────────────────

_learner_instance: Optional[MFECaptureLearner] = None


def get_mfe_capture_learner() -> MFECaptureLearner:
    global _learner_instance
    if _learner_instance is None:
        _learner_instance = MFECaptureLearner()
        _learner_instance.load()
    return _learner_instance
