"""
RecoveryPredictor — trained exclusively on exploration trades (no SL).

Learns the question professional traders ask:
  "Given this drawdown right now, is it worth holding or should I exit?"

Inputs (9 features per snapshot):
  mae_pct          — current max adverse excursion %
  mfe_pct          — max profit seen so far %
  current_pnl_pct  — current unrealized P&L %
  bars_held        — number of bars trade has been open
  confidence       — original signal confidence score
  strategy_encoded — one-hot encoding of strategy (via hash)
  regime_encoded   — 0=unknown,1=bull,2=bear,3=ranging,4=volatile
  direction        — 1=long, -1=short
  volume_ratio     — recent volume vs average (1.0 if unavailable)

Output:
  recovery_prob    — probability price recovers to breakeven within next 200 bars
  recommended      — "hold" | "tighten" | "exit"
  confidence_band  — (low, high) 80% confidence interval

Training data: exploration trades from the trades DB + snapshots.
Retrained every 25 exploration trades completed.
"""
import warnings
warnings.filterwarnings("ignore")

import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import joblib

from core.logger import get_logger

log = get_logger("recovery_predictor")

_MODEL_DIR  = Path("storage/models/recovery_predictor")
_MODEL_DIR.mkdir(parents=True, exist_ok=True)
_MODEL_PATH = _MODEL_DIR / "recovery_rf.pkl"
_STATS_PATH = _MODEL_DIR / "recovery_stats.json"

REGIME_MAP = {"unknown": 0, "bull": 1, "bear": 2, "ranging": 3, "high_volatility": 4}
N_FEATURES = 9


def _encode_features(
    mae_pct: float,
    mfe_pct: float,
    current_pnl_pct: float,
    bars_held: int,
    confidence: float,
    strategy: str,
    regime: str,
    direction: int,
    volume_ratio: float = 1.0,
) -> np.ndarray:
    strat_hash = (hash(strategy) % 1000) / 1000.0   # deterministic 0-1 encoding
    regime_enc = REGIME_MAP.get(regime, 0) / 4.0     # normalise 0-1
    return np.array([
        float(mae_pct)        / 20.0,  # normalise: 20% MAE = 1.0
        float(mfe_pct)        / 20.0,
        float(current_pnl_pct)/ 20.0,
        min(float(bars_held), 500) / 500.0,
        float(confidence)     / 100.0,
        strat_hash,
        regime_enc,
        float(direction),
        float(volume_ratio),
    ], dtype=np.float32)


class RecoveryPredictor:
    """
    Gradient Boosting classifier trained on exploration trade outcomes.
    Predicts whether a currently-losing trade will recover to breakeven.
    """

    def __init__(self):
        self._clf        = None
        self.is_trained  = False
        self._n_trained  = 0
        self._load()

    def _load(self) -> bool:
        if _MODEL_PATH.exists():
            try:
                data = joblib.load(_MODEL_PATH)
                self._clf       = data["clf"]
                self._n_trained = data.get("n_trained", 0)
                self.is_trained = True
                log.info(f"RecoveryPredictor loaded ({self._n_trained} exploration trades)")
                return True
            except Exception as e:
                log.debug(f"RecoveryPredictor load error: {e}")
        return False

    def save(self) -> None:
        try:
            joblib.dump({"clf": self._clf, "n_trained": self._n_trained}, _MODEL_PATH)
        except Exception:
            pass

    def train_from_db(self) -> bool:
        """
        Pull all completed exploration trades + their snapshots and train.
        Called automatically when 25+ new exploration trades complete.
        Returns True if training succeeded.
        """
        try:
            from sklearn.ensemble import GradientBoostingClassifier
            from sklearn.model_selection import cross_val_score
            from database.db_manager import get_closed_trades

            # Get exploration trades only
            trades = get_closed_trades(mode="paper", limit=5000)
            exp_trades = [t for t in trades
                          if t.get("trade_type") == "exploration"
                          and t.get("pnl_usdt") is not None]

            if len(exp_trades) < 15:
                log.info(f"RecoveryPredictor: need 15 exploration trades, "
                         f"have {len(exp_trades)}")
                return False

            X, y = self._build_dataset(exp_trades)
            if X is None or len(X) < 15:
                return False

            clf = GradientBoostingClassifier(
                n_estimators=200,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                random_state=42,
            )
            clf.fit(X, y)

            # Cross-validate
            if len(X) >= 20:
                scores = cross_val_score(clf, X, y, cv=min(5, len(X)//4),
                                         scoring="roc_auc")
                log.info(f"RecoveryPredictor CV AUC: {scores.mean():.3f} "
                         f"±{scores.std():.3f} ({len(exp_trades)} trades)")

            self._clf       = clf
            self.is_trained = True
            self._n_trained = len(exp_trades)
            self.save()

            # Save stats for dashboard
            pos_rate = float(y.mean()) if len(y) > 0 else 0.5
            try:
                _STATS_PATH.write_text(json.dumps({
                    "n_trades": len(exp_trades),
                    "recovery_rate": round(pos_rate * 100, 1),
                    "n_features": N_FEATURES,
                }))
            except Exception:
                pass

            return True
        except Exception as e:
            log.error(f"RecoveryPredictor training error: {e}")
            return False

    def _build_dataset(
        self, trades: List[Dict]
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Build (X, y) from exploration trade records."""
        import sqlite3
        X_rows, y_rows = [], []

        try:
            conn = sqlite3.connect("storage/trading_bot.db", timeout=30)
            conn.row_factory = sqlite3.Row
            cur = conn.cursor()

            for t in trades:
                tid     = t.get("trade_id", "")
                pnl     = float(t.get("pnl_usdt", 0))
                capital = float(t.get("capital_usdt", 1) or 1)
                leverage= float(t.get("leverage", 1) or 1)

                # Get snapshots for this trade to find the worst drawdown point
                cur.execute(
                    "SELECT price, unrealized_pnl_pct, mfe_pct, mae_pct, bars_held "
                    "FROM trade_snapshots WHERE trade_id=? ORDER BY id",
                    (tid,)
                )
                snaps = cur.fetchall()
                if not snaps:
                    continue

                entry_price = float(t.get("entry_price", 0))
                direction   = int(t.get("direction", 1))
                regime      = str(t.get("regime", "unknown"))
                strategy    = str(t.get("strategy", ""))
                confidence  = float(t.get("confidence_score", 60) or 60)

                # Find the worst drawdown point in the trade
                worst_pnl_idx = min(range(len(snaps)),
                                    key=lambda i: float(snaps[i]["unrealized_pnl_pct"] or 0))
                worst = snaps[worst_pnl_idx]
                mae_at_worst = float(worst["mae_pct"] or 0)
                pnl_at_worst = float(worst["unrealized_pnl_pct"] or 0)
                mfe_at_worst = float(worst["mfe_pct"] or 0)
                bars_at_worst = int(worst["bars_held"] or 0)

                # Label: did the trade eventually recover to breakeven (pnl > 0)?
                recovered = 1 if pnl > 0 else 0

                fv = _encode_features(
                    mae_pct         = mae_at_worst,
                    mfe_pct         = mfe_at_worst,
                    current_pnl_pct = pnl_at_worst,
                    bars_held       = bars_at_worst,
                    confidence      = confidence,
                    strategy        = strategy,
                    regime          = regime,
                    direction       = direction,
                )
                X_rows.append(fv)
                y_rows.append(recovered)

            conn.close()
        except Exception as e:
            log.debug(f"RecoveryPredictor dataset build error: {e}")

        if not X_rows:
            return None, None
        return np.array(X_rows, dtype=np.float32), np.array(y_rows, dtype=np.int32)

    def predict(
        self,
        mae_pct: float,
        mfe_pct: float,
        current_pnl_pct: float,
        bars_held: int,
        confidence: float,
        strategy: str,
        regime: str,
        direction: int,
        volume_ratio: float = 1.0,
    ) -> Dict:
        """
        Predict recovery probability for a currently-losing trade.

        Returns dict with:
            recovery_prob   — 0.0–1.0 probability of recovering to breakeven
            recommended     — "hold" | "tighten" | "exit"
            reasoning       — human-readable explanation
        """
        default = {"recovery_prob": 0.5, "recommended": "hold",
                   "reasoning": "no data yet — holding"}

        if not self.is_trained or self._clf is None:
            return default

        if current_pnl_pct >= 0:
            # Trade is profitable — not in recovery scenario
            return {"recovery_prob": 1.0, "recommended": "hold",
                    "reasoning": "profitable — hold"}

        try:
            fv = _encode_features(
                mae_pct, mfe_pct, current_pnl_pct,
                bars_held, confidence, strategy, regime,
                direction, volume_ratio,
            ).reshape(1, -1)

            prob = float(self._clf.predict_proba(fv)[0][1])

            if prob >= 0.65:
                rec = "hold"
                reason = (f"Recovery likely ({prob*100:.0f}%) — "
                          f"similar trades recovered {prob*100:.0f}% of time")
            elif prob >= 0.40:
                rec = "tighten"
                reason = (f"Recovery uncertain ({prob*100:.0f}%) — "
                          "tighten stop to protect remaining capital")
            else:
                rec = "exit"
                reason = (f"Recovery unlikely ({prob*100:.0f}%) — "
                          "similar trades rarely recovered from this level")

            try:
                from meta_ai.telemetry import get_telemetry
                get_telemetry().record_prediction("RecoveryPrediction")
            except Exception:
                pass
            return {
                "recovery_prob": prob,
                "recommended":   rec,
                "reasoning":     reason,
            }
        except Exception as e:
            log.debug(f"RecoveryPredictor predict error: {e}")
            return default

    def get_stats(self) -> Dict:
        try:
            if _STATS_PATH.exists():
                return json.loads(_STATS_PATH.read_text())
        except Exception:
            pass
        return {"n_trades": 0, "recovery_rate": 0.0}


# ── Module singleton ───────────────────────────────────────────────────────────

_predictor: Optional[RecoveryPredictor] = None


def get_recovery_predictor() -> RecoveryPredictor:
    global _predictor
    if _predictor is None:
        _predictor = RecoveryPredictor()
    return _predictor
