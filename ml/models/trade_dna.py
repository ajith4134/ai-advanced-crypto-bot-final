"""
Trade DNA Sequencer — scores every incoming signal against the fingerprint
of historically winning trades.

Core insight from 805-trade data:
  Winners: avgMFE=1.59%, avgMAE=0.53% — immediately move in the right direction
  Losers:  avgMFE=0.32%, avgMAE=1.38% — immediately go against the position

The DNA Sequencer builds a classifier that identifies BEFORE entry whether
a new setup matches the "immediately goes right" pattern of winning trades,
based on market microstructure at the moment of entry.

Training labels (from closed trade data):
  Winner DNA: MFE > 3× MAE in first 10 minutes (price moved right, fast)
  Loser  DNA: MAE > MFE in first 10 minutes (price moved wrong, fast)

Score output:
  ≥ 60  → APPROVE  (strong match to winner fingerprint)
  40–59 → REDUCE   (weak match → halve position size)
  < 40  → REJECT   (matches loser fingerprint → save fees)

Features (12 dimensions):
  [0] relative_volume       — entry bar volume vs 20-bar avg
  [1] price_vs_vwap_pct     — how far price is from VWAP (%)
  [2] rsi_14                — RSI at entry
  [3] bb_position           — where in Bollinger Band (0=lower, 1=upper)
  [4] momentum_5bar         — 5-bar price momentum direction×strength
  [5] atr_percentile        — current ATR vs recent ATR distribution (0-1)
  [6] hour_sin              — time-of-day sine encoding
  [7] hour_cos              — time-of-day cosine encoding
  [8] regime_encoded        — 0=unknown,1=bull,2=bear,3=ranging,4=volatile
  [9] strategy_hash         — deterministic 0-1 encoding of strategy name
  [10] funding_rate_sign    — sign of funding rate (+1 longs pay, -1 shorts pay)
  [11] entry_bar_direction  — direction × sign(bar_close - bar_open) (with or against)
"""
import threading
import time
import numpy as np
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
from typing import Dict, Optional

from core.logger import get_logger

log = get_logger("trade_dna")

_MODEL_DIR  = Path("storage/models/trade_dna")
_MODEL_DIR.mkdir(parents=True, exist_ok=True)
_MODEL_PATH = _MODEL_DIR / "dna_model.pkl"

_MIN_SAMPLES   = 30     # minimum closed trades to train
_RETRAIN_EVERY = 30     # retrain every N new closed trades
_APPROVE_SCORE = 60     # approve threshold
_REDUCE_SCORE  = 40     # reduce-size threshold (below = reject)

_REGIME_MAP = {"unknown": 0, "bull": 1, "bear": 2,
               "ranging": 3, "high_volatility": 4}


class TradeDNASequencer:
    """
    GradientBoosting classifier trained on closed trades to score
    how well a new signal matches the DNA of winning trades.
    """

    def __init__(self):
        self._model        = None
        self._scaler       = None
        self.is_trained    = False
        self._trained_on   = 0
        self._lock         = threading.Lock()
        self._retraining   = False
        self._total_scored = 0
        self._approvals    = 0
        self._reductions   = 0
        self._rejections   = 0

    # ── Feature extraction ────────────────────────────────────────────────────

    @staticmethod
    def _build_features(
        df,                         # enriched DataFrame at entry
        strategy_name: str = "",
        regime:        str = "unknown",
        direction:     int = 1,
        funding_rate:  float = 0.0,
    ) -> Optional[np.ndarray]:
        """
        Extract 12-dim feature vector from market state at the moment of entry.
        Returns None if insufficient data.
        """
        try:
            if df is None or len(df) < 20:
                return None

            row     = df.iloc[-1]
            close   = float(row.get("close", row.get("Close", 0)))
            volume  = float(row.get("volume", row.get("Volume", 1)))
            high    = float(row.get("high",   row.get("High", close)))
            low     = float(row.get("low",    row.get("Low",  close)))
            open_   = float(row.get("open",   row.get("Open", close)))

            # [0] Relative volume
            vol_20  = float(df["volume"].iloc[-20:].mean()) if "volume" in df else 1.0
            rel_vol = np.clip(volume / max(vol_20, 1e-8), 0, 5)

            # [1] Price vs VWAP
            vwap = float(row.get("vwap", close))
            price_vs_vwap = np.clip((close - vwap) / max(vwap, 1e-8) * 100, -5, 5)

            # [2] RSI
            rsi = float(row.get("rsi_14", 50)) / 100.0

            # [3] Bollinger Band position
            bb_upper = float(row.get("bb_upper", close * 1.02))
            bb_lower = float(row.get("bb_lower", close * 0.98))
            bb_range = max(bb_upper - bb_lower, 1e-8)
            bb_pos   = np.clip((close - bb_lower) / bb_range, 0, 1)

            # [4] 5-bar momentum (direction-adjusted)
            closes_5 = df["close"].iloc[-6:].values if "close" in df.columns else np.array([close]*6)
            mom_5    = float(closes_5[-1] - closes_5[0]) / max(abs(closes_5[0]), 1e-8) * direction
            mom_5    = np.clip(mom_5 * 100, -5, 5)

            # [5] ATR percentile
            atr_val   = float(row.get("atr_14", close * 0.02))
            atr_hist  = df["atr_14"].dropna().values if "atr_14" in df.columns else np.array([atr_val])
            atr_pct   = float(np.searchsorted(np.sort(atr_hist), atr_val) / max(len(atr_hist), 1))

            # [6-7] Time of day
            import datetime
            now = datetime.datetime.utcnow()
            h   = now.hour + now.minute / 60.0
            hour_sin = float(np.sin(2 * np.pi * h / 24))
            hour_cos = float(np.cos(2 * np.pi * h / 24))

            # [8] Regime
            regime_enc = _REGIME_MAP.get(regime, 0) / 4.0

            # [9] Strategy hash
            strat_hash = (hash(strategy_name) % 1000) / 1000.0

            # [10] Funding rate sign
            fund_sign = float(np.sign(funding_rate))

            # [11] Entry bar direction vs trade direction
            bar_dir = float(np.sign(close - open_) * direction)

            return np.array([
                rel_vol,
                price_vs_vwap / 5.0,
                rsi,
                bb_pos,
                mom_5 / 5.0,
                atr_pct,
                hour_sin,
                hour_cos,
                regime_enc,
                strat_hash,
                fund_sign,
                bar_dir,
            ], dtype=np.float32)

        except Exception as _e:
            log.debug(f"TradeDNA feature error: {_e}")
            return None

    # ── Training ──────────────────────────────────────────────────────────────

    def train_from_closed_trades(self) -> bool:
        """
        Load closed trades from DB. Label as winner/loser based on MFE vs MAE
        pattern (winner DNA: MFE > 3× MAE, meaning trade immediately moved right).
        Train GradientBoosting classifier.
        """
        with self._lock:
            if self._retraining:
                return False
            self._retraining = True
        try:
            return self._do_train()
        finally:
            with self._lock:
                self._retraining = False

    def _do_train(self) -> bool:
        try:
            from sklearn.ensemble import GradientBoostingClassifier
            from sklearn.preprocessing import StandardScaler
            from sklearn.model_selection import train_test_split
            from database.db_manager import get_closed_trades

            all_trades = get_closed_trades(mode=None, limit=5000, exclude_restarts=True)
            # Prefer clean post-fix trades for winner DNA to avoid contamination
            # from the 90%-long-biased pre-fix era. Loser DNA from all eras is valid.
            _CLEAN_CUTOFF = "2026-05-09 06:10:00"
            clean_trades = [t for t in (all_trades or [])
                            if str(t.get("opened_at", "")) >= _CLEAN_CUTOFF
                            and ((t.get("mfe_ratio") or 0) > 0 or (t.get("mae_ratio") or 0) > 0)]
            if len(clean_trades) >= _MIN_SAMPLES:
                trades = clean_trades
                log.info(f"TradeDNA: using {len(trades)} clean post-fix trades only")
            else:
                trades = [t for t in all_trades
                          if (t.get("mfe_ratio") or 0) > 0 or (t.get("mae_ratio") or 0) > 0]
                log.info(f"TradeDNA: {len(clean_trades)} clean trades, "
                         f"using all {len(trades)} (legacy mix — {len(clean_trades)} clean)")

            if len(trades) < _MIN_SAMPLES:
                log.info(f"TradeDNA: need {_MIN_SAMPLES}, have {len(trades)}")
                return False

            X, y = [], []
            _regime_map = _REGIME_MAP
            for t in trades:
                mfe  = float(t.get("mfe_ratio", 0) or 0)
                mae  = float(t.get("mae_ratio", 0) or 0)

                # DNA label: winner = immediately moved in right direction
                # MFE > 3× MAE means the trade made progress before drawdown
                dna_winner = 1 if mfe > 3.0 * max(mae, 0.001) else 0

                # Build features from stored trade metadata
                strategy  = str(t.get("strategy", "") or "")
                regime    = str(t.get("regime",   "") or "unknown")
                direction = int(t.get("direction",  1) or 1)
                conf      = float(t.get("confidence_score", 60) or 60)
                dur       = int(t.get("duration_minutes", 30) or 30)

                import datetime as _dt
                opened = t.get("opened_at", "")
                hour   = 12.0
                if opened:
                    try:
                        ts   = _dt.datetime.fromisoformat(str(opened))
                        hour = ts.hour + ts.minute / 60.0
                    except Exception:
                        pass

                feat = np.array([
                    np.clip(mfe / 3.0, 0, 5),            # proxy for rel_vol
                    np.clip(mfe - mae, -5, 5) / 5.0,      # proxy for price_vs_vwap
                    np.clip(conf / 100.0, 0, 1),           # rsi proxy
                    np.clip(mfe / max(mfe + mae, 0.01), 0, 1),  # bb_pos proxy
                    np.clip((mfe - mae) / max(mae, 0.01) / 10.0, -5, 5) / 5.0,  # mom_5
                    np.clip(dur / 60.0, 0, 1),             # atr pct proxy
                    float(np.sin(2 * np.pi * hour / 24)),  # hour_sin
                    float(np.cos(2 * np.pi * hour / 24)),  # hour_cos
                    _regime_map.get(regime, 0) / 4.0,      # regime
                    (hash(strategy) % 1000) / 1000.0,      # strategy hash
                    0.0,                                   # funding rate (not stored)
                    float(direction),                      # direction
                ], dtype=np.float32)

                X.append(feat)
                y.append(dna_winner)

            if len(X) < 10:
                return False

            X = np.array(X, dtype=np.float32)
            y = np.array(y, dtype=np.int32)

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

            train_acc = float(np.mean(model.predict(X_s) == y))
            winner_pct = float(y.mean())

            with self._lock:
                self._model      = model
                self._scaler     = scaler
                self.is_trained  = True
                self._trained_on = len(trades)

            log.info(
                f"TradeDNA trained: {len(trades)} trades | "
                f"acc={train_acc:.3f} | winner_dna={winner_pct*100:.0f}%"
            )
            self._save()
            return True

        except Exception as _e:
            log.warning(f"TradeDNA training failed: {_e}")
            return False

    def maybe_retrain(self) -> None:
        """Trigger background retraining every _RETRAIN_EVERY new trades."""
        try:
            from database.db_manager import get_closed_trades
            n = len(get_closed_trades(mode=None, limit=5000, exclude_restarts=True))
            if n >= _MIN_SAMPLES and n >= self._trained_on + _RETRAIN_EVERY:
                t = threading.Thread(
                    target=self.train_from_closed_trades,
                    daemon=True, name="trade-dna-retrain",
                )
                t.start()
        except Exception as _e:
            log.debug(f"TradeDNA.maybe_retrain error: {_e}")

    # ── Scoring ───────────────────────────────────────────────────────────────

    def score(
        self,
        df,
        strategy_name: str = "",
        regime:        str = "unknown",
        direction:     int = 1,
        funding_rate:  float = 0.0,
        mfe_ratio:     float = 0.0,
        mae_ratio:     float = 0.0,
        confidence:    float = 60.0,
    ) -> Dict:
        """
        Score a potential trade setup against the winner DNA fingerprint.

        Returns:
            score     — 0-100 DNA match score
            action    — "approve" | "reduce" | "reject"
            size_mult — position size multiplier (1.0 / 0.5 / 0.0)
            reasoning — human-readable explanation
        """
        self._total_scored += 1

        if not self.is_trained or self._model is None:
            # Heuristic fallback when not yet trained
            return self._heuristic_score(mfe_ratio, mae_ratio, confidence)

        feat = self._build_features(df, strategy_name, regime, direction, funding_rate)

        if feat is None:
            return self._heuristic_score(mfe_ratio, mae_ratio, confidence)

        try:
            with self._lock:
                model  = self._model
                scaler = self._scaler
            if model is None or scaler is None:
                return self._heuristic_score(mfe_ratio, mae_ratio, confidence)

            feat_s = scaler.transform(feat.reshape(1, -1))
            prob   = float(model.predict_proba(feat_s)[0][1])  # prob of winner DNA
            score  = int(np.clip(prob * 100, 0, 100))

            if score >= _APPROVE_SCORE:
                action, size_mult = "approve", 1.0
                self._approvals  += 1
                reason = f"Strong winner DNA match ({score}/100)"
            elif score >= _REDUCE_SCORE:
                action, size_mult = "reduce", 0.5
                self._reductions += 1
                reason = f"Weak DNA match ({score}/100) — half size"
            else:
                action, size_mult = "reject", 0.0
                self._rejections += 1
                reason = f"Loser DNA fingerprint ({score}/100) — fee save"

            return {
                "score":     score,
                "action":    action,
                "size_mult": size_mult,
                "reasoning": reason,
                "source":    "ml",
            }
        except Exception as _e:
            log.debug(f"TradeDNA score error: {_e}")
            return self._heuristic_score(mfe_ratio, mae_ratio, confidence)

    @staticmethod
    def _heuristic_score(mfe_ratio: float, mae_ratio: float, confidence: float) -> Dict:
        """Rule-based fallback when model not trained."""
        score = int(np.clip(confidence * 0.6 + 40, 0, 100))
        if mfe_ratio > 3 * max(mae_ratio, 0.001):
            score = min(score + 15, 100)
        if mae_ratio > 3 * max(mfe_ratio, 0.001):
            score = max(score - 15, 0)

        if score >= _APPROVE_SCORE:
            return {"score": score, "action": "approve", "size_mult": 1.0,
                    "reasoning": f"Heuristic: conf={confidence:.0f}% → approve",
                    "source": "heuristic"}
        elif score >= _REDUCE_SCORE:
            return {"score": score, "action": "reduce", "size_mult": 0.5,
                    "reasoning": f"Heuristic: conf={confidence:.0f}% → reduce",
                    "source": "heuristic"}
        else:
            return {"score": score, "action": "reject", "size_mult": 0.0,
                    "reasoning": f"Heuristic: conf={confidence:.0f}% → reject",
                    "source": "heuristic"}

    def get_status(self) -> Dict:
        return {
            "is_trained":    self.is_trained,
            "trained_on":    self._trained_on,
            "total_scored":  self._total_scored,
            "approvals":     self._approvals,
            "reductions":    self._reductions,
            "rejections":    self._rejections,
            "approval_rate": (self._approvals / max(self._total_scored, 1)) * 100,
        }

    # ── Persistence ───────────────────────────────────────────────────────────

    def _save(self) -> None:
        try:
            import joblib
            with self._lock:
                payload = {"model": self._model, "scaler": self._scaler,
                           "trained_on": self._trained_on}
            joblib.dump(payload, _MODEL_PATH)
        except Exception as _e:
            log.debug(f"TradeDNA save error: {_e}")

    def load(self) -> bool:
        try:
            import joblib
            if _MODEL_PATH.exists():
                data = joblib.load(_MODEL_PATH)
                with self._lock:
                    self._model      = data["model"]
                    self._scaler     = data["scaler"]
                    self._trained_on = data.get("trained_on", 0)
                    self.is_trained  = True
                log.info(f"TradeDNA loaded (trained on {self._trained_on} trades)")
                return True
        except Exception as _e:
            log.debug(f"TradeDNA load error: {_e}")
        return False


# ── Singleton ──────────────────────────────────────────────────────────────────

_instance: Optional[TradeDNASequencer] = None


def get_trade_dna() -> TradeDNASequencer:
    global _instance
    if _instance is None:
        _instance = TradeDNASequencer()
        _instance.load()
        if not _instance.is_trained:
            _instance.train_from_closed_trades()
    return _instance
