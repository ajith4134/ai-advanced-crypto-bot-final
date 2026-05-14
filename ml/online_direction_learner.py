"""
Online Direction Learner
=========================
A continuously-trained binary classifier that predicts LONG (1) vs SHORT (-1)
direction for every trade signal — replacing the raw weighted vote as the primary
direction arbiter once it has accumulated enough evidence.

Architecture:
  Input features (~80 dims):
    - Direction vote from every strategy (1=LONG, -1=SHORT, 0=no-fire)
    - Vote strength from every strategy (0–1)
    - New signals: orderbook depth, exchange flow, gamma, microstructure OFI
    - Regime (one-hot: bull/bear/high_vol/ranging/unknown)
    - Market features: RSI, entropy, funding rate, ATR%, OI velocity

  Model:
    river.ensemble.AdaptiveRandomForest  — handles concept drift automatically
    Fallback: river.linear_model.LogisticRegression (if ARF unavailable)

  Training signal:
    After each closed trade: 1 if direction was correct (trade won), 0 if wrong

  Promotion phases (conservative — learner earns authority from data):
    Phase 0  (0–199 trades):   shadow only — output logged, not used
    Phase 1  (200–499 trades): 20% weight if rolling accuracy > 40%
    Phase 2  (500–999 trades): 40% weight if rolling accuracy > 45%
    Phase 3  (1000+ trades):   60% weight if rolling accuracy > 50%

  The vote system never drops below 40% weight — the learner supplements,
  not replaces, so a catastrophic cold-start cannot destroy direction quality.

Persistence:
  storage/models/online_direction_learner.pkl  — model state
  storage/models/odl_meta.json                 — trade count, accuracy history
"""
import json
import pickle
import threading
import time
from collections import deque
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from core.logger import get_logger

log = get_logger("online_direction_learner")

_MODEL_PATH = Path("storage/models/online_direction_learner.pkl")
_META_PATH  = Path("storage/models/odl_meta.json")
_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

# ── Promotion thresholds ───────────────────────────────────────────────────────
_PHASE1_TRADES   = 200
_PHASE2_TRADES   = 500
_PHASE3_TRADES   = 1000
_PHASE1_ACC_MIN  = 0.40
_PHASE2_ACC_MIN  = 0.45
_PHASE3_ACC_MIN  = 0.50
_ACC_WINDOW      = 100   # rolling accuracy over last N trades

# ── Strategy name list (for consistent feature ordering) ──────────────────────
_KNOWN_STRATEGIES = [
    "ema_cross_9_21", "ema_cross_21_50", "ema_cross_50_200",
    "triple_ema", "macd_trend", "ichimoku", "supertrend", "adx_trend",
    "parabolic_sar", "donchian_breakout", "vwap_trend", "linreg_trend",
    "rsi_reversion_28_72", "rsi_reversion_25_75", "bb_reversion",
    "zscore_rev_2.0", "zscore_rev_2.5", "vwap_reversion", "keltner_rev",
    "stochastic_rev", "cci_rev", "williams_r_rev",
    "roc_momentum_2.0", "roc_momentum_4.0", "dual_momentum",
    "mfi_divergence", "obv_divergence", "cvd_momentum",
    "volume_surge_2.5", "volume_surge_4.0",
    "atr_breakout_2.0", "atr_breakout_3.0", "range_breakout_20",
    "range_breakout_10", "bb_squeeze", "sr_breakout",
    "volume_breakout_15", "volume_breakout_30", "opening_range",
    "ob_imbalance_0.2", "ob_imbalance_0.35", "funding_rate_strat",
    "ls_ratio", "oi_divergence",
    "candlestick_pattern", "chart_pattern", "harmonic_pattern",
    "elliott_wave", "wyckoff_phase",
    "kalman_trend", "wavelet_trend", "fourier_cycle", "hurst_exp",
    "fear_greed", "sentiment_momentum", "onchain_signal",
    "ict_smart_money", "vol_surface",
    # Extra voters
    "ml_ensemble", "onchain_adv", "options_bias", "cross_ex_ob",
    "cx_basis", "tick_cvd", "pairs_trade", "funding_arb",
    "symbolic_formula", "ob_depth", "exchange_flow",
    "gamma_amplify", "microstructure_ofi",
]

_REGIMES = ["bull", "bear", "high_volatility", "ranging", "recovery", "unknown"]


def _build_feature_vector(
    long_votes:    Dict[str, float],
    short_votes:   Dict[str, float],
    signal_scores: Dict[str, float],
    regime:        str,
    market:        Dict,
) -> Dict[str, float]:
    """
    Build a river-compatible feature dict (sparse — only fired keys included).
    river's LogisticRegression handles sparse dicts natively — no fixed-length needed.

    Features:
      dir_{strategy}   — direction vote: +1, -1 per firing strategy
      str_{strategy}   — vote strength: 0–1 per firing strategy
      regime_{r}       — one-hot regime flag
      rsi, entropy, funding, atr_pct, oi_vel, confidence — market scalars
      long_total       — sum of all long vote weights
      short_total      — sum of all short vote weights
      vote_margin      — (long - short) / (long + short + 1e-6)
    """
    features: Dict[str, float] = {}

    for key, weight in long_votes.items():
        safe = key.replace("-", "_").replace(".", "_")[:30]
        features[f"dir_{safe}"] = 1.0
        features[f"str_{safe}"] = float(weight)

    for key, weight in short_votes.items():
        safe = key.replace("-", "_").replace(".", "_")[:30]
        features[f"dir_{safe}"] = -1.0
        features[f"str_{safe}"] = float(weight)

    # Regime one-hot
    r_lower = str(regime or "unknown").lower()
    for r in _REGIMES:
        features[f"regime_{r}"] = 1.0 if r in r_lower else 0.0

    # Market scalars
    features["rsi"]        = float(market.get("rsi", 50.0)) / 100.0
    features["entropy"]    = float(market.get("entropy", 0.5))
    features["funding"]    = float(np.clip(market.get("funding_rate", 0.0) * 1000, -1, 1))
    features["atr_pct"]    = float(np.clip(market.get("atr_pct", 0.01) * 10, 0, 1))
    features["oi_vel"]     = float(np.clip(market.get("oi_velocity", 0.0) * 100, -1, 1))
    features["confidence"] = float(market.get("confidence", 60.0)) / 100.0

    # Aggregate vote signals
    lt = sum(long_votes.values())
    st = sum(short_votes.values())
    features["long_total"]   = float(lt)
    features["short_total"]  = float(st)
    features["vote_margin"]  = float((lt - st) / (lt + st + 1e-6))

    return features


class OnlineDirectionLearner:
    """Continuously-trained direction classifier. Use get_direction_learner()."""

    def __init__(self):
        self._lock          = threading.Lock()
        self._model         = None
        self._trade_count   = 0
        self._correct_count = 0
        self._rolling       = deque(maxlen=_ACC_WINDOW)
        self._phase         = 0
        self._enabled       = True
        self._load()
        self._init_model()

    # ── Model lifecycle ────────────────────────────────────────────────────────

    def _init_model(self) -> None:
        if self._model is not None:
            return
        # Online logistic regression — lightweight, updates instantly per trade
        try:
            from river.linear_model import LogisticRegression
            from river.optim import SGD
            self._model = LogisticRegression(optimizer=SGD(lr=0.005))
            log.info("[ODL] LogisticRegression initialised")
        except Exception as _e:
            log.error(f"[ODL] Model init failed: {_e}")
            self._model = None

    # ── Prediction ─────────────────────────────────────────────────────────────

    def predict(
        self,
        long_votes:    Dict[str, float],
        short_votes:   Dict[str, float],
        signal_scores: Dict[str, float],
        regime:        str,
        market:        Dict,
    ) -> Tuple[int, float, float]:
        """
        Returns (direction, prob_long, learner_weight).
        direction: 1=LONG, -1=SHORT, 0=abstain
        prob_long: probability 0–1 that LONG is correct
        learner_weight: current authority weight (0 = shadow, up to 0.6)
        """
        if not self._enabled or self._model is None:
            return 0, 0.5, 0.0

        try:
            x      = _build_feature_vector(long_votes, short_votes,
                                           signal_scores, regime, market)
            probs  = self._model.predict_proba_one(x)
            p_long = float(probs.get(True, probs.get(1, 0.5)))
            direction = 1 if p_long > 0.52 else (-1 if p_long < 0.48 else 0)
            weight = self._current_weight()
            return direction, p_long, weight
        except Exception as _e:
            log.debug(f"[ODL] predict error: {_e}")
            return 0, 0.5, 0.0

    # ── Training ────────────────────────────────────────────────────────────────

    def update(
        self,
        long_votes:    Dict[str, float],
        short_votes:   Dict[str, float],
        signal_scores: Dict[str, float],
        regime:        str,
        market:        Dict,
        actual_direction: int,   # 1 if LONG was correct, -1 if SHORT was correct
        won:           bool,
    ) -> None:
        """
        Called after every closed trade. actual_direction = the direction
        that would have been profitable (1=LONG, -1=SHORT).
        """
        if not self._enabled or self._model is None:
            return
        try:
            x = _build_feature_vector(long_votes, short_votes,
                                      signal_scores, regime, market)
            # Label: True if LONG was correct direction, False if SHORT
            y = (actual_direction == 1)

            # Predict BEFORE update (for accuracy tracking)
            try:
                probs   = self._model.predict_proba_one(x)
                p_long  = float(probs.get(True, probs.get(1, 0.5)))
                pred    = p_long > 0.50
                correct = int(pred == y)
            except Exception:
                correct = 0

            self._model.learn_one(x, y)

            with self._lock:
                self._trade_count   += 1
                self._correct_count += correct
                self._rolling.append(correct)
                self._phase = self._compute_phase()

            if self._trade_count % 50 == 0:
                acc = self.rolling_accuracy()
                log.info(
                    f"[ODL] trades={self._trade_count} phase={self._phase} "
                    f"rolling_acc={acc:.1%} weight={self._current_weight():.2f}"
                )
                self._save()

        except Exception as _e:
            log.debug(f"[ODL] update error: {_e}")

    # ── Phase / weight ──────────────────────────────────────────────────────────

    def _compute_phase(self) -> int:
        n   = self._trade_count
        acc = self.rolling_accuracy()
        if   n >= _PHASE3_TRADES and acc >= _PHASE3_ACC_MIN: return 3
        elif n >= _PHASE2_TRADES and acc >= _PHASE2_ACC_MIN: return 2
        elif n >= _PHASE1_TRADES and acc >= _PHASE1_ACC_MIN: return 1
        else:                                                  return 0

    def _current_weight(self) -> float:
        """Learner authority weight: 0 (shadow) → max 0.60."""
        return {0: 0.0, 1: 0.20, 2: 0.40, 3: 0.60}.get(self._phase, 0.0)

    def rolling_accuracy(self) -> float:
        with self._lock:
            r = list(self._rolling)
        return float(sum(r) / len(r)) if r else 0.0

    def get_status(self) -> Dict:
        return {
            "trade_count":     self._trade_count,
            "phase":           self._phase,
            "learner_weight":  self._current_weight(),
            "rolling_accuracy": round(self.rolling_accuracy(), 4),
            "enabled":         self._enabled,
        }

    # ── Persistence ─────────────────────────────────────────────────────────────

    def _save(self) -> None:
        try:
            with open(_MODEL_PATH, "wb") as f:
                pickle.dump(self._model, f)
            meta = {
                "trade_count":   self._trade_count,
                "correct_count": self._correct_count,
                "phase":         self._phase,
                "rolling":       list(self._rolling),
                "saved_at":      time.time(),
            }
            with open(_META_PATH, "w") as f:
                json.dump(meta, f, indent=2)
        except Exception as _e:
            log.debug(f"[ODL] save error: {_e}")

    def _load(self) -> None:
        try:
            if _MODEL_PATH.exists():
                with open(_MODEL_PATH, "rb") as f:
                    self._model = pickle.load(f)
                log.info("[ODL] model loaded from disk")
            if _META_PATH.exists():
                with open(_META_PATH) as f:
                    meta = json.load(f)
                self._trade_count   = int(meta.get("trade_count", 0))
                self._correct_count = int(meta.get("correct_count", 0))
                self._phase         = int(meta.get("phase", 0))
                for v in meta.get("rolling", []):
                    self._rolling.append(int(v))
                log.info(
                    f"[ODL] meta loaded — trades={self._trade_count} "
                    f"phase={self._phase} acc={self.rolling_accuracy():.1%}"
                )
        except Exception as _e:
            log.debug(f"[ODL] load error: {_e}")


# ── Singleton ──────────────────────────────────────────────────────────────────

_instance: Optional[OnlineDirectionLearner] = None
_inst_lock = threading.Lock()


def get_direction_learner() -> OnlineDirectionLearner:
    global _instance
    if _instance is None:
        with _inst_lock:
            if _instance is None:
                _instance = OnlineDirectionLearner()
    return _instance
