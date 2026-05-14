"""
Signal Ranker — Outcome-Based Expected Value Scorer

Converts the binary "pass/fail" gate system into a continuous EV ranking.
Every signal gets an Expected Value (EV) score from 0–100 combining:

  1. ML confidence (how certain the ensemble is)         weight 0.30
  2. Trade DNA score (does it match past winner profile)  weight 0.20
  3. Symbol bandit mean WR (learned from closed trades)   weight 0.20
  4. MetaFail health (inverse P(failure) for strategy)    weight 0.15
  5. DirBias quality (is this direction historically clean) weight 0.15

Instead of binary gate blocks, the EV score determines:
  ≥ 60   → trade at full size (good opportunity)
  45–59  → trade at 70% size (marginal, but don't block)
  30–44  → trade at 40% size (weak — mostly for data collection)
  < 30   → trade at 10% minimum (very weak — pure exploration/data)

The EV threshold adapts based on current open trade slots:
  - When many slots available → lower threshold (accept more trades)
  - When slots nearly full   → higher threshold (only take best signals)

This implements Suggestion 5: filters become ranking signals, not vetoes.
The bot always trades something — the question is how much size.

Integration:
  paper_trader calls compute_ev_score() after all gates, before sizing.
  The returned size_mult replaces the gate-based reject/return pattern for
  the rare case where every gate approved but EV is still low.
"""

import json
import math
import threading
import time
from collections import deque
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from core.logger import get_logger

log = get_logger("signal_ranker")

_STATE_PATH = Path("storage/signal_ranker.json")
_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)

_HISTORY_MAXLEN = 500  # EV score history for baseline calculation
_MIN_HISTORY    = 20   # minimum scores before adaptive threshold activates

# Fixed weights summing to 1.0
# Weights now include contextual WR from WinnerPatternMiner (Engine 1)
_W_CONFIDENCE = 0.25
_W_DNA        = 0.18
_W_BANDIT     = 0.17
_W_METAFAIL   = 0.15
_W_DIRBIAS    = 0.12
_W_CONTEXT_WR = 0.13   # WinnerPatternMiner contextual win rate


class SignalRanker:
    """Singleton. Use get_signal_ranker()."""

    def __init__(self):
        self._lock          = threading.Lock()
        self._ev_history:   deque = deque(maxlen=_HISTORY_MAXLEN)
        self._outcome_pairs: deque = deque(maxlen=_HISTORY_MAXLEN)  # (ev_score, won)
        self._last_save     = 0.0
        self._load_state()

    # ── Public API ─────────────────────────────────────────────────────────────

    def compute_ev_score(self,
                         confidence: float,
                         dna_score:  float = 60.0,
                         symbol:     str   = "",
                         direction:  int   = 0,
                         strategy:   str   = "",
                         regime:     str   = "unknown",
                         meta_fail_p: float = 0.0,
                         dir_bias_ratio: float = 1.0,
                         context_wr: float = -1.0) -> Dict:
        """
        Compute a 0–100 EV score for this signal and return sizing guidance.

        Parameters:
          confidence    — ML ensemble confidence % (0–100)
          dna_score     — TradeDNA score (0–100)
          symbol        — for symbol bandit lookup
          direction     — 1=LONG, -1=SHORT for bandit lookup
          strategy      — for meta-failure P lookup
          regime        — current regime
          meta_fail_p   — P(strategy failure) from MetaFailPredictor (0–1)
          dir_bias_ratio— LONG/SHORT quality ratio from DirBias (1.0 = neutral)

        Returns dict with:
          ev_score    float 0–100
          size_mult   float  (0.10 to 1.0)
          tier        str    "strong" | "marginal" | "weak" | "minimal"
          reasoning   str
        """
        # ── Component scores (each normalised to 0–1) ──────────────────────────
        conf_score = max(0.0, min(1.0, (confidence - 45.0) / 55.0))   # 45%→0, 100%→1

        dna_norm   = max(0.0, min(1.0, dna_score / 100.0))

        bandit_score = 0.5   # neutral default
        if symbol:
            try:
                from trading.symbol_bandit import get_symbol_bandit
                bandit_score = get_symbol_bandit().get_mean_score(symbol, direction)
            except Exception:
                pass
        bandit_norm = float(np.clip(bandit_score, 0.0, 1.0))

        # MetaFail: healthy (p=0) → 1.0, failing (p=1) → 0.0
        metafail_norm = max(0.0, 1.0 - meta_fail_p)

        # DirBias: ratio 1.0 (neutral) → 0.5, ratio 2.0+ (strong favour) → 1.0
        if direction == 1:
            dirbias_norm = float(np.clip(math.log(dir_bias_ratio + 0.01) / math.log(4), -1, 1))
        else:
            dirbias_norm = float(np.clip(-math.log(dir_bias_ratio + 0.01) / math.log(4), -1, 1))
        dirbias_norm = (dirbias_norm + 1.0) / 2.0   # rescale −1..1 → 0..1

        # ContextualWR: from WinnerPatternMiner (Engine 1)
        # Normalise: overall_WR (e.g. 0.17) → 0.5 neutral; 0.0 → 0.0; 0.50 → 1.0
        if context_wr < 0:
            # Not provided — look up live
            try:
                from ml.winner_pattern_miner import get_winner_pattern_miner
                context_wr = get_winner_pattern_miner().get_contextual_wr(
                    strategy=strategy, regime=regime,
                    direction=direction, confidence=confidence,
                )
            except Exception:
                context_wr = 0.50   # neutral fallback
        contextwr_norm = float(np.clip(context_wr * 2.0, 0.0, 1.0))

        # ── Weighted EV score ──────────────────────────────────────────────────
        ev_raw = (
            _W_CONFIDENCE * conf_score    +
            _W_DNA        * dna_norm      +
            _W_BANDIT     * bandit_norm   +
            _W_METAFAIL   * metafail_norm +
            _W_DIRBIAS    * dirbias_norm  +
            _W_CONTEXT_WR * contextwr_norm
        )
        ev_score = float(np.clip(ev_raw * 100, 0, 100))

        # Record for baseline tracking
        with self._lock:
            self._ev_history.append(ev_score)

        # ── Tier and size multiplier ───────────────────────────────────────────
        if ev_score >= 60:
            tier = "strong";   size_mult = 1.00
        elif ev_score >= 45:
            tier = "marginal"; size_mult = 0.70
        elif ev_score >= 30:
            tier = "weak";     size_mult = 0.40
        else:
            tier = "minimal";  size_mult = 0.10

        components = {
            "confidence": round(conf_score, 3),
            "dna":        round(dna_norm, 3),
            "bandit":     round(bandit_norm, 3),
            "metafail":   round(metafail_norm, 3),
            "dirbias":    round(dirbias_norm, 3),
            "context_wr": round(contextwr_norm, 3),
        }
        reasoning = (f"EV={ev_score:.1f} tier={tier} "
                     f"conf={confidence:.0f}% dna={dna_score:.0f} "
                     f"bandit={bandit_norm:.2f} mf={meta_fail_p:.2f} "
                     f"bias={dir_bias_ratio:.2f}")

        self._maybe_save()
        return {
            "ev_score":   ev_score,
            "size_mult":  size_mult,
            "tier":       tier,
            "components": components,
            "reasoning":  reasoning,
        }

    def record_outcome(self, ev_score: float, won: bool) -> None:
        """Feed closed trade outcome back to calibrate the ranker."""
        with self._lock:
            self._outcome_pairs.append((ev_score, won))
        self._maybe_save()

    def get_ev_win_rate_correlation(self) -> Optional[float]:
        """
        Returns Pearson correlation between EV score and win outcome.
        Positive = ranker is correctly identifying winners.
        None if insufficient data.
        """
        with self._lock:
            pairs = list(self._outcome_pairs)
        if len(pairs) < _MIN_HISTORY:
            return None
        evs  = np.array([p[0] for p in pairs])
        wins = np.array([float(p[1]) for p in pairs])
        if evs.std() < 1e-6:
            return 0.0
        return float(np.corrcoef(evs, wins)[0, 1])

    def get_stats(self) -> Dict:
        with self._lock:
            h = list(self._ev_history)
            p = list(self._outcome_pairs)
        corr = self.get_ev_win_rate_correlation()
        return {
            "n_scored":         len(h),
            "n_with_outcomes":  len(p),
            "avg_ev_score":     round(float(np.mean(h)), 1) if h else 0.0,
            "p50_ev":           round(float(np.percentile(h, 50)), 1) if h else 0.0,
            "ev_win_correlation": round(corr, 3) if corr is not None else None,
            "tiers": {
                "strong":   sum(1 for s in h if s >= 60),
                "marginal": sum(1 for s in h if 45 <= s < 60),
                "weak":     sum(1 for s in h if 30 <= s < 45),
                "minimal":  sum(1 for s in h if s < 30),
            },
        }

    # ── Internal ───────────────────────────────────────────────────────────────

    def _maybe_save(self) -> None:
        if time.time() - self._last_save > 300:  # save every 5 min
            threading.Thread(target=self._save_state, daemon=True).start()
            self._last_save = time.time()

    def _save_state(self) -> None:
        try:
            with self._lock:
                payload = {
                    "saved_at":       time.time(),
                    "ev_history":     list(self._ev_history),
                    "outcome_pairs":  list(self._outcome_pairs),
                }
            with open(_STATE_PATH, "w") as fp:
                json.dump(payload, fp)
        except Exception as _e:
            log.debug(f"[SignalRanker] save failed: {_e}")

    def _load_state(self) -> None:
        try:
            if not _STATE_PATH.exists():
                return
            with open(_STATE_PATH) as fp:
                payload = json.load(fp)
            with self._lock:
                self._ev_history.extend(payload.get("ev_history", []))
                self._outcome_pairs.extend(
                    [tuple(p) for p in payload.get("outcome_pairs", [])]
                )
            log.info(f"[SignalRanker] loaded — "
                     f"{len(self._ev_history)} scores, "
                     f"{len(self._outcome_pairs)} outcome pairs")
        except Exception as _e:
            log.debug(f"[SignalRanker] load failed: {_e}")


# ── Singleton ──────────────────────────────────────────────────────────────────

_instance: Optional[SignalRanker] = None
_inst_lock = threading.Lock()


def get_signal_ranker() -> SignalRanker:
    global _instance
    if _instance is None:
        with _inst_lock:
            if _instance is None:
                _instance = SignalRanker()
    return _instance
