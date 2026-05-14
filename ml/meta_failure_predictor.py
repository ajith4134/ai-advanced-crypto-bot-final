"""
Meta-Failure Predictor  (Gen-6 intelligence)

Predicts WHEN a strategy is about to stop working — before the StrategyCoroner's
20-trade threshold triggers.

The Coroner suspends after WR drops below 42% over 20 trades (reactive).
This module monitors the TREND of performance and warns while WR is still
above 42% but heading there.

Four signals are combined into a single P(failure) score:

  Signal 1 — Win-Rate Slope (weight 0.40)
    Split last 20 outcomes into 4 groups of 5.  Compute WR per group.
    Fit a linear slope.  Steep negative = rapidly declining performance.

  Signal 2 — MFE/MAE Quality Drift (weight 0.25)
    Track last 15 trade MFE/MAE ratios.  Declining ratio = trades are
    yielding less profit per unit of risk — a structural edge decay signal.

  Signal 3 — Regime Mismatch (weight 0.20)
    Build a per-strategy regime→WR map from all historical closed trades.
    Identify "bad" regimes (WR < 35%).  Score = fraction of recent 10 trades
    that happened in a "bad" regime for this strategy.

  Signal 4 — Confidence Calibration Decay (weight 0.15)
    In a healthy model, higher confidence → higher WR.  Measure this
    correlation over last 20 trades.  If high-confidence trades start losing
    at the same rate as low-confidence trades, the model is miscalibrated.

P(failure) Thresholds → Action:
  < 0.40  healthy            size_mult = 1.0, no penalty
  0.40-0.55  watch           size_mult = 0.85, conf −2 %
  0.55-0.70  warning         size_mult = 0.65, conf −4 %
  0.70-0.85  alert           size_mult = 0.45, conf −6 %
  ≥ 0.85    preemptive_suspend  action = "block" (only if ≥ 20 trades)

Cold-start guards:
  < 10 trades per strategy  → always return "healthy"
  < 15 trades               → signals 1 and 4 use reduced windows; no block
"""

import json
import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Deque, List, Optional, Tuple

import numpy as np

from core.logger import get_logger

log = get_logger("meta_failure")

_STATE_PATH       = Path("storage/meta_failure_state.json")
_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)

_MIN_TRADES       = 10    # minimum per-strategy before any signal fires
_GLOBAL_SOFT_FLOOR = 200  # below this total trades → max action = "watch" (size ×0.85 only)
_GLOBAL_HARD_FLOOR = 500  # below this total trades → "block" action not permitted
_SLOPE_WINDOW     = 20    # outcomes window for slope calculation
_SLOPE_GROUPS     = 4     # split window into this many groups
_MFE_WINDOW       = 15    # MFE/MAE samples for drift
_REGIME_WINDOW    = 10    # recent trades for regime mismatch
_CONF_WINDOW      = 20    # trades for calibration decay

_W_SLOPE          = 0.40
_W_MFE            = 0.25
_W_REGIME         = 0.20
_W_CONF           = 0.15

# Normalisation constants: slope → signal_value
# A slope of −0.02 per group (~full collapse over 4 groups) → signal = 1.0
_SLOPE_SCALE      = 0.02   # divide raw slope by this to get [0..1] bad score

# MFE/MAE: a slope of −0.05 per trade in MFE/MAE ratio → signal = 1.0
_MFE_SCALE        = 0.05

_BAD_REGIME_WR    = 0.35   # regimes with WR below this are "bad" for the strategy


@dataclass
class _StrategyWindow:
    """In-memory rolling window for one strategy."""
    name:        str
    outcomes:    Deque[bool]  = field(default_factory=lambda: deque(maxlen=50))
    pnl_pcts:    Deque[float] = field(default_factory=lambda: deque(maxlen=50))
    mfes:        Deque[float] = field(default_factory=lambda: deque(maxlen=50))
    maes:        Deque[float] = field(default_factory=lambda: deque(maxlen=50))
    regimes:     Deque[str]   = field(default_factory=lambda: deque(maxlen=50))
    confidences: Deque[float] = field(default_factory=lambda: deque(maxlen=50))

    @property
    def n(self) -> int:
        return len(self.outcomes)


class MetaFailurePredictor:
    """Singleton.  Use get_meta_failure_predictor() to access."""

    def __init__(self):
        self._lock        = threading.Lock()
        self._windows:    Dict[str, _StrategyWindow] = {}
        self._regime_map: Dict[str, Dict[str, float]] = {}  # strategy → regime → WR
        self._load_state()
        self._build_regime_map()

    # ── Public API ─────────────────────────────────────────────────────────────

    def record_outcome(self, strategy: str, won: bool, pnl_pct: float,
                       mfe: float = 0.0, mae: float = 0.0,
                       regime: str = "unknown", confidence: float = 60.0) -> None:
        """Call after every trade closes.  Feeds the rolling window."""
        with self._lock:
            w = self._windows.setdefault(strategy, _StrategyWindow(name=strategy))
            w.outcomes.append(won)
            w.pnl_pcts.append(pnl_pct)
            w.mfes.append(mfe)
            w.maes.append(mae)
            w.regimes.append(regime)
            w.confidences.append(confidence)

        # Incrementally update regime map for this strategy+regime
        with self._lock:
            if regime and regime != "unknown":
                rm = self._regime_map.setdefault(strategy, {})
                alpha = 0.10
                prev = rm.get(regime, None)
                rm[regime] = (float(won) if prev is None
                              else prev * (1 - alpha) + float(won) * alpha)

        self._save_state_async()

    def score(self, strategy: str, current_regime: str = "unknown") -> Dict:
        """
        Compute P(failure) for a strategy and return a scoring dict.

        Returns:
          p_failure      float  0.0–1.0
          action         str    "healthy" | "watch" | "warning" | "alert" | "block"
          size_mult      float
          confidence_adj float  (negative = penalty)
          reasoning      str
          signals        dict   raw signal values for diagnostics
        """
        with self._lock:
            w = self._windows.get(strategy)
            regime_map = dict(self._regime_map.get(strategy, {}))

        if w is None or w.n < _MIN_TRADES:
            return self._neutral(f"cold-start ({0 if w is None else w.n} trades)")

        # Compute four signals
        s1 = self._signal_wr_slope(w)
        s2 = self._signal_mfe_drift(w)
        s3 = self._signal_regime_mismatch(w, current_regime, regime_map)
        s4 = self._signal_conf_calibration(w)

        p_fail = (_W_SLOPE * s1 + _W_MFE * s2 + _W_REGIME * s3 + _W_CONF * s4)
        p_fail = float(np.clip(p_fail, 0.0, 1.0))

        # Data maturity tiers — gate authority scales with total closed trades:
        #   < 200 → watch-only (max size ×0.85, conf −2%)
        #   200–499 → moderate (max alert, no hard block)
        #   500+ + per-strategy ≥ 20 trades → full authority including block
        try:
            from database.db_manager import get_closed_trades
            _total_global = len(get_closed_trades(limit=10_000))
        except Exception:
            _total_global = 0

        can_block = (_total_global >= _GLOBAL_HARD_FLOOR and w.n >= _SLOPE_WINDOW)
        can_alert = _total_global >= _GLOBAL_SOFT_FLOOR

        # Survival Governor: walk-forward consistency check + authority
        _gov_auth = 1.0
        if can_block:
            try:
                from trading.survival_governor import get_survival_governor
                _gov      = get_survival_governor()
                _gov_auth = _gov.get_engine_authority("MetaFail")
                # Block only approved after 3 consistent high-failure readings
                can_block = _gov.validate_block("MetaFail", strategy, "block")
                if not _gov.can_hard_block("MetaFail"):
                    can_block = False
            except Exception:
                pass

        signals   = {"wr_slope": round(s1, 3), "mfe_drift": round(s2, 3),
                     "regime_mismatch": round(s3, 3), "conf_decay": round(s4, 3)}

        # Soft-floor: max action is "watch"
        if not can_alert:
            if p_fail >= 0.55:
                return {"p_failure": p_fail, "action": "watch",
                        "size_mult": 0.85, "confidence_adj": -2.0,
                        "reasoning": f"'{strategy}' soft-watch P(fail)={p_fail:.2f} (<200 trades)",
                        "signals": signals}
            return {"p_failure": p_fail, "action": "healthy",
                    "size_mult": 1.0, "confidence_adj": 0.0,
                    "reasoning": f"'{strategy}' healthy (soft-floor) P(fail)={p_fail:.2f}",
                    "signals": signals}

        def _r(action, size_mult, conf_adj, reasoning):
            """Apply governor authority to size_mult and return result."""
            return {"p_failure": p_fail, "action": action,
                    "size_mult": min(size_mult, size_mult * _gov_auth),
                    "confidence_adj": conf_adj, "reasoning": reasoning,
                    "signals": signals}

        if p_fail >= 0.85 and can_block:
            try:
                from ai_civilization.evolution.genome_trade_bridge import (
                    suspend_genome_for_strategy)
                suspend_genome_for_strategy(strategy, reason="meta_failure")
            except Exception:
                pass
            return _r("block", 0.0, -10.0,
                      f"'{strategy}' preemptive suspend P(fail)={p_fail:.2f} signals={signals}")
        if p_fail >= 0.70:
            return _r("alert", 0.45, -6.0,
                      f"'{strategy}' failure alert P(fail)={p_fail:.2f} signals={signals}")
        if p_fail >= 0.55:
            return _r("warning", 0.65, -4.0,
                      f"'{strategy}' failure warning P(fail)={p_fail:.2f} signals={signals}")
        if p_fail >= 0.40:
            return _r("watch", 0.85, -2.0,
                      f"'{strategy}' on watch P(fail)={p_fail:.2f}")
        return _r("healthy", 1.0, 0.0,
                  f"'{strategy}' healthy P(fail)={p_fail:.2f}")

    # ── Signal Computations ────────────────────────────────────────────────────

    def _signal_wr_slope(self, w: _StrategyWindow) -> float:
        """
        Split last `_SLOPE_WINDOW` outcomes into `_SLOPE_GROUPS` groups.
        Fit linear regression on group WRs. Negative slope → rising bad score.
        Returns 0.0 (healthy) to 1.0 (rapid decline).
        """
        outcomes = list(w.outcomes)[-_SLOPE_WINDOW:]
        if len(outcomes) < 8:
            return 0.0
        n_groups = min(_SLOPE_GROUPS, len(outcomes) // 4)
        if n_groups < 2:
            return 0.0
        group_size = len(outcomes) // n_groups
        group_wrs = []
        for i in range(n_groups):
            grp = outcomes[i * group_size: (i + 1) * group_size]
            group_wrs.append(sum(grp) / len(grp))

        # Linear regression slope (y = WR, x = group index 0..n-1)
        xs = np.arange(len(group_wrs), dtype=float)
        ys = np.array(group_wrs, dtype=float)
        slope = float(np.polyfit(xs, ys, 1)[0])

        # Negative slope = declining WR = bad.  Scale: -0.02 per group → 1.0
        bad_score = max(0.0, -slope / _SLOPE_SCALE)
        return min(1.0, bad_score)

    def _signal_mfe_drift(self, w: _StrategyWindow) -> float:
        """
        Compute slope of MFE/MAE ratio over last `_MFE_WINDOW` trades.
        Declining ratio = edge shrinking. Returns 0.0 (fine) to 1.0 (bad).
        """
        n = min(len(w.mfes), _MFE_WINDOW)
        if n < 5:
            return 0.0
        mfes = list(w.mfes)[-n:]
        maes = list(w.maes)[-n:]
        ratios = [m / (ma + 0.001) for m, ma in zip(mfes, maes)]
        if len(ratios) < 4:
            return 0.0
        xs = np.arange(len(ratios), dtype=float)
        ys = np.array(ratios, dtype=float)
        slope = float(np.polyfit(xs, ys, 1)[0])
        # Negative slope means quality drifting down
        bad_score = max(0.0, -slope / _MFE_SCALE)
        return min(1.0, bad_score)

    def _signal_regime_mismatch(self, w: _StrategyWindow, current_regime: str,
                                 regime_map: Dict[str, float]) -> float:
        """
        Fraction of recent trades in "bad" regimes for this strategy.
        Also penalises if current_regime has a low historical WR.
        Returns 0.0 (all good regimes) to 1.0 (all bad regimes).
        """
        if not regime_map:
            return 0.0

        # Recent regime history
        recent_regimes = list(w.regimes)[-_REGIME_WINDOW:]
        if not recent_regimes:
            return 0.0

        bad = sum(
            1 for r in recent_regimes
            if regime_map.get(r, 0.5) < _BAD_REGIME_WR
        )
        history_score = bad / len(recent_regimes)

        # Current regime penalty: if entering now and WR historically poor
        current_wr = regime_map.get(current_regime, 0.5)
        current_score = max(0.0, (_BAD_REGIME_WR - current_wr) / _BAD_REGIME_WR)

        return float(np.clip(0.6 * history_score + 0.4 * current_score, 0.0, 1.0))

    def _signal_conf_calibration(self, w: _StrategyWindow) -> float:
        """
        In a well-calibrated system: high-confidence trades win more often.
        Measure this: split into high-conf (≥65%) and low-conf (<65%).
        If high-conf WR ≤ low-conf WR, calibration has broken → bad score.
        Returns 0.0 (well-calibrated) to 1.0 (fully broken calibration).
        """
        n = min(len(w.outcomes), _CONF_WINDOW)
        if n < 8:
            return 0.0
        outcomes    = list(w.outcomes)[-n:]
        confidences = list(w.confidences)[-n:]

        high_wins, high_n = 0, 0
        low_wins,  low_n  = 0, 0
        for won, conf in zip(outcomes, confidences):
            if conf >= 65.0:
                high_wins += int(won); high_n += 1
            else:
                low_wins  += int(won); low_n  += 1

        if high_n < 3 or low_n < 3:
            return 0.0

        high_wr = high_wins / high_n
        low_wr  = low_wins  / low_n

        # If high-conf WR > low-conf WR → healthy (score 0)
        # If equal or reversed → broken
        gap = low_wr - high_wr   # positive means reversed (bad)
        bad_score = max(0.0, gap / 0.30)   # 0.30 WR gap = full reversal → 1.0
        return min(1.0, bad_score)

    # ── Helpers ────────────────────────────────────────────────────────────────

    def _neutral(self, reason: str) -> Dict:
        return {
            "p_failure": 0.0, "action": "healthy",
            "size_mult": 1.0, "confidence_adj": 0.0,
            "reasoning": reason,
            "signals": {"wr_slope": 0.0, "mfe_drift": 0.0,
                        "regime_mismatch": 0.0, "conf_decay": 0.0},
        }

    def _build_regime_map(self) -> None:
        """
        Build per-strategy regime→WR map from all historical closed trades.
        Called once at startup; incremental updates happen via record_outcome().
        """
        try:
            from database.db_manager import get_closed_trades
            trades = get_closed_trades(limit=10_000)
        except Exception as _e:
            log.debug(f"[MetaFail] regime map build failed: {_e}")
            return

        # Accumulate wins/total per (strategy, regime)
        acc: Dict[str, Dict[str, List[int]]] = {}
        for t in trades:
            strat  = t.get("strategy", "") or ""
            regime = t.get("regime",   "") or "unknown"
            won    = float(t.get("pnl_usdt", 0.0) or 0.0) > 0
            if not strat:
                continue
            acc.setdefault(strat, {}).setdefault(regime, [0, 0])
            acc[strat][regime][0] += int(won)
            acc[strat][regime][1] += 1

        with self._lock:
            for strat, regimes in acc.items():
                rm = self._regime_map.setdefault(strat, {})
                for regime, (wins, total) in regimes.items():
                    if total >= 3:
                        rm[regime] = wins / total

        log.info(f"[MetaFail] regime map built — "
                 f"{sum(len(v) for v in self._regime_map.values())} strategy-regime entries")

    def _save_state_async(self) -> None:
        threading.Thread(target=self._save_state, daemon=True).start()

    def _save_state(self) -> None:
        try:
            with self._lock:
                state = {
                    "saved_at": time.time(),
                    "regime_map": {
                        s: dict(rm) for s, rm in self._regime_map.items()
                    },
                    "windows": {
                        s: {
                            "outcomes":    list(w.outcomes),
                            "pnl_pcts":   list(w.pnl_pcts),
                            "mfes":       list(w.mfes),
                            "maes":       list(w.maes),
                            "regimes":    list(w.regimes),
                            "confidences": list(w.confidences),
                        }
                        for s, w in self._windows.items()
                    },
                }
            with open(_STATE_PATH, "w") as fp:
                json.dump(state, fp, indent=2)
        except Exception as _e:
            log.debug(f"[MetaFail] save failed: {_e}")

    def _load_state(self) -> None:
        try:
            if not _STATE_PATH.exists():
                return
            with open(_STATE_PATH) as fp:
                state = json.load(fp)
            with self._lock:
                for s, rm in state.get("regime_map", {}).items():
                    self._regime_map[s] = rm
                for s, wd in state.get("windows", {}).items():
                    w = _StrategyWindow(name=s)
                    w.outcomes.extend(wd.get("outcomes", []))
                    w.pnl_pcts.extend(wd.get("pnl_pcts", []))
                    w.mfes.extend(wd.get("mfes", []))
                    w.maes.extend(wd.get("maes", []))
                    w.regimes.extend(wd.get("regimes", []))
                    w.confidences.extend(wd.get("confidences", []))
                    self._windows[s] = w
            n_strats = len(self._windows)
            log.info(f"[MetaFail] loaded state — {n_strats} strategies tracked")
        except Exception as _e:
            log.debug(f"[MetaFail] load failed: {_e}")


# ── Singleton accessor ─────────────────────────────────────────────────────────

_instance: Optional[MetaFailurePredictor] = None
_inst_lock = threading.Lock()


def get_meta_failure_predictor() -> MetaFailurePredictor:
    global _instance
    if _instance is None:
        with _inst_lock:
            if _instance is None:
                _instance = MetaFailurePredictor()
    return _instance
