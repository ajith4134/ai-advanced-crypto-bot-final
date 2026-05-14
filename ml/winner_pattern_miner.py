"""
Winner Pattern Miner  (Engine 1 — Data-Efficient Version)

Discovers what conditions consistently separate winning trades from losing
trades using the closed-trade database. No external dependencies required —
operates entirely on the fields already stored per trade:

  regime, strategy, direction, confidence_score, mfe_ratio, mae_ratio,
  duration_minutes, pnl_usdt, exit_reason, trade_type

Five pattern dimensions analysed:

  1. REGIME          win rate per regime
  2. STRATEGY        win rate per strategy
  3. DIRECTION       win rate per direction (LONG vs SHORT)
  4. CONFIDENCE      win rate per confidence bucket (45-55%, 55-65%, 65-75%, 75%+)
  5. REGIME×STRATEGY win rate for each (regime, strategy) combination

Rules are generated for any cell with enough samples (min 5 trades).
Each rule carries:
  win_rate    — empirical win rate
  n_trades    — sample size
  z_score     — how many σ above/below 0.50 baseline (statistical signal strength)
  adj         — recommended confidence adjustment (negative = penalty, positive = boost)
  size_mult   — recommended position size multiplier
  valid       — True if walk-forward validation confirms the rule holds out-of-sample

Walk-forward validation:
  Train on first 70% of trades (chronological).
  Test on last 30%.
  Rule is valid if out-of-sample WR is directionally consistent with training WR.

Outputs:
  get_contextual_wr(strategy, regime, direction, confidence) → float
    Returns the expected win rate given the current trade context.
    Falls back from most-specific (regime×strategy) to least-specific (overall).

  get_scoring(strategy, regime, direction, confidence) → Dict
    Returns {confidence_adj, size_mult, reasoning} for the gate pipeline.

Refresh: every 6 hours or after 20 new closed trades.
Storage: storage/winner_patterns.json
"""

import json
import math
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from core.logger import get_logger

log = get_logger("winner_miner")

_STATE_PATH     = Path("storage/winner_patterns.json")
_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)

_REFRESH_SEC    = 6 * 3600    # re-mine every 6 h
_MIN_SAMPLES    = 5           # minimum trades per cell to generate a rule
_WALK_SPLIT     = 0.70        # first 70% for training, last 30% for validation
_BASELINE_WR    = 0.50        # theoretical baseline; adjusted to actual overall WR

# Confidence adjustment bounds
_MAX_BOOST_PCT  =  5.0   # maximum positive confidence adjustment
_MAX_PENALTY_PCT = -10.0 # maximum negative confidence adjustment

# WR thresholds for action tiers
_BOOST_WR    = 0.40   # WR ≥ 40% → boost
_NEUTRAL_LO  = 0.30   # 30–40% → neutral
_SOFT_PEN_WR = 0.20   # 20–30% → soft penalty
_HARD_PEN_WR = 0.12   # < 12% with n≥5 → hard penalty
_SUSPEND_WR  = 0.06   # < 6%  with n≥8 → recommend coroner suspension


class WinnerPatternMiner:
    """Singleton. Use get_winner_pattern_miner()."""

    def __init__(self):
        self._lock          = threading.Lock()
        self._rules:        Dict[str, Dict] = {}   # rule_key → rule dict
        self._overall_wr:   float = 0.50
        self._total_trades: int = 0
        self._last_refresh: float = 0.0
        self._last_trade_count: int = 0
        self._load_state()
        # Mine immediately on startup if we have trades
        self._maybe_refresh(force=True)

    # ── Public API ──────────────────────────────────────────────────────────────

    def get_contextual_wr(self, strategy: str = "", regime: str = "",
                          direction: int = 0, confidence: float = 60.0) -> float:
        """
        Return the expected win rate given this trade's context.
        Uses the most specific rule available, falls back to overall WR.
        """
        self._maybe_refresh()
        with self._lock:
            # Specificity ladder: regime×strategy → strategy → regime → direction → overall
            keys = [
                f"rs:{regime}:{strategy}",
                f"s:{strategy}",
                f"r:{regime}",
                f"d:{direction}",
                f"c:{self._conf_bucket(confidence)}",
            ]
            for key in keys:
                rule = self._rules.get(key)
                if rule and rule.get("valid") and rule.get("n_trades", 0) >= _MIN_SAMPLES:
                    return float(rule["win_rate"])
            return self._overall_wr

    def get_scoring(self, strategy: str = "", regime: str = "",
                    direction: int = 0, confidence: float = 60.0) -> Dict:
        """
        Return confidence adjustment and size multiplier based on discovered patterns.

        Returns:
          confidence_adj  float  — add to signal confidence (negative = penalty)
          size_mult       float  — multiply position size by this
          contextual_wr   float  — expected WR in this context
          reasoning       str
          rules_used      list   — which rules contributed
        """
        self._maybe_refresh()

        with self._lock:
            all_rules = dict(self._rules)
            overall   = self._overall_wr

        contextual_wr = overall
        conf_adj      = 0.0
        size_mult     = 1.0
        rules_used    = []

        # Check each dimension; accumulate adjustments
        checks = [
            (f"rs:{regime}:{strategy}", "regime×strategy"),
            (f"s:{strategy}",           "strategy"),
            (f"r:{regime}",             "regime"),
            (f"d:{direction}",          "direction"),
            (f"c:{self._conf_bucket(confidence)}", "confidence_tier"),
        ]

        for key, dim in checks:
            rule = all_rules.get(key)
            if not rule or not rule.get("valid") or rule.get("n_trades", 0) < _MIN_SAMPLES:
                continue

            wr   = float(rule["win_rate"])
            n    = int(rule["n_trades"])
            zsco = float(rule.get("z_score", 0.0))

            # Only apply if signal is statistically meaningful (|z| > 1.0)
            if abs(zsco) < 1.0 and n < 15:
                continue

            adj, mult = self._wr_to_action(wr, n)
            # Scale adjustment by z-score confidence (stronger signal = fuller adjustment)
            scale = min(1.0, abs(zsco) / 2.0)
            adj   = adj * scale

            conf_adj  += adj
            size_mult *= mult
            rules_used.append(f"{dim}={wr*100:.0f}% (n={n},z={zsco:.1f})")

            # Update contextual WR from most-specific rule
            if f"rs:" in key and wr != overall:
                contextual_wr = wr
            elif contextual_wr == overall and f"s:" in key:
                contextual_wr = wr

        # Clamp
        conf_adj  = float(np.clip(conf_adj, _MAX_PENALTY_PCT, _MAX_BOOST_PCT))
        size_mult = float(np.clip(size_mult, 0.3, 1.3))

        reasoning = (f"contextual_WR={contextual_wr*100:.0f}% "
                     f"adj={conf_adj:+.1f}% size×{size_mult:.2f} "
                     f"rules=[{', '.join(rules_used[:3])}]")
        if not rules_used:
            reasoning = f"no significant patterns yet (overall WR={overall*100:.0f}%)"

        return {
            "confidence_adj": conf_adj,
            "size_mult":      size_mult,
            "contextual_wr":  contextual_wr,
            "reasoning":      reasoning,
            "rules_used":     rules_used,
        }

    def get_top_rules(self, min_n: int = 5, top_k: int = 20) -> List[Dict]:
        """Return the strongest validated rules for logging/dashboard."""
        with self._lock:
            rules = list(self._rules.values())
        rules = [r for r in rules if r.get("valid") and r.get("n_trades", 0) >= min_n]
        rules.sort(key=lambda r: abs(r.get("z_score", 0)), reverse=True)
        return rules[:top_k]

    def refresh(self) -> None:
        """Force an immediate re-mine from the database."""
        self._build_rules()

    # ── Internal ────────────────────────────────────────────────────────────────

    def _maybe_refresh(self, force: bool = False) -> None:
        if force or time.time() - self._last_refresh > _REFRESH_SEC:
            self._build_rules()

    def _build_rules(self) -> None:
        """Load all closed trades, mine patterns, walk-forward validate."""
        try:
            from database.db_manager import get_closed_trades
            trades = get_closed_trades(limit=10_000)
        except Exception as _e:
            log.debug(f"[WinnerMiner] DB read failed: {_e}")
            return

        if len(trades) < _MIN_SAMPLES * 2:
            log.debug(f"[WinnerMiner] too few trades ({len(trades)}) — skip")
            return

        # Sort chronologically (oldest first for walk-forward split)
        trades = sorted(trades, key=lambda t: t.get("opened_at", "") or "")

        n_train = int(len(trades) * _WALK_SPLIT)
        train   = trades[:n_train]
        test    = trades[n_train:]

        overall_wr = (sum(1 for t in trades if float(t.get("pnl_usdt") or 0) > 0)
                      / len(trades))

        # ── Mine patterns on training set ─────────────────────────────────────
        buckets: Dict[str, List[bool]] = defaultdict(list)
        for t in train:
            won    = float(t.get("pnl_usdt") or 0) > 0
            regime = t.get("regime", "unknown") or "unknown"
            strat  = t.get("strategy", "") or ""
            dirn   = int(t.get("direction") or 0)
            conf   = float(t.get("confidence_score") or 0)

            buckets[f"r:{regime}"].append(won)
            if strat:
                buckets[f"s:{strat}"].append(won)
                buckets[f"rs:{regime}:{strat}"].append(won)
            if dirn in (1, -1):
                buckets[f"d:{dirn}"].append(won)
            bucket = self._conf_bucket(conf)
            if bucket:
                buckets[f"c:{bucket}"].append(won)

        # Build test index for validation
        test_buckets: Dict[str, List[bool]] = defaultdict(list)
        for t in test:
            won    = float(t.get("pnl_usdt") or 0) > 0
            regime = t.get("regime", "unknown") or "unknown"
            strat  = t.get("strategy", "") or ""
            dirn   = int(t.get("direction") or 0)
            conf   = float(t.get("confidence_score") or 0)
            test_buckets[f"r:{regime}"].append(won)
            if strat:
                test_buckets[f"s:{strat}"].append(won)
                test_buckets[f"rs:{regime}:{strat}"].append(won)
            if dirn in (1, -1):
                test_buckets[f"d:{dirn}"].append(won)
            bucket = self._conf_bucket(conf)
            if bucket:
                test_buckets[f"c:{bucket}"].append(won)

        # ── Generate and validate rules ────────────────────────────────────────
        new_rules: Dict[str, Dict] = {}
        for key, outcomes in buckets.items():
            n = len(outcomes)
            if n < _MIN_SAMPLES:
                continue
            wr      = sum(outcomes) / n
            z_score = self._z_score(wr, n, overall_wr)
            _, mult  = self._wr_to_action(wr, n)

            # Walk-forward validation: does the rule hold on out-of-sample data?
            test_outs = test_buckets.get(key, [])
            if len(test_outs) >= 3:
                test_wr = sum(test_outs) / len(test_outs)
                # Valid if: both below or both above overall WR (directional consistency)
                valid = ((wr < overall_wr and test_wr < overall_wr)
                         or (wr > overall_wr and test_wr > overall_wr))
            else:
                # Not enough test data — cautiously mark valid only for very strong signals
                valid = abs(z_score) >= 2.0

            adj, _ = self._wr_to_action(wr, n)
            new_rules[key] = {
                "key":        key,
                "win_rate":   round(wr, 4),
                "n_trades":   n,
                "z_score":    round(z_score, 3),
                "adj":        round(adj, 2),
                "size_mult":  round(mult, 3),
                "valid":      valid,
                "n_test":     len(test_outs),
                "test_wr":    round(sum(test_outs)/len(test_outs), 4) if test_outs else None,
            }

        # Log top findings
        top = sorted(new_rules.values(),
                     key=lambda r: abs(r.get("z_score", 0)), reverse=True)[:8]
        for r in top:
            validity = "✅" if r["valid"] else "❌"
            log.info(f"[WinnerMiner] {validity} {r['key']}: "
                     f"WR={r['win_rate']*100:.0f}% n={r['n_trades']} "
                     f"z={r['z_score']:+.1f} adj={r['adj']:+.1f}%")

        with self._lock:
            self._rules         = new_rules
            self._overall_wr    = overall_wr
            self._total_trades  = len(trades)
            self._last_refresh  = time.time()
            self._last_trade_count = len(trades)

        self._save_state()
        log.info(f"[WinnerMiner] mined {len(new_rules)} rules from {len(trades)} trades "
                 f"(train={n_train} test={len(test)}) overall_WR={overall_wr*100:.0f}%")

    # ── Helpers ─────────────────────────────────────────────────────────────────

    @staticmethod
    def _conf_bucket(confidence: float) -> str:
        if confidence < 45:   return ""
        if confidence < 55:   return "45-55"
        if confidence < 65:   return "55-65"
        if confidence < 75:   return "65-75"
        return "75+"

    @staticmethod
    def _z_score(wr: float, n: int, baseline: float = 0.50) -> float:
        """One-sample proportion z-score vs baseline."""
        if n < 2 or baseline <= 0 or baseline >= 1:
            return 0.0
        se = math.sqrt(baseline * (1 - baseline) / n)
        return (wr - baseline) / se if se > 0 else 0.0

    @staticmethod
    def _wr_to_action(wr: float, n: int) -> Tuple[float, float]:
        """Map win rate to (confidence_adj, size_mult)."""
        if wr >= _BOOST_WR:
            return 3.0, 1.10
        if wr >= _NEUTRAL_LO:
            return 0.0, 1.00
        if wr >= _SOFT_PEN_WR:
            return -3.0, 0.80
        if wr >= _HARD_PEN_WR or n < 8:
            return -6.0, 0.60
        return -9.0, 0.40  # < 6% WR with n≥8 — near-suspension territory

    def _save_state(self) -> None:
        try:
            with self._lock:
                payload = {
                    "saved_at":      time.time(),
                    "overall_wr":    self._overall_wr,
                    "total_trades":  self._total_trades,
                    "rules":         dict(self._rules),
                }
            with open(_STATE_PATH, "w") as fp:
                json.dump(payload, fp, indent=2)
        except Exception as _e:
            log.debug(f"[WinnerMiner] save failed: {_e}")

    def _load_state(self) -> None:
        try:
            if not _STATE_PATH.exists():
                return
            with open(_STATE_PATH) as fp:
                payload = json.load(fp)
            with self._lock:
                self._rules         = payload.get("rules", {})
                self._overall_wr    = payload.get("overall_wr", 0.50)
                self._total_trades  = payload.get("total_trades", 0)
                self._last_refresh  = payload.get("saved_at", 0.0)
            log.info(f"[WinnerMiner] loaded {len(self._rules)} rules, "
                     f"overall_WR={self._overall_wr*100:.0f}%")
        except Exception as _e:
            log.debug(f"[WinnerMiner] load failed: {_e}")


# ── Singleton ──────────────────────────────────────────────────────────────────

_instance: Optional[WinnerPatternMiner] = None
_inst_lock = threading.Lock()


def get_winner_pattern_miner() -> WinnerPatternMiner:
    global _instance
    if _instance is None:
        with _inst_lock:
            if _instance is None:
                _instance = WinnerPatternMiner()
    return _instance
