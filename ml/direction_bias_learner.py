"""
Direction Bias Learner

Learns WHEN to go LONG vs SHORT by analysing closed-trade MFE/MAE data
split by direction.  For every (symbol, strategy, regime) combination it
computes:

  long_quality  = avg_long_mfe  / (avg_long_mae  + 0.001)
  short_quality = avg_short_mfe / (avg_short_mae + 0.001)
  bias_ratio    = long_quality  / (short_quality + 0.001)

  bias_ratio > 2.0  → historical LONGs significantly cleaner → prefer LONG
  bias_ratio < 0.50 → historical SHORTs significantly cleaner → prefer SHORT
  0.50–2.0          → neutral, follow the strategy signal

It also learns the optimal entry window (bar at which MFE was typically
achieved) per symbol+strategy so callers can decide how long to wait for
a fill.

Refresh: re-reads DB every 6 hours (lazy, on first call after expiry).
Cold-start guard: never blocks when fewer than 50 total closed trades.
Gate-challenge compatibility: like other gates, strong bias only reduces
size / confidence — it does NOT hard-block until >= 100 closed trades.
"""

import json
import time
import threading
from pathlib import Path
from typing import Dict, Optional, Tuple

from core.logger import get_logger

log = get_logger("dir_bias")

_CACHE_PATH   = Path("storage/direction_bias.json")
_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)

_REFRESH_SEC  = 6 * 3600   # re-read DB every 6 h
_MIN_DIR_SAMPLES = 5        # minimum trades per direction to use bias
_COLD_START_TRADES = 50     # below this → fully neutral, no adjustments
_SOFT_ADJUST_TRADES = 200   # 50–200 → tiny soft adjustments only (±2%)
_HARD_BLOCK_TRADES = 500    # 500+ → strong bias can hard-block

# bias_ratio thresholds
_STRONG_LONG  = 3.0   # long 3× better than short → penalise SHORT heavily
_WEAK_LONG    = 2.0   # long 2× better → soft penalty on SHORT
_WEAK_SHORT   = 0.50  # short 2× better → soft penalty on LONG
_STRONG_SHORT = 0.33  # short 3× better → penalise LONG heavily


class DirectionBiasLearner:
    """Singleton.  Use get_direction_bias() to retrieve the instance."""

    def __init__(self):
        self._lock         = threading.Lock()
        self._bias_table:  Dict[str, Dict] = {}   # key → bias entry
        self._total_trades: int = 0
        self._last_refresh: float = 0.0
        self._load_cache()

    # ── Public API ─────────────────────────────────────────────────────────────

    def score(self, symbol: str, strategy: str, regime: str,
              direction: int) -> Dict:
        """
        Return a scoring dict for the given trade parameters.

        Returns:
          size_mult      float  — multiply sizing capital by this (0.5–1.0)
          confidence_adj float  — add to signal confidence (negative = penalty)
          action         str    — "approve" | "reduce" | "block"
          reasoning      str    — human-readable explanation
          bias_ratio     float  — raw LONG/SHORT quality ratio
          avg_bar_of_mfe int    — expected bar when MFE typically peaks (entry timing hint)
        """
        self._maybe_refresh()

        with self._lock:
            total = self._total_trades

        # Cold-start: not enough data to say anything meaningful
        if total < _COLD_START_TRADES:
            return {
                "size_mult": 1.0, "confidence_adj": 0.0,
                "action": "approve", "reasoning": "cold-start, neutral",
                "bias_ratio": 1.0, "avg_bar_of_mfe": 0,
            }

        result = self._lookup(symbol, strategy, regime, direction)
        return result

    def get_entry_timing(self, symbol: str, strategy: str) -> int:
        """
        Return the average bar-number at which MFE typically peaks for
        a given direction on this symbol+strategy (0 = no data).
        Used by the pending-entry logic to calibrate pullback window.
        """
        self._maybe_refresh()
        with self._lock:
            for key in [f"{symbol}_{strategy}", symbol]:
                entry = self._bias_table.get(key)
                if entry:
                    return int(entry.get("avg_bar_of_mfe", 0))
        return 0

    def refresh(self) -> None:
        """Force a refresh from the database."""
        self._build_from_db()

    # ── Internal ───────────────────────────────────────────────────────────────

    def _maybe_refresh(self) -> None:
        if time.time() - self._last_refresh > _REFRESH_SEC:
            self._build_from_db()

    def _lookup(self, symbol: str, strategy: str, regime: str,
                direction: int) -> Dict:
        """
        Look up bias at three specificity levels, most-specific first.
        Falls back to less specific if not enough data at the specific level.
        """
        with self._lock:
            levels = [
                f"{symbol}_{strategy}_{regime}",
                f"{symbol}_{strategy}",
                f"{symbol}",
            ]
            for key in levels:
                entry = self._bias_table.get(key)
                if entry and entry.get("valid"):
                    return self._compute_result(entry, direction, key)

        return {
            "size_mult": 1.0, "confidence_adj": 0.0,
            "action": "approve", "reasoning": "no bias data yet",
            "bias_ratio": 1.0, "avg_bar_of_mfe": 0,
        }

    def _compute_result(self, entry: Dict, direction: int, key: str) -> Dict:
        bias_ratio     = float(entry.get("bias_ratio", 1.0))
        avg_bar_of_mfe = int(entry.get("avg_bar_of_mfe", 0))
        total          = self._total_trades

        # Three-tier data maturity system:
        #   < 50  → fully neutral (cold start)
        #   50–199 → tiny soft adjustments only (still learning)
        #   200–499 → moderate adjustments, no hard block
        #   500+  → full authority including hard block
        can_block   = total >= _HARD_BLOCK_TRADES       # 500+
        can_reduce  = total >= _SOFT_ADJUST_TRADES      # 200+
        soft_only   = total >= _COLD_START_TRADES       # 50–199

        # Survival Governor: check engine authority and walk-forward consistency
        _gov_auth = 1.0
        try:
            from trading.survival_governor import get_survival_governor
            _gov      = get_survival_governor()
            _gov_auth = _gov.get_engine_authority("DirBias")
            # Block only approved if governor's walk-forward check passes
            if can_block:
                can_block = _gov.validate_block("DirBias", key, "block")
        except Exception:
            pass

        dir_label = "LONG" if direction == 1 else "SHORT"
        opp_label = "SHORT" if direction == 1 else "LONG"

        if direction == 1:
            bad_strong = bias_ratio < _STRONG_SHORT
            bad_weak   = bias_ratio < _WEAK_SHORT
            good       = bias_ratio > _WEAK_LONG
        else:
            bad_strong = bias_ratio > _STRONG_LONG
            bad_weak   = bias_ratio > _WEAK_LONG
            good       = bias_ratio < _WEAK_SHORT

        def _r(size_mult, confidence_adj, action, reasoning):
            """Build result dict applying governor authority to size_mult."""
            effective_size = min(size_mult, size_mult * _gov_auth)
            return {"size_mult": effective_size, "confidence_adj": confidence_adj,
                    "action": action, "reasoning": reasoning,
                    "bias_ratio": bias_ratio, "avg_bar_of_mfe": avg_bar_of_mfe}

        # Soft-only tier (50–199 trades): max ±2% conf adj, no size reduction
        if not can_reduce:
            if bad_strong and soft_only:
                return _r(1.0, -2.0, "approve",
                          f"{dir_label} disfavoured [{key}] bias={bias_ratio:.2f} (soft-only <200)")
            return _r(1.0, 0.0, "approve", "neutral (cold)")

        # Moderate tier (200–499 trades): size reduction allowed, no hard block
        if not can_block:
            if bad_strong:
                return _r(0.65, -4.0, "reduce",
                          f"{dir_label} strongly disfavoured [{key}] bias={bias_ratio:.2f} (reduce only <500)")
            if bad_weak:
                return _r(0.80, -2.0, "reduce",
                          f"{dir_label} mildly disfavoured [{key}] bias={bias_ratio:.2f}")
            if good:
                return _r(1.0, 1.0, "approve",
                          f"{dir_label} favoured [{key}] bias={bias_ratio:.2f}")
            return _r(1.0, 0.0, "approve", "neutral bias")

        # Full authority (500+ trades, governor-approved): hard block permitted
        if bad_strong:
            return _r(0.5, -8.0, "block",
                      f"{dir_label} strongly disfavoured [{key}] bias={bias_ratio:.2f}, "
                      f"{opp_label} {1/bias_ratio if direction==1 else bias_ratio:.1f}× cleaner")
        if bad_weak:
            return _r(0.75, -4.0, "reduce",
                      f"{dir_label} mildly disfavoured [{key}] bias={bias_ratio:.2f}")
        if good:
            return _r(1.0, 2.0, "approve",
                      f"{dir_label} favoured [{key}] bias={bias_ratio:.2f}")
        return _r(1.0, 0.0, "approve", "neutral bias")

    def _build_from_db(self) -> None:
        try:
            from database.db_manager import get_closed_trades
            trades = get_closed_trades(limit=10_000)
        except Exception as _e:
            log.debug(f"[DirBias] DB read failed: {_e}")
            return

        # Filter trades that have useful MFE/MAE (not 0/0 from early exploration)
        trades = [t for t in trades if t.get("mfe_ratio", 0) > 0 or t.get("mae_ratio", 0) > 0]

        total = len(trades)
        table: Dict[str, Dict] = {}

        def _acc(d: Dict, mfe: float, mae: float, bar: int, direction: int) -> None:
            alpha = 0.15
            if direction == 1:
                n = d["long_n"]
                d["long_mfe"] = mfe if n == 0 else d["long_mfe"] * (1 - alpha) + mfe * alpha
                d["long_mae"] = mae if n == 0 else d["long_mae"] * (1 - alpha) + mae * alpha
                d["long_bar"] = bar if n == 0 else d["long_bar"] * (1 - alpha) + bar * alpha
                d["long_n"]   = n + 1
            elif direction == -1:
                n = d["short_n"]
                d["short_mfe"] = mfe if n == 0 else d["short_mfe"] * (1 - alpha) + mfe * alpha
                d["short_mae"] = mae if n == 0 else d["short_mae"] * (1 - alpha) + mae * alpha
                d["short_bar"] = bar if n == 0 else d["short_bar"] * (1 - alpha) + bar * alpha
                d["short_n"]   = n + 1

        def _blank() -> Dict:
            return {
                "long_mfe": 0.0, "long_mae": 0.0, "long_bar": 0.0, "long_n": 0,
                "short_mfe": 0.0, "short_mae": 0.0, "short_bar": 0.0, "short_n": 0,
            }

        for t in trades:
            sym      = t.get("symbol", "")
            strat    = t.get("strategy", "") or ""
            regime   = t.get("regime", "") or ""
            direction= int(t.get("direction", 0) or 0)
            mfe      = float(t.get("mfe_ratio", 0.0))
            mae      = float(t.get("mae_ratio", 0.0))
            bar      = 0   # bar_of_mfe only available from JSON profiles

            if not sym or direction not in (1, -1):
                continue

            for key in [sym, f"{sym}_{strat}", f"{sym}_{strat}_{regime}"]:
                table.setdefault(key, _blank())
                _acc(table[key], mfe, mae, bar, direction)

        # Compute bias_ratio for each entry and mark valid
        new_table: Dict[str, Dict] = {}
        for key, d in table.items():
            ln, sn = d["long_n"], d["short_n"]
            if ln < _MIN_DIR_SAMPLES and sn < _MIN_DIR_SAMPLES:
                continue
            long_q  = d["long_mfe"]  / (d["long_mae"]  + 0.001) if ln >= _MIN_DIR_SAMPLES else None
            short_q = d["short_mfe"] / (d["short_mae"] + 0.001) if sn >= _MIN_DIR_SAMPLES else None

            if long_q is None and short_q is None:
                continue
            if long_q is None:
                bias_ratio = 0.1   # heavily short-favoured (no long data)
            elif short_q is None:
                bias_ratio = 10.0  # heavily long-favoured (no short data)
            else:
                bias_ratio = long_q / (short_q + 0.001)

            # Dominant direction bar-of-mfe for entry timing hint
            avg_bar = (d["long_bar"] if d["long_n"] >= d["short_n"] else d["short_bar"])

            new_table[key] = {
                "bias_ratio":     bias_ratio,
                "long_q":         long_q or 0.0,
                "short_q":        short_q or 0.0,
                "long_n":         ln,
                "short_n":        sn,
                "avg_bar_of_mfe": int(avg_bar),
                "valid":          True,
            }

        # Also enrich avg_bar_of_mfe from on-disk MFE profiles (has actual bar data)
        self._enrich_from_profiles(new_table)

        with self._lock:
            self._bias_table   = new_table
            self._total_trades = total
            self._last_refresh = time.time()

        self._save_cache(new_table, total)
        log.info(f"[DirBias] refreshed — {total} trades, {len(new_table)} bias entries")

    def _enrich_from_profiles(self, table: Dict) -> None:
        """Overwrite avg_bar_of_mfe from the richer JSON profile data."""
        from trading.exit_engine import _MFE_PROFILES_DIR
        try:
            for f in _MFE_PROFILES_DIR.glob("*.json"):
                try:
                    with open(f) as fp:
                        prof = json.load(fp)
                except Exception:
                    continue
                sym   = prof.get("symbol", "")
                strat = prof.get("strategy", "")
                if not sym:
                    continue
                for key in [sym, f"{sym}_{strat}"]:
                    entry = table.get(key)
                    if not entry:
                        continue
                    # Pick bar data from whichever direction dominates
                    long_bars  = prof.get("long_bar_of_mfe", [])
                    short_bars = prof.get("short_bar_of_mfe", [])
                    if long_bars and entry["long_n"] >= entry["short_n"]:
                        entry["avg_bar_of_mfe"] = int(sum(long_bars) / len(long_bars))
                    elif short_bars:
                        entry["avg_bar_of_mfe"] = int(sum(short_bars) / len(short_bars))
        except Exception as _e:
            log.debug(f"[DirBias] profile enrich error: {_e}")

    def _save_cache(self, table: Dict, total: int) -> None:
        try:
            payload = {"total_trades": total, "table": table,
                       "saved_at": time.time()}
            with open(_CACHE_PATH, "w") as fp:
                json.dump(payload, fp, indent=2)
        except Exception as _e:
            log.debug(f"[DirBias] cache save failed: {_e}")

    def _load_cache(self) -> None:
        try:
            if not _CACHE_PATH.exists():
                return
            with open(_CACHE_PATH) as fp:
                payload = json.load(fp)
            with self._lock:
                self._bias_table    = payload.get("table", {})
                self._total_trades  = payload.get("total_trades", 0)
                self._last_refresh  = payload.get("saved_at", 0.0)
            log.info(f"[DirBias] loaded cache — {self._total_trades} trades, "
                     f"{len(self._bias_table)} entries")
        except Exception as _e:
            log.debug(f"[DirBias] cache load failed: {_e}")


# ── Singleton accessor ─────────────────────────────────────────────────────────

_instance: Optional[DirectionBiasLearner] = None
_inst_lock = threading.Lock()


def get_direction_bias() -> DirectionBiasLearner:
    global _instance
    if _instance is None:
        with _inst_lock:
            if _instance is None:
                _instance = DirectionBiasLearner()
    return _instance
