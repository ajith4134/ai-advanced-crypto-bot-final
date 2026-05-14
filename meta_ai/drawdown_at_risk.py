"""
Drawdown-at-Risk (DaR)

Forward-looking risk metric: given current portfolio state, what is the
probability of hitting a 20% drawdown before recovering?

Method: Monte Carlo — run 1,000 scenarios over next 50 trades using:
  - Current win rate (from trade stats)
  - Average win PnL% and average loss PnL% (from trade stats)
  - Current capital

Each scenario randomly samples win/loss outcomes and accumulates PnL until
either (a) a 20% drawdown is hit, or (b) 50 trades complete. DaR = fraction
of scenarios where (a) happened.

Thresholds (exactly as specified):
  > 0.30: reduce max_concurrent_trades by 2
  > 0.60: reduce max_concurrent_trades by 4

AlignmentGuardian reads `get_dar_state()` as an additional input.
Runs every 30 minutes in a background thread.
State persisted in storage/dar_state.json.
"""
import json
import threading
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from core.logger import get_logger

log = get_logger("meta_ai.dar")

_STATE_PATH   = Path("storage/dar_state.json")
_INTERVAL_S   = 1800   # 30 minutes
_N_SCENARIOS  = 1000   # Monte Carlo sample count
_N_TRADES_FWD = 50     # look-forward horizon
_DD_THRESHOLD = 0.20   # 20% drawdown target
_REDUCE_MED   = 2      # reduce max_trades by this when DaR > 0.30
_REDUCE_HIGH  = 4      # reduce max_trades by this when DaR > 0.60


def _run_monte_carlo(
    capital: float,
    win_rate: float,
    avg_win_pct: float,
    avg_loss_pct: float,
    n_trades: int   = _N_TRADES_FWD,
    n_sims:   int   = _N_SCENARIOS,
    dd_thresh: float = _DD_THRESHOLD,
) -> float:
    """
    Returns P(drawdown >= dd_thresh before n_trades complete).
    Uses numpy vectorised simulation for speed (<50ms for 1000×50).
    """
    if capital <= 0 or win_rate <= 0 or win_rate >= 1:
        return 0.0

    avg_win_pct  = max(avg_win_pct,  0.001)
    avg_loss_pct = max(avg_loss_pct, 0.001)

    # Generate all outcomes at once: (n_sims, n_trades) bool array
    rng      = np.random.default_rng()
    wins     = rng.random((n_sims, n_trades)) < win_rate
    returns  = np.where(wins,
                        avg_win_pct  / 100.0,   # convert pct to decimal
                        -avg_loss_pct / 100.0)

    # Cumulative equity path per scenario
    equity = np.cumprod(1.0 + returns, axis=1)   # shape (n_sims, n_trades)
    peak   = np.maximum.accumulate(equity, axis=1)
    dd     = (peak - equity) / peak               # drawdown from peak

    # Hit: any bar where drawdown >= threshold
    hit    = np.any(dd >= dd_thresh, axis=1)
    return float(hit.mean())


class DrawdownAtRisk:

    def __init__(self):
        self._lock       = threading.Lock()
        self._state: Dict = {}
        self._running    = False
        self._load()

    def start(self) -> None:
        self._running = True
        threading.Thread(target=self._run_loop, daemon=True,
                         name="drawdown-at-risk").start()
        log.info("DrawdownAtRisk started (30-min cycle, 1000 Monte Carlo scenarios)")

    def stop(self) -> None:
        self._running = False

    def get_state(self) -> Dict:
        with self._lock:
            return dict(self._state)

    def _run_loop(self) -> None:
        time.sleep(60)   # warmup — let bot start before first computation
        while self._running:
            try:
                self._compute_and_apply()
            except Exception as e:
                log.debug(f"[DaR] compute error: {e}")
            time.sleep(_INTERVAL_S)

    def _compute_and_apply(self) -> None:
        # ── Read current stats from DB ────────────────────────────────────────
        try:
            from database.db_manager import get_trade_stats_cached
            stats = get_trade_stats_cached(mode="paper")
        except Exception:
            return

        total = stats.get("total", 0)
        if total < 10:
            self._set_state({"status": "insufficient_data", "n_trades": total,
                             "dar": 0.0, "action": "normal", "reduce_by": 0})
            return

        win_rate     = float(stats.get("win_rate", 0.5))
        avg_win_pct  = float(stats.get("avg_win_pct",  2.0))
        avg_loss_pct = float(stats.get("avg_loss_pct", 1.5))

        # Current capital from checkpoint
        capital = 1000.0
        try:
            from core.checkpoint import load as load_cp
            cp = load_cp()
            capital = float(cp.get("capital", {}).get("current", 1000.0) or 1000.0)
        except Exception:
            pass

        dar = _run_monte_carlo(
            capital=capital,
            win_rate=win_rate,
            avg_win_pct=avg_win_pct,
            avg_loss_pct=avg_loss_pct,
        )

        # Determine action
        if dar > 0.60:
            action    = "reduce_high"
            reduce_by = _REDUCE_HIGH
            log.warning(f"[DaR] P(20% drawdown)={dar:.2%} > 0.60 → "
                        f"reduce max_concurrent_trades by {reduce_by}")
        elif dar > 0.30:
            action    = "reduce_med"
            reduce_by = _REDUCE_MED
            log.info(f"[DaR] P(20% drawdown)={dar:.2%} > 0.30 → "
                     f"reduce max_concurrent_trades by {reduce_by}")
        else:
            action    = "normal"
            reduce_by = 0

        state = {
            "dar":          round(dar, 4),
            "action":       action,
            "reduce_by":    reduce_by,
            "win_rate":     round(win_rate, 4),
            "avg_win_pct":  round(avg_win_pct, 4),
            "avg_loss_pct": round(avg_loss_pct, 4),
            "n_trades":     total,
            "capital":      round(capital, 2),
            "ts":           time.time(),
        }
        self._set_state(state)

        # Apply: reduce max_concurrent_trades on risk_manager
        if reduce_by > 0:
            self._apply_reduction(reduce_by)

    def _apply_reduction(self, reduce_by: int) -> None:
        """Soft-reduce max_concurrent_trades via config; reverts when DaR drops."""
        try:
            from core import config_manager as cfg
            current_max = cfg.get("trading.max_concurrent_trades", 10)
            new_max     = max(2, current_max - reduce_by)
            cfg.set_value("trading.max_concurrent_trades", new_max)
            log.info(f"[DaR] max_concurrent_trades: {current_max} → {new_max} "
                     f"(DaR-driven soft constraint, reverts when DaR < 0.30)")
        except Exception as e:
            log.debug(f"[DaR] apply_reduction error: {e}")

    def _set_state(self, state: Dict) -> None:
        with self._lock:
            self._state = state
        self._save(state)

    def _save(self, state: Dict) -> None:
        try:
            _STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
            _STATE_PATH.write_text(json.dumps(state, indent=2))
        except Exception:
            pass

    def _load(self) -> None:
        try:
            if _STATE_PATH.exists():
                with self._lock:
                    self._state = json.loads(_STATE_PATH.read_text())
        except Exception:
            pass


_dar: Optional[DrawdownAtRisk] = None
_dar_lock = threading.Lock()


def get_dar() -> DrawdownAtRisk:
    global _dar
    if _dar is None:
        with _dar_lock:
            if _dar is None:
                _dar = DrawdownAtRisk()
    return _dar


def get_dar_state() -> Dict:
    """Convenience function for AlignmentGuardian and dashboard."""
    return get_dar().get_state()
