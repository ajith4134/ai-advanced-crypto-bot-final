"""
Strategy Coroner — monitors rolling strategy performance and auto-suspends
strategies that prove consistently unprofitable, protecting capital from
repeatedly bad setups.

Data-driven trigger: from 805 trades, four strategies had 35-40% win rate
and consistently negative avg PnL (range_breakout, volume_breakout,
volume_surge, macd_trend). This module auto-detects and suspends them.

Rules:
  Hard-suspend : WR < 15%  AND  avg PnL < 0  after  8+ trades → instant suspend
                 (catches clearly broken strategies before window fills)
  Suspend      : rolling 20-trade WR < 42%  AND  avg PnL < 0
  Re-activate  : suspended AND rolling 30-trade WR ≥ 48%
  Watch-list   : WR 42-48% → allow trades but reduce size by 50%
  Star         : avg_pnl > 0 AND MFE > MAE AND n ≥ 5 → boost size by 1.3×

Integrated into:
  strategies/selector.py  → checks is_suspended() before including strategy
  paper_trader + live_trader → record outcome → Coroner updates state
"""
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, Deque, Optional, Set

from core.logger import get_logger

log = get_logger("strategy_coroner")

# ── Bayesian suspension thresholds ─────────────────────────────────────────────
# Instead of hard WR thresholds, the Coroner now uses the posterior probability
# P(true_WR < threshold) computed from Beta(wins+1, losses+1).
# This naturally requires more evidence to suspend strategies with few trades.
#
# Example: 8 trades, 2 wins (25% WR) → Beta(3,7) → P(θ<0.38) ≈ 0.75 → not suspended
#          20 trades, 6 wins (30% WR) → Beta(7,15) → P(θ<0.38) ≈ 0.84 → not suspended
#          30 trades, 9 wins (30% WR) → Beta(10,22) → P(θ<0.38) ≈ 0.93 → SUSPENDED
#
_SUSPEND_WR            = 0.38   # suspension threshold on true WR
_REACTIVATE_WR         = 0.45   # recovery threshold on true WR
_WATCH_WR              = 0.45   # watch zone floor (Bayesian size scaling)
_SUSPEND_CONFIDENCE    = 0.85   # P(true_WR < _SUSPEND_WR) must exceed this to suspend
_REACTIVATE_CONFIDENCE = 0.70   # P(true_WR > _REACTIVATE_WR) must exceed this to reactivate
_HARD_SUSPEND_WR       = 0.12   # hard floor — if posterior mode below this → instant suspend
_HARD_SUSPEND_MIN      = 20     # minimum trades before any suspension evaluation
_SUSPEND_WINDOW        = 30     # recent-trade window for rolling evaluation
_REACTIVATE_WINDOW     = 40     # recent-trade window for reactivation check


def _beta_p_below(wins: int, losses: int, threshold: float) -> float:
    """P(θ < threshold) from Beta(wins+1, losses+1) posterior."""
    try:
        from scipy.stats import beta as _beta_dist
        return float(_beta_dist.cdf(threshold, wins + 1, losses + 1))
    except Exception:
        # Fallback: smooth probability estimate when scipy unavailable.
        # Uses Jeffrey's-prior posterior mean (wins+0.5)/(n+1) and maps
        # the distance to threshold onto [0, 1] so the caller receives a
        # real probability rather than a hard 0/1 boolean.
        n = wins + losses
        if n == 0:
            return 0.5
        posterior_mean = (wins + 0.5) / (n + 1.0)
        # Sigmoid-style mapping: further below threshold → closer to 1.0
        margin = threshold - posterior_mean
        return float(max(0.0, min(1.0, 0.5 + margin * 5.0)))


def _beta_p_above(wins: int, losses: int, threshold: float) -> float:
    """P(θ > threshold) = 1 − P(θ ≤ threshold) from Beta posterior."""
    return 1.0 - _beta_p_below(wins, losses, threshold)


@dataclass
class StrategyRecord:
    """Tracks recent outcomes for one strategy."""
    name:     str
    outcomes: Deque[bool]  = field(default_factory=lambda: deque(maxlen=50))
    pnls:     Deque[float] = field(default_factory=lambda: deque(maxlen=50))
    suspended:bool = False
    suspended_at: float = 0.0
    suspension_count: int = 0
    last_updated: float = field(default_factory=time.time)
    # MFE/MAE loaded from strategy_performance table at startup.
    # Used by get_size_multiplier() to identify star performers (MFE > MAE).
    avg_mfe: float = 0.0
    avg_mae: float = 0.0

    @property
    def win_rate(self) -> float:
        if not self.outcomes:
            return 0.5   # neutral when no data
        return sum(self.outcomes) / len(self.outcomes)

    @property
    def avg_pnl(self) -> float:
        if not self.pnls:
            return 0.0
        return sum(self.pnls) / len(self.pnls)

    @property
    def n_trades(self) -> int:
        return len(self.outcomes)

    def status(self) -> str:
        if self.n_trades < 10:
            return "insufficient_data"
        wr = self.win_rate
        if self.suspended:
            return "suspended"
        if wr < _WATCH_WR:
            return "watch_list"    # 42–48%: half size
        return "active"


class StrategyCoroner:
    """
    Monitors per-strategy rolling performance and enforces auto-suspension
    of underperforming strategies.

    Thread-safe. Records are updated after every trade close.
    Selector queries is_suspended() / get_size_multiplier() before entry.
    """

    def __init__(self):
        self._lock    = threading.Lock()
        self._records: Dict[str, StrategyRecord] = {}
        self._load_from_db()

    def _load_from_db(self) -> None:
        """Bootstrap record state from the strategy_performance table."""
        try:
            from database.db_manager import get_strategy_performance
            perfs = get_strategy_performance(limit=200)
            with self._lock:
                for p in perfs:
                    name = p.get("strategy_name", "")
                    if not name:
                        continue
                    rec = StrategyRecord(name=name)
                    n        = int(p.get("total_trades", 0) or 0)
                    _raw_wr  = p.get("win_rate")            # explicit None check — avoids
                    wr       = float(_raw_wr) if _raw_wr is not None else 0.5  # 0.0 or 0.5 = 0.5 bug
                    # Synthetic population: fill outcomes proportionally so
                    # the Coroner starts informed rather than neutral.
                    rec.avg_mfe = float(p.get("avg_mfe", 0) or 0)
                    rec.avg_mae = float(p.get("avg_mae", 0) or 0)
                    if n >= 10:
                        wins  = int(round(min(n, 50) * wr))
                        total = min(n, 50)
                        for i in range(total):
                            rec.outcomes.append(i < wins)
                            rec.pnls.append(float(p.get("avg_pnl", 0) or 0))
                    avg_p  = float(p.get("avg_pnl", 0) or 0)
                    wins_n = int(round(wr * n))
                    losses_n = n - wins_n
                    # Bayesian pre-suspension on boot
                    p_hard = _beta_p_below(wins_n, losses_n, _HARD_SUSPEND_WR)
                    p_roll = _beta_p_below(wins_n, losses_n, _SUSPEND_WR)
                    if avg_p < 0 and n >= _HARD_SUSPEND_MIN and p_hard >= 0.90:
                        rec.suspended    = True
                        rec.suspended_at = time.time()
                        log.info(f"[Coroner] Hard-pre-suspended '{name}' "
                                 f"P(WR<{_HARD_SUSPEND_WR*100:.0f}%)={p_hard*100:.0f}% n={n}")
                    elif avg_p < 0 and n >= _SUSPEND_WINDOW and p_roll >= _SUSPEND_CONFIDENCE:
                        rec.suspended    = True
                        rec.suspended_at = time.time()
                        log.info(f"[Coroner] Bayesian-pre-suspended '{name}' "
                                 f"P(WR<{_SUSPEND_WR*100:.0f}%)={p_roll*100:.0f}% n={n}")
                    self._records[name] = rec
        except Exception as _e:
            log.debug(f"[Coroner] DB bootstrap error: {_e}")

    # ── Public API ─────────────────────────────────────────────────────────────

    def record_outcome(self, strategy_name: str, won: bool, pnl: float) -> None:
        """
        Call after every trade close. Updates the rolling window and
        re-evaluates suspend/re-activate status.
        """
        with self._lock:
            rec = self._records.setdefault(
                strategy_name, StrategyRecord(name=strategy_name)
            )
            rec.outcomes.append(won)
            rec.pnls.append(pnl)
            rec.last_updated = time.time()
            self._evaluate(rec)

    def is_suspended(self, strategy_name: str) -> bool:
        """Returns True if this strategy is currently suspended (block entry)."""
        with self._lock:
            rec = self._records.get(strategy_name)
            return rec.suspended if rec else False

    def get_size_multiplier(self, strategy_name: str) -> float:
        """
        Returns a Bayesian position-size multiplier based on posterior confidence
        that the strategy's true win rate is below the suspension threshold.

          P(WR < 0.38) < 0.30  → 1.0 (healthy) or 1.3 (star)
          P(WR < 0.38) 0.30–0.50 → 0.85 (mild concern)
          P(WR < 0.38) 0.50–0.70 → 0.70 (watch)
          P(WR < 0.38) 0.70–0.85 → 0.55 (heavy concern)
          P(WR < 0.38) ≥ 0.85   → 0.0  (suspended)
        """
        with self._lock:
            rec = self._records.get(strategy_name)
            if rec is None:
                return 1.0
            if rec.suspended:
                return 0.0
            if rec.n_trades < 5:
                return 1.0

            wins   = sum(rec.outcomes)
            losses = rec.n_trades - wins
            p_fail = _beta_p_below(wins, losses, _SUSPEND_WR)

            # Star performer tier: strong positive signal
            if (rec.avg_pnl > 0 and rec.avg_mfe > 0
                    and rec.avg_mfe > rec.avg_mae and p_fail < 0.20):
                return 1.3

            # Graduated Bayesian size scaling
            if p_fail >= 0.70:
                return 0.55
            if p_fail >= 0.50:
                return 0.70
            if p_fail >= 0.30:
                return 0.85
            return 1.0

    def get_suspended_strategies(self) -> Set[str]:
        with self._lock:
            return {n for n, r in self._records.items() if r.suspended}

    def get_status_report(self) -> Dict:
        """Dashboard / overseer status snapshot."""
        with self._lock:
            suspended  = [n for n, r in self._records.items() if r.suspended]
            watch      = [n for n, r in self._records.items()
                          if not r.suspended and r.n_trades >= 10
                          and r.win_rate < _WATCH_WR]
            active     = [n for n, r in self._records.items()
                          if not r.suspended and (r.n_trades < 10
                                                   or r.win_rate >= _WATCH_WR)]
            return {
                "total_tracked":  len(self._records),
                "suspended":      suspended,
                "watch_list":     watch,
                "active":         active,
                "n_suspended":    len(suspended),
                "n_watch":        len(watch),
            }

    # ── Internal evaluation ────────────────────────────────────────────────────

    def _evaluate(self, rec: StrategyRecord) -> None:
        """Re-assess suspend / re-activate using Bayesian Beta posteriors.
        Must be called with self._lock held."""
        if rec.n_trades < _HARD_SUSPEND_MIN:
            return

        ap   = rec.avg_pnl
        wins = sum(rec.outcomes)
        n    = rec.n_trades
        losses = n - wins

        if rec.suspended:
            # Re-activation: need P(true_WR > _REACTIVATE_WR) > _REACTIVATE_CONFIDENCE
            recent = list(rec.outcomes)[-_REACTIVATE_WINDOW:]
            r_wins   = sum(recent)
            r_losses = len(recent) - r_wins
            p_recover = _beta_p_above(r_wins, r_losses, _REACTIVATE_WR)
            if p_recover >= _REACTIVATE_CONFIDENCE:
                rec.suspended = False
                log.info(
                    f"[Coroner] ✅ RE-ACTIVATED '{rec.name}' "
                    f"P(WR>{_REACTIVATE_WR*100:.0f}%)={p_recover*100:.0f}% "
                    f"(last {len(recent)} trades, wins={r_wins})"
                )
                try:
                    from ai_civilization.evolution.genome_trade_bridge import (
                        reactivate_genome_for_strategy)
                    reactivate_genome_for_strategy(rec.name)
                except Exception:
                    pass
        else:
            # Hard-suspend: P(true_WR < _HARD_SUSPEND_WR) very high → strategy never worked
            p_hard = _beta_p_below(wins, losses, _HARD_SUSPEND_WR)
            if p_hard >= 0.90 and ap < 0:
                rec.suspended      = True
                rec.suspended_at   = time.time()
                rec.suspension_count += 1
                log.warning(
                    f"[Coroner] ⛔ HARD-SUSPENDED '{rec.name}' "
                    f"P(WR<{_HARD_SUSPEND_WR*100:.0f}%)={p_hard*100:.0f}% "
                    f"avgPnL={ap:.3f}% (n={n})"
                )
                try:
                    from ai_civilization.evolution.genome_trade_bridge import (
                        suspend_genome_for_strategy)
                    suspend_genome_for_strategy(rec.name, reason="coroner_hard")
                except Exception:
                    pass
                return

            # Rolling-window Bayesian suspend using last _SUSPEND_WINDOW trades
            recent = list(rec.outcomes)[-_SUSPEND_WINDOW:]
            if len(recent) >= _SUSPEND_WINDOW:
                r_wins   = sum(recent)
                r_losses = len(recent) - r_wins
                p_fail   = _beta_p_below(r_wins, r_losses, _SUSPEND_WR)
                if p_fail >= _SUSPEND_CONFIDENCE and ap < 0:
                    rec.suspended      = True
                    rec.suspended_at   = time.time()
                    rec.suspension_count += 1
                    log.warning(
                        f"[Coroner] ⛔ BAYESIAN-SUSPENDED '{rec.name}' "
                        f"P(WR<{_SUSPEND_WR*100:.0f}%)={p_fail*100:.0f}% "
                        f"avgPnL={ap:.3f}% (n={n}, suspension #{rec.suspension_count})"
                    )
                    try:
                        from ai_civilization.evolution.genome_trade_bridge import (
                            suspend_genome_for_strategy)
                        suspend_genome_for_strategy(rec.name, reason="coroner_bayesian")
                    except Exception:
                        pass
                elif p_fail >= 0.50 and ap < 0:
                    log.debug(
                        f"[Coroner] ⚠ WATCH '{rec.name}' "
                        f"P(WR<{_SUSPEND_WR*100:.0f}%)={p_fail*100:.0f}% "
                        f"avgPnL={ap:.3f}% → size scaled"
                    )


# ── Singleton ──────────────────────────────────────────────────────────────────

_coroner: Optional[StrategyCoroner] = None
_coroner_lock = threading.Lock()


def get_strategy_coroner() -> StrategyCoroner:
    global _coroner
    with _coroner_lock:
        if _coroner is None:
            _coroner = StrategyCoroner()
            log.info(f"[Coroner] Loaded — "
                     f"{len(_coroner.get_suspended_strategies())} strategies pre-suspended")
    return _coroner
