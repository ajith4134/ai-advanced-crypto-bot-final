"""
Idea Intelligence Engine
=========================
Tracks the real-world performance of every named experimental idea and uses
Thompson Sampling (Bayesian multi-armed bandit) to adaptively shift the
exploration budget toward ideas that are generating profit — while still
exploring underperformers enough to detect market-regime changes.

How it works
------------
Each idea has a Beta(alpha, beta) distribution where:
  alpha = wins + 1   (successes + Laplace prior)
  beta  = losses + 1 (failures  + Laplace prior)

On every bar where multiple ideas fire simultaneously, a random sample
from each idea's Beta distribution is drawn.  The idea with the highest
sampled value is selected.  This is Thompson Sampling:
  - High performers (high WR) have tight, high distributions → often win
  - Low performers have wide, low distributions → rarely win but sometimes
    get explored (natural exploration-exploitation balance)
  - Brand-new ideas start at Beta(1,1) = uniform → fair initial chance

Suspension
----------
After _MIN_TRIALS trials, if WR < _SUSPEND_WR_THRESHOLD:
  The idea is suspended (skipped in detect()).
After _REACTIVATE_DAYS days, suspended ideas are automatically reactivated
so they can be tested again (market regimes change).

Persistence
-----------
Stats are saved to storage/idea_intelligence.json on every update.
Loaded at startup.  Dashboard reads from get_all_stats().
"""

import json
import os
import random
import threading
from datetime import datetime, timezone, timedelta
from typing import Dict, Optional, Tuple
from core.logger import get_logger

log = get_logger("idea_intelligence")

_STATS_FILE            = "storage/idea_intelligence.json"
_MIN_TRIALS_SUSPEND    = 20     # minimum closed trades before suspension eligible
_SUSPEND_WR_THRESHOLD  = 0.18   # WR < 18% after 20+ trades → suspend
_REACTIVATE_DAYS       = 7      # suspended ideas auto-reactivate after 7 days
_PROMOTE_WR_THRESHOLD  = 0.55   # WR > 55% = "top performer" badge

# Canonical list of all 20 named exploration ideas.
# Used by proactive fill logic to pick the least-tested idea next.
ALL_EXPLORATION_IDEA_NAMES: list = [
    "CVD_DIVERGENCE_REVERSAL",
    "VOLATILITY_SQUEEZE_IGNITION",
    "WYCKOFF_SPRING",
    "LIQUIDATION_CASCADE_RIDE",
    "SESSION_OPEN_BREAKOUT",
    "OI_PRICE_DIVERGENCE",
    "FUNDING_EXTREME_REVERSAL",
    "PANIC_BOTTOM_BOUNCE",
    "CROSS_SECTIONAL_MOMENTUM",
    "SMART_MONEY_ORDER_BLOCK",
    "BTC_ETH_STAT_ARB",
    "ALTCOIN_SEASON_ROTATION",
    "CASCADE_AFTERMATH",
    "ANTI_SIGNAL",
    "UNCERTAINTY_EXPLORER",
    "REGIME_GAP_EXPLORER",
    "CARRY_EXPERIMENT",
    "RECOVERY_ARC",
    "DREAMER_GUIDED",
    "MICRO_SPIKE_SCALP",
    "USER_IDEA_ORIGINAL",   # generic exploration (no specific idea fired)
]


class IdeaStats:
    """Per-idea performance counters + suspension state."""
    __slots__ = ("wins", "total", "total_pnl", "suspended", "suspended_at",
                 "last_fired_at")

    def __init__(self):
        self.wins         = 0
        self.total        = 0
        self.total_pnl    = 0.0
        self.suspended    = False
        self.suspended_at: Optional[str] = None
        self.last_fired_at: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "wins":          self.wins,
            "total":         self.total,
            "total_pnl":     self.total_pnl,
            "suspended":     self.suspended,
            "suspended_at":  self.suspended_at,
            "last_fired_at": self.last_fired_at,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "IdeaStats":
        s = cls()
        s.wins          = int(d.get("wins",    0))
        s.total         = int(d.get("total",   0))
        s.total_pnl     = float(d.get("total_pnl", 0.0))
        s.suspended     = bool(d.get("suspended",  False))
        s.suspended_at  = d.get("suspended_at")
        s.last_fired_at = d.get("last_fired_at")
        return s


class IdeaIntelligence:
    """
    Thompson-Sampling-based idea performance tracker.

    Public API
    ----------
    update(idea, won, pnl_pct)     — call after every exploration trade closes
    thompson_weight(idea)          — sample from Beta posterior (for selection)
    is_suspended(idea)             — True if idea is currently suspended
    get_all_stats()                — full dict for dashboard display
    select_from_candidates(list)   — Thompson-sample the best of several firing ideas
    """

    def __init__(self):
        self._lock  = threading.Lock()
        self._stats: Dict[str, IdeaStats] = {}
        self._load()
        log.info(f"IdeaIntelligence loaded — {len(self._stats)} ideas tracked")

    # ── Outcome feed ──────────────────────────────────────────────────────────

    def update(self, idea: str, won: bool, pnl_pct: float) -> None:
        """
        Record the outcome of a closed exploration trade.
        Called by paper_trader._close_trade() for every exploration.
        """
        with self._lock:
            if idea not in self._stats:
                self._stats[idea] = IdeaStats()
            s = self._stats[idea]
            s.total     += 1
            s.wins      += 1 if won else 0
            s.total_pnl += pnl_pct
            s.last_fired_at = datetime.now(timezone.utc).isoformat()

            wr = s.wins / s.total if s.total > 0 else 0.0

            # Suspension check
            if (s.total >= _MIN_TRIALS_SUSPEND and
                    wr < _SUSPEND_WR_THRESHOLD and
                    not s.suspended):
                s.suspended    = True
                s.suspended_at = datetime.now(timezone.utc).isoformat()
                log.warning(
                    f"[IdeaIntelligence] SUSPENDED {idea} — "
                    f"WR={wr*100:.1f}% after {s.total} trades "
                    f"(threshold {_SUSPEND_WR_THRESHOLD*100:.0f}%)"
                )

            # Promotion log
            if won and wr >= _PROMOTE_WR_THRESHOLD and s.total >= 10:
                log.info(
                    f"[IdeaIntelligence] TOP PERFORMER {idea} — "
                    f"WR={wr*100:.1f}% avg_pnl={s.total_pnl/s.total:.2f}% "
                    f"({s.total} trades)"
                )

        self._save()

    # ── Thompson Sampling ─────────────────────────────────────────────────────

    def thompson_weight(self, idea: str) -> float:
        """
        Draw a sample from Beta(wins+1, losses+1) for this idea.
        Higher-performing ideas will tend to produce higher samples.
        New ideas start at Beta(1,1) = Uniform[0,1] → fair initial chance.
        """
        with self._lock:
            s = self._stats.get(idea)
        wins   = s.wins   if s else 0
        total  = s.total  if s else 0
        losses = total - wins
        alpha  = wins   + 1.0  # Laplace prior
        beta   = losses + 1.0
        try:
            return random.betavariate(alpha, beta)
        except (ValueError, ZeroDivisionError):
            return 0.5

    def select_from_candidates(self, candidates: list) -> dict:
        """
        Given a list of dicts {"idea":..., "direction":..., "confidence":...},
        use Thompson Sampling to select the one most likely to win.

        Logs the selection with all candidate weights for transparency.
        """
        if not candidates:
            return None
        if len(candidates) == 1:
            return candidates[0]

        weights = [(c, self.thompson_weight(c["idea"])) for c in candidates]
        best    = max(weights, key=lambda x: x[1])
        selected = best[0]
        cand_str = ", ".join(f"{c['idea']}:{w:.2f}" for c, w in weights)
        log.info(
            f"[IdeaIntelligence] Thompson selected {selected['idea']} "
            f"from {len(candidates)} candidates [{cand_str}]"
        )
        return selected

    # ── Suspension check ──────────────────────────────────────────────────────

    def is_suspended(self, idea: str) -> bool:
        """
        Returns True if the idea is currently suspended.
        Automatically reactivates ideas that have been suspended for
        _REACTIVATE_DAYS days (market regimes change, worth re-testing).
        """
        with self._lock:
            s = self._stats.get(idea)
            if s is None or not s.suspended:
                return False
            # Auto-reactivate after timeout
            if s.suspended_at:
                try:
                    dt = datetime.fromisoformat(s.suspended_at)
                    if datetime.now(timezone.utc) - dt >= timedelta(days=_REACTIVATE_DAYS):
                        s.suspended    = False
                        s.suspended_at = None
                        log.info(f"[IdeaIntelligence] REACTIVATED {idea} after {_REACTIVATE_DAYS}d timeout")
                        return False
                except Exception:
                    pass
            return True

    # ── Dashboard stats ───────────────────────────────────────────────────────

    def get_all_stats(self) -> Dict[str, dict]:
        """
        Full per-idea stats dict for the dashboard panel.
        Keys: total, wins, losses, win_rate, avg_pnl, total_pnl,
              suspended, thompson_weight, last_fired_at, status, capital_multiplier
        """
        result = {}
        with self._lock:
            for idea, s in sorted(self._stats.items()):
                total  = s.total
                wins   = s.wins
                losses = total - wins
                wr     = wins / total if total > 0 else None
                avg_p  = s.total_pnl / total if total > 0 else None
                th_w   = self.thompson_weight(idea)
                status = (
                    "suspended" if s.suspended else
                    "top"       if (wr is not None and wr >= _PROMOTE_WR_THRESHOLD and total >= 10) else
                    "learning"  if total < _MIN_TRIALS_SUSPEND else
                    "active"
                )
                result[idea] = {
                    "total":              total,
                    "wins":               wins,
                    "losses":             losses,
                    "win_rate":           wr,
                    "avg_pnl_pct":        avg_p,
                    "total_pnl_pct":      s.total_pnl,
                    "suspended":          s.suspended,
                    "thompson_weight":    th_w,
                    "last_fired_at":      s.last_fired_at,
                    "status":             status,
                    "capital_multiplier": self.get_capital_multiplier(idea),
                }
        return result

    def get_capital_multiplier(self, idea: str) -> float:
        """
        Returns a capital scaling multiplier for this idea based on its live track record.

        The multiplier is applied in paper_trader when an idea fires, so ideas that
        have proven themselves get a proportionally larger slice of the exploration
        budget — and ideas underperforming get less exposure until they improve.

        Scale:
          < 10 trades (still learning)  → 1.0× (neutral, don't punish new ideas)
          WR ≥ 60% and avg PnL ≥ 0.8%  → up to 2.5× (top performer)
          WR ≥ 50% and avg PnL ≥ 0.3%  → up to 1.8× (good performer)
          WR 35–50%                      → 1.0× (neutral)
          WR < 35%                       → 0.6× (reduce exposure)
          suspended                      → 0.5× (safety floor; idea is usually blocked)
        """
        with self._lock:
            s = self._stats.get(idea)
        if s is None or s.total < 10:
            return 1.0

        wr      = s.wins / s.total
        avg_pnl = s.total_pnl / s.total

        if s.suspended:
            return 0.5

        if wr >= 0.60 and avg_pnl >= 0.8:
            mult = 1.0 + (wr - 0.50) * 3.0 + avg_pnl * 0.5
            return round(min(2.5, mult), 2)

        if wr >= 0.50 and avg_pnl >= 0.3:
            mult = 1.0 + (wr - 0.50) * 2.0 + avg_pnl * 0.3
            return round(min(1.8, mult), 2)

        if wr < 0.35:
            return round(max(0.6, 0.8 + wr * 0.5), 2)

        return 1.0

    def get_ranked_ideas(self) -> list:
        """
        Returns a list of dicts, sorted best-to-worst by composite score.

        Composite score = WR × 0.6 + clipped(avg_pnl / 2.0) × 0.4
        Ideas with < 5 trades are appended at the end with rank None
        (still learning — not enough data to rank meaningfully).

        Each dict keys: rank, idea, score, capital_multiplier, + all get_all_stats() fields.
        """
        stats = self.get_all_stats()
        ranked   = []
        learning = []

        for idea, d in stats.items():
            if d["total"] >= 5 and d["avg_pnl_pct"] is not None:
                wr    = d["win_rate"] or 0.0
                avg_p = d["avg_pnl_pct"] or 0.0
                score = wr * 0.6 + min(max(avg_p / 2.0, -0.5), 0.5) * 0.4
                ranked.append((idea, score, d))
            else:
                learning.append((idea, d))

        ranked.sort(key=lambda x: x[1], reverse=True)

        result = []
        for i, (idea, score, d) in enumerate(ranked):
            result.append({
                "rank":               i + 1,
                "idea":               idea,
                "score":              round(score, 4),
                "capital_multiplier": self.get_capital_multiplier(idea),
                **d,
            })
        for idea, d in learning:
            result.append({
                "rank":               None,
                "idea":               idea,
                "score":              None,
                "capital_multiplier": self.get_capital_multiplier(idea),
                **d,
            })
        return result

    def get_top_performers(self, n: int = 3) -> list:
        """Return top N ideas by avg PnL (minimum 5 trades each)."""
        stats = self.get_all_stats()
        qualified = [
            (idea, d) for idea, d in stats.items()
            if d["total"] >= 5 and d["avg_pnl_pct"] is not None
               and not d["suspended"]
        ]
        qualified.sort(key=lambda x: x[1]["avg_pnl_pct"], reverse=True)
        return qualified[:n]

    def get_suspended_ideas(self) -> list:
        """Return list of currently suspended idea names."""
        with self._lock:
            return [idea for idea, s in self._stats.items() if s.suspended]

    def get_least_tested_ideas(self, n: int = 5,
                                exclude_suspended: bool = True) -> list:
        """
        Return the `n` idea names with fewest total closed trades,
        sorted ascending (least tested first).

        Used by the proactive exploration fill system to ensure all ideas
        receive roughly equal testing budget — the least-explored idea gets
        the next proactive slot, giving every idea a fair data sample before
        any comparative analysis is done.

        Args:
          n                 — how many ideas to return
          exclude_suspended — skip ideas currently suspended (True by default)
        """
        with self._lock:
            known_stats = dict(self._stats)

        result = []
        for idea in ALL_EXPLORATION_IDEA_NAMES:
            if exclude_suspended and self.is_suspended(idea):
                continue
            total = known_stats[idea].total if idea in known_stats else 0
            result.append((idea, total))

        # Sort by total ascending (least tested first), then alphabetically
        result.sort(key=lambda x: (x[1], x[0]))
        return [idea for idea, _ in result[:n]]

    # ── Persistence ───────────────────────────────────────────────────────────

    def _save(self) -> None:
        try:
            os.makedirs(os.path.dirname(_STATS_FILE), exist_ok=True)
            payload = {k: v.to_dict() for k, v in self._stats.items()}
            with open(_STATS_FILE, "w") as f:
                json.dump(payload, f, indent=2)
        except Exception as _e:
            log.debug(f"[IdeaIntelligence] save failed: {_e}")

    def _load(self) -> None:
        try:
            if os.path.exists(_STATS_FILE):
                with open(_STATS_FILE) as f:
                    raw = json.load(f)
                self._stats = {k: IdeaStats.from_dict(v) for k, v in raw.items()}
        except Exception as _e:
            log.debug(f"[IdeaIntelligence] load failed: {_e}")
            self._stats = {}


# ── Module singleton ──────────────────────────────────────────────────────────

_intelligence: Optional[IdeaIntelligence] = None
_intelligence_lock = threading.Lock()


def get_idea_intelligence() -> IdeaIntelligence:
    global _intelligence
    with _intelligence_lock:
        if _intelligence is None:
            _intelligence = IdeaIntelligence()
    return _intelligence
