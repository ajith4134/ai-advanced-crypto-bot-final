"""
Survival Governor — Hard Governance Layer Over All Intelligence Engines

The most important component of the self-learning system.
Every other engine (DirBias, MetaFail, Winner Miner, Bandit) can make
mistakes, overfit, or lock the bot into a bad pattern.
The Survival Governor is the circuit breaker that prevents this.

Four responsibilities:

  1. EXPLORATION FLOOR ENFORCER
     Tracks the rolling 50-trade exploration rate.
     If it drops below 10%, forces the next trade to be exploration.
     No engine, configuration, or market condition can suppress exploration
     below 10% — this ensures the bot always collects diverse training data
     and never fully converges on a narrow policy.

  2. ENGINE AUTHORITY MONITOR
     Tracks how aggressively each engine is influencing trade decisions.
     If any single engine is reducing/blocking >65% of signals evaluated,
     that engine is likely overfitting and its authority is halved until
     it rebalances (falls back below 40% influence).
     Rebalancing is automatic — no manual intervention needed.

  3. WALK-FORWARD CONSISTENCY VALIDATOR
     Before any engine can hard-block a (symbol, regime, direction) combo,
     the block recommendation must have been issued on 3+ consecutive
     independent evaluations (not just one anomalous data point).
     This prevents a single bad trading session from permanently suppressing
     a profitable pattern.

  4. P&L DEGRADATION CIRCUIT BREAKER
     Tracks net P&L per session (calendar day or bot restart).
     If 5+ consecutive sessions are net-negative despite the intelligence
     engines being active, it means the engines are making things worse —
     enter "degraded mode":
       - All engine hard-blocks → size-reductions only
       - Exploration rate forced to ≥ 30%
       - Engine authority halved
     Degraded mode lifts after 2 consecutive positive sessions.

Storage: storage/survival_governor.json
"""

import json
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from core.logger import get_logger

log = get_logger("survival_governor")

_STATE_PATH = Path("storage/survival_governor.json")
_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)

# ── Tunable constants ──────────────────────────────────────────────────────────
_EXPL_WINDOW          = 50    # rolling window for exploration rate check
_EXPL_FLOOR           = 0.10  # minimum exploration rate (10%)
_EXPL_DEGRADED_FLOOR  = 0.30  # minimum exploration rate in degraded mode

_ENGINE_INFLUENCE_WINDOW   = 100  # trades to measure per-engine influence
_ENGINE_OVERFIT_THRESHOLD  = 0.65  # if engine influences >65% of trades → overfit signal
_ENGINE_REBALANCE_THRESHOLD= 0.40  # engine rebalances when influence drops below this
_ENGINE_AUTHORITY_PENALTY  = 0.50  # authority multiplier when engine is overfitting

_CONSISTENCY_WINDOW   = 3     # consecutive same-recommendation before promoting block

_DEGRADED_SESSIONS    = 5     # consecutive negative sessions → enter degraded mode
_RECOVERY_SESSIONS    = 2     # consecutive positive sessions → exit degraded mode
_SESSION_WINDOW       = 100   # max trades per session window for session P&L calc


class _EngineRecord:
    """Tracks one engine's influence over recent trades."""

    __slots__ = ("name", "evaluations", "influences", "authority", "overfit_since")

    def __init__(self, name: str):
        self.name        = name
        self.evaluations: deque = deque(maxlen=_ENGINE_INFLUENCE_WINDOW)  # 1 per trade evaluated
        self.influences:  deque = deque(maxlen=_ENGINE_INFLUENCE_WINDOW)  # 1 if engine influenced this trade
        self.authority   = 1.0    # current authority multiplier (0.5 if overfitting)
        self.overfit_since: Optional[float] = None

    @property
    def influence_rate(self) -> float:
        if not self.evaluations:
            return 0.0
        return sum(self.influences) / len(self.evaluations)


class SurvivalGovernor:
    """Singleton. Use get_survival_governor()."""

    def __init__(self):
        self._lock = threading.Lock()

        # Responsibility 1: Exploration floor
        self._trade_types: deque = deque(maxlen=_EXPL_WINDOW)  # True = exploration

        # Responsibility 2: Engine authority
        self._engines: Dict[str, _EngineRecord] = {}

        # Responsibility 3: Walk-forward consistency
        # key → deque of recent recommendations ("block"/"reduce"/"approve")
        self._consistency: Dict[str, deque] = {}

        # Responsibility 4: P&L degradation
        self._session_pnls: deque = deque(maxlen=20)  # net P&L per session
        self._current_session_pnl = 0.0
        self._session_trade_count = 0
        self._degraded_mode       = False
        self._consecutive_negative = 0
        self._consecutive_positive = 0
        self._session_id          = self._new_session_id()

        self._load_state()
        log.info(f"[SurvivalGovernor] loaded — "
                 f"degraded={self._degraded_mode} "
                 f"expl_rate={self.exploration_rate:.0%}")

    # ── Public API — called by paper_trader ────────────────────────────────────

    def check_pre_trade(self, is_exploration: bool, n_open_trades: int,
                        max_trades: int) -> Dict:
        """
        Call this just before opening any trade.
        Returns governance directives the paper_trader must honour.

        Returns:
          force_exploration  bool  — must override _is_exploration = True
          min_size_usdt      float — minimum capital regardless of engine outputs
          authority_mult     float — multiply _combined_size_mult by this
          degraded_mode      bool  — currently in degraded mode
          reasoning          str
        """
        with self._lock:
            degraded = self._degraded_mode

        expl_rate = self.exploration_rate
        force_expl = False
        reasoning_parts = []

        # Rule 1: Exploration floor
        expl_floor = _EXPL_DEGRADED_FLOOR if degraded else _EXPL_FLOOR
        if expl_rate < expl_floor and not is_exploration:
            force_expl = True
            reasoning_parts.append(
                f"expl_floor enforced: rate={expl_rate:.0%} < {expl_floor:.0%}"
            )

        # Rule 2: If degraded, minimum exploration 30%
        if degraded and not is_exploration and expl_rate < _EXPL_DEGRADED_FLOOR:
            force_expl = True
            reasoning_parts.append("degraded_mode: forcing exploration ≥30%")

        # Authority multiplier (product of all overfitting engine penalties)
        auth_mult = 1.0
        with self._lock:
            for eng in self._engines.values():
                if eng.authority < 1.0:
                    auth_mult *= eng.authority
                    reasoning_parts.append(f"{eng.name} authority×{eng.authority:.2f}")

        if degraded:
            auth_mult *= 0.5
            reasoning_parts.append("degraded_mode: authority×0.5")

        return {
            "force_exploration": force_expl,
            "min_size_usdt":     10.0,
            "authority_mult":    float(auth_mult),
            "degraded_mode":     degraded,
            "reasoning":         "; ".join(reasoning_parts) if reasoning_parts else "ok",
        }

    def record_trade(self, is_exploration: bool, won: bool, pnl_usdt: float) -> None:
        """
        Call after every trade closes.
        Updates exploration rate and session P&L tracking.
        """
        with self._lock:
            self._trade_types.append(is_exploration)
            self._current_session_pnl  += pnl_usdt
            self._session_trade_count  += 1

            # End session every 50 trades (proxy for daily boundary)
            if self._session_trade_count >= _SESSION_WINDOW:
                self._close_session()

        self._save_async()

    def record_engine_influence(self, engine_name: str, influenced: bool) -> None:
        """
        Call after each trade evaluation for each engine.
        influenced=True means the engine reduced size or blocked the trade.
        """
        with self._lock:
            rec = self._engines.setdefault(engine_name, _EngineRecord(engine_name))
            rec.evaluations.append(1)
            rec.influences.append(1 if influenced else 0)
            self._check_engine_authority(rec)

    # ── Public API — called by DirBias / MetaFail ──────────────────────────────

    def validate_block(self, engine_name: str, key: str,
                       recommendation: str) -> bool:
        """
        Walk-forward consistency check before an engine can hard-block.

        The same engine+key combination must have recommended "block" (or "alert")
        on _CONSISTENCY_WINDOW consecutive independent evaluations before the
        governor approves a hard-block.

        Returns True if block is approved, False if not yet consistent.
        """
        with self._lock:
            # In degraded mode: never approve hard blocks
            if self._degraded_mode:
                return False

            ckey = f"{engine_name}:{key}"
            hist = self._consistency.setdefault(ckey, deque(maxlen=_CONSISTENCY_WINDOW))
            hist.append(recommendation)

            # Need _CONSISTENCY_WINDOW consecutive "bad" recommendations
            bad_recs = {"block", "alert", "warning"}
            if len(hist) >= _CONSISTENCY_WINDOW and all(r in bad_recs for r in hist):
                return True
            return False

    def get_engine_authority(self, engine_name: str) -> float:
        """
        Returns the current authority multiplier for an engine (0.5 if overfitting, 1.0 normal).
        Engines should multiply their size_mult by this before returning.
        """
        with self._lock:
            rec = self._engines.get(engine_name)
            if rec is None:
                return 1.0
            return rec.authority

    def can_hard_block(self, engine_name: str) -> bool:
        """Returns False if engine is in degraded mode or overfitting → no hard blocks."""
        with self._lock:
            if self._degraded_mode:
                return False
            rec = self._engines.get(engine_name)
            if rec and rec.authority < 1.0:
                return False
            return True

    # ── Properties ─────────────────────────────────────────────────────────────

    @property
    def exploration_rate(self) -> float:
        with self._lock:
            tt = list(self._trade_types)
        if not tt:
            return 0.5  # neutral on cold start
        return sum(tt) / len(tt)

    @property
    def is_degraded(self) -> bool:
        with self._lock:
            return self._degraded_mode

    def get_status(self) -> Dict:
        """Full status snapshot for dashboard/logging."""
        with self._lock:
            engine_stats = {
                name: {
                    "influence_rate": round(rec.influence_rate, 3),
                    "authority":      rec.authority,
                    "overfit_since":  rec.overfit_since,
                }
                for name, rec in self._engines.items()
            }
            session_pnls = list(self._session_pnls)
        return {
            "exploration_rate":     round(self.exploration_rate, 3),
            "exploration_floor":    _EXPL_DEGRADED_FLOOR if self._degraded_mode else _EXPL_FLOOR,
            "degraded_mode":        self._degraded_mode,
            "consecutive_negative": self._consecutive_negative,
            "consecutive_positive": self._consecutive_positive,
            "current_session_pnl":  round(self._current_session_pnl, 2),
            "session_history":      session_pnls[-5:],
            "engines":              engine_stats,
        }

    # ── Internal ───────────────────────────────────────────────────────────────

    def _check_engine_authority(self, rec: _EngineRecord) -> None:
        """Must be called with self._lock held."""
        rate = rec.influence_rate
        if rate > _ENGINE_OVERFIT_THRESHOLD and rec.authority == 1.0:
            rec.authority    = _ENGINE_AUTHORITY_PENALTY
            rec.overfit_since = time.time()
            log.warning(
                f"[SurvivalGovernor] ⚠ ENGINE OVERFIT: '{rec.name}' "
                f"influence={rate:.0%} > {_ENGINE_OVERFIT_THRESHOLD:.0%} threshold "
                f"→ authority×{_ENGINE_AUTHORITY_PENALTY}"
            )
        elif rate < _ENGINE_REBALANCE_THRESHOLD and rec.authority < 1.0:
            rec.authority    = 1.0
            rec.overfit_since = None
            log.info(
                f"[SurvivalGovernor] ✅ ENGINE REBALANCED: '{rec.name}' "
                f"influence={rate:.0%} → authority restored"
            )

    def _close_session(self) -> None:
        """Close the current session and evaluate degraded-mode trigger. Lock must be held."""
        self._session_pnls.append(self._current_session_pnl)
        session_won = self._current_session_pnl > 0

        if session_won:
            self._consecutive_positive += 1
            self._consecutive_negative  = 0
        else:
            self._consecutive_negative += 1
            self._consecutive_positive  = 0

        log.info(
            f"[SurvivalGovernor] Session closed: P&L=${self._current_session_pnl:.2f} "
            f"({'+' if session_won else '-'}) "
            f"neg_streak={self._consecutive_negative} pos_streak={self._consecutive_positive}"
        )

        # Enter degraded mode
        if (not self._degraded_mode
                and self._consecutive_negative >= _DEGRADED_SESSIONS):
            self._degraded_mode = True
            log.warning(
                f"[SurvivalGovernor] 🔴 DEGRADED MODE ACTIVATED — "
                f"{self._consecutive_negative} consecutive negative sessions. "
                f"All engine authority halved, exploration ≥ 30%."
            )

        # Exit degraded mode
        if (self._degraded_mode
                and self._consecutive_positive >= _RECOVERY_SESSIONS):
            self._degraded_mode = False
            log.info(
                f"[SurvivalGovernor] 🟢 DEGRADED MODE LIFTED — "
                f"{self._consecutive_positive} consecutive positive sessions."
            )

        # Reset session counters
        self._current_session_pnl  = 0.0
        self._session_trade_count  = 0
        self._session_id           = self._new_session_id()

    @staticmethod
    def _new_session_id() -> str:
        return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    def _save_async(self) -> None:
        threading.Thread(target=self._save_state, daemon=True).start()

    def _save_state(self) -> None:
        try:
            with self._lock:
                payload = {
                    "saved_at":             time.time(),
                    "trade_types":          list(self._trade_types),
                    "session_pnls":         list(self._session_pnls),
                    "current_session_pnl":  self._current_session_pnl,
                    "session_trade_count":  self._session_trade_count,
                    "degraded_mode":        self._degraded_mode,
                    "consecutive_negative": self._consecutive_negative,
                    "consecutive_positive": self._consecutive_positive,
                    "engines": {
                        name: {
                            "authority":    rec.authority,
                            "overfit_since":rec.overfit_since,
                            "evaluations":  list(rec.evaluations),
                            "influences":   list(rec.influences),
                        }
                        for name, rec in self._engines.items()
                    },
                    "consistency": {
                        k: list(v)
                        for k, v in self._consistency.items()
                    },
                }
            with open(_STATE_PATH, "w") as fp:
                json.dump(payload, fp, indent=2)
        except Exception as _e:
            log.debug(f"[SurvivalGovernor] save failed: {_e}")

    def _load_state(self) -> None:
        try:
            if not _STATE_PATH.exists():
                return
            with open(_STATE_PATH) as fp:
                payload = json.load(fp)
            with self._lock:
                self._trade_types.extend(payload.get("trade_types", []))
                self._session_pnls.extend(payload.get("session_pnls", []))
                self._current_session_pnl  = payload.get("current_session_pnl", 0.0)
                self._session_trade_count  = payload.get("session_trade_count", 0)
                self._degraded_mode        = payload.get("degraded_mode", False)
                self._consecutive_negative = payload.get("consecutive_negative", 0)
                self._consecutive_positive = payload.get("consecutive_positive", 0)

                for name, ed in payload.get("engines", {}).items():
                    rec = _EngineRecord(name)
                    rec.authority    = ed.get("authority", 1.0)
                    rec.overfit_since= ed.get("overfit_since")
                    rec.evaluations.extend(ed.get("evaluations", []))
                    rec.influences.extend(ed.get("influences", []))
                    self._engines[name] = rec

                for k, v in payload.get("consistency", {}).items():
                    dq = deque(maxlen=_CONSISTENCY_WINDOW)
                    dq.extend(v)
                    self._consistency[k] = dq
        except Exception as _e:
            log.debug(f"[SurvivalGovernor] load failed: {_e}")


# ── Singleton ──────────────────────────────────────────────────────────────────

_instance: Optional[SurvivalGovernor] = None
_inst_lock = threading.Lock()


def get_survival_governor() -> SurvivalGovernor:
    global _instance
    if _instance is None:
        with _inst_lock:
            if _instance is None:
                _instance = SurvivalGovernor()
    return _instance
