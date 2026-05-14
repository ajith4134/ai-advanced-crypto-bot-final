"""
AgentRegistry — singleton population of all civilization agents.

Persisted to storage/ai_civilization/agent_society.json. Subscribes to
core.event_bus.TRADE_CLOSED to attribute outcomes to relevant strategy and
regime specialists. Trust scoring uses an EWMA over correctness so recent
behavior dominates without erasing history.
"""
import json
import threading
from datetime import datetime, timezone
from typing import Any, Optional

from core.logger import get_logger
from core import event_bus

from ai_civilization.config import AGENT_SOCIETY_FILE
from ai_civilization.society.agent_base import (
    Agent, KIND_STRATEGY, KIND_REGIME,
)

log = get_logger("civ.society.registry")


# Trust dynamics (EWMA)
_TRUST_ALPHA  = 0.10   # weight on each new outcome
_TRUST_FLOOR  = 0.0
_TRUST_CEIL   = 1.0
_TRUST_DEGRADE_DELTA = 0.005  # nudge applied for misalignment between confidence and outcome


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class AgentRegistry:

    def __init__(self):
        self._lock = threading.Lock()
        self._agents: dict[str, Agent] = {}
        self._index_by_kind: dict[str, set[str]] = {}
        self._index_by_specialization: dict[tuple[str, str], set[str]] = {}
        self._subscribed = False
        self._load()

    # ── CRUD ─────────────────────────────────────────────────────────────────

    def register(self, agent: Agent) -> str:
        with self._lock:
            self._agents[agent.agent_id] = agent
            self._index_by_kind.setdefault(agent.kind, set()).add(agent.agent_id)
            for k, v in agent.specialization.items():
                self._index_by_specialization.setdefault(
                    (str(k), str(v)), set()
                ).add(agent.agent_id)
            self._save_locked()
        return agent.agent_id

    def get(self, agent_id: str) -> Optional[Agent]:
        with self._lock:
            return self._agents.get(agent_id)

    def all(self) -> list[Agent]:
        with self._lock:
            return list(self._agents.values())

    def all_active(self) -> list[Agent]:
        with self._lock:
            return [a for a in self._agents.values() if a.status == "active"]

    def by_kind(self, kind: str) -> list[Agent]:
        with self._lock:
            ids = self._index_by_kind.get(kind, set())
            return [self._agents[a] for a in ids if a in self._agents]

    def find_by_specialization(self, key: str, value: str) -> list[Agent]:
        with self._lock:
            ids = self._index_by_specialization.get((str(key), str(value)), set())
            return [self._agents[a] for a in ids
                    if a in self._agents and self._agents[a].status == "active"]

    def count(self) -> int:
        with self._lock:
            return len(self._agents)

    def count_active(self) -> int:
        with self._lock:
            return sum(1 for a in self._agents.values() if a.status == "active")

    # ── Outcome attribution ──────────────────────────────────────────────────

    def record_outcome(
        self, agent_id: str, won: bool, pnl_pct: float
    ) -> None:
        with self._lock:
            a = self._agents.get(agent_id)
            if a is None or a.status != "active":
                return
            a.performance.record(won=won, pnl_pct=pnl_pct)
            new_correct = 1.0 if won else 0.0
            a.trust_score = float(min(_TRUST_CEIL, max(
                _TRUST_FLOOR,
                a.trust_score * (1 - _TRUST_ALPHA) + new_correct * _TRUST_ALPHA,
            )))
            a.last_active = _now_iso()
            if a.performance.decisions_made % 25 == 0:
                self._save_locked()

    def apply_trust_delta(self, agent_id: str, delta: float, reason: str = "") -> None:
        with self._lock:
            a = self._agents.get(agent_id)
            if a is None or a.status != "active":
                return
            a.trust_score = float(min(_TRUST_CEIL, max(_TRUST_FLOOR,
                a.trust_score + float(delta))))
            a.last_active = _now_iso()
            if reason:
                a.beliefs.setdefault("trust_log", []).append(
                    {"delta": float(delta), "reason": reason, "ts": _now_iso()}
                )
                if len(a.beliefs["trust_log"]) > 50:
                    a.beliefs["trust_log"] = a.beliefs["trust_log"][-50:]

    # ── Event subscription ──────────────────────────────────────────────────

    def subscribe_to_event_bus(self) -> None:
        """Idempotent. Hooks TRADE_CLOSED to update strategy + regime specialists."""
        if self._subscribed:
            return
        try:
            event_bus.subscribe(event_bus.Events.TRADE_CLOSED, self._on_trade_closed)
            self._subscribed = True
            log.info("AgentRegistry subscribed to TRADE_CLOSED")
        except Exception as e:
            log.error(f"AgentRegistry event_bus subscribe failed: {e}")

    def _on_trade_closed(self, trade: Any) -> None:
        try:
            t = trade if isinstance(trade, dict) else (
                dict(vars(trade)) if hasattr(trade, "__dict__") else {}
            )
            strat  = str(t.get("strategy") or t.get("strategy_name") or "")
            regime = str(t.get("regime")   or t.get("market_regime") or "").lower()
            pnl    = 0.0
            for k in ("pnl_pct", "pnl_percent", "pnl_pct_realized"):
                if t.get(k) is not None:
                    try:
                        pnl = float(t[k]); break
                    except Exception:
                        pass
            won = pnl > 0

            for a in self.find_by_specialization("strategy", strat):
                self.record_outcome(a.agent_id, won=won, pnl_pct=pnl)
            for a in self.find_by_specialization("regime", regime):
                self.record_outcome(a.agent_id, won=won, pnl_pct=pnl)
        except Exception as e:
            log.debug(f"AgentRegistry._on_trade_closed failed: {e}")

    # ── Persistence ──────────────────────────────────────────────────────────

    def _save_locked(self) -> None:
        try:
            payload = {a_id: a.to_dict() for a_id, a in self._agents.items()}
            AGENT_SOCIETY_FILE.write_text(json.dumps(payload, indent=2, default=str))
        except Exception as e:
            log.error(f"AgentRegistry save failed: {e}")

    def _load(self) -> None:
        if not AGENT_SOCIETY_FILE.exists():
            return
        try:
            data = json.loads(AGENT_SOCIETY_FILE.read_text())
            for a_id, raw in data.items():
                a = Agent.from_dict(raw)
                self._agents[a_id] = a
                self._index_by_kind.setdefault(a.kind, set()).add(a_id)
                for k, v in a.specialization.items():
                    self._index_by_specialization.setdefault(
                        (str(k), str(v)), set()
                    ).add(a_id)
            log.info(f"AgentRegistry loaded {len(self._agents)} agents")
        except Exception as e:
            log.error(f"AgentRegistry load failed: {e}")


_singleton: Optional[AgentRegistry] = None
_lock = threading.Lock()


def get_registry() -> AgentRegistry:
    global _singleton
    with _lock:
        if _singleton is None:
            _singleton = AgentRegistry()
    return _singleton
