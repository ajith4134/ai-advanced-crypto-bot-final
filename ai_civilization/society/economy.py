"""
Agent Economy — derives influence / capital allocation / priority from
agent trust, performance, and age. No money is actually moved; this layer
produces recommendations that the Executive Capital Governor (Step 2) and
later steps consume.
"""
import threading
from datetime import datetime, timezone
from typing import Optional

from core.logger import get_logger
from ai_civilization.society.registry import get_registry, AgentRegistry

log = get_logger("civ.society.economy")


class AgentEconomy:

    def __init__(self, registry: Optional[AgentRegistry] = None):
        self._registry = registry or get_registry()

    # ── Influence ────────────────────────────────────────────────────────────

    def influence(self, agent_id: str) -> float:
        """Single-agent influence in [0, 1]. trust x consistency x maturity."""
        a = self._registry.get(agent_id)
        if a is None or a.status != "active":
            return 0.0
        consistency = self._consistency_factor(a)
        maturity = self._maturity_factor(a)
        return float(min(1.0, max(0.0, a.trust_score * consistency * maturity)))

    def influence_distribution_by_kind(self, kind: str) -> dict[str, float]:
        """Normalized influence weights across all active agents of one kind."""
        agents = [a for a in self._registry.by_kind(kind) if a.status == "active"]
        raw = {a.agent_id: self.influence(a.agent_id) for a in agents}
        total = sum(raw.values())
        if total <= 0:
            n = max(len(agents), 1)
            return {aid: 1.0 / n for aid in raw}
        return {aid: w / total for aid, w in raw.items()}

    # ── Capital allocation recommendation ────────────────────────────────────

    def capital_allocation(self, kind: str = "strategy_specialist") -> dict[str, float]:
        """
        Recommended fraction of available trade-budget per agent of `kind`.
        Sums to <= 1.0 (the unused fraction stays in reserve).
        Underperformers (trust < 0.30) are zeroed out.
        """
        agents = [a for a in self._registry.by_kind(kind) if a.status == "active"]
        weights: dict[str, float] = {}
        for a in agents:
            inf = self.influence(a.agent_id)
            if a.trust_score < 0.30:
                weights[a.agent_id] = 0.0
            else:
                weights[a.agent_id] = inf
        total = sum(weights.values())
        if total <= 0:
            return weights
        return {aid: round(w / total * 0.9, 4) for aid, w in weights.items()}

    # ── Priority (compute / memory / inspection) ─────────────────────────────

    def priority(self, agent_id: str) -> int:
        """0 (lowest) to 3 (highest). Higher = gets more compute/memory."""
        a = self._registry.get(agent_id)
        if a is None or a.status != "active":
            return 0
        inf = self.influence(agent_id)
        if inf >= 0.65:
            return 3
        if inf >= 0.45:
            return 2
        if inf >= 0.25:
            return 1
        return 0

    # ── Helpers ──────────────────────────────────────────────────────────────

    @staticmethod
    def _consistency_factor(agent) -> float:
        """High recent WR vs long WR alignment ~ consistency."""
        if agent.performance.decisions_made < 20:
            return 0.6
        long_wr = agent.performance.win_rate()
        recent  = agent.performance.recent_win_rate(25)
        # closer alignment between recent and long-term -> higher consistency
        diff = abs(recent - long_wr)
        return float(max(0.4, 1.0 - diff * 1.5))

    @staticmethod
    def _maturity_factor(agent) -> float:
        """Decisions_made-based maturity. Cold-start agents capped at 0.7."""
        n = agent.performance.decisions_made
        if n < 10:
            return 0.5
        if n < 30:
            return 0.7
        if n < 100:
            return 0.85
        return 1.0


_singleton: Optional[AgentEconomy] = None
_lock = threading.Lock()


def get_economy() -> AgentEconomy:
    global _singleton
    with _lock:
        if _singleton is None:
            _singleton = AgentEconomy()
    return _singleton
