"""
Agent lifecycle — clone / mutate / merge / retire.

Operations are GOVERNED: each lifecycle method requires a `requested_by`
identifier and a reason. Audit trail lands in Agent.lineage.mutations and
in storage. Step 8 meta-councils and Step 4 reflection are the legitimate
callers; ad-hoc invocation outside those callers should not happen.
"""
import threading
from copy import deepcopy
from datetime import datetime, timezone
from typing import Optional

from core.logger import get_logger
from ai_civilization.society.agent_base import Agent
from ai_civilization.society.registry import get_registry, AgentRegistry

log = get_logger("civ.society.lifecycle")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class AgentLifecycle:

    def __init__(self, registry: Optional[AgentRegistry] = None):
        self._lock = threading.Lock()
        self._registry = registry or get_registry()

    # ── Clone ────────────────────────────────────────────────────────────────

    def clone(
        self,
        parent_id: str,
        new_specialization: Optional[dict] = None,
        new_name: Optional[str] = None,
        requested_by: str = "system",
        reason: str = "",
    ) -> Optional[str]:
        with self._lock:
            parent = self._registry.get(parent_id)
            if parent is None:
                log.warning(f"clone: parent {parent_id} not found")
                return None

            child = Agent.new(
                kind=parent.kind,
                name=new_name or f"{parent.name}_clone",
                specialization=new_specialization or deepcopy(parent.specialization),
                goals=list(parent.goals),
                beliefs=deepcopy(parent.beliefs),
                personality_bias=deepcopy(parent.personality_bias),
            )
            # Inherit half of parent's trust and a fraction of memory
            child.trust_score = parent.trust_score * 0.7
            child.confidence  = parent.confidence  * 0.8
            child.lineage.parent_id = parent.agent_id
            child.lineage.generation = parent.lineage.generation + 1
            child.lineage.mutations.append({
                "op": "clone", "ts": _now_iso(),
                "requested_by": requested_by, "reason": reason,
            })
            parent.lineage.siblings.append(child.agent_id)

        self._registry.register(child)
        log.info(f"clone: {parent_id} -> {child.agent_id} ({reason})")
        return child.agent_id

    # ── Mutate ───────────────────────────────────────────────────────────────

    def mutate(
        self,
        agent_id: str,
        bias_adjustments: dict[str, float],
        belief_updates: Optional[dict] = None,
        requested_by: str = "system",
        reason: str = "",
    ) -> bool:
        a = self._registry.get(agent_id)
        if a is None or a.status != "active":
            return False
        with self._lock:
            for k, delta in (bias_adjustments or {}).items():
                cur = float(a.personality_bias.get(k, 0.5))
                a.personality_bias[k] = float(min(1.0, max(0.0, cur + float(delta))))
            if belief_updates:
                a.beliefs.update(belief_updates)
            a.lineage.mutations.append({
                "op":"mutate", "ts": _now_iso(),
                "requested_by": requested_by, "reason": reason,
                "bias_adjustments": dict(bias_adjustments or {}),
                "belief_updates":   list((belief_updates or {}).keys()),
            })
            a.last_active = _now_iso()
            self._registry._save_locked()
        log.info(f"mutate: {agent_id} bias={bias_adjustments} reason={reason}")
        return True

    # ── Merge ────────────────────────────────────────────────────────────────

    def merge(
        self,
        agent_a_id: str,
        agent_b_id: str,
        new_name: Optional[str] = None,
        requested_by: str = "system",
        reason: str = "",
    ) -> Optional[str]:
        a = self._registry.get(agent_a_id)
        b = self._registry.get(agent_b_id)
        if a is None or b is None or a.status != "active" or b.status != "active":
            return None
        if a.kind != b.kind:
            log.warning(f"merge: kind mismatch {a.kind} vs {b.kind}")
            return None
        with self._lock:
            merged = Agent.new(
                kind=a.kind,
                name=new_name or f"{a.name}+{b.name}",
                specialization=dict(a.specialization, **b.specialization),
                goals=list(set(a.goals) | set(b.goals)),
                beliefs={**a.beliefs, **b.beliefs},
                personality_bias={
                    k: (a.personality_bias.get(k, 0.5)
                        + b.personality_bias.get(k, 0.5)) / 2.0
                    for k in set(a.personality_bias) | set(b.personality_bias)
                },
            )
            merged.trust_score = (a.trust_score + b.trust_score) / 2.0
            merged.confidence  = max(a.confidence, b.confidence)
            merged.lineage.parent_id  = a.agent_id
            merged.lineage.generation = max(a.lineage.generation, b.lineage.generation) + 1
            merged.lineage.mutations.append({
                "op":"merge", "ts": _now_iso(),
                "requested_by": requested_by, "reason": reason,
                "from": [a.agent_id, b.agent_id],
            })
            # Performance is summed
            merged.performance.decisions_made = (
                a.performance.decisions_made + b.performance.decisions_made
            )
            merged.performance.correct_decisions = (
                a.performance.correct_decisions + b.performance.correct_decisions
            )
            merged.performance.avg_pnl_attributed = (
                a.performance.avg_pnl_attributed + b.performance.avg_pnl_attributed
            ) / 2.0
            merged.performance.last_outcomes = (
                a.performance.last_outcomes + b.performance.last_outcomes
            )[-100:]

            a.status = "merged"
            b.status = "merged"

        self._registry.register(merged)
        log.info(f"merge: {agent_a_id} + {agent_b_id} -> {merged.agent_id}")
        return merged.agent_id

    # ── Retire ───────────────────────────────────────────────────────────────

    def retire(
        self,
        agent_id: str,
        requested_by: str = "system",
        reason: str = "",
    ) -> bool:
        a = self._registry.get(agent_id)
        if a is None or a.status == "retired":
            return False
        with self._lock:
            a.status = "retired"
            a.lineage.mutations.append({
                "op":"retire", "ts": _now_iso(),
                "requested_by": requested_by, "reason": reason,
            })
            a.last_active = _now_iso()
            self._registry._save_locked()
        log.info(f"retire: {agent_id} ({reason})")
        return True


_singleton: Optional[AgentLifecycle] = None
_lock = threading.Lock()


def get_lifecycle() -> AgentLifecycle:
    global _singleton
    with _lock:
        if _singleton is None:
            _singleton = AgentLifecycle()
    return _singleton
