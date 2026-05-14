"""Agent dataclasses — Agent, AgentPerformance, AgentLineage."""
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Optional


# Conventional agent kinds. Free-form strings allowed; these are the v1 set.
KIND_STRATEGY       = "strategy_specialist"
KIND_REGIME         = "regime_specialist"
KIND_RISK_GUARDIAN  = "risk_guardian"


@dataclass
class AgentPerformance:
    decisions_made:     int   = 0
    correct_decisions:  int   = 0
    avg_pnl_attributed: float = 0.0   # rolling mean of pnl_pct
    last_outcomes:      list  = field(default_factory=list)   # bounded list of bools

    def record(self, won: bool, pnl_pct: float, max_history: int = 100) -> None:
        self.decisions_made += 1
        if won:
            self.correct_decisions += 1
        # Rolling mean
        n = self.decisions_made
        self.avg_pnl_attributed = (
            self.avg_pnl_attributed * (n - 1) + float(pnl_pct)
        ) / n
        self.last_outcomes.append(bool(won))
        if len(self.last_outcomes) > max_history:
            self.last_outcomes = self.last_outcomes[-max_history:]

    def win_rate(self) -> float:
        return self.correct_decisions / max(self.decisions_made, 1)

    def recent_win_rate(self, n: int = 25) -> float:
        if not self.last_outcomes:
            return 0.0
        seq = self.last_outcomes[-n:]
        return sum(1 for x in seq if x) / max(len(seq), 1)


@dataclass
class AgentLineage:
    parent_id:   Optional[str] = None
    generation:  int           = 0
    mutations:   list          = field(default_factory=list)   # list[dict]
    siblings:    list          = field(default_factory=list)


@dataclass
class Agent:
    agent_id:         str
    kind:             str
    name:             str
    specialization:   dict           = field(default_factory=dict)
    goals:            list           = field(default_factory=list)
    beliefs:          dict           = field(default_factory=dict)
    confidence:       float          = 0.5
    trust_score:      float          = 0.5
    personality_bias: dict           = field(default_factory=lambda: {
        "risk_aversion":      0.5,
        "patience":           0.5,
        "contrarianism":      0.3,
        "conviction_strength": 0.5,
    })
    performance:      AgentPerformance = field(default_factory=AgentPerformance)
    lineage:          AgentLineage     = field(default_factory=AgentLineage)
    status:           str           = "active"   # active | retired | merged
    created_at:       str           = ""
    last_active:      str           = ""

    @classmethod
    def new(
        cls, kind: str, name: str,
        specialization: Optional[dict] = None,
        goals:          Optional[list] = None,
        beliefs:        Optional[dict] = None,
        personality_bias: Optional[dict] = None,
    ) -> "Agent":
        ts = datetime.now(timezone.utc).isoformat()
        # ms timestamp + uuid short suffix avoids id collisions during rapid seeding
        agent_id = (
            f"AGENT-{kind}-{int(datetime.now(timezone.utc).timestamp() * 1000)}"
            f"-{uuid.uuid4().hex[:6]}"
        )
        a = cls(
            agent_id=agent_id, kind=kind, name=name,
            specialization=specialization or {},
            goals=goals or [],
            beliefs=beliefs or {},
            created_at=ts, last_active=ts,
        )
        if personality_bias:
            a.personality_bias.update(personality_bias)
        return a

    def to_dict(self) -> dict:
        d = asdict(self)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Agent":
        perf_d = d.get("performance", {}) or {}
        perf = AgentPerformance(
            decisions_made=int(perf_d.get("decisions_made", 0)),
            correct_decisions=int(perf_d.get("correct_decisions", 0)),
            avg_pnl_attributed=float(perf_d.get("avg_pnl_attributed", 0.0)),
            last_outcomes=list(perf_d.get("last_outcomes", []) or []),
        )
        lin_d = d.get("lineage", {}) or {}
        lin = AgentLineage(
            parent_id=lin_d.get("parent_id"),
            generation=int(lin_d.get("generation", 0)),
            mutations=list(lin_d.get("mutations", []) or []),
            siblings=list(lin_d.get("siblings", []) or []),
        )
        return cls(
            agent_id=d["agent_id"],
            kind=d["kind"],
            name=d["name"],
            specialization=dict(d.get("specialization", {}) or {}),
            goals=list(d.get("goals", []) or []),
            beliefs=dict(d.get("beliefs", {}) or {}),
            confidence=float(d.get("confidence", 0.5)),
            trust_score=float(d.get("trust_score", 0.5)),
            personality_bias=dict(d.get("personality_bias", {}) or {}),
            performance=perf,
            lineage=lin,
            status=d.get("status", "active"),
            created_at=d.get("created_at", ""),
            last_active=d.get("last_active", ""),
        )
