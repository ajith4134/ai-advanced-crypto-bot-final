"""Shared types for meta-councils — MetaIssue, MetaVerdict, severity/health constants."""
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


SEVERITY_INFO     = "info"
SEVERITY_WARNING  = "warning"
SEVERITY_CRITICAL = "critical"

HEALTH_HEALTHY  = "healthy"
HEALTH_DEGRADED = "degraded"
HEALTH_CRITICAL = "critical"


@dataclass
class MetaIssue:
    severity: str
    code:     str           # short stable identifier (e.g. "CIV_OVERFITTING")
    message:  str
    evidence: dict          = field(default_factory=dict)
    affected: list          = field(default_factory=list)   # genome_ids / agent_ids / strategy names


@dataclass
class MetaVerdict:
    council_name:   str
    timestamp:      str
    overall_health: str                    = HEALTH_HEALTHY
    issues:         list                   = field(default_factory=list)   # list[MetaIssue]
    recommended_actions: list              = field(default_factory=list)   # list[dict]
    summary_text:   str                    = ""

    @classmethod
    def now(cls, council_name: str) -> "MetaVerdict":
        return cls(
            council_name=council_name,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )

    def add(self, issue: MetaIssue) -> None:
        self.issues.append(issue)

    def has_critical(self) -> bool:
        return any(i.severity == SEVERITY_CRITICAL for i in self.issues)

    def has_warning(self) -> bool:
        return any(i.severity == SEVERITY_WARNING for i in self.issues)

    def finalize(self) -> "MetaVerdict":
        if self.has_critical():
            self.overall_health = HEALTH_CRITICAL
        elif self.has_warning():
            self.overall_health = HEALTH_DEGRADED
        else:
            self.overall_health = HEALTH_HEALTHY
        if not self.summary_text:
            self.summary_text = self._render()
        return self

    def _render(self) -> str:
        head = f"[{self.council_name}] health={self.overall_health}  issues={len(self.issues)}"
        if not self.issues:
            return head + "  (no issues)"
        rows = [head]
        for i in sorted(self.issues, key=lambda x: {"critical":0,"warning":1,"info":2}.get(x.severity, 3)):
            rows.append(f"  [{i.severity.upper()}] {i.code}: {i.message}")
        return "\n".join(rows)
