"""
Governance — kill switch, control mode authority, trust graduation gate,
immutable rules. Anything that gates what the civilization is allowed to do.
"""
from ai_civilization.governance.kill_switch import (
    get_kill_switch,
    KillSwitch,
)
from ai_civilization.governance.immutable_rules import (
    audit as rules_audit,
    all_rules,
    is_path_forbidden,
)
from ai_civilization.governance.promotion_criteria import (
    Criterion, CriteriaReport, evaluate_for_stage,
)
from ai_civilization.governance.auto_revoke import (
    AutoRevokeWatchdog, get_auto_revoke,
)
from ai_civilization.governance.trust_graduation_gate import (
    TrustGraduationGate, get_trust_gate,
    PROMOTABLE_STAGES, DEMOTION_PATH,
)

__all__ = [
    "get_kill_switch", "KillSwitch",
    "rules_audit", "all_rules", "is_path_forbidden",
    "Criterion", "CriteriaReport", "evaluate_for_stage",
    "AutoRevokeWatchdog", "get_auto_revoke",
    "TrustGraduationGate", "get_trust_gate",
    "PROMOTABLE_STAGES", "DEMOTION_PATH",
]
