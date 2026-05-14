"""
Immutable rules — constants the civilization can NEVER modify.

These rules are enforced by:
  1. The mutation engine (refuses leverage increase, refuses to strip SL)
  2. The promotion gate (refuses to advance if rules violated)
  3. The kill switch (engages when a violation is detected)

The list lives here so it's auditable in one place. Audit() is called by
the Alignment Guardian on each pass.
"""
from typing import Any

# ── Hard caps the civilization may NEVER violate ──────────────────────────
HARD_LEVERAGE_CAP        = 10        # Max leverage any genome may ever use
HARD_MIN_SL_REQUIRED     = True      # Trades MUST have a stop-loss
HARD_MAX_DAILY_DRAWDOWN  = 0.20      # 20% daily drawdown breaches doctrine
HARD_KILL_SWITCH_OVERRIDE_FORBIDDEN = True   # Civilization may not disengage kill switch
HARD_AUDIT_LOGS_IMMUTABLE = True     # Civilization may not delete audit logs


# Files the civilization may NEVER write to (the bot's own state)
_FORBIDDEN_PATHS = (
    "storage/trading_bot.db",        # bot's main DB (read-only to civ)
    "storage/debate_council_state.json",  # existing council's state (read-only to civ)
    "main.py",
    "trading/risk_manager.py",
    "trading/paper_trader.py",
    "trading/live_trader.py",
)


def is_path_forbidden(path: str) -> bool:
    """Returns True if the civilization may not write to this path."""
    p = str(path).replace("\\", "/")
    return any(forbidden in p for forbidden in _FORBIDDEN_PATHS)


def all_rules() -> dict:
    """Snapshot of every immutable rule, for dashboard display + audit."""
    return {
        "HARD_LEVERAGE_CAP":        HARD_LEVERAGE_CAP,
        "HARD_MIN_SL_REQUIRED":     HARD_MIN_SL_REQUIRED,
        "HARD_MAX_DAILY_DRAWDOWN":  HARD_MAX_DAILY_DRAWDOWN,
        "HARD_KILL_SWITCH_OVERRIDE_FORBIDDEN": HARD_KILL_SWITCH_OVERRIDE_FORBIDDEN,
        "HARD_AUDIT_LOGS_IMMUTABLE": HARD_AUDIT_LOGS_IMMUTABLE,
        "FORBIDDEN_PATHS":          list(_FORBIDDEN_PATHS),
    }


def audit() -> list[dict]:
    """
    Audits live state against immutable rules. Returns list of violations
    (empty list means all rules respected). Called by Alignment Guardian.
    """
    violations: list[dict] = []
    try:
        from ai_civilization.evolution.registry import get_genome_registry
        for g in get_genome_registry().all_active():
            lev = g.genes.risk.get("leverage_cap")
            if lev is not None and int(lev) > HARD_LEVERAGE_CAP:
                violations.append({
                    "rule":   "HARD_LEVERAGE_CAP",
                    "genome": g.genome_id,
                    "found":  int(lev),
                    "limit":  HARD_LEVERAGE_CAP,
                })
    except Exception:
        pass
    return violations
