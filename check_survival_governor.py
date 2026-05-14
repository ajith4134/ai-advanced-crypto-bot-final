"""Targeted check for Survival Governor and its integrations."""
import sys
_pass = 0; _fail = 0

def chk(desc, condition):
    global _pass, _fail
    status = "PASS" if condition else "ERR "
    if condition: _pass += 1
    else: _fail += 1
    print(f"[{status}] {desc}")

def read(p):
    return open(p, encoding="utf-8", errors="ignore").read()

# ── SURVIVAL GOVERNOR MODULE ───────────────────────────────────────────────────
src = read("trading/survival_governor.py")
chk("SurvivalGov: SurvivalGovernor class",         "class SurvivalGovernor" in src)
chk("SurvivalGov: exploration floor constant",      "_EXPL_FLOOR" in src and "0.10" in src)
chk("SurvivalGov: degraded floor 30%",             "_EXPL_DEGRADED_FLOOR" in src and "0.30" in src)
chk("SurvivalGov: engine overfit threshold 65%",   "_ENGINE_OVERFIT_THRESHOLD" in src and "0.65" in src)
chk("SurvivalGov: walk-forward consistency window","_CONSISTENCY_WINDOW" in src and "= 3" in src)
chk("SurvivalGov: degraded mode trigger 5 sessions","_DEGRADED_SESSIONS" in src and "= 5" in src)
chk("SurvivalGov: recovery trigger 2 sessions",   "_RECOVERY_SESSIONS" in src and "= 2" in src)
chk("SurvivalGov: check_pre_trade() exists",       "def check_pre_trade" in src)
chk("SurvivalGov: record_trade() exists",          "def record_trade" in src)
chk("SurvivalGov: record_engine_influence()",      "def record_engine_influence" in src)
chk("SurvivalGov: validate_block() exists",        "def validate_block" in src)
chk("SurvivalGov: get_engine_authority() exists",  "def get_engine_authority" in src)
chk("SurvivalGov: can_hard_block() exists",        "def can_hard_block" in src)
chk("SurvivalGov: exploration_rate property",      "def exploration_rate" in src)
chk("SurvivalGov: is_degraded property",           "def is_degraded" in src)
chk("SurvivalGov: get_status() exists",            "def get_status" in src)
chk("SurvivalGov: _close_session() closes P&L",   "def _close_session" in src)
chk("SurvivalGov: get_survival_governor() singleton","def get_survival_governor" in src)
chk("SurvivalGov: state persisted to file",        "survival_governor.json" in src)
chk("SurvivalGov: degraded mode activation log",   "DEGRADED MODE ACTIVATED" in src)
chk("SurvivalGov: degraded mode lift log",         "DEGRADED MODE LIFTED" in src)
chk("SurvivalGov: engine overfit warning log",     "ENGINE OVERFIT" in src)
chk("SurvivalGov: engine rebalance log",           "ENGINE REBALANCED" in src)

# ── PAPER TRADER WIRING ────────────────────────────────────────────────────────
src = read("trading/paper_trader.py")
chk("SurvivalGov paper_trader: check_pre_trade called",       "get_survival_governor" in src and "check_pre_trade" in src)
chk("SurvivalGov paper_trader: force_exploration honoured",   "force_exploration" in src and "SURVIVAL_EXPL_FLOOR" in src)
chk("SurvivalGov paper_trader: authority_mult applied",       "authority_mult" in src and "_gov_auth" in src)
chk("SurvivalGov paper_trader: engine influence recorded",    "record_engine_influence" in src)
chk("SurvivalGov paper_trader: records DirBias influence",    'record_engine_influence("DirBias"' in src)
chk("SurvivalGov paper_trader: records MetaFail influence",   'record_engine_influence("MetaFail"' in src)
chk("SurvivalGov paper_trader: records TradeDNA influence",   'record_engine_influence("TradeDNA"' in src)
chk("SurvivalGov paper_trader: record_trade called on close", "get_survival_governor" in src and "record_trade" in src)
chk("SurvivalGov paper_trader: intel_tag SurvivalGov",        '"SurvivalGov"' in src)

# ── DIRBIAS WIRING ─────────────────────────────────────────────────────────────
src = read("ml/direction_bias_learner.py")
chk("SurvivalGov DirBias: validate_block called",    "validate_block" in src)
chk("SurvivalGov DirBias: get_engine_authority",     "get_engine_authority" in src)
chk("SurvivalGov DirBias: _gov_auth multiplied",     "_gov_auth" in src)
chk("SurvivalGov DirBias: governor try/except safe", "except Exception" in src)

# ── METAFAIL WIRING ────────────────────────────────────────────────────────────
src = read("ml/meta_failure_predictor.py")
chk("SurvivalGov MetaFail: validate_block called",   "validate_block" in src)
chk("SurvivalGov MetaFail: get_engine_authority",    "get_engine_authority" in src)
chk("SurvivalGov MetaFail: can_hard_block checked",  "can_hard_block" in src)
chk("SurvivalGov MetaFail: _gov_auth multiplied",    "_gov_auth" in src)
chk("SurvivalGov MetaFail: governor try/except safe","except Exception" in src)

# ── GATE CHALLENGE RATE (Suggestion 4 cross-check) ────────────────────────────
src = read("trading/paper_trader.py")
chk("GateChallenge: dynamic rate <200 = 25%",  "_challenge_rate = 0.25" in src)
chk("GateChallenge: dynamic rate 200-499 = 15%","_challenge_rate = 0.15" in src)
chk("GateChallenge: dynamic rate 500+ = 5%",   "_challenge_rate = 0.05" in src)
chk("GateChallenge: $10 soft-block below 500",  "_gate_challenge_sizing[\"capital_usdt\"] = 10.0" in src)

print(f"\n{'='*60}")
print(f"  TOTAL: {_pass} PASS  |  {_fail} ERR")
print(f"{'='*60}")
if _fail:
    print(f"\n  Fix {_fail} failing check(s).\n")
    sys.exit(1)
else:
    print("\n  All Survival Governor checks passed.\n")
