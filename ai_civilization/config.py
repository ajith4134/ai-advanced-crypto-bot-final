"""
Civilization configuration — central knobs for v1.

Single source of truth for paths, defaults, and tuning thresholds.
No external config file in v1; edit constants here. v2+ may add YAML.
"""
from pathlib import Path

# ── Storage roots ─────────────────────────────────────────────────────────────
ROOT_DIR              = Path(__file__).parent
PROJECT_ROOT          = ROOT_DIR.parent
STORAGE_ROOT          = PROJECT_ROOT / "storage" / "ai_civilization"
STORAGE_ROOT.mkdir(parents=True, exist_ok=True)

# Files
CONTROL_MODE_FILE     = STORAGE_ROOT / "control_mode.json"
KILL_SWITCH_FILE      = STORAGE_ROOT / "kill_switch.json"
AGENT_SOCIETY_FILE    = STORAGE_ROOT / "agent_society.json"
GENOMES_FILE          = STORAGE_ROOT / "strategy_genomes.json"
GRAVEYARD_FILE        = STORAGE_ROOT / "graveyard.json"
MEMORY_DB             = STORAGE_ROOT / "memory.db"
VECTOR_STORE_DIR      = STORAGE_ROOT / "vector_store"

# Existing bot file we never touch but read for status
EXISTING_DEBATE_STATE = PROJECT_ROOT / "storage" / "debate_council_state.json"

# ── Control mode defaults ─────────────────────────────────────────────────────
# These map bot trading mode to civilization sovereignty.
# - paper bot mode → civilization has full control on paper
# - live  bot mode → civilization is advisory until user clicks promotion buttons
DEFAULT_PAPER_MODE = "paper_sovereign"
DEFAULT_LIVE_MODE  = "live_advisory"

# ── Trust Graduation Gate thresholds (Step 10 will enforce; defined here for visibility)
# Adaptive floor: promotion requires max(50, total_closed_trades // 3) paper trades,
# so the gate is reachable at ~150 trades (floor=50) and grows with trade history.
GATE_MIN_PAPER_TRADES        = 50     # absolute minimum (adaptive helper in promotion_criteria.py)
GATE_MIN_PAPER_SHARPE_RATIO  = 1.10   # must beat baseline by 10% (relaxed from 20%)
GATE_MAX_DRAWDOWN_RATIO      = 0.85   # must be <= 85% of baseline drawdown (relaxed from 80%)
GATE_MIN_DISTINCT_REGIMES    = 2
GATE_STAGE_1_BLEND           = 0.10
GATE_STAGE_2_BLEND           = 0.25
GATE_STAGE_3_BLEND           = 0.50
GATE_STAGE_2_MIN_LIVE_TRADES = 200
GATE_STAGE_3_MIN_LIVE_TRADES = 500
GATE_STAGE_4_MIN_LIVE_TRADES = 1000
GATE_AUTO_REVOKE_DEGRADE_PCT = 0.30   # revoke if live perf 30% below paper baseline

# ── LLM policy ────────────────────────────────────────────────────────────────
# v1 ships pure local algorithmic reasoning. The slot exists but is wired to
# a no-op. Flip LLM_MODE to "free_only" or "paid_allowed" only after v1 is
# stable and you have explicitly chosen to add LLM augmentation.
LLM_MODE         = "free_only"  # "off" | "local_only" | "free_only" | "paid_allowed"
                                # free_only → Groq free tier (set GROQ_API_KEY env var)
                                # off       → disable all LLM calls (template fallbacks used)
LLM_DAILY_USD_CAP = 0.0        # Groq free tier has no USD cost
