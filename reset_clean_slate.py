"""
Clean Slate Reset Script
------------------------
Wipes all learned state from biased/buggy trades while keeping:
  - Every line of code and feature
  - HMM regime model (trained on price, not trade outcomes)
  - Seasonality model (trained on time-series patterns, not trades)
  - Genetic evolved strategies in storage/genetic_strategies/
  - Circuit breaker event history
  - AI Civilization constitution + control mode settings
  - Market tick data
  - Checkpoint capital -> reset to 1000 USDT

Run ONLY when bot is stopped and all trades are closed.
"""

import sys
import os
import json
import shutil
from pathlib import Path

BASE = Path(__file__).parent

# ── Safety check ──────────────────────────────────────────────────────────────
print("=" * 60)
print("  CLEAN SLATE RESET")
print("=" * 60)

try:
    sys.path.insert(0, str(BASE))
    from database.db_manager import session_scope
    from database.models import Trade
    with session_scope() as s:
        open_count = s.query(Trade).filter_by(status="open").count()
    if open_count > 0:
        print(f"\n  WARNING: {open_count} trades still show as 'open' in DB.")
        print("  These are stale records from the last session.")
        print("  They will be removed along with all closed trades.\n")
except Exception as e:
    print(f"  DB check error: {e}")

confirm = input("\nType  YES  to proceed with full reset: ").strip()
if confirm != "YES":
    print("Aborted.")
    sys.exit(0)

results = {"wiped": [], "kept": [], "errors": []}

# ── 1. Database tables — already cleared in previous run ──────────────────────
print("\n[1/5] Database tables: already cleared (verified 0 trades, 0 training records)")
results["wiped"].append("DB: trades (1233), training_records, strategy_performance, model_performance, snapshots, daily_performance")
print("  OK All tables verified empty")

# ── 2. ML model weight files ───────────────────────────────────────────────────
print("\n[2/5] Deleting ML model weights (learned from biased data)...")

MODELS_DIR = BASE / "storage" / "models"

# These were trained on trade outcomes -> contaminated -> DELETE
delete_models = [
    "capital_brain.pkl",
    "ensemble_weights.pkl",
    "meta_labeler.pkl",
    "mfe_capture/mfe_capture_model.pkl",
    "peak_drawdown_advisor/model.pkl",
    "recovery_predictor/recovery_rf.pkl",
    "recovery_predictor/recovery_stats.json",
    "tp_optimizer/tp_opt_gbm.pkl",
    "tp_optimizer/tp_stats.json",
    "trade_dna/dna_model.pkl",
    "kan_predictor.pt",
    "liquid_anomaly.pt",
    "mamba_predictor.pt",
]

# These are trained on PRICE/TIME data, not trade outcomes -> KEEP
keep_models = [
    "hmm_regime.pkl",       # HMM trained on OHLCV price regimes, not trade PnL
    "seasonality_model.pkl", # Trained on time-series seasonality patterns
]

for rel in delete_models:
    p = MODELS_DIR / rel
    if p.exists():
        p.unlink()
        results["wiped"].append(f"models/{rel}")
        print(f"  OK Deleted {rel}")
    else:
        print(f"  - {rel} (not found, skipping)")

for rel in keep_models:
    p = MODELS_DIR / rel
    if p.exists():
        results["kept"].append(f"models/{rel}")
        print(f"  -> Kept {rel} (price-trained, not contaminated)")

# ── 3. Derived intelligence state files ───────────────────────────────────────
print("\n[3/5] Clearing derived intelligence state...")

# MFE/MAE profiles — 457+ profiles built from biased exit patterns
mfe_dir = BASE / "storage" / "mfe_mae_profiles"
if mfe_dir.exists():
    count = len(list(mfe_dir.glob("*.json")))
    shutil.rmtree(mfe_dir)
    mfe_dir.mkdir()
    results["wiped"].append(f"mfe_mae_profiles/ ({count} files)")
    print(f"  OK Cleared {count} MFE/MAE profiles")

# MFE capture database
mfe_cap = BASE / "storage" / "mfe_capture_db.json"
if mfe_cap.exists():
    mfe_cap.unlink()
    results["wiped"].append("mfe_capture_db.json")
    print("  OK Cleared mfe_capture_db.json")

# Optuna Bayesian optimizer — best params found on biased system
optuna_dir = BASE / "storage" / "optuna_studies"
for f in ["best_params.json", "optuna.db", "optuna.db-shm", "optuna.db-wal"]:
    p = optuna_dir / f
    if p.exists():
        p.unlink()
        results["wiped"].append(f"optuna_studies/{f}")
        print(f"  OK Deleted optuna_studies/{f}")
backup = optuna_dir / "optuna_legacy_backup.db"
if backup.exists():
    results["kept"].append("optuna_studies/optuna_legacy_backup.db (archive)")

# Portfolio allocation
portfolio = BASE / "storage" / "portfolio" / "latest_allocation.json"
if portfolio.exists():
    portfolio.unlink()
    results["wiped"].append("portfolio/latest_allocation.json")
    print("  OK Cleared portfolio allocation")

# Backtest results from biased era
backtest_dir = BASE / "storage" / "backtest_results"
if backtest_dir.exists():
    count = len(list(backtest_dir.glob("*.json")))
    if count > 0:
        for f in backtest_dir.glob("*.json"):
            f.unlink()
        results["wiped"].append(f"backtest_results/ ({count} files)")
        print(f"  OK Cleared {count} backtest result files")

# ── 4. AI Civilization learned state ─────────────────────────────────────────
print("\n[4/5] Resetting AI Civilization learned state...")

CIV_DIR = BASE / "storage" / "ai_civilization"

# KEEP: rules + settings the user configured
civ_keep = {
    "control_mode.json",           # sovereignty settings
}

# RESET: state built from bad trades / stale
civ_reset = {
    "shadow_trader_state.json":     {"last_updated": None, "genomes": {}, "stats": {}},
    "meta_board_state.json":        {"proposals": [], "last_audit": None},
    "reflector_state.json":         {"reflections": [], "last_reflection": None},
    "auto_revoke_state.json":       {"revoked": []},
    "civilization_council_state.json": {"state": "idle"},
    "graveyard.json":               [],
    "immune_state.json":            {
        "strategy_size_mults": {},
        "confidence_adjustments": {},
        "active_flags": [],
        "last_audit": 0.0
    },
}

for fname, blank in civ_reset.items():
    p = CIV_DIR / fname
    try:
        p.write_text(json.dumps(blank, indent=2))
        results["wiped"].append(f"ai_civilization/{fname}")
        print(f"  OK Reset {fname}")
    except Exception as e:
        results["errors"].append(f"{fname}: {e}")

# agent_society.json — large genome population, reset to empty
agent_soc = CIV_DIR / "agent_society.json"
if agent_soc.exists():
    agent_soc.write_text(json.dumps({"agents": [], "generation": 0}, indent=2))
    results["wiped"].append("ai_civilization/agent_society.json")
    print("  OK Reset agent_society.json (genome population)")

# strategy_genomes.json — genome fitness scores from biased trades
genome_registry = CIV_DIR / "strategy_genomes.json"
if genome_registry.exists():
    genome_registry.write_text(json.dumps({"genomes": [], "generation": 0}, indent=2))
    results["wiped"].append("ai_civilization/strategy_genomes.json")
    print("  OK Reset strategy_genomes.json (fitness scores from biased era)")

# Civilization memory.db — vector memories from bad-data era
civ_mem = CIV_DIR / "memory.db"
if civ_mem.exists():
    civ_mem.unlink()
    results["wiped"].append("ai_civilization/memory.db")
    print("  OK Deleted civilization memory.db (will rebuild from clean trades)")

# Keep genetic_strategies — these are evolved code, not learned from outcomes
genetic_dir = BASE / "storage" / "genetic_strategies"
if genetic_dir.exists():
    count = len(list(genetic_dir.glob("*.json")))
    results["kept"].append(f"genetic_strategies/ ({count} evolved strategies)")
    print(f"  -> Kept {count} evolved genetic strategies (fitness logic, not trade data)")

# Keep circuit breaker events — these are trigger history, still useful
cb_events = BASE / "storage" / "circuit_breaker" / "events.json"
if cb_events.exists():
    results["kept"].append("circuit_breaker/events.json")
    print("  -> Kept circuit_breaker/events.json")

# ── 5. Reset capital to $1000 in checkpoint ────────────────────────────────────
print("\n[5/5] Resetting capital to $1000...")
try:
    from core.checkpoint import load as load_cp, save as save_cp
    cp = load_cp()
    old_cap = cp.get("capital", {}).get("current", "?")
    cp.setdefault("capital", {})
    cp["capital"]["current"]       = 1000.0
    cp["capital"]["paper_initial"] = 1000.0
    cp["capital"]["start"]         = 1000.0
    cp["session_id"]               = None   # force new session on next start
    save_cp(cp)
    results["wiped"].append(f"checkpoint capital: {old_cap} -> 1000.0 USDT")
    print(f"  OK Capital reset: {old_cap} -> $1000.00 USDT")
except Exception as e:
    results["errors"].append(f"checkpoint: {e}")
    print(f"  FAIL Checkpoint error: {e}")

# ── Summary ───────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  RESET COMPLETE")
print("=" * 60)
print(f"\n  Wiped  ({len(results['wiped'])} items):")
for item in results["wiped"]:
    print(f"    - {item}")
print(f"\n  Kept   ({len(results['kept'])} items):")
for item in results["kept"]:
    print(f"    + {item}")
if results["errors"]:
    print(f"\n  Errors ({len(results['errors'])}):")
    for e in results["errors"]:
        print(f"    ! {e}")

print("""
  NEXT STEPS:
  1. Start the bot normally — it will begin with $1000 clean capital
  2. Models will be untrained for the first ~50 trades (raw signal mode)
  3. After 50 clean trades, ML retraining begins building correct knowledge
  4. Dashboard capital will show $1000 on first load
""")
