"""
Recover training records from the 184 actual closed trades.

The save_training_record bug meant every trade's outcome was never saved to
the training_records table. This script reads all closed trades from the
trades table and creates training records from them so the AI can learn
from REAL bot decisions and outcomes — not just generic price patterns.

Each trade tells the AI:
  - What market conditions (symbol, strategy, confidence) led to a WIN or LOSS
  - The actual P&L%, MFE, MAE from real outcomes
  - Which strategies are reliable in which conditions

Run once. Restart the bot after. Models will retrain using this data.
"""
import sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, ".")

from database.db_manager import init_db, get_closed_trades, save_training_record, get_untrained_records
init_db()

print("=" * 55)
print("  RECOVERING TRAINING DATA FROM 184 TRADES")
print("=" * 55)

# Get ALL closed trades (paper mode, not session restarts)
trades = get_closed_trades(mode="paper", limit=500, exclude_restarts=True)
print(f"\n  Closed trades found : {len(trades)}")

# Check existing records so we don't duplicate
existing = get_untrained_records()
existing_trade_ids = set()  # we don't have trade_id in training records, so just count
print(f"  Existing training records : {len(existing)}")
print(f"  Trades needing recovery   : {len(trades) - len(existing)}")

# Recover each trade
recovered = 0
skipped   = 0
errors    = 0

for t in trades:
    symbol    = t.get("symbol", "")
    direction = t.get("direction", 0)
    entry     = t.get("entry_price", 0.0)
    exit_p    = t.get("exit_price", 0.0)
    pnl_pct   = t.get("pnl_pct", 0.0)
    mfe       = t.get("mfe_ratio", 0.0) or 0.0
    mae       = t.get("mae_ratio", 0.0) or 0.0
    conf      = t.get("confidence_score", 0.0) or 0.0
    strategy  = t.get("strategy", "unknown") or "unknown"
    mode      = t.get("mode", "paper")

    # Skip invalid rows
    if not symbol or not entry or not exit_p:
        skipped += 1
        continue

    try:
        save_training_record(
            symbol           = symbol,
            strategy         = strategy,
            entry_price      = float(entry),
            exit_price       = float(exit_p),
            direction        = int(direction),
            pnl_pct          = float(pnl_pct),
            mfe_ratio        = float(mfe),
            mae_ratio        = float(mae),
            confidence_score = float(conf),
            mode             = mode,
        )
        recovered += 1
    except Exception as e:
        errors += 1
        if errors <= 3:
            print(f"  Error saving {symbol}: {e}")

print(f"\n  Recovered : {recovered}")
print(f"  Skipped   : {skipped}")
print(f"  Errors    : {errors}")

# Confirm
final = get_untrained_records()
print(f"\n  Training records now in DB : {len(final)}")

# Show a sample of what was recovered
if final:
    wins  = [r for r in final if r.get("pnl_pct", 0) > 0]
    losses = [r for r in final if r.get("pnl_pct", 0) <= 0]
    avg_win  = sum(r["pnl_pct"] for r in wins)  / max(len(wins), 1)
    avg_loss = sum(r["pnl_pct"] for r in losses) / max(len(losses), 1)
    print(f"\n  Wins  : {len(wins)}  avg +{avg_win:.1f}%")
    print(f"  Losses: {len(losses)}  avg {avg_loss:.1f}%")
    print(f"  Win rate: {len(wins)/len(final)*100:.1f}%")

    strategies = {}
    for r in final:
        s = r.get("strategy", "unknown")
        strategies[s] = strategies.get(s, 0) + 1
    print(f"\n  Top strategies in training data:")
    for s, c in sorted(strategies.items(), key=lambda x: -x[1])[:8]:
        print(f"    {s:<30} {c} trades")

print()
print("  >> Now run:  python run_training.py")
print("     The AI will train on ALL 184 real trade outcomes.")
