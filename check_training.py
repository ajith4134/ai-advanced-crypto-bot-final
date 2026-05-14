"""Check training data, model status, and run a full training cycle."""
import sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, ".")

from database.db_manager import init_db, get_untrained_records, get_trade_stats, get_closed_trades
init_db()

print("=" * 55)
print("  TRAINING DATA STATUS")
print("=" * 55)

recs   = get_untrained_records()
stats  = get_trade_stats("paper")
trades = get_closed_trades(mode="paper", limit=3)

print(f"  Untrained training records : {len(recs)}")
print(f"  Total closed trades        : {stats['total']}")
print(f"  Win rate                   : {stats['win_rate']*100:.1f}%")
print(f"  Total PnL                  : ${stats['total_pnl']:.2f}")

if recs:
    r = recs[0]
    print(f"\n  Sample record keys: {list(r.keys())}")
    print(f"  Sample: symbol={r.get('symbol')} dir={r.get('direction')} pnl={r.get('pnl_pct'):.2f}%")

print()
print("=" * 55)
print("  MODEL FILE STATUS")
print("=" * 55)

from pathlib import Path
model_dir = Path("storage/models")
for f in sorted(model_dir.rglob("*.pkl")) + sorted(model_dir.rglob("*.zip")) + sorted(model_dir.rglob("*.pt")):
    size_kb = f.stat().st_size // 1024
    print(f"  {f.relative_to(model_dir)}  ({size_kb} KB)")

print()
print("=" * 55)
print("  ML ENSEMBLE STATUS")
print("=" * 55)

from ml.models.ensemble import MasterEnsemble
ens = MasterEnsemble()
try:
    ens.load_all()
except Exception as e:
    print(f"  Load error: {e}")

print(f"  is_trained    : {ens.is_trained}")
print(f"  LSTM trained  : {ens.lstm_bi.is_trained}")
print(f"  GRU trained   : {ens.gru.is_trained}")
print(f"  CNN trained   : {ens.cnn_bilstm.is_trained}")
print(f"  Tree trained  : {ens.tree_ens.is_trained}")

print()
print("=" * 55)
print("  RUNNING INCREMENTAL UPDATE from trade records")
print("=" * 55)

from ml.trainer import MasterTrainer
from ml.rl.rl_agents import RLEnsemble

trainer = MasterTrainer(ensemble=ens)
result  = trainer.incremental_update(min_samples=10)
print(f"  incremental_update result: {result}")
print(f"  is_trained after update  : {ens.is_trained}")

# Check untrained records after
recs2 = get_untrained_records()
print(f"  Untrained records after   : {len(recs2)}  (was {len(recs)})")

print()
print("=" * 55)
print("  RUNNING FULL TRAINING on top symbols (this takes a few min)")
print("=" * 55)

symbols = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT",
           "ADAUSDT", "LINKUSDT", "AVAXUSDT", "DOGEUSDT", "MATICUSDT"]

print(f"  Training on: {symbols}")
print("  Starting...")

result2 = trainer.run_full_training(symbols, epochs=30)
print(f"  Status     : {result2.get('status')}")
print(f"  Version    : {result2.get('version')}")
print(f"  Time       : {result2.get('elapsed_s', 0):.0f}s")
print(f"  Results    : {result2.get('results', {}).keys()}")
print(f"  is_trained : {ens.is_trained}")

# Save
try:
    ens.save_all()
    print("  Models saved successfully!")
except Exception as e:
    print(f"  Save error: {e}")

# Check model files after
print()
print("  Model files after training:")
for f in sorted(model_dir.rglob("*.pkl")) + sorted(model_dir.rglob("*.zip")) + sorted(model_dir.rglob("*.pt")):
    size_kb = f.stat().st_size // 1024
    print(f"    {f.relative_to(model_dir)}  ({size_kb} KB)")
