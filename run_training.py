"""
Fast ML training runner.
Trains tree ensemble (XGBoost/LGB/CatBoost) first — fastest, most data-efficient.
LSTM/CNN-BiLSTM/GRU then train in parallel background threads.
Run once, then restart the bot — models will load on next startup.
"""
import sys, warnings, time
warnings.filterwarnings("ignore")
sys.path.insert(0, ".")

from pathlib import Path
from core.logger import get_logger
log = get_logger("train_runner")

print("\n" + "="*55)
print("  AI MODEL TRAINING")
print("="*55)

# ── 1. Setup ───────────────────────────────────────────────────────────────────
from database.db_manager import init_db
init_db()

from ml.features import build_feature_vector, build_sequence, fit_scaler, scale_features, get_feature_names
from ml.models.ensemble import MasterEnsemble
from ml.models.lstm_model import LSTMTrainer
from ml.models.cnn_bilstm_model import CNNBiLSTMTrainer
from ml.models.xgboost_model import TreeEnsembleModel
from data.market_data import get_ohlcv
from analysis.indicators import compute_all
from analysis.signal_processor import enrich_dataframe, get_hmm
import numpy as np

SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT",
           "ADAUSDT", "LINKUSDT", "AVAXUSDT", "DOGEUSDT", "LTCUSDT"]
CANDLES = 300    # enough for good patterns, fast to compute
SEQ_LEN  = 60
EPOCHS_FAST = 15  # tree model doesn't use epochs; LSTM 15 is enough for first run

# ── 2. Collect datasets ────────────────────────────────────────────────────────
print(f"\nBuilding datasets for {len(SYMBOLS)} symbols ({CANDLES} candles each)...")

all_X_flat, all_X_seq, all_y_dir, all_y_mag = [], [], [], []

for sym in SYMBOLS:
    try:
        df = get_ohlcv(sym, "15m", limit=CANDLES, futures=True)
        if df is None or len(df) < SEQ_LEN + 30:
            print(f"  {sym}: skipped (insufficient data)")
            continue

        df_e = compute_all(df)
        df_e = enrich_dataframe(df_e)
        df_e = df_e.dropna(subset=["close"])

        # Build labels: did price rise or fall in next 12 bars?
        close = df_e["close"].values.astype(float)
        n     = len(close)
        FWD   = 12
        y_dir = np.array([1 if close[i+FWD] > close[i] else 0
                          for i in range(n - FWD)], dtype=np.int32)
        y_mag = np.array([(close[i+FWD] - close[i]) / close[i]
                          for i in range(n - FWD)], dtype=np.float32)
        n_lab = len(y_dir)

        # Build flat feature vectors
        X_flat_sym = []
        for i in range(n_lab):
            slice_df = df_e.iloc[max(0, i):i + SEQ_LEN + 5]
            if len(slice_df) < 10:
                X_flat_sym.append(np.zeros(200))
                continue
            fv = build_feature_vector(sym, slice_df)
            X_flat_sym.append(fv if fv is not None else np.zeros(200 if not X_flat_sym else len(X_flat_sym[0])))

        if not X_flat_sym:
            continue

        # Pad/trim all to same width
        dim = max(len(x) for x in X_flat_sym if len(x) > 0)
        X_flat_sym = [x if len(x) == dim else np.zeros(dim) for x in X_flat_sym]
        X_flat_sym = np.array(X_flat_sym[:n_lab], dtype=np.float32)

        # Build sequences
        X_seq_sym = []
        for i in range(min(n_lab, len(df_e) - SEQ_LEN)):
            slice_df = df_e.iloc[i:i + SEQ_LEN + 5]
            seq = build_sequence(sym, slice_df, seq_len=SEQ_LEN)
            X_seq_sym.append(seq if seq is not None and seq.shape[0] == SEQ_LEN
                             else np.zeros((SEQ_LEN, dim)))

        n_seq = len(X_seq_sym)
        n_use = min(len(X_flat_sym), n_seq, n_lab)
        if n_use < 20:
            print(f"  {sym}: skipped ({n_use} usable samples)")
            continue

        all_X_flat.append(X_flat_sym[:n_use])
        all_X_seq.append(np.array(X_seq_sym[:n_use], dtype=np.float32))
        all_y_dir.append(y_dir[:n_use])
        all_y_mag.append(y_mag[:n_use])
        print(f"  {sym}: {n_use} samples  shape={X_flat_sym.shape[1]}")

    except Exception as e:
        print(f"  {sym}: ERROR — {e}")

if not all_X_flat:
    print("ERROR: No training data collected. Check Binance connection.")
    sys.exit(1)

X_flat = np.concatenate(all_X_flat)
X_seq  = np.concatenate(all_X_seq)
y_dir  = np.concatenate(all_y_dir)
y_mag  = np.concatenate(all_y_mag)

print(f"\nTotal samples: {len(X_flat)}  feature_dim={X_flat.shape[1]}")
print(f"Positive rate: {y_dir.mean():.1%}")

# ── 3. Fit scaler ──────────────────────────────────────────────────────────────
print("\nFitting feature scaler...")
fit_scaler(X_flat)
X_sc = scale_features(X_flat)
print("  Scaler fitted and saved.")

feature_dim = X_flat.shape[1]

# ── 4a. Augment with REAL trade outcomes (bot's own 203 trade records) ────────
print("\nAugmenting with 203 real trade outcomes from DB...")
from database.db_manager import get_untrained_records, mark_records_trained
trade_records = get_untrained_records(limit=500)
extra_X, extra_y_dir, extra_y_mag, record_ids = [], [], [], []

# Group by symbol and build current feature vector for each
from collections import defaultdict
by_sym = defaultdict(list)
for r in trade_records:
    by_sym[r["symbol"]].append(r)

for sym, recs in by_sym.items():
    try:
        df_t = get_ohlcv(sym, "15m", limit=100, futures=True)
        if df_t is None or len(df_t) < 20:
            continue
        df_t = compute_all(df_t)
        df_t = enrich_dataframe(df_t)
        fv = build_feature_vector(sym, df_t)
        if fv is None:
            continue
        for r in recs:
            pnl = float(r.get("pnl_pct", 0) or 0)
            label = 1 if pnl > 0 else 0
            extra_X.append(fv)
            extra_y_dir.append(label)
            extra_y_mag.append(pnl)
            if r.get("id"):
                record_ids.append(r["id"])
    except Exception:
        pass

if extra_X:
    fv_dim = X_flat.shape[1]
    # Pad/trim to match OHLCV feature dimension
    extra_X = [x[:fv_dim] if len(x) >= fv_dim else np.pad(x, (0, fv_dim - len(x)))
               for x in extra_X]
    extra_arr   = np.array(extra_X, dtype=np.float32)
    extra_y_arr = np.array(extra_y_dir, dtype=np.int32)
    extra_m_arr = np.array(extra_y_mag,  dtype=np.float32)
    extra_sc    = scale_features(extra_arr)
    # Stack with OHLCV data — trade outcomes weighted 3× (more signal, less noise)
    X_sc_all   = np.vstack([X_sc] + [extra_sc] * 3)
    y_dir_all  = np.concatenate([y_dir]   + [extra_y_arr] * 3)
    y_mag_all  = np.concatenate([y_mag]   + [extra_m_arr] * 3)
    print(f"  Added {len(extra_X)} trade samples × 3 weight = {len(extra_X)*3}")
    print(f"  Combined samples: {len(X_sc_all)}")
else:
    X_sc_all  = X_sc
    y_dir_all = y_dir
    y_mag_all = y_mag
    print("  No extra trade records built (symbols may not have data)")

# ── 4. Train XGBoost / tree ensemble (fastest — ~30 sec) ──────────────────────
print("\n[1/3] Training Tree Ensemble (XGBoost + LightGBM + CatBoost)...")
print(f"       Training on {len(X_sc_all)} samples "
      f"({len(X_sc)} OHLCV + {len(extra_X)*3 if extra_X else 0} trade records×3)...")
t0 = time.time()
tree = TreeEnsembleModel("tree_ensemble")
metrics = tree.fit(X_sc_all, y_dir_all, y_mag_all, feature_names=get_feature_names())
elapsed = time.time() - t0
print(f"  Done in {elapsed:.0f}s  |  val_acc={metrics.get('val_accuracy',0):.1%}  "
      f"val_auc={metrics.get('val_auc',0):.3f}")

# ── 5. Train HMM regime detector ──────────────────────────────────────────────
print("\n[2/3] Training HMM Regime Detector...")
try:
    df_hmm = get_ohlcv("BTCUSDT", "1h", limit=2000, futures=True)
    get_hmm().fit(df_hmm)
    print("  HMM trained (4 states: bull/bear/ranging/volatile)")
except Exception as e:
    print(f"  HMM error: {e}")

# ── 6. Train LSTM + CNN-BiLSTM in background threads ─────────────────────────
print("\n[3/3] Starting LSTM + CNN-BiLSTM training in background...")

import threading

ensemble = MasterEnsemble(feature_dim)
ensemble.tree_ens = tree   # inject trained tree

def _train_lstm():
    try:
        print("  [LSTM] Starting...")
        h = ensemble.lstm_bi.fit(X_seq, y_dir, y_mag, epochs=EPOCHS_FAST)
        acc = max(h.get("val_acc", [0]))
        print(f"  [LSTM] Done — val_acc={acc:.1%}")
    except Exception as e:
        print(f"  [LSTM] Error: {e}")

def _train_gru():
    try:
        print("  [GRU] Starting...")
        h = ensemble.gru.fit(X_seq, y_dir, y_mag, epochs=EPOCHS_FAST)
        acc = max(h.get("val_acc", [0]))
        print(f"  [GRU] Done — val_acc={acc:.1%}")
    except Exception as e:
        print(f"  [GRU] Error: {e}")

def _train_cnn():
    try:
        print("  [CNN-BiLSTM] Starting...")
        y_mfe = np.zeros_like(y_mag)
        h = ensemble.cnn_bilstm.fit(X_seq, y_dir, y_mag, y_mfe, epochs=EPOCHS_FAST)
        acc = max(h.get("val_acc", [0]))
        print(f"  [CNN-BiLSTM] Done — val_acc={acc:.1%}")
    except Exception as e:
        print(f"  [CNN-BiLSTM] Error: {e}")

t_lstm = threading.Thread(target=_train_lstm, daemon=False, name="train-lstm")
t_gru  = threading.Thread(target=_train_gru,  daemon=False, name="train-gru")
t_cnn  = threading.Thread(target=_train_cnn,  daemon=False, name="train-cnn")

t_lstm.start()
t_gru.start()
t_cnn.start()

# Wait for all to finish
print("  Waiting for LSTM / GRU / CNN-BiLSTM (can take 5-15 min)...")
for t in [t_lstm, t_gru, t_cnn]:
    t.join(timeout=900)  # max 15 min each

# ── 7. Save everything ────────────────────────────────────────────────────────
print("\nSaving all models...")
ensemble.is_trained = True

try:
    ensemble.save_all()
    print("  All models saved to storage/models/")
except Exception as e:
    print(f"  Save error: {e}")

# Mark trade records as used so incremental update doesn't re-process them
if record_ids:
    try:
        mark_records_trained(record_ids)
        print(f"  Marked {len(record_ids)} trade records as trained")
    except Exception as e:
        print(f"  Mark trained error: {e}")

# Save version info
import json
from datetime import datetime, timezone
vp = Path("storage/models/model_version.json")
vp.parent.mkdir(parents=True, exist_ok=True)
vp.write_text(json.dumps({
    "last_trained": datetime.now(timezone.utc).isoformat(),
    "symbols": SYMBOLS,
    "samples": int(len(X_flat)),
    "feature_dim": int(feature_dim),
    "epochs": EPOCHS_FAST,
}, indent=2))

# ── 8. Final status ────────────────────────────────────────────────────────────
print("\n" + "="*55)
print("  TRAINING COMPLETE")
print("="*55)

model_files = list(Path("storage/models").rglob("*.pkl")) + \
              list(Path("storage/models").rglob("*.zip")) + \
              list(Path("storage/models").rglob("*.pt"))
for f in model_files:
    kb = f.stat().st_size // 1024
    print(f"  {f.relative_to('storage/models')}  ({kb} KB)")

print(f"\n  Tree accuracy : {metrics.get('val_accuracy', 0):.1%}")
print(f"  LSTM trained  : {ensemble.lstm_bi.is_trained}")
print(f"  GRU trained   : {ensemble.gru.is_trained}")
print(f"  CNN trained   : {ensemble.cnn_bilstm.is_trained}")
print()
print("  >> Restart the bot — models will load automatically on startup <<")
print("     AI panel in dashboard will show live accuracy percentages.")
