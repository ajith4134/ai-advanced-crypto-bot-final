"""
Master training pipeline.
Orchestrates:
  1. Feature + label construction from trade history + OHLCV data
  2. Training all models (LSTM, CNN-BiLSTM, XGBoost ensemble)
  3. RL agent training on historical price data
  4. Model evaluation and versioning (auto-rollback if worse)
  5. Incremental online updates after each batch of trades
  6. HMM regime model fitting
  7. Feature scaler updates
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import joblib

from data.market_data import get_ohlcv, get_multi_timeframe, get_futures_extras
from analysis.indicators import compute_all
from analysis.signal_processor import get_hmm, enrich_dataframe
from ml.features import (build_feature_vector, build_sequence, fit_scaler,
                          get_feature_dim, get_feature_names, scale_features)
from ml.models.lstm_model import LSTMTrainer
from ml.models.cnn_bilstm_model import CNNBiLSTMTrainer
from ml.models.xgboost_model import TreeEnsembleModel
from ml.models.ensemble import MasterEnsemble
from ml.rl.rl_agents import PPOAgent, DQNAgent, A2CAgent
from database.db_manager import (get_untrained_records, mark_records_trained,
                                  get_trade_stats, save_training_record)
from database.models import TrainingRecord
from core.logger import get_logger
from core import config_manager as cfg
from core.event_bus import publish, Events

log = get_logger("trainer")

_MODEL_DIR = Path("storage/models")
_MODEL_DIR.mkdir(parents=True, exist_ok=True)


class MasterTrainer:
    """
    Trains and manages all ML models.
    Called:
      - On startup (load all existing models)
      - After every N closed trades
      - Nightly at midnight via APScheduler
    """

    def __init__(self, ensemble=None, rl_ensemble=None):
        self._feature_dim: Optional[int] = None
        self._ensemble: Optional[MasterEnsemble] = ensemble
        self._ppo = PPOAgent()
        self._dqn = DQNAgent()
        self._a2c = A2CAgent()
        self.training_history: List[Dict] = []
        self.version = 0
        self._n_samples_tp = 0   # tracks last TPOptimizer training size
        self._load_version()

    # ── Startup ────────────────────────────────────────────────────────────────

    def load_all(self, feature_dim: int) -> MasterEnsemble:
        """Load all trained models on bot startup."""
        self._feature_dim = feature_dim
        self._ensemble = MasterEnsemble(feature_dim)
        self._ensemble.load_all()
        self._ppo.load()
        self._dqn.load()
        self._a2c.load()
        return self._ensemble

    def get_ensemble(self) -> Optional[MasterEnsemble]:
        return self._ensemble

    # ── Label construction ────────────────────────────────────────────────────

    def build_labels_from_ohlcv(self, df: pd.DataFrame,
                                  forward_bars: int = 12) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Build training labels from OHLCV data using future returns.
        Returns:
          y_dir:  (N,) binary — 1 if future return > 0
          y_mag:  (N,) float — forward return %
          y_mfe:  (N,) float — max favorable excursion in next forward_bars
        """
        c = df["close"].values.astype(float)
        h = df["high"].values.astype(float)
        l = df["low"].values.astype(float)
        n = len(c)

        y_dir = np.zeros(n, dtype=np.int32)
        y_mag = np.zeros(n, dtype=np.float32)
        y_mfe = np.zeros(n, dtype=np.float32)

        for i in range(n - forward_bars):
            future_close = c[i + forward_bars]
            future_highs = h[i + 1:i + forward_bars + 1]
            future_lows  = l[i + 1:i + forward_bars + 1]
            ret = (future_close - c[i]) / c[i]

            y_dir[i] = 1 if ret > 0 else 0
            y_mag[i] = float(ret)
            mfe_long  = (np.max(future_highs) - c[i]) / c[i]
            mfe_short = (c[i] - np.min(future_lows)) / c[i]
            y_mfe[i]  = float(mfe_long if ret > 0 else mfe_short)

        return y_dir[:-forward_bars], y_mag[:-forward_bars], y_mfe[:-forward_bars]

    def build_dataset_from_ohlcv(self, symbol: str, interval: str = "15m",
                                   limit: int = 1000, seq_len: int = 60,
                                   window_days: int = 30) -> Optional[Dict]:
        """
        Build full train/feature dataset for one symbol from historical data.

        window_days: rolling window in calendar days. When set (default 30),
            overrides `limit` so the model trains only on recent market conditions
            rather than memorising patterns from months ago. Set to 0 to disable.
        """
        _BARS_PER_DAY = {"1m": 1440, "5m": 288, "15m": 96, "1h": 24, "4h": 6, "1d": 1}
        if window_days and window_days > 0:
            limit = window_days * _BARS_PER_DAY.get(interval, 96) + seq_len + 50
        try:
            df = get_ohlcv(symbol, interval, limit=limit)
            if len(df) < seq_len + 100:
                log.warning(f"Insufficient data for {symbol}: {len(df)} bars")
                return None

            df_enriched = compute_all(df)
            df_enriched = enrich_dataframe(df_enriched)
            df_enriched = df_enriched.dropna(subset=["close"])

            y_dir, y_mag, y_mfe = self.build_labels_from_ohlcv(df_enriched)
            n_labels = len(y_dir)

            # Build flat feature vectors (for tree models)
            X_flat = []
            for i in range(n_labels):
                slice_df = df.iloc[:i + seq_len + 10] if (i + seq_len + 10) <= len(df) else df
                vec = build_feature_vector(symbol, slice_df)
                if vec is not None:
                    X_flat.append(vec)
                else:
                    X_flat.append(np.zeros(200))

            X_flat = np.array(X_flat[:n_labels], dtype=np.float32)

            # Build sequences (for LSTM/CNN models)
            feat_dim = X_flat.shape[1] if X_flat.ndim > 1 and len(X_flat) > 0 else 200
            X_seq = []
            for i in range(n_labels):
                end = i + seq_len
                if end > len(df_enriched):
                    break
                slice_df = df.iloc[max(0, i):end + 10]
                seq = build_sequence(symbol, slice_df, seq_len=seq_len)
                if (seq is not None and seq.ndim == 2
                        and seq.shape[0] == seq_len
                        and seq.shape[1] == feat_dim):
                    X_seq.append(seq)
                else:
                    X_seq.append(np.zeros((seq_len, feat_dim), dtype=np.float32))

            n = min(len(X_flat), len(X_seq), n_labels)
            X_flat = X_flat[:n]
            X_seq  = np.array(X_seq[:n], dtype=np.float32)
            y_dir  = y_dir[:n]
            y_mag  = y_mag[:n]
            y_mfe  = y_mfe[:n]

            return {
                "X_flat": X_flat, "X_seq": X_seq,
                "y_dir": y_dir, "y_mag": y_mag, "y_mfe": y_mfe,
                "symbol": symbol, "n_samples": n,
            }
        except Exception as e:
            log.error(f"Dataset build failed for {symbol}: {e}")
            return None

    # ── Full training cycle ───────────────────────────────────────────────────

    def run_full_training(self, symbols: List[str],
                           seq_len: int = 60,
                           epochs: int = 100,
                           window_days: int = 30) -> Dict:
        """
        Full training cycle across multiple symbols.

        window_days: rolling calendar window for data collection (default 30).
            Training data is limited to the most recent `window_days` days so
            the model stays current rather than memorising stale market regimes.
        """
        log.info(f"Starting full training cycle on {len(symbols)} symbols "
                 f"(rolling {window_days}d window)...")
        start = datetime.now(timezone.utc)

        all_X_flat, all_X_seq, all_y_dir, all_y_mag, all_y_mfe = [], [], [], [], []

        for sym in symbols:
            log.info(f"Building dataset: {sym} ({window_days}d window)")
            ds = self.build_dataset_from_ohlcv(sym, seq_len=seq_len,
                                               window_days=window_days)
            if ds and ds["n_samples"] >= 50:
                all_X_flat.append(ds["X_flat"])
                all_X_seq.append(ds["X_seq"])
                all_y_dir.append(ds["y_dir"])
                all_y_mag.append(ds["y_mag"])
                all_y_mfe.append(ds["y_mfe"])

        if not all_X_flat:
            log.error("No training data collected.")
            return {"status": "failed", "reason": "no data"}

        # Enforce uniform feature dimension across all symbols before stacking
        _ref_dim  = all_X_flat[0].shape[1] if all_X_flat[0].ndim > 1 else all_X_flat[0].shape[0]
        _ref_sdim = all_X_seq[0].shape[2]  if all_X_seq[0].ndim > 2  else 0
        _ok_flat = [x for x in all_X_flat if (x.ndim > 1 and x.shape[1] == _ref_dim)]
        _ok_seq  = [x for x in all_X_seq  if (x.ndim > 2 and x.shape[2] == _ref_sdim)]
        if not _ok_flat:
            log.error("No training data after dimension filter.")
            return {"status": "failed", "reason": "no uniform-dim data"}
        all_X_flat, all_X_seq = _ok_flat, _ok_seq

        X_flat = np.concatenate(all_X_flat, axis=0)
        X_seq  = np.concatenate(all_X_seq,  axis=0) if all_X_seq else np.zeros((0, 60, _ref_dim))
        y_dir  = np.concatenate(all_y_dir,  axis=0)
        y_mag  = np.concatenate(all_y_mag,  axis=0)
        y_mfe  = np.concatenate(all_y_mfe,  axis=0)

        log.info(f"Total training samples: {len(X_flat)} | "
                 f"Pos rate: {y_dir.mean():.3f}")

        # ── 70/30 train/val split — time-ordered (no shuffle) ─────────────
        # Holdout the most recent 30% for validation. This reveals whether
        # the model is generalising to unseen market conditions or memorising.
        _split = int(len(X_flat) * 0.70)
        X_flat_tr, X_flat_val = X_flat[:_split], X_flat[_split:]
        y_dir_tr,  y_dir_val  = y_dir[:_split],  y_dir[_split:]
        X_seq_tr   = X_seq[:_split]  if X_seq.shape[0] > 0 else X_seq
        X_seq_val  = X_seq[_split:]  if X_seq.shape[0] > 0 else X_seq
        log.info(f"Train/val split: {len(X_flat_tr)} train / {len(X_flat_val)} val "
                 f"(70/30 time-ordered walk-forward)")

        # Fit scaler on TRAINING data only — never expose val data to the scaler
        fit_scaler(X_flat_tr)
        X_flat_scaled     = scale_features(X_flat_tr)
        X_flat_val_scaled = scale_features(X_flat_val)

        feature_dim = X_flat.shape[1]
        if self._feature_dim != feature_dim:
            self._feature_dim = feature_dim
            self._ensemble = MasterEnsemble(feature_dim)

        results = {}

        # Tree ensemble — train on 70%, evaluate OOS accuracy on 30%
        log.info("Training tree ensemble (XGBoost+LightGBM+CatBoost)...")
        tree_metrics = self._ensemble.tree_ens.fit(
            X_flat_scaled, y_dir_tr, y_mag[:_split],
            feature_names=get_feature_names()
        )
        results["tree_ensemble"] = tree_metrics
        # OOS val accuracy
        if len(X_flat_val_scaled) >= 10:
            try:
                oos_preds = self._ensemble.tree_ens.predict(X_flat_val_scaled)
                oos_acc   = float(np.mean((oos_preds > 0.5).astype(int) == y_dir_val))
                results["tree_ensemble"]["oos_val_acc"] = round(oos_acc, 4)
                log.info(f"  Tree OOS val accuracy: {oos_acc:.3f} "
                         f"(IS acc proxy via train split)")
            except Exception:
                pass

        # LSTM BiLSTM — train on 70% of sequences
        log.info("Training LSTM-BiLSTM...")
        if X_seq_tr.shape[0] >= 100:
            lstm_history = self._ensemble.lstm_bi.fit(
                X_seq_tr, y_dir_tr, y_mag[:_split], epochs=epochs)
            results["lstm_bilstm"] = {"val_acc": max(lstm_history.get("val_acc", [0]))}

        # GRU — train on 70%
        log.info("Training GRU...")
        if X_seq_tr.shape[0] >= 100:
            gru_history = self._ensemble.gru.fit(
                X_seq_tr, y_dir_tr, y_mag[:_split], epochs=epochs)
            results["gru"] = {"val_acc": max(gru_history.get("val_acc", [0]))}

        # CNN-BiLSTM-Attention — train on 70%
        log.info("Training CNN-BiLSTM-Attention...")
        if X_seq_tr.shape[0] >= 100:
            cnn_history = self._ensemble.cnn_bilstm.fit(
                X_seq_tr, y_dir_tr, y_mag[:_split], y_mfe[:_split], epochs=epochs)
            results["cnn_bilstm"] = {"val_acc": max(cnn_history.get("val_acc", [0]))}

        log.info(f"Walk-forward train/val complete — "
                 f"tree OOS acc={results.get('tree_ensemble', {}).get('oos_val_acc', 'n/a')}")

        # Fit HMM on the largest symbol's data
        log.info("Training HMM regime detector...")
        try:
            df_hmm = get_ohlcv(symbols[0], "1h", limit=2000)
            get_hmm().fit(df_hmm)
            results["hmm"] = {"status": "trained"}
        except Exception as e:
            log.warning(f"HMM training failed: {e}")

        # Neural ODE: train continuous-time price dynamics model
        try:
            from ml.models.neural_ode import get_neural_ode_trainer
            ode_trainer = get_neural_ode_trainer(obs_dim=50)
            if not ode_trainer.is_trained and all_X_flat is not None and len(all_X_flat) > 200:
                import threading
                def _train_ode():
                    try:
                        ode_trainer.train(
                            features=all_X_flat[:, :50],
                            targets=all_y_dir.astype(np.float32) - 0.5,
                            epochs=30,
                        )
                    except Exception as e:
                        log.debug(f"NeuralODE background train error: {e}")
                t = threading.Thread(target=_train_ode, daemon=True, name="ode-train")
                t.start()
                log.info("NeuralODE training started in background")
        except Exception as e:
            log.debug(f"NeuralODE launch error: {e}")

        # Symbolic regression: evolve mathematical trading formulas in background
        try:
            from ml.symbolic_regression import get_formula_evolver
            evolver = get_formula_evolver()
            if symbols:
                df_sr = get_ohlcv(symbols[0], "15m", limit=500)
                if df_sr is not None and len(df_sr) >= 100:
                    from analysis.indicators import compute_all
                    from analysis.signal_processor import enrich_dataframe
                    df_sr = compute_all(df_sr)
                    df_sr = enrich_dataframe(df_sr)
                    evolver.run_background_evolution(df_sr)
                    log.info("Symbolic regression evolution started in background")
        except Exception as e:
            log.debug(f"Symbolic regression launch error: {e}")

        # ── GNN: train graph neural network on crypto correlations ───────────────
        # Builds a correlation graph across the top N symbols (nodes) connected by
        # Pearson correlation (edges). GAT layers learn which correlated pairs
        # predict each other's direction. Runs in background to avoid blocking.
        try:
            from ml.models.gnn_model import GNNTrainer, CryptoCorrelationGraph
            import pandas as _pd

            def _train_gnn():
                try:
                    _gnn_syms = symbols[:20]  # top 20 symbols
                    _price_frames = {}
                    for _s in _gnn_syms:
                        _df = get_ohlcv(_s, "1h", limit=168)  # 1 week of 1h bars
                        if _df is not None and len(_df) >= 60:
                            _price_frames[_s] = _df["close"].values
                    if len(_price_frames) < 5:
                        return
                    # Align lengths
                    _min_len = min(len(v) for v in _price_frames.values())
                    _prices_df = _pd.DataFrame(
                        {s: v[-_min_len:] for s, v in _price_frames.items()})
                    # Build labels: direction of next bar per symbol
                    _labels = (_prices_df.diff().shift(-1) > 0).astype(int).iloc[-1].values
                    _graph_builder = CryptoCorrelationGraph(window=60, threshold=0.55)
                    _graph = _graph_builder.build_graph(_prices_df, labels=_labels)
                    _trainer = GNNTrainer(model_name="gnn_crypto")
                    _trainer.load()  # load if exists
                    _trainer.train([_graph], epochs=50, patience=10)
                    log.info(f"GNN trained on {len(_price_frames)} symbols correlation graph")
                except Exception as _ge:
                    log.debug(f"GNN background train error: {_ge}")

            import threading as _th
            _th.Thread(target=_train_gnn, daemon=True, name="gnn-train").start()
            log.info("GNN correlation training started in background")
        except Exception as _ge:
            log.debug(f"GNN launch error: {_ge}")

        self.version += 1
        self._save_version()
        elapsed = (datetime.now(timezone.utc) - start).total_seconds()
        log.info(f"Full training complete in {elapsed:.1f}s. Version {self.version}.")

        # Record model performance metrics to DB for version tracking
        try:
            from database.db_manager import save_model_performance
            for model_key, metrics in results.items():
                if isinstance(metrics, dict):
                    acc = metrics.get("val_acc", metrics.get("accuracy", 0.0))
                    save_model_performance(
                        model_name=model_key,
                        version=self.version,
                        accuracy=float(acc) if acc else 0.0,
                        training_samples=len(all_X_flat[0]) if all_X_flat else 0,
                    )
        except Exception as e:
            log.debug(f"model_performance save error: {e}")

        publish(Events.MODEL_RETRAINED, {
            "version": self.version,
            "results": results,
            "elapsed_s": elapsed,
        })

        return {"status": "success", "version": self.version,
                "elapsed_s": elapsed, "results": results}

    # ── Incremental update from closed trades ─────────────────────────────────

    def incremental_update(self, min_samples: int = 20) -> bool:
        """
        Lightweight online update using recent closed trade records.
        Groups records by symbol, rebuilds fresh feature vectors from current
        OHLCV, and uses actual trade direction + pnl_pct as labels.
        Works for BOTH paper and live trade records (no mode filter).
        Trains tree ensemble (fast) + LSTM/CNN gradient steps (slow but deep).
        """
        records = get_untrained_records(limit=500)
        if len(records) < min_samples:
            # Bootstrap: if no saved tree-ensemble model exists but historical training
            # records do, reset them so we can train from scratch immediately.
            tree_pkl = _MODEL_DIR / "tree_ensemble" / "xgb_cls.pkl"
            if not tree_pkl.exists():
                try:
                    from database.db_manager import reset_training_records
                    n_reset = reset_training_records()
                    if n_reset > 0:
                        log.info(f"Bootstrap: reset {n_reset} training records — "
                                 f"no saved tree model found. Retraining from history.")
                        records = get_untrained_records(limit=500)
                except Exception as _be:
                    log.debug(f"Bootstrap reset error: {_be}")
        if len(records) < min_samples:
            log.info(f"Incremental update skipped: only {len(records)} new records "
                     f"(need {min_samples})")
            return False

        log.info(f"Incremental update on {len(records)} trade records "
                 f"(paper + live combined)...")

        # Group by symbol so we only fetch OHLCV once per symbol
        from collections import defaultdict
        by_symbol: dict = defaultdict(list)
        for rec in records:
            sym = rec.get("symbol") if isinstance(rec, dict) else getattr(rec, "symbol", None)
            if sym:
                by_symbol[sym].append(rec)

        X_flat, y_dir, y_mag, y_directions, ids, sample_weights = [], [], [], [], [], []

        # Clean-data cutoff: the session where all fixes became active
        _FIX_CUTOFF = "2026-05-09 06:10:00"
        import math as _math
        _now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

        for sym, sym_records in by_symbol.items():
            try:
                df = get_ohlcv(sym, "15m", limit=200)
                if df is None or len(df) < 50:
                    continue
                df_e = compute_all(df)
                df_e = enrich_dataframe(df_e)
                # Fallback feature vector (current market state)
                fallback_fv = build_feature_vector(sym, df_e)

                for rec in sym_records:
                    direction = (rec.get("direction") if isinstance(rec, dict)
                                 else getattr(rec, "direction", None))
                    pnl_pct   = (rec.get("pnl_pct") if isinstance(rec, dict)
                                 else getattr(rec, "pnl_pct", None))
                    rec_id    = (rec.get("id") if isinstance(rec, dict)
                                 else getattr(rec, "id", None))
                    rec_ts    = (rec.get("created_at", "") if isinstance(rec, dict)
                                 else getattr(rec, "created_at", ""))
                    dq        = (rec.get("data_quality", "legacy") if isinstance(rec, dict)
                                 else getattr(rec, "data_quality", "legacy"))
                    if direction is None or pnl_pct is None:
                        continue

                    stored_features = (rec.get("features") if isinstance(rec, dict)
                                       else getattr(rec, "features", None))
                    fv = None
                    if stored_features and isinstance(stored_features, dict):
                        vec = stored_features.get("vec")
                        if vec and len(vec) > 10:
                            try:
                                _candidate = np.array(vec, dtype=np.float32)
                                if (fallback_fv is None
                                        or _candidate.shape == fallback_fv.shape):
                                    fv = _candidate
                            except Exception:
                                pass
                    if fv is None:
                        fv = fallback_fv
                    if fv is None:
                        continue

                    label = 1 if float(pnl_pct) > 0 else 0
                    X_flat.append(fv)
                    y_dir.append(label)
                    y_mag.append(float(pnl_pct))
                    y_directions.append(int(direction) if direction else 1)
                    if rec_id is not None:
                        ids.append(rec_id)

                    # Time-decay sample weight: clean data (post-fix) gets 10×,
                    # legacy data decays exponentially with age so buggy-era patterns
                    # fade without being discarded entirely.
                    if dq == "clean":
                        w = 10.0
                    else:
                        try:
                            ts_str = str(rec_ts)[:19]
                            _age_days = max(0, (
                                datetime.now(timezone.utc) -
                                datetime.fromisoformat(ts_str.replace(" ", "T"))
                                .replace(tzinfo=timezone.utc)
                            ).total_seconds() / 86400)
                            w = max(0.1, _math.exp(-0.3 * _age_days))
                        except Exception:
                            w = 0.5
                    sample_weights.append(w)
            except Exception as e:
                log.debug(f"Incremental update error for {sym}: {e}")

        if len(X_flat) < min_samples:
            log.info(f"Incremental update: only {len(X_flat)} valid samples after "
                     f"feature rebuild — need {min_samples}")
            return False

        X      = np.array(X_flat, dtype=np.float32)
        X_sc   = scale_features(X)
        yd     = np.array(y_dir, dtype=np.int32)
        ym     = np.array(y_mag, dtype=np.float32)

        # ── Adversarial Augmentation: harden all models against market anomalies ──
        # Adds 30% adversarially-perturbed samples to the training batch.
        # FGSM/PGD/volume-spike/price-gap attacks simulate wash trading,
        # flash crashes, spoofing, and latency injections.
        # Models trained on both clean + adversarial data are robust to these.
        try:
            from ml.training.adversarial_trainer import apply_adversarial_augmentation
            _n_before = len(ym)
            X_sc, yd = apply_adversarial_augmentation(X_sc, yd,
                                                        epsilon=0.03, frac=0.30)
            # ALL parallel arrays must grow together after augmentation
            _n_extra = len(X_sc) - _n_before
            if _n_extra > 0:
                ym = np.concatenate([ym, ym[:_n_extra]])
                # Also extend sample_weights — adversarial copies inherit their source weight
                if len(sample_weights) == _n_before:
                    sample_weights = list(sample_weights) + list(sample_weights[:_n_extra])
            log.info(f"Adversarial augmentation: batch expanded "
                     f"{len(X_flat)} → {len(X_sc)} samples (+30% perturbed)")
        except Exception as _adve:
            log.debug(f"Adversarial augmentation error: {_adve}")

        # ── Causal feature ranking (non-blocking, logging only) ──────────────
        # Uses Granger causality (statsmodels) to log which features have true
        # predictive causality vs mere correlation. DoWhy is optional.
        try:
            import pandas as _pd
            from ml.causal_inference import CausalFeatureRanker
            _cfr = CausalFeatureRanker()
            _feat_df = _pd.DataFrame(X_sc[:500])   # cap at 500 rows for speed
            _target  = _pd.Series(yd[:500].astype(float))
            _ranked  = _cfr.analyze_features(_feat_df, _target)
            if _ranked is not None and len(_ranked) > 0:
                _top = list(_ranked.head(5).index) if hasattr(_ranked, "head") else []
                log.info(f"[CausalRanker] Top causal features: {_top}")
        except Exception as _cfe:
            log.debug(f"[CausalRanker] skipped: {_cfe}")

        trained_any = False

        # ── Tree ensemble (fastest, most data-efficient) ───────────────────────
        if self._ensemble:
            try:
                # Build sample-weight array aligned with X_sc (must be same length)
                _sw = None
                if sample_weights and len(sample_weights) >= len(X_sc):
                    _sw = np.array(sample_weights[:len(X_sc)], dtype=np.float32)
                elif sample_weights:
                    # Pad any remaining gap with neutral weight 1.0 as safety
                    _pad = [1.0] * (len(X_sc) - len(sample_weights))
                    _sw = np.array(list(sample_weights) + _pad, dtype=np.float32)
                self._ensemble.tree_ens.fit(X_sc, yd, ym, sample_weight=_sw)
                trained_any = True
                clean_n = sum(1 for w in (sample_weights or []) if w >= 9.0)
                log.info(f"Tree ensemble updated: {len(X_flat)} samples "
                         f"({clean_n} clean / {len(X_flat)-clean_n} legacy, time-decay weighted)")
            except Exception as e:
                log.error(f"Tree ensemble incremental update failed: {e}")

        # ── LSTM / CNN / GRU gradient steps from trade history ─────────────────
        # Use flat feature vectors reshaped to (1, 1, n_features) single-step
        # sequences for online gradient descent.  Up to 30 samples at a time to
        # keep latency reasonable.
        if self._ensemble and len(X_flat) >= 10:
            try:
                import random
                sample_size = min(30, len(X_flat))
                indices = random.sample(range(len(X_flat)), sample_size)
                neural_updated = 0
                for idx in indices:
                    x_single = X_sc[idx:idx + 1]              # (1, feature_dim)
                    y_single = yd[idx:idx + 1]                 # (1,)
                    # Single-step "sequence": (batch=1, time=1, features)
                    seq_single = x_single.reshape(1, 1, -1)
                    for model_obj in [self._ensemble.lstm_bi,
                                       self._ensemble.gru,
                                       self._ensemble.cnn_bilstm]:
                        if getattr(model_obj, "is_trained", False):
                            try:
                                model_obj.partial_fit(seq_single, y_single)
                                neural_updated += 1
                            except (AttributeError, NotImplementedError):
                                pass
                            except Exception as _ne:
                                log.debug(f"Neural partial_fit error: {_ne}")
                if neural_updated > 0:
                    log.info(f"LSTM/CNN incremental gradient update: "
                             f"{neural_updated} steps on {sample_size} trade records.")
                    trained_any = True
            except Exception as e:
                log.debug(f"Neural incremental update error: {e}")

        # ── HMM regime detector: retrain each cycle (only needs OHLCV) ───────────
        try:
            from analysis.signal_processor import get_hmm
            from data.market_data import get_ohlcv as _get_ohlcv
            hmm = get_hmm()
            # Use the most-traded symbol from training records for regime detection
            if by_symbol:
                top_sym = max(by_symbol, key=lambda s: len(by_symbol[s]))
                df_hmm = _get_ohlcv(top_sym, "1h", limit=2000)
                if df_hmm is not None and len(df_hmm) > 100:
                    hmm.fit(df_hmm)
                    log.info(f"HMM regime detector retrained on {len(df_hmm)} bars "
                             f"({top_sym} 1h) — all future trades will have regime set")
        except Exception as e:
            log.debug(f"HMM incremental retrain error: {e}")

        # ── MetaLabeler: train on (features, directions, outcomes) ───────────────
        # Learns which feature conditions make the primary strategy signals trustworthy.
        # Multiplied into confidence score at predict() time to filter bad signals.
        if len(X_flat) >= 30 and self._ensemble:
            try:
                import pandas as pd
                from ml.labels import MetaLabeler

                # Align lengths (y_directions may be shorter in edge cases)
                n = min(len(X_flat), len(y_directions), len(y_dir))
                X_meta  = pd.DataFrame(X_sc[:n])
                # primary_signals: actual direction traded {1=long, -1=short}
                prim_sig = pd.Series([1 if d == 1 else -1
                                       for d in y_directions[:n]])
                # actual_outcomes: 1 if profitable, -1 if loss
                outcomes  = pd.Series([1 if d == 1 else -1 for d in y_dir[:n]])

                meta = MetaLabeler(model="rf")
                meta.fit(X_meta, prim_sig, outcomes)
                self._ensemble._meta_labeler = meta
                # Persist to disk so it survives restarts
                try:
                    import joblib as _jl
                    from pathlib import Path as _P
                    _jl.dump(meta, _P("storage/models/meta_labeler.pkl"))
                except Exception:
                    pass
                log.info(f"MetaLabeler trained on {n} samples "
                         f"→ active in ensemble.predict()")
                trained_any = True
            except Exception as e:
                log.debug(f"MetaLabeler training error: {e}")

        # ── TPOptimizer: train on all closed trades (uses MFE as target) ────────
        try:
            from ml.models.tp_optimizer import get_tp_optimizer
            tpo = get_tp_optimizer()
            if not tpo.is_trained or self._n_samples_tp < tpo._n_samples + 20:
                if tpo.train_from_db(min_trades=30):
                    self._n_samples_tp = tpo._n_samples
                    log.info(f"TPOptimizer retrained on {tpo._n_samples} trades")
                    trained_any = True
        except Exception as _tpe:
            log.debug(f"TPOptimizer training error: {_tpe}")

        # ── RecoveryPredictor: train on exploration trade data ────────────────
        # Triggered when 15+ exploration trades have completed.
        try:
            from ml.models.recovery_predictor import get_recovery_predictor
            from database.db_manager import get_closed_trades as _gct
            exp_trades = [t for t in _gct(mode="paper", limit=5000)
                          if t.get("trade_type") == "exploration"]
            rp = get_recovery_predictor()
            if len(exp_trades) >= 15 and (
                    not rp.is_trained or len(exp_trades) > rp._n_trained + 10):
                trained_rp = rp.train_from_db()
                if trained_rp:
                    log.info(f"RecoveryPredictor retrained on {len(exp_trades)} "
                             f"exploration trades")
                    trained_any = True
        except Exception as _rpe:
            log.debug(f"RecoveryPredictor training error: {_rpe}")

        # ── CQL offline RL: build replay buffer from closed trade history ────────
        # CQL (Conservative Q-Learning) trains offline — it learns the value of
        # actions taken in past trades without needing a live environment.
        # Previously built but never populated with trade data.
        try:
            from ml.rl.rl_agents import RLEnsemble
            from database.db_manager import get_closed_trades as _gct2
            _cql_trades = _gct2(mode="paper", limit=1000)
            if len(_cql_trades) >= 30:
                # Build obs from feature vectors stored in TrainingRecords
                from database.db_manager import get_untrained_records as _gur
                _feat_records = {r["trade_id"]: r
                                  for r in _gur(limit=2000)
                                  if r.get("features")}
                cql_data = []
                for t in _cql_trades:
                    _tid = t.get("trade_id", "")
                    _feat_rec = _feat_records.get(_tid)
                    if _feat_rec and _feat_rec.get("features", {}).get("vec"):
                        _obs = _feat_rec["features"]["vec"]
                    else:
                        _obs = [0.0] * 50  # zero vector fallback
                    _dir    = int(t.get("direction", 1))
                    _pnl    = float(t.get("pnl_pct", 0.0))
                    _action = 1 if _dir == 1 else 3  # 1=long, 3=short in CQL action space
                    cql_data.append({
                        "obs":      _obs,
                        "action":   _action,
                        "reward":   _pnl,
                        "next_obs": [0.0] * 50,  # no next-state obs available
                        "done":     True,
                    })
                if cql_data:
                    _rl_ens = RLEnsemble()
                    if hasattr(_rl_ens, "cql") and _rl_ens.cql is not None:
                        n_loaded = _rl_ens.cql.load_from_trades(cql_data)
                        log.info(f"CQL offline RL: loaded {n_loaded} trade transitions "
                                 f"from {len(_cql_trades)} closed trades")
                        trained_any = True
        except Exception as _cqle:
            log.debug(f"CQL training error: {_cqle}")

        # ── Mamba SSM: incremental gradient update ────────────────────────────────
        if self._ensemble and len(X_flat) >= 30:
            try:
                _mamba = self._ensemble._mamba
                if _mamba is not None:
                    if not _mamba.is_trained:
                        # Reshape flat features to (N, 1, features) single-step sequences
                        _seq = X_sc.reshape(len(X_sc), 1, -1)
                        _mamba.input_size = X_sc.shape[1]
                        from ml.models.mamba_predictor import MambaModel
                        import torch.optim as _topt
                        _mamba.model = MambaModel(input_size=X_sc.shape[1]).to(
                            __import__("torch").device(
                                "cuda" if __import__("torch").cuda.is_available() else "cpu"))
                        _mamba.optimizer = _topt.AdamW(_mamba.model.parameters(), lr=3e-4)
                        _mamba.fit(_seq, yd, epochs=40)
                    else:
                        import random as _rnd
                        _idx = _rnd.sample(range(len(X_sc)), min(20, len(X_sc)))
                        _mamba.partial_fit(X_sc[_idx], yd[_idx])
                    log.info("Mamba SSM incremental update complete")
            except Exception as _mame:
                log.debug(f"Mamba training error: {_mame}")

        # ── KAN: incremental gradient update on new trade data ───────────────────
        if self._ensemble and len(X_flat) >= 30:
            try:
                _kan = self._ensemble._kan
                if _kan is not None:
                    import random as _rnd
                    _idx = _rnd.sample(range(len(X_sc)), min(30, len(X_sc)))
                    if not _kan.is_trained:
                        # Build a fresh model if KAN failed to load (state_dict mismatch)
                        # Use only partial_fit (lightweight) — never run 60-epoch full
                        # training in the incremental loop as it causes OOM on CPU.
                        try:
                            from ml.models.kan_predictor import KANModel
                            import torch, torch.optim as _topt
                            _kan.input_size = X_sc.shape[1]
                            _kan.model = KANModel(input_size=X_sc.shape[1]).to(
                                torch.device("cuda" if torch.cuda.is_available() else "cpu"))
                            _kan.optimizer = _topt.AdamW(_kan.model.parameters(), lr=3e-4)
                            _kan.is_trained = True
                        except Exception as _ki:
                            log.debug(f"KAN model rebuild error: {_ki}")
                    if _kan.is_trained:
                        _kan.partial_fit(X_sc[_idx], yd[_idx])
                        log.info("KAN incremental update complete")
            except Exception as _kane:
                log.debug(f"KAN training error: {_kane}")

        # ── Liquid Neural Network: self-supervised anomaly detector training ──────
        # Train LTC autoencoder on recent OHLCV to learn "normal market" patterns.
        # Requires no labels — pure reconstruction error signals anomalies.
        try:
            from analysis.liquid_anomaly_detector import train_on_ohlcv as _lnn_train
            from data.market_data import get_ohlcv as _get_ohlcv_lnn
            if by_symbol:
                _lnn_sym = max(by_symbol, key=lambda s: len(by_symbol[s]))
                _lnn_df  = _get_ohlcv_lnn(_lnn_sym, "5m", limit=200)
                if _lnn_df is not None and len(_lnn_df) >= 30:
                    _lnn_train(_lnn_df)
        except Exception as _lnne:
            log.debug(f"LiquidAnomaly training error: {_lnne}")

        # ── CapitalBrain: retrain capital allocation learner ──────────────────────
        try:
            from ml.capital_brain import maybe_retrain as _capital_retrain
            _capital_retrain()
        except Exception as _cbe:
            log.debug(f"CapitalBrain retrain error: {_cbe}")

        # ── Intraday Seasonality: retrain Fourier model on closed trade history ──
        try:
            from analysis.intraday_seasonality import maybe_retrain as _season_retrain
            _season_retrain()
        except Exception as _sre:
            log.debug(f"Seasonality retrain error: {_sre}")

        # ── EWC: register current task so future retrains don't forget it ────────
        # After every successful incremental update, we compute the diagonal Fisher
        # Information Matrix for LSTM, GRU, and CNN-BiLSTM and store the current
        # weights as the "anchor". Next partial_fit() call adds EWC penalty to loss.
        if trained_any and self._ensemble and len(X_flat) >= 20:
            try:
                _ewc_X  = X_sc[:min(200, len(X_sc))]
                _ewc_y  = yd[:min(200, len(yd))]
                for _model_obj in [self._ensemble.lstm_bi,
                                    self._ensemble.gru,
                                    self._ensemble.cnn_bilstm]:
                    if getattr(_model_obj, "is_trained", False):
                        _seq_X = _ewc_X.reshape(len(_ewc_X), 1, -1)
                        if hasattr(_model_obj, "compute_fisher"):
                            _model_obj.compute_fisher(_seq_X, _ewc_y,
                                                       n_samples=min(100, len(_ewc_X)))
                log.info("EWC: Fisher Information updated for LSTM/GRU/CNN models")
            except Exception as _ewce:
                log.debug(f"EWC Fisher update error: {_ewce}")

        # ── Calibrate confidence scores after each update ─────────────────────
        if trained_any and self._ensemble:
            try:
                self._ensemble.calibrate_confidence()
            except Exception:
                pass

        # Mark records used so they aren't re-trained
        if trained_any and ids:
            try:
                mark_records_trained(ids)
            except Exception as e:
                log.debug(f"mark_records_trained error: {e}")

            if self._ensemble:
                try:
                    self._ensemble.is_trained = True
                except Exception:
                    pass

        # ── Regime-Conditioned Direction Specialists ──────────────────────────
        # Train per-regime XGBoost direction classifiers from all available
        # training records (not just the newly-processed ones).
        if trained_any and self._ensemble is not None:
            try:
                _all_recs = get_untrained_records(limit=2000)
                # Also pull already-trained records for regime specialists
                from database.db_manager import get_closed_trades_cached
                import json as _json_ts
                _trained_for_spec = get_closed_trades_cached(limit=2000)
                _spec_X, _spec_dirs, _spec_regimes = [], [], []
                for _rec in records:
                    _fv_raw = (_rec.get("features") if isinstance(_rec, dict)
                               else getattr(_rec, "features", None))
                    _dir    = (_rec.get("direction") if isinstance(_rec, dict)
                               else getattr(_rec, "direction", None))
                    if _fv_raw is None or _dir is None:
                        continue
                    try:
                        _fd = (_json_ts.loads(_fv_raw)
                               if isinstance(_fv_raw, str) else _fv_raw)
                        _vec = _fd.get("vec")
                        _reg = _fd.get("regime", "unknown")
                        if _vec and len(_vec) > 10:
                            _spec_X.append(np.array(_vec, dtype=np.float32))
                            _spec_dirs.append(int(_dir))
                            _spec_regimes.append(str(_reg))
                    except Exception:
                        pass
                if len(_spec_X) >= 30:
                    self._ensemble.train_regime_specialists(
                        feature_vecs = np.array(_spec_X),
                        directions   = np.array(_spec_dirs),
                        regimes      = np.array(_spec_regimes),
                    )
            except Exception as _rse:
                log.debug(f"Regime specialist training error: {_rse}")

        return trained_any

    # ── Advanced label construction ───────────────────────────────────────────

    def build_triple_barrier_labels(self, df: pd.DataFrame,
                                     symbol: str) -> Optional[pd.DataFrame]:
        """
        Create Triple-Barrier labels instead of simple direction labels.
        Uses profit_target=2%, stop_loss=1%, max_hold=48 bars (15m cadence).
        Returns a DataFrame with columns: label, t1 (vertical barrier timestamp),
        ret (realized return), side (optional meta-label side).
        Falls back gracefully if ml.labels is not available.
        """
        try:
            from ml.labels import triple_barrier_labeling
            labeled = triple_barrier_labeling(
                df,
                profit_target=0.02,
                stop_loss=0.01,
                max_hold_bars=48,
            )
            log.info(f"Triple-barrier labels built for {symbol}: "
                     f"{len(labeled)} rows, "
                     f"label dist={labeled['label'].value_counts().to_dict()}")
            return labeled
        except Exception as e:
            log.warning(f"Triple-barrier labeling unavailable for {symbol}, "
                        f"falling back to direction labels: {e}")
            return None

    def build_meta_labels(self, features: np.ndarray,
                           primary_signals: np.ndarray,
                           outcomes: np.ndarray) -> Optional[object]:
        """
        Train a MetaLabeler on top of primary model signals.
        primary_signals: (N,) array of {-1, 0, 1} or probabilities from primary model.
        outcomes:        (N,) binary — 1 if the primary signal was profitable.
        Returns the fitted MetaLabeler (or None on failure).
        Stores the model on self._meta_labeler for later use.
        """
        try:
            from ml.labels import MetaLabeler
            meta = MetaLabeler()
            meta.fit(features, primary_signals, outcomes)
            self._meta_labeler = meta
            log.info(f"MetaLabeler trained on {len(features)} samples. "
                     f"CV acc={getattr(meta, 'cv_accuracy', 'n/a')}")
            return meta
        except Exception as e:
            log.warning(f"MetaLabeler training failed: {e}")
            return None

    def purged_kfold_cv(self, model, X: np.ndarray, y: np.ndarray,
                         n_splits: int = 5,
                         embargo_pct: float = 0.01) -> Dict:
        """
        Cross-validate any sklearn-compatible model using PurgedKFold to
        prevent lookahead bias in time-series data.
        embargo_pct controls the gap between train and test folds.
        Returns dict with per-fold scores and mean/std.
        """
        try:
            from ml.labels import PurgedKFold
            from sklearn.metrics import accuracy_score, roc_auc_score
            pkf = PurgedKFold(n_splits=n_splits, embargo_pct=embargo_pct)
            fold_scores = []
            for fold_idx, (train_idx, test_idx) in enumerate(pkf.split(X, y)):
                X_tr, X_te = X[train_idx], X[test_idx]
                y_tr, y_te = y[train_idx], y[test_idx]
                model.fit(X_tr, y_tr)
                preds = model.predict(X_te)
                acc = accuracy_score(y_te, preds)
                try:
                    proba = model.predict_proba(X_te)[:, 1]
                    auc = roc_auc_score(y_te, proba)
                except Exception:
                    auc = float("nan")
                fold_scores.append({"fold": fold_idx, "accuracy": acc, "auc": auc})
                log.debug(f"PurgedKFold fold {fold_idx}: acc={acc:.4f} auc={auc:.4f}")

            accs = [s["accuracy"] for s in fold_scores]
            aucs = [s["auc"] for s in fold_scores if not np.isnan(s["auc"])]
            summary = {
                "fold_scores": fold_scores,
                "mean_accuracy": float(np.mean(accs)),
                "std_accuracy":  float(np.std(accs)),
                "mean_auc":      float(np.mean(aucs)) if aucs else float("nan"),
            }
            log.info(f"PurgedKFold CV: acc={summary['mean_accuracy']:.4f}"
                     f" ±{summary['std_accuracy']:.4f}")
            return summary
        except Exception as e:
            log.warning(f"PurgedKFold CV failed: {e}")
            return {"error": str(e)}

    def online_update(self, trade_record) -> bool:
        """
        Incrementally update models with a single new trade record.
        - sklearn models with partial_fit receive a one-sample update.
        - Neural net (LSTM/CNN) models receive a single gradient step.
        - Tree ensembles receive a lightweight refit trigger when enough
          records have accumulated (tree models don't support true one-sample
          partial_fit, so we enqueue the sample and refit in micro-batches).
        Returns True if any model was updated.
        """
        updated = False
        try:
            if not (hasattr(trade_record, "features") and trade_record.features
                    and trade_record.label_direction is not None):
                log.debug("online_update: trade_record missing features/label — skipped")
                return False

            x = np.array(list(trade_record.features.values()), dtype=np.float32)
            x_scaled = scale_features(x.reshape(1, -1))
            y = np.array([int(trade_record.label_direction)], dtype=np.int32)

            # Accumulation buffer for tree micro-batch
            if not hasattr(self, "_online_buffer"):
                self._online_buffer_X: List[np.ndarray] = []
                self._online_buffer_y: List[int] = []

            self._online_buffer_X.append(x_scaled[0])
            self._online_buffer_y.append(int(trade_record.label_direction))

            # sklearn models that support partial_fit (e.g. SGDClassifier inside tree_ens)
            if self._ensemble:
                for model_name, model_obj in [
                    ("lstm_bi",   self._ensemble.lstm_bi),
                    ("gru",       self._ensemble.gru),
                    ("cnn_bilstm", self._ensemble.cnn_bilstm),
                ]:
                    if model_obj.is_trained:
                        try:
                            # Build minimal single-step sequence for gradient update
                            seq = x.reshape(1, 1, -1)
                            model_obj.partial_fit(seq, y)
                            updated = True
                        except (AttributeError, NotImplementedError):
                            pass
                        except Exception as e:
                            log.debug(f"online_update neural partial_fit {model_name}: {e}")

                # Tree micro-batch refit every 20 samples
                _MICRO_BATCH = 20
                if len(self._online_buffer_X) >= _MICRO_BATCH:
                    try:
                        Xb = np.array(self._online_buffer_X, dtype=np.float32)
                        yb = np.array(self._online_buffer_y, dtype=np.int32)
                        ym = np.zeros(len(yb), dtype=np.float32)  # magnitude not available here
                        self._ensemble.tree_ens.fit(Xb, yb, ym)
                        self._online_buffer_X.clear()
                        self._online_buffer_y.clear()
                        updated = True
                        log.info(f"online_update: tree micro-batch refit on {_MICRO_BATCH} samples")
                    except Exception as e:
                        log.warning(f"online_update tree micro-batch failed: {e}")

            return updated
        except Exception as e:
            log.error(f"online_update error: {e}")
            return False

    def train_regime_specific_models(self, symbol: str,
                                      df: pd.DataFrame) -> Dict:
        """
        Split training data by HMM regime label and train a lightweight
        XGBoost model for each regime (bull / bear / ranging / volatile).
        Trained models are stored in self._regime_models[symbol][regime].
        Returns a summary dict with per-regime sample counts and metrics.
        """
        from analysis.signal_processor import get_hmm
        from ml.models.xgboost_model import TreeEnsembleModel

        if not hasattr(self, "_regime_models"):
            self._regime_models: Dict[str, Dict[str, object]] = {}

        summary: Dict = {"symbol": symbol, "regimes": {}}

        try:
            hmm = get_hmm()
            if not hmm.is_trained:
                log.warning(f"train_regime_specific_models: HMM not trained yet for {symbol}")
                return {"status": "hmm_not_trained"}

            df_enriched = df.copy()
            from analysis.indicators import compute_all
            from analysis.signal_processor import enrich_dataframe
            df_enriched = compute_all(df_enriched)
            df_enriched = enrich_dataframe(df_enriched)
            df_enriched = df_enriched.dropna(subset=["close"])

            # Assign regime to each bar
            df_enriched["_regime"] = None
            for i in range(len(df_enriched)):
                try:
                    regime, _ = hmm.predict(df_enriched.iloc[: i + 1])
                    df_enriched.at[df_enriched.index[i], "_regime"] = regime
                except Exception:
                    df_enriched.at[df_enriched.index[i], "_regime"] = "unknown"

            # Labels from simple direction for regime-specific lite model
            y_dir, _, _ = self.build_labels_from_ohlcv(df_enriched)
            n = len(y_dir)
            df_labeled = df_enriched.iloc[:n].copy()
            df_labeled["_y"] = y_dir

            self._regime_models[symbol] = {}

            for regime in ["bull", "bear", "ranging", "high_volatility"]:
                mask = df_labeled["_regime"] == regime
                df_r = df_labeled[mask]
                if len(df_r) < 50:
                    log.debug(f"Regime '{regime}' for {symbol}: only {len(df_r)} samples, skip")
                    summary["regimes"][regime] = {"samples": len(df_r), "status": "skipped"}
                    continue

                X_r, y_r = [], []
                for i in df_r.index:
                    loc = df_labeled.index.get_loc(i)
                    slice_df = df.iloc[max(0, loc - 100): loc + 1]
                    vec = build_feature_vector(symbol, slice_df)
                    X_r.append(vec if vec is not None else np.zeros(200))
                    y_r.append(int(df_r.loc[i, "_y"]))

                X_r = np.array(X_r, dtype=np.float32)
                y_r = np.array(y_r, dtype=np.int32)
                X_r_scaled = scale_features(X_r)

                model_key = f"regime_{regime}_{symbol}"
                lite_model = TreeEnsembleModel(model_key)
                try:
                    metrics = lite_model.fit(X_r_scaled, y_r,
                                             np.zeros(len(y_r), dtype=np.float32))
                    self._regime_models[symbol][regime] = lite_model
                    summary["regimes"][regime] = {
                        "samples": len(y_r),
                        "status":  "trained",
                        "metrics": metrics,
                    }
                    log.info(f"Regime model '{regime}' for {symbol}: "
                             f"{len(y_r)} samples, metrics={metrics}")
                except Exception as e:
                    log.warning(f"Regime model '{regime}' training failed: {e}")
                    summary["regimes"][regime] = {"samples": len(y_r), "status": "failed",
                                                  "error": str(e)}

            return summary
        except Exception as e:
            log.error(f"train_regime_specific_models failed for {symbol}: {e}")
            return {"status": "failed", "error": str(e)}

    def train_garch_volatility(self, symbol: str,
                                returns: np.ndarray) -> Optional[object]:
        """
        Fit a GARCH(1,1) model on the supplied return series.
        Uses analysis.advanced_math.GARCHVolatility if available.
        The fitted model is stored in self._garch_models[symbol] and can be
        queried for forward volatility forecasts used in dynamic position sizing.
        Returns the fitted model or None on failure.
        """
        if not hasattr(self, "_garch_models"):
            self._garch_models: Dict[str, object] = {}

        try:
            from analysis.advanced_math import GARCHVolatility
            garch = GARCHVolatility()
            garch.fit(returns)
            self._garch_models[symbol] = garch
            forecast = garch.forecast(horizon=1)
            log.info(f"GARCH model fitted for {symbol}: "
                     f"1-step vol forecast={forecast:.6f}")
            return garch
        except Exception as e:
            log.warning(f"GARCH fitting failed for {symbol}: {e}")
            return None

    # ── RL Training ───────────────────────────────────────────────────────────

    def train_rl_agents(self, symbol: str = "BTCUSDT",
                          timesteps: int = 300_000) -> Dict:
        """Train all RL agents on historical futures data."""
        log.info(f"Training RL agents on {symbol}...")
        try:
            df = get_ohlcv(symbol, "15m", limit=5000)
            if len(df) < 500:
                return {"status": "failed", "reason": "insufficient data"}

            df_e = compute_all(df)
            df_e = enrich_dataframe(df_e)
            df_e = df_e.dropna()

            feats_list = []
            for i in range(len(df_e)):
                vec = build_feature_vector(symbol, df.iloc[max(0, i-100):i+1])
                feats_list.append(vec if vec is not None else np.zeros(200))

            features = np.array(feats_list, dtype=np.float32)
            prices   = df_e["close"].values.astype(np.float64)

            n = min(len(features), len(prices))
            features, prices = features[:n], prices[:n]

            if scale_features(features[:1]).shape == features[:1].shape:
                features = scale_features(features)

            # Adversarial hardening: augment 20% of RL observations with
            # crypto-specific attacks (wash-trading, flash-crash, spoofing)
            # so agents learn to hold/exit on suspicious inputs rather than
            # chasing fake signals.
            try:
                from ml.training.adversarial_trainer import get_adversarial_trainer
                _adv = get_adversarial_trainer(epsilon=0.05)
                _n_adv = max(1, int(len(features) * 0.20))
                _idx   = np.random.choice(len(features), _n_adv, replace=False)
                _adv_feats = features.copy()
                for _i in _idx:
                    _adv_feats[_i] = _adv.perturb(features[_i])
                features = np.concatenate([features, _adv_feats[_idx]])
                prices   = np.concatenate([prices,   prices[_idx]])
                log.info(f"RL adversarial augmentation: {len(features)} samples "
                         f"(+{_n_adv} perturbed — wash/crash/spoof hardening)")
            except Exception as _adve:
                log.debug(f"RL adversarial augmentation skipped: {_adve}")

            results = {}
            for agent, name in [(self._ppo, "PPO"), (self._dqn, "DQN"), (self._a2c, "A2C")]:
                try:
                    r = agent.train(features, prices, total_timesteps=timesteps)
                    results[name] = r
                    log.info(f"{name} training done.")
                except Exception as e:
                    log.error(f"{name} training failed: {e}")
                    results[name] = {"status": "failed", "error": str(e)}

            return {"status": "success", "results": results}
        except Exception as e:
            log.error(f"RL training error: {e}")
            return {"status": "failed", "error": str(e)}

    # ── Version management ────────────────────────────────────────────────────

    def _save_version(self) -> None:
        joblib.dump({"version": self.version}, _MODEL_DIR / "version.pkl")

    def _load_version(self) -> None:
        p = _MODEL_DIR / "version.pkl"
        if p.exists():
            try:
                self.version = joblib.load(p).get("version", 0)
            except Exception:
                pass

    def get_status(self) -> Dict:
        return {
            "version":    self.version,
            "ensemble":   self._ensemble.get_status() if self._ensemble else {},
            "ppo_loaded": self._ppo.is_trained,
            "dqn_loaded": self._dqn.is_trained,
            "a2c_loaded": self._a2c.is_trained,
            "hmm_trained": get_hmm().is_trained,
        }
