"""
Exit Prediction Models for crypto trading bot.

Two complementary approaches:
  1. LSTMExitPredictor  - BiLSTM with attention, predicts reversal/continuation
                          probability and optimal exit timing from trade state sequences.
  2. QuantileExitPredictor - GradientBoostingRegressor with quantile loss for
                             distributional forecasts of future returns (q10/q50/q90).
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path
from typing import Optional, Tuple, Dict, List
import joblib

from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler

from core.logger import get_logger

log = get_logger("exit_predictor")

_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------------------------------------------------------
# Feature constants
# ---------------------------------------------------------------------------

# Names of the 8 per-timestep features fed to the LSTM
LSTM_FEATURE_NAMES: List[str] = [
    "mfe_pct",        # max favorable excursion %
    "mae_pct",        # max adverse excursion %
    "price_velocity", # (close - close[t-5]) / close[t-5]
    "atr_ratio",      # ATR / price  (normalized volatility)
    "bars_held",      # bars since trade open
    "pnl_pct",        # current unrealized PnL %
    "volume_ratio",   # current vol / 20-bar avg vol
    "rsi_14",         # RSI normalised 0-1
]
LSTM_INPUT_SIZE: int = len(LSTM_FEATURE_NAMES)  # 8

# Names of the 12 flat features fed to the quantile forest
QRF_FEATURE_NAMES: List[str] = [
    "mfe_pct",
    "mae_pct",
    "pnl_pct",
    "bars_held",
    "atr_ratio",
    "volume_ratio",
    "rsi_14",
    "adx",
    "trend_direction",   # +1 / -1
    "sl_distance_pct",   # (price - sl) / price
    "tp_distance_pct",   # (tp - price) / price
    "mfe_progress",      # mfe_pct / expected_mfe
]
QRF_INPUT_SIZE: int = len(QRF_FEATURE_NAMES)  # 12


# ===========================================================================
# 1.  LSTM EXIT PREDICTOR
# ===========================================================================

class _AttentionLayer(nn.Module):
    """Additive attention over a sequence of LSTM outputs."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.attn = nn.Linear(hidden_size, 1)

    def forward(self, lstm_out: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # lstm_out: (B, T, H)
        scores = self.attn(lstm_out).squeeze(-1)          # (B, T)
        weights = torch.softmax(scores, dim=1)             # (B, T)
        context = (lstm_out * weights.unsqueeze(-1)).sum(dim=1)  # (B, H)
        return context, weights


class LSTMExitPredictor(nn.Module):
    """
    3-layer Bidirectional LSTM with additive attention.

    Input:  (batch, seq_len, 8)   — one row of LSTM_FEATURE_NAMES per timestep
    Output: dict with three prediction heads:
        reversal_prob      float in [0, 1]
        continuation_prob  float in [0, 1]
        optimal_exit_bars  float in [1, 20]  (rounded to int at inference)
    """

    def __init__(
        self,
        input_size: int = LSTM_INPUT_SIZE,
        hidden_size: int = 64,
        num_layers: int = 3,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.input_size  = input_size
        self.hidden_size = hidden_size
        self.num_layers  = num_layers

        self.bilstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=True,
        )
        bi_hidden = hidden_size * 2          # 128 after concatenating both directions
        self.layer_norm = nn.LayerNorm(bi_hidden)
        self.attention  = _AttentionLayer(bi_hidden)
        self.dropout    = nn.Dropout(dropout)

        # Shared trunk
        self.fc1 = nn.Linear(bi_hidden, 64)
        self.fc2 = nn.Linear(64, 32)
        self.act  = nn.GELU()

        # Three prediction heads
        self.head_reversal      = nn.Linear(32, 1)   # sigmoid → P(reversal)
        self.head_continuation  = nn.Linear(32, 1)   # sigmoid → P(continuation)
        self.head_exit_bars     = nn.Linear(32, 1)   # clamped to [1, 20]

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        x: (B, T, input_size)
        Returns dict of (B, 1) tensors.
        """
        lstm_out, _ = self.bilstm(x)           # (B, T, 2*H)
        lstm_out    = self.layer_norm(lstm_out)
        context, attn_weights = self.attention(lstm_out)  # (B, 2*H)
        context = self.dropout(context)

        h = self.act(self.fc1(context))
        h = self.dropout(h)
        h = self.act(self.fc2(h))

        reversal_prob     = torch.sigmoid(self.head_reversal(h))
        continuation_prob = torch.sigmoid(self.head_continuation(h))
        # Clamp to [1, 20] via scaled sigmoid
        exit_bars_raw = self.head_exit_bars(h)
        optimal_exit_bars = 1.0 + 19.0 * torch.sigmoid(exit_bars_raw)  # (1, 20]

        return {
            "reversal_prob":     reversal_prob,       # (B, 1)
            "continuation_prob": continuation_prob,   # (B, 1)
            "optimal_exit_bars": optimal_exit_bars,   # (B, 1)
            "attn_weights":      attn_weights,         # (B, T)
        }


class LSTMExitTrainer:
    """
    Training and inference wrapper for LSTMExitPredictor.

    Sequences shape : (N, seq_len, 8)
    labels_reversal : (N,)  binary  — 1 if price reverses in next 4 bars
    labels_exit_bars: (N,)  int     — bars until optimal exit (1-20)
    """

    _SAVE_DIR = Path("storage/models/exit_lstm")

    def __init__(
        self,
        hidden_size: int = 64,
        num_layers: int = 3,
        dropout: float = 0.2,
        lr: float = 1e-3,
        weight_decay: float = 1e-5,
    ) -> None:
        self.hidden_size  = hidden_size
        self.model = LSTMExitPredictor(
            input_size=LSTM_INPUT_SIZE,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
        ).to(_DEVICE)

        self.optimizer = optim.AdamW(
            self.model.parameters(), lr=lr, weight_decay=weight_decay
        )
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=50, eta_min=1e-6
        )
        self.bce_loss  = nn.BCELoss()
        self.mse_loss  = nn.MSELoss()
        self.best_val_loss: float = float("inf")
        self.is_trained: bool = False
        self._SAVE_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    def train(
        self,
        sequences: np.ndarray,
        labels_reversal: np.ndarray,
        labels_exit_bars: np.ndarray,
        epochs: int = 50,
        batch_size: int = 64,
        val_split: float = 0.15,
        patience: int = 10,
    ) -> Dict:
        """
        Parameters
        ----------
        sequences        : (N, seq_len, 8)  float32
        labels_reversal  : (N,)  binary 0/1
        labels_exit_bars : (N,)  int 1-20
        epochs           : training epochs
        Returns          : history dict
        """
        n     = len(sequences)
        n_val = max(1, int(n * val_split))
        idx   = np.random.permutation(n)
        tr_idx, va_idx = idx[n_val:], idx[:n_val]

        # Normalise exit_bars to [0, 1] for stable training, then recover
        eb_norm = (labels_exit_bars.astype(np.float32) - 1.0) / 19.0  # [0,1]

        def _to_tensor(arr, dtype=torch.float32):
            return torch.tensor(arr, dtype=dtype)

        X_tr  = _to_tensor(sequences[tr_idx])
        yr_tr = _to_tensor(labels_reversal[tr_idx]).unsqueeze(1)
        ye_tr = _to_tensor(eb_norm[tr_idx]).unsqueeze(1)

        X_va  = _to_tensor(sequences[va_idx]).to(_DEVICE)
        yr_va = _to_tensor(labels_reversal[va_idx]).unsqueeze(1).to(_DEVICE)
        ye_va = _to_tensor(eb_norm[va_idx]).unsqueeze(1).to(_DEVICE)

        loader = DataLoader(
            TensorDataset(X_tr, yr_tr, ye_tr),
            batch_size=batch_size, shuffle=True, num_workers=2,
        )

        history: Dict[str, List[float]] = {
            "train_loss": [], "val_loss": [], "val_rev_acc": []
        }
        patience_ctr = 0

        for epoch in range(epochs):
            self.model.train()
            epoch_loss = 0.0
            for xb, yr_b, ye_b in loader:
                xb   = xb.to(_DEVICE)
                yr_b = yr_b.to(_DEVICE)
                ye_b = ye_b.to(_DEVICE)

                self.optimizer.zero_grad()
                out = self.model(xb)

                # Reversal + continuation are complementary (sum close to 1)
                loss_rev  = self.bce_loss(out["reversal_prob"], yr_b)
                loss_cont = self.bce_loss(out["continuation_prob"], 1.0 - yr_b)
                # Normalised exit_bars target already in [0,1]; model outputs [1,20]
                # so map back: (out - 1) / 19
                eb_pred_norm = (out["optimal_exit_bars"] - 1.0) / 19.0
                loss_bars = self.mse_loss(eb_pred_norm, ye_b)

                loss = 0.4 * loss_rev + 0.4 * loss_cont + 0.2 * loss_bars
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()
                epoch_loss += loss.item()

            # Validation
            self.model.eval()
            with torch.no_grad():
                out_v      = self.model(X_va)
                loss_rev_v = self.bce_loss(out_v["reversal_prob"], yr_va)
                loss_cont_v = self.bce_loss(out_v["continuation_prob"], 1.0 - yr_va)
                eb_pred_v  = (out_v["optimal_exit_bars"] - 1.0) / 19.0
                loss_bars_v = self.mse_loss(eb_pred_v, ye_va)
                val_loss   = (0.4 * loss_rev_v + 0.4 * loss_cont_v +
                              0.2 * loss_bars_v).item()

                pred_rev = (out_v["reversal_prob"].cpu().numpy() > 0.5).astype(int).flatten()
                val_acc  = float(np.mean(pred_rev == labels_reversal[va_idx]))

            self.scheduler.step()
            avg_tr = epoch_loss / max(len(loader), 1)
            history["train_loss"].append(avg_tr)
            history["val_loss"].append(val_loss)
            history["val_rev_acc"].append(val_acc)

            if epoch % 10 == 0:
                log.info(
                    f"[LSTMExit] Epoch {epoch}/{epochs}  "
                    f"train={avg_tr:.4f}  val={val_loss:.4f}  rev_acc={val_acc:.3f}"
                )

            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.save()
                patience_ctr = 0
            else:
                patience_ctr += 1
                if patience_ctr >= patience:
                    log.info(f"[LSTMExit] Early stop at epoch {epoch}")
                    break

        self.is_trained = True
        self.load()          # restore best checkpoint
        return history

    # ------------------------------------------------------------------
    def predict_single(self, sequence: np.ndarray) -> Dict:
        """
        Parameters
        ----------
        sequence : (seq_len, 8) numpy array of trade-state features

        Returns
        -------
        dict with keys:
            reversal_prob      float [0, 1]
            continuation_prob  float [0, 1]
            optimal_exit_bars  int   [1, 20]
            tighten_signal     bool  — True when reversal_prob > 0.55
        """
        self.model.eval()
        with torch.no_grad():
            x = torch.tensor(sequence[np.newaxis, ...], dtype=torch.float32).to(_DEVICE)
            out = self.model(x)
        rev_p  = float(out["reversal_prob"].cpu().item())
        cont_p = float(out["continuation_prob"].cpu().item())
        bars   = int(round(float(out["optimal_exit_bars"].cpu().item())))
        bars   = max(1, min(20, bars))

        return {
            "reversal_prob":     rev_p,
            "continuation_prob": cont_p,
            "optimal_exit_bars": bars,
            "tighten_signal":    rev_p > 0.55,
        }

    # ------------------------------------------------------------------
    def predict_batch(self, sequences: np.ndarray) -> Dict[str, np.ndarray]:
        """
        sequences: (N, seq_len, 8)
        Returns arrays of shape (N,) for each output key.
        """
        self.model.eval()
        with torch.no_grad():
            x   = torch.tensor(sequences, dtype=torch.float32).to(_DEVICE)
            out = self.model(x)
        rev_p  = out["reversal_prob"].cpu().numpy().flatten()
        cont_p = out["continuation_prob"].cpu().numpy().flatten()
        bars   = np.clip(
            np.round(out["optimal_exit_bars"].cpu().numpy().flatten()).astype(int),
            1, 20
        )
        return {
            "reversal_prob":     rev_p,
            "continuation_prob": cont_p,
            "optimal_exit_bars": bars,
            "tighten_signal":    rev_p > 0.55,
        }

    # ------------------------------------------------------------------
    def save(self, path: Optional[Path] = None) -> None:
        save_path = Path(path) if path else self._SAVE_DIR / "exit_lstm.pt"
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state":    self.model.state_dict(),
                "optimizer_state": self.optimizer.state_dict(),
                "best_val_loss":  self.best_val_loss,
                "hidden_size":    self.hidden_size,
                "input_size":     LSTM_INPUT_SIZE,
            },
            save_path,
        )
        log.info(f"[LSTMExit] Saved to {save_path}")

    def load(self, path: Optional[Path] = None) -> bool:
        load_path = Path(path) if path else self._SAVE_DIR / "exit_lstm.pt"
        if not load_path.exists():
            log.warning(f"[LSTMExit] Checkpoint not found at {load_path}")
            return False
        try:
            ckpt = torch.load(load_path, map_location=_DEVICE)
            self.model.load_state_dict(ckpt["model_state"])
            self.best_val_loss = ckpt.get("best_val_loss", float("inf"))
            self.is_trained    = True
            log.info(f"[LSTMExit] Loaded from {load_path}")
            return True
        except Exception as exc:
            log.error(f"[LSTMExit] Load failed: {exc}")
            return False


# ===========================================================================
# 2.  QUANTILE REGRESSION FOREST FOR EXIT
# ===========================================================================

class QuantileExitPredictor:
    """
    Distributional exit predictor using sklearn GradientBoostingRegressor with
    quantile loss for three quantile levels: 10th, 50th, 90th percentile.

    Input  : flat state vector of shape (12,)  — see QRF_FEATURE_NAMES
    Output : q10 / q50 / q90 future return forecasts + recommended_action
    """

    # GradientBoostingRegressor hyper-parameters
    _GB_PARAMS = dict(
        n_estimators   = 300,
        max_depth      = 5,
        learning_rate  = 0.05,
        subsample      = 0.8,
        min_samples_leaf = 10,
        max_features   = "sqrt",
        random_state   = 42,
    )
    _SAVE_DIR = Path("storage/models/exit_quantile")
    _QUANTILES = (0.10, 0.50, 0.90)

    def __init__(self) -> None:
        self._models: Dict[str, GradientBoostingRegressor] = {}
        self._scaler = StandardScaler()
        self.is_trained: bool = False
        self._SAVE_DIR.mkdir(parents=True, exist_ok=True)

        # Build one regressor per quantile
        for q in self._QUANTILES:
            key = self._q_key(q)
            self._models[key] = GradientBoostingRegressor(
                loss="quantile",
                alpha=q,
                **self._GB_PARAMS,
            )

    # ------------------------------------------------------------------
    @staticmethod
    def _q_key(q: float) -> str:
        return f"q{int(round(q * 100)):02d}"   # 0.10 → "q10"

    # ------------------------------------------------------------------
    def train(
        self,
        X_states: np.ndarray,
        y_future_returns: np.ndarray,
    ) -> None:
        """
        Parameters
        ----------
        X_states        : (N, 12)  trade-state feature matrix
        y_future_returns: (N,)     realised future return over next 12 bars
        """
        if X_states.shape[1] != QRF_INPUT_SIZE:
            raise ValueError(
                f"Expected {QRF_INPUT_SIZE} features, got {X_states.shape[1]}"
            )

        X_scaled = self._scaler.fit_transform(X_states.astype(np.float64))

        for q in self._QUANTILES:
            key = self._q_key(q)
            log.info(f"[QuantileExit] Training {key} regressor on {len(X_states)} samples …")
            self._models[key].fit(X_scaled, y_future_returns.astype(np.float64))
            log.info(f"[QuantileExit] {key} done")

        self.is_trained = True

    # ------------------------------------------------------------------
    def predict(self, state_vec: np.ndarray) -> Dict:
        """
        Parameters
        ----------
        state_vec : (12,) or (1, 12) trade-state feature vector

        Returns
        -------
        dict with keys:
            q10                float  10th-pct return over next 12 bars  (downside risk)
            q50                float  median expected return
            q90                float  90th-pct return                    (upside potential)
            risk_reward_ratio  float  q90 / abs(q10) — higher is better
            recommended_action str   'hold' | 'tighten' | 'exit'
        """
        if not self.is_trained:
            raise RuntimeError("QuantileExitPredictor has not been trained yet.")

        vec = np.asarray(state_vec, dtype=np.float64).reshape(1, -1)
        if vec.shape[1] != QRF_INPUT_SIZE:
            raise ValueError(
                f"Expected {QRF_INPUT_SIZE} features, got {vec.shape[1]}"
            )
        vec_scaled = self._scaler.transform(vec)

        preds = {
            self._q_key(q): float(self._models[self._q_key(q)].predict(vec_scaled)[0])
            for q in self._QUANTILES
        }
        q10, q50, q90 = preds["q10"], preds["q50"], preds["q90"]

        # Risk/reward ratio
        denom = abs(q10) if abs(q10) > 1e-9 else 1e-9
        rr_ratio = q90 / denom

        # Extract pnl_pct from state vector for action logic
        pnl_idx = QRF_FEATURE_NAMES.index("pnl_pct")
        current_pnl = float(vec[0, pnl_idx])

        action = self._recommend_action(q10, q90, current_pnl)

        return {
            "q10":               q10,
            "q50":               q50,
            "q90":               q90,
            "risk_reward_ratio": rr_ratio,
            "recommended_action": action,
        }

    # ------------------------------------------------------------------
    @staticmethod
    def _recommend_action(q10: float, q90: float, current_pnl: float) -> str:
        """
        Decision logic:
          - if q10 < -current_pnl * 0.5  → 'tighten' (downside threatens half of gains)
          - elif q90 < current_pnl * 0.8 → 'exit'    (upside below 80 % of current gain)
          - else                          → 'hold'
        """
        if q10 < -current_pnl * 0.5:
            return "tighten"
        if q90 < current_pnl * 0.8:
            return "exit"
        return "hold"

    # ------------------------------------------------------------------
    def predict_batch(self, X_states: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Batch prediction for (N, 12) state matrix.
        Returns dict of arrays length N.
        """
        if not self.is_trained:
            raise RuntimeError("QuantileExitPredictor has not been trained yet.")

        X_scaled = self._scaler.transform(X_states.astype(np.float64))
        q10_arr  = self._models["q10"].predict(X_scaled)
        q50_arr  = self._models["q50"].predict(X_scaled)
        q90_arr  = self._models["q90"].predict(X_scaled)

        denom    = np.where(np.abs(q10_arr) > 1e-9, np.abs(q10_arr), 1e-9)
        rr_ratio = q90_arr / denom

        pnl_idx = QRF_FEATURE_NAMES.index("pnl_pct")
        current_pnl = X_states[:, pnl_idx]

        actions = np.array(
            [self._recommend_action(q10_arr[i], q90_arr[i], current_pnl[i])
             for i in range(len(X_states))]
        )

        return {
            "q10":                q10_arr,
            "q50":                q50_arr,
            "q90":                q90_arr,
            "risk_reward_ratio":  rr_ratio,
            "recommended_action": actions,
        }

    # ------------------------------------------------------------------
    def save(self, path: Optional[Path] = None) -> None:
        save_dir = Path(path) if path else self._SAVE_DIR
        save_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "models":     self._models,
            "scaler":     self._scaler,
            "is_trained": self.is_trained,
            "quantiles":  self._QUANTILES,
        }
        out_path = save_dir / "exit_quantile.pkl"
        joblib.dump(payload, out_path)
        log.info(f"[QuantileExit] Saved to {out_path}")

    def load(self, path: Optional[Path] = None) -> bool:
        load_dir  = Path(path) if path else self._SAVE_DIR
        load_path = load_dir / "exit_quantile.pkl"
        if not load_path.exists():
            log.warning(f"[QuantileExit] Checkpoint not found at {load_path}")
            return False
        try:
            payload = joblib.load(load_path)
            self._models     = payload["models"]
            self._scaler     = payload["scaler"]
            self.is_trained  = payload.get("is_trained", True)
            log.info(f"[QuantileExit] Loaded from {load_path}")
            return True
        except Exception as exc:
            log.error(f"[QuantileExit] Load failed: {exc}")
            return False
