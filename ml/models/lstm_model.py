"""
LSTM / GRU / Bidirectional LSTM models for price direction + magnitude prediction.
Supports:
  - Standard LSTM
  - Bidirectional LSTM
  - GRU
  - Stacked LSTM with dropout and batch norm
  - Attention-augmented LSTM
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path
from typing import Optional, Tuple, Dict
import joblib

from core.logger import get_logger

log = get_logger("lstm_model")

_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class AttentionLayer(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.attn = nn.Linear(hidden_size, 1)

    def forward(self, lstm_out: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        scores = self.attn(lstm_out).squeeze(-1)
        weights = torch.softmax(scores, dim=1)
        context = (lstm_out * weights.unsqueeze(-1)).sum(dim=1)
        return context, weights


class LSTMModel(nn.Module):
    """
    Full LSTM architecture with:
      - Stacked LSTM layers (configurable depth)
      - Bidirectional option
      - Self-attention layer
      - Residual connections
      - Layer normalization
      - Multi-task head: direction (binary) + magnitude (regression) + volatility
    """

    def __init__(self, input_size: int, hidden_size: int = 256, num_layers: int = 3,
                 dropout: float = 0.3, bidirectional: bool = True,
                 use_attention: bool = True, use_gru: bool = False):
        super().__init__()
        self.use_attention  = use_attention
        self.bidirectional  = bidirectional
        self.hidden_size    = hidden_size
        self.num_layers     = num_layers
        self.num_directions = 2 if bidirectional else 1

        RNN = nn.GRU if use_gru else nn.LSTM
        self.rnn = RNN(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )

        rnn_out_size = hidden_size * self.num_directions

        if use_attention:
            self.attention = AttentionLayer(rnn_out_size)

        self.layer_norm = nn.LayerNorm(rnn_out_size)
        self.dropout    = nn.Dropout(dropout)

        # Projection for residual connection
        self.residual_proj = nn.Linear(input_size, rnn_out_size)

        # Shared trunk
        self.fc1 = nn.Linear(rnn_out_size, 128)
        self.fc2 = nn.Linear(128, 64)
        self.act  = nn.GELU()

        # Task-specific heads
        self.head_direction  = nn.Linear(64, 1)   # sigmoid → P(long)
        self.head_magnitude  = nn.Linear(64, 1)   # raw → expected return %
        self.head_volatility = nn.Linear(64, 1)   # raw → expected volatility

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        rnn_out, _ = self.rnn(x)  # (B, T, H*D)
        rnn_out = self.layer_norm(rnn_out)

        # Residual: project input last timestep
        res = self.residual_proj(x[:, -1, :])

        if self.use_attention:
            context, attn_weights = self.attention(rnn_out)
        else:
            context = rnn_out[:, -1, :]
            attn_weights = None

        context = context + res
        context = self.dropout(context)

        h = self.act(self.fc1(context))
        h = self.dropout(h)
        h = self.act(self.fc2(h))

        return {
            "direction":  torch.sigmoid(self.head_direction(h)),
            "magnitude":  self.head_magnitude(h),
            "volatility": torch.relu(self.head_volatility(h)),
            "attn":       attn_weights,
        }


class LSTMTrainer:
    """Complete training / inference wrapper for LSTMModel."""

    def __init__(self, input_size: int, model_name: str = "lstm",
                 hidden_size: int = 256, num_layers: int = 3,
                 dropout: float = 0.3, bidirectional: bool = True,
                 use_gru: bool = False, use_attention: bool = True,
                 lr: float = 1e-3, weight_decay: float = 1e-5):
        self.model_name  = model_name
        self.input_size  = input_size
        self.save_path   = Path(f"storage/models/{model_name}.pt")
        self.save_path.parent.mkdir(parents=True, exist_ok=True)

        self.model = LSTMModel(
            input_size=input_size, hidden_size=hidden_size,
            num_layers=num_layers, dropout=dropout,
            bidirectional=bidirectional, use_gru=use_gru,
            use_attention=use_attention,
        ).to(_DEVICE)

        self.optimizer = optim.AdamW(self.model.parameters(), lr=lr,
                                      weight_decay=weight_decay)
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=50, eta_min=1e-6
        )
        self.dir_loss_fn = nn.BCELoss()
        self.reg_loss_fn = nn.HuberLoss(delta=0.01)
        self.best_val_loss = float("inf")
        self.is_trained = False

        # EWC regulariser — prevents forgetting past market regimes on incremental retrain
        try:
            from ml.ewc import EWCRegularizer
            self._ewc = EWCRegularizer(lambda_=400.0)
            _ewc_path = str(self.save_path).replace(".pt", "_ewc.pkl")
            self._ewc.load(_ewc_path)  # restore previous task Fisher if it exists
        except Exception:
            self._ewc = None

    def fit(self, X: np.ndarray, y_dir: np.ndarray, y_mag: np.ndarray,
            epochs: int = 100, batch_size: int = 64,
            val_split: float = 0.15, patience: int = 15) -> Dict:
        """
        X: (N, seq_len, features), y_dir: (N,) binary, y_mag: (N,) float returns
        """
        n = len(X)
        n_val = max(1, int(n * val_split))
        idx = np.random.permutation(n)
        train_idx, val_idx = idx[n_val:], idx[:n_val]

        X_t  = torch.tensor(X[train_idx], dtype=torch.float32)
        yd_t = torch.tensor(y_dir[train_idx], dtype=torch.float32).unsqueeze(1)
        ym_t = torch.tensor(y_mag[train_idx], dtype=torch.float32).unsqueeze(1)
        X_v  = torch.tensor(X[val_idx], dtype=torch.float32)
        yd_v = torch.tensor(y_dir[val_idx], dtype=torch.float32).unsqueeze(1)
        ym_v = torch.tensor(y_mag[val_idx], dtype=torch.float32).unsqueeze(1)

        train_loader = DataLoader(TensorDataset(X_t, yd_t, ym_t),
                                   batch_size=batch_size, shuffle=True,
                                   num_workers=2, pin_memory=False)

        history = {"train_loss": [], "val_loss": [], "val_acc": []}
        patience_counter = 0

        for epoch in range(epochs):
            self.model.train()
            train_loss = 0.0
            for xb, ydb, ymb in train_loader:
                xb, ydb, ymb = xb.to(_DEVICE), ydb.to(_DEVICE), ymb.to(_DEVICE)
                self.optimizer.zero_grad()
                out = self.model(xb)
                loss = (self.dir_loss_fn(out["direction"], ydb) * 0.6 +
                        self.reg_loss_fn(out["magnitude"], ymb) * 0.4)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()
                train_loss += loss.item()

            self.model.eval()
            with torch.no_grad():
                xv = X_v.to(_DEVICE)
                out_v = self.model(xv)
                val_loss = (self.dir_loss_fn(out_v["direction"], yd_v.to(_DEVICE)) * 0.6 +
                            self.reg_loss_fn(out_v["magnitude"], ym_v.to(_DEVICE)) * 0.4).item()
                pred_dir = (out_v["direction"].cpu().numpy() > 0.5).astype(int).flatten()
                val_acc = float(np.mean(pred_dir == y_dir[val_idx]))

            self.scheduler.step()
            avg_train = train_loss / max(len(train_loader), 1)
            history["train_loss"].append(avg_train)
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)

            if epoch % 10 == 0:
                log.info(f"[{self.model_name}] Epoch {epoch}/{epochs} "
                         f"train={avg_train:.4f} val={val_loss:.4f} acc={val_acc:.3f}")

            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.save()
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    log.info(f"[{self.model_name}] Early stop at epoch {epoch}")
                    break

        self.is_trained = True
        self.load()  # restore best weights
        return history

    def predict(self, X: np.ndarray) -> Dict[str, np.ndarray]:
        """Returns direction probability, magnitude, volatility for each sample."""
        self.model.eval()
        with torch.no_grad():
            xt = torch.tensor(X, dtype=torch.float32).to(_DEVICE)
            if xt.dim() == 2:
                xt = xt.unsqueeze(0)
            out = self.model(xt)
        return {
            "direction":  out["direction"].cpu().numpy().flatten(),
            "magnitude":  out["magnitude"].cpu().numpy().flatten(),
            "volatility": out["volatility"].cpu().numpy().flatten(),
        }

    def predict_single(self, x: np.ndarray) -> Dict:
        """Predict for a single sample. x shape: (seq_len, features)."""
        result = self.predict(x[np.newaxis, ...])
        return {
            "direction":  float(result["direction"][0]),
            "magnitude":  float(result["magnitude"][0]),
            "volatility": float(result["volatility"][0]),
        }

    def partial_fit(self, X: np.ndarray, y_dir: np.ndarray) -> float:
        """
        Single online gradient step on one mini-batch, with EWC regularisation.

        Called by trainer.py incremental_update() after each closed trade batch.
        EWC penalty resists changing weights that were important for past regimes,
        preventing catastrophic forgetting when market conditions change.

        Args:
            X     : (batch, seq_len, features) or (batch, features) — auto-reshaped
            y_dir : (batch,) binary direction labels

        Returns: total loss value (float)
        """
        if not self.is_trained:
            raise NotImplementedError("Model not trained yet — call fit() first")

        self.model.train()
        xt  = torch.tensor(X, dtype=torch.float32)
        if xt.dim() == 2:
            xt = xt.unsqueeze(1)   # add time dim: (batch, 1, features)
        xt  = xt.to(_DEVICE)
        ydt = torch.tensor(y_dir, dtype=torch.float32).view(-1, 1).to(_DEVICE)

        self.optimizer.zero_grad()
        out  = self.model(xt)
        loss = self.dir_loss_fn(out["direction"], ydt)

        # Add EWC penalty if at least one past task is registered
        if self._ewc is not None and self._ewc.is_registered:
            ewc_pen = self._ewc.penalty(self.model)
            loss    = loss + ewc_pen

        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        return float(loss.item())

    def compute_fisher(self, X: np.ndarray, y_dir: np.ndarray,
                        n_samples: int = 200) -> None:
        """
        Compute the diagonal Fisher Information Matrix and store optimal weights.

        Call this AFTER a full incremental training round finishes to register
        the current task with EWC. Next call to partial_fit() will then protect
        these weights against forgetting.

        Args:
            X       : (N, seq_len, features) training data
            y_dir   : (N,) direction labels
            n_samples: how many samples to use (default 200)
        """
        if self._ewc is None or not self.is_trained:
            return

        xt  = torch.tensor(X, dtype=torch.float32)
        if xt.dim() == 2:
            xt = xt.unsqueeze(1)

        def _loss_fn(out):
            # Use direction head for Fisher; need matching y
            # We pass a 0.5 neutral label so gradient reflects uncertainty
            y_dummy = torch.full((out["direction"].shape[0], 1), 0.5,
                                  dtype=torch.float32, device=_DEVICE)
            return self.dir_loss_fn(out["direction"], y_dummy)

        self._ewc.register_task(self.model, xt, _loss_fn, n_samples=n_samples)

        # Persist to disk so EWC survives restarts
        try:
            _ewc_path = str(self.save_path).replace(".pt", "_ewc.pkl")
            self._ewc.save(_ewc_path)
        except Exception as _e:
            log.debug(f"EWC persist error [{self.model_name}]: {_e}")

    def save(self) -> None:
        torch.save({
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "best_val_loss": self.best_val_loss,
            "input_size": self.input_size,
        }, self.save_path)

    def load(self) -> bool:
        if not self.save_path.exists():
            return False
        try:
            ckpt = torch.load(self.save_path, map_location=_DEVICE)
            # Dim-mismatch guard: saved input_size must equal current input_size.
            # When feature engineering grows (e.g. 229 → 258), old checkpoints
            # would silently size_mismatch and leave is_trained=False; here we
            # detect that, delete the stale .pt, and force a fresh training
            # cycle on the next incremental update instead of carrying a
            # half-loaded model that breaks downstream.
            saved_in = ckpt.get("input_size")
            if saved_in is not None and saved_in != self.input_size:
                log.warning(
                    f"[{self.model_name}] dim mismatch "
                    f"(saved={saved_in}, current={self.input_size}) — "
                    f"discarding stale checkpoint, will retrain"
                )
                try:
                    self.save_path.unlink()
                except Exception:
                    pass
                return False
            self.model.load_state_dict(ckpt["model_state"])
            self.best_val_loss = ckpt.get("best_val_loss", float("inf"))
            self.is_trained = True
            log.info(f"[{self.model_name}] Model loaded from {self.save_path}")
            return True
        except Exception as e:
            log.error(f"[{self.model_name}] Load failed: {e}")
            # Stale incompatible checkpoint — remove so next cycle retrains
            try:
                self.save_path.unlink()
            except Exception:
                pass
            return False
