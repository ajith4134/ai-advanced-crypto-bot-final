"""
CNN-BiLSTM-Attention model.
Proven top performer in 2025 benchmarks for crypto price prediction:
  1. 1D-CNN layers extract local spatial features (short-term patterns)
  2. Bidirectional LSTM captures temporal dependencies in both directions
  3. Multi-head self-attention weights the most relevant time steps
  4. Multi-task heads: direction, magnitude, optimal exit timing
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path
from typing import Dict, Optional, Tuple

from core.logger import get_logger

log = get_logger("cnn_bilstm")

_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_k    = d_model // n_heads
        self.n_heads = n_heads
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(0.1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, D = x.shape
        Q = self.W_q(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_k(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_v(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.d_k ** 0.5)
        weights = torch.softmax(scores, dim=-1)
        weights = self.drop(weights)

        context = torch.matmul(weights, V)
        context = context.transpose(1, 2).contiguous().view(B, T, D)
        out = self.W_o(context)
        return self.norm(out + x), weights.mean(dim=1)


class CNNBiLSTMAttention(nn.Module):
    """
    Architecture:
      Input (B, T, F)
      → CNN block: extract local feature patterns across time
      → BiLSTM block: bidirectional sequence modeling
      → Multi-head attention: temporal weighting
      → Global pooling + last hidden
      → FC trunk
      → Multi-task output heads
    """

    def __init__(self, input_size: int, cnn_channels: int = 128,
                 cnn_kernel: int = 3, lstm_hidden: int = 256,
                 lstm_layers: int = 2, n_attn_heads: int = 4,
                 dropout: float = 0.3):
        super().__init__()
        self.input_size = input_size

        # CNN block — extracts local temporal patterns
        self.cnn = nn.Sequential(
            nn.Conv1d(input_size, cnn_channels, kernel_size=cnn_kernel, padding=cnn_kernel // 2),
            nn.BatchNorm1d(cnn_channels),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Conv1d(cnn_channels, cnn_channels, kernel_size=cnn_kernel, padding=cnn_kernel // 2),
            nn.BatchNorm1d(cnn_channels),
            nn.GELU(),
            nn.Conv1d(cnn_channels, cnn_channels * 2, kernel_size=1),  # expand channels
            nn.BatchNorm1d(cnn_channels * 2),
            nn.GELU(),
        )
        cnn_out = cnn_channels * 2

        # BiLSTM block
        self.bilstm = nn.LSTM(
            input_size=cnn_out,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )
        lstm_out = lstm_hidden * 2

        # Multi-head attention
        self.attention = MultiHeadSelfAttention(lstm_out, n_heads=n_attn_heads)
        self.attn_norm = nn.LayerNorm(lstm_out)

        # Aggregation
        self.global_avg_pool = lambda x: x.mean(dim=1)
        self.global_max_pool = lambda x: x.max(dim=1).values

        fc_in = lstm_out * 2  # avg + max pooled

        # FC trunk
        self.fc = nn.Sequential(
            nn.Linear(fc_in, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout * 0.7),
        )

        # Output heads
        self.head_direction  = nn.Linear(128, 1)   # P(long)
        self.head_magnitude  = nn.Linear(128, 1)   # expected return
        self.head_volatility = nn.Linear(128, 1)   # expected volatility
        self.head_mfe_ratio  = nn.Linear(128, 1)   # predicted MFE as fraction of ATR
        self.head_confidence = nn.Linear(128, 1)   # model self-confidence

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        # CNN: (B, T, F) → (B, F, T) → CNN → (B, C, T) → (B, T, C)
        x_cnn = self.cnn(x.transpose(1, 2)).transpose(1, 2)

        # BiLSTM: (B, T, C) → (B, T, 2H)
        lstm_out, _ = self.bilstm(x_cnn)

        # Attention: (B, T, 2H) → (B, T, 2H)
        attn_out, attn_weights = self.attention(lstm_out)

        # Pooling
        avg = self.global_avg_pool(attn_out)
        mx  = self.global_max_pool(attn_out)
        pooled = torch.cat([avg, mx], dim=1)

        h = self.fc(pooled)

        return {
            "direction":  torch.sigmoid(self.head_direction(h)),
            "magnitude":  self.head_magnitude(h),
            "volatility": torch.relu(self.head_volatility(h)),
            "mfe_ratio":  torch.relu(self.head_mfe_ratio(h)),
            "confidence": torch.sigmoid(self.head_confidence(h)),
            "attn":       attn_weights,
        }


class CNNBiLSTMTrainer:
    """Full train/eval/save wrapper for CNNBiLSTMAttention."""

    def __init__(self, input_size: int, model_name: str = "cnn_bilstm",
                 lr: float = 5e-4, weight_decay: float = 1e-5):
        self.model_name = model_name
        self.save_path  = Path(f"storage/models/{model_name}.pt")
        self.save_path.parent.mkdir(parents=True, exist_ok=True)
        self.input_size = input_size

        self.model = CNNBiLSTMAttention(input_size=input_size).to(_DEVICE)

        self.optimizer = optim.AdamW(self.model.parameters(), lr=lr,
                                      weight_decay=weight_decay)
        self.scheduler = optim.lr_scheduler.OneCycleLR(
            self.optimizer, max_lr=lr * 5,
            total_steps=1000, pct_start=0.3,
            anneal_strategy="cos",
        )
        self.dir_loss_fn = nn.BCELoss()
        self.mag_loss_fn = nn.HuberLoss(delta=0.005)
        self.mfe_loss_fn = nn.HuberLoss(delta=0.1)
        self.best_val_loss = float("inf")
        self.is_trained = False

        # EWC regulariser — prevents catastrophic forgetting on incremental retrain
        try:
            from ml.ewc import EWCRegularizer
            self._ewc = EWCRegularizer(lambda_=400.0)
            _ewc_path = str(self.save_path).replace(".pt", "_ewc.pkl")
            self._ewc.load(_ewc_path)
        except Exception:
            self._ewc = None

    def fit(self, X: np.ndarray, y_dir: np.ndarray, y_mag: np.ndarray,
            y_mfe: Optional[np.ndarray] = None,
            epochs: int = 120, batch_size: int = 64,
            val_split: float = 0.15, patience: int = 20) -> Dict:
        n = len(X)
        n_val = max(1, int(n * val_split))
        idx = np.random.permutation(n)
        tr, vl = idx[n_val:], idx[:n_val]

        if y_mfe is None:
            y_mfe = np.abs(y_mag)

        def to_t(arr, dtype=torch.float32):
            return torch.tensor(arr, dtype=dtype)

        Xt = to_t(X[tr]); Xv = to_t(X[vl])
        ydt = to_t(y_dir[tr]).unsqueeze(1); ydv = to_t(y_dir[vl]).unsqueeze(1)
        ymt = to_t(y_mag[tr]).unsqueeze(1); ymv = to_t(y_mag[vl]).unsqueeze(1)
        mft = to_t(y_mfe[tr]).unsqueeze(1); mfv = to_t(y_mfe[vl]).unsqueeze(1)

        loader = DataLoader(TensorDataset(Xt, ydt, ymt, mft),
                             batch_size=batch_size, shuffle=True, num_workers=2)

        history = {"train_loss": [], "val_loss": [], "val_acc": []}
        no_improve = 0

        for epoch in range(epochs):
            self.model.train()
            ep_loss = 0.0
            for xb, ydb, ymb, mfb in loader:
                xb, ydb, ymb, mfb = (t.to(_DEVICE) for t in (xb, ydb, ymb, mfb))
                self.optimizer.zero_grad()
                out = self.model(xb)
                loss = (self.dir_loss_fn(out["direction"], ydb) * 0.5 +
                        self.mag_loss_fn(out["magnitude"], ymb) * 0.3 +
                        self.mfe_loss_fn(out["mfe_ratio"], mfb) * 0.2)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()
                try:
                    self.scheduler.step()
                except Exception:
                    pass
                ep_loss += loss.item()

            self.model.eval()
            with torch.no_grad():
                out_v = self.model(Xv.to(_DEVICE))
                val_loss = (self.dir_loss_fn(out_v["direction"], ydv.to(_DEVICE)) * 0.5 +
                            self.mag_loss_fn(out_v["magnitude"], ymv.to(_DEVICE)) * 0.3 +
                            self.mfe_loss_fn(out_v["mfe_ratio"], mfv.to(_DEVICE)) * 0.2).item()
                pred_dir = (out_v["direction"].cpu().numpy() > 0.5).astype(int).flatten()
                val_acc = float(np.mean(pred_dir == y_dir[vl]))

            avg_loss = ep_loss / max(len(loader), 1)
            history["train_loss"].append(avg_loss)
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)

            if epoch % 10 == 0:
                log.info(f"[{self.model_name}] Ep{epoch} train={avg_loss:.4f} "
                         f"val={val_loss:.4f} acc={val_acc:.3f}")

            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.save()
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    log.info(f"[{self.model_name}] Early stop at epoch {epoch}")
                    break

        self.is_trained = True
        self.load()
        return history

    def predict_single(self, x: np.ndarray) -> Dict:
        self.model.eval()
        with torch.no_grad():
            xt = torch.tensor(x[np.newaxis], dtype=torch.float32).to(_DEVICE)
            out = self.model(xt)
        return {
            "direction":  float(out["direction"].cpu().item()),
            "magnitude":  float(out["magnitude"].cpu().item()),
            "volatility": float(out["volatility"].cpu().item()),
            "mfe_ratio":  float(out["mfe_ratio"].cpu().item()),
            "confidence": float(out["confidence"].cpu().item()),
        }

    def partial_fit(self, X: np.ndarray, y_dir: np.ndarray) -> float:
        """
        Single online gradient step with EWC regularisation.
        Prevents catastrophic forgetting when retraining on new regime data.
        """
        if not self.is_trained:
            raise NotImplementedError("Model not trained yet")

        self.model.train()
        xt  = torch.tensor(X, dtype=torch.float32)
        if xt.dim() == 2:
            xt = xt.unsqueeze(1)
        xt  = xt.to(_DEVICE)
        ydt = torch.tensor(y_dir, dtype=torch.float32).view(-1, 1).to(_DEVICE)

        if not hasattr(self, "optimizer"):
            import torch.optim as _optim
            self.optimizer = _optim.AdamW(self.model.parameters(), lr=1e-4)

        self.optimizer.zero_grad()
        out  = self.model(xt)
        loss = self.dir_loss_fn(out["direction"], ydt)

        if self._ewc is not None and self._ewc.is_registered:
            loss = loss + self._ewc.penalty(self.model)

        loss.backward()
        import torch.nn as _nn
        _nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        return float(loss.item())

    def compute_fisher(self, X: np.ndarray, y_dir: np.ndarray,
                        n_samples: int = 200) -> None:
        """Compute diagonal Fisher Information and anchor weights for EWC."""
        if self._ewc is None or not self.is_trained:
            return

        xt = torch.tensor(X, dtype=torch.float32)
        if xt.dim() == 2:
            xt = xt.unsqueeze(1)

        def _loss_fn(out):
            y_dummy = torch.full((out["direction"].shape[0], 1), 0.5,
                                  dtype=torch.float32, device=_DEVICE)
            return self.dir_loss_fn(out["direction"], y_dummy)

        self._ewc.register_task(self.model, xt, _loss_fn, n_samples=n_samples)
        try:
            _ewc_path = str(self.save_path).replace(".pt", "_ewc.pkl")
            self._ewc.save(_ewc_path)
        except Exception as _e:
            log.debug(f"EWC persist error [{self.model_name}]: {_e}")

    def save(self) -> None:
        torch.save({
            "model_state":   self.model.state_dict(),
            "best_val_loss": self.best_val_loss,
            "input_size":    self.input_size,
        }, self.save_path)

    def load(self) -> bool:
        if not self.save_path.exists():
            return False
        try:
            ckpt = torch.load(self.save_path, map_location=_DEVICE)
            self.model.load_state_dict(ckpt["model_state"])
            self.best_val_loss = ckpt.get("best_val_loss", float("inf"))
            self.is_trained = True
            log.info(f"[{self.model_name}] Loaded")
            return True
        except Exception as e:
            log.error(f"[{self.model_name}] Load failed: {e}")
            return False
