"""
Mamba State Space Model (SSM) for Financial Time Series
=========================================================
Based on: "Mamba: Linear-Time Sequence Modeling with Selective State Spaces"
           Gu & Dao, 2023 — arxiv:2312.00752

Finance applications:
  "Mamba Meets Financial Markets: Graph-Mamba Approach" (arXiv:2410.03707)
  "CMDMamba: Dual-layer Mamba" Frontiers AI 2025
  Results: 11.6% MSE improvement on DAX, 10.2% on S&P500 vs LSTM/Transformer

WHY MAMBA BEATS LSTM FOR CRYPTO
─────────────────────────────────
LSTM processes sequences with fixed gating — every token costs O(1) but the gate
weights are the same regardless of input content. This means LSTM treats a quiet,
low-volume bar the same as a high-impact breakout bar.

Mamba's key innovation: SELECTIVE STATE TRANSITIONS.
The model learns to SELECTIVELY UPDATE its internal state based on what's currently
happening. During noisy, range-bound markets → small state update (mostly forget).
During high-impact events (liquidation cascade, news spike) → large state update.

This makes Mamba ~10x more efficient than Transformer (O(n) vs O(n²)) and
empirically superior to LSTM on financial time series with 1000+ timesteps.

ARCHITECTURE (self-contained, no Mamba library dependency)
────────────────────────────────────────────────────────────
We implement the core Selective SSM mechanism in pure PyTorch:

    h_t = A · h_{t-1} + B(x_t) · x_t      (state transition)
    y_t = C(x_t) · h_t + D · x_t           (output projection)

Where A is a fixed diagonal matrix (stable), and B, C are INPUT-DEPENDENT
(the "selective" part — they change based on current input):
    B(x_t) = Linear(x_t)    ← selection: what to write into state
    C(x_t) = Linear(x_t)    ← selection: what to read from state
    Δ(x_t) = softplus(Linear(x_t))  ← how fast state updates (time constant)

This self-contained implementation mirrors the core SSM mechanism from the
Mamba paper without requiring the official CUDA kernel.

INTEGRATION
────────────
    Input  : sequence of OHLCV+features (N, seq_len, features) — same as LSTM
    Output : direction probability [0,1] + magnitude
    Joins  : MasterEnsemble as 6th voter alongside LSTM/GRU/CNN/Tree/KAN
    Trained: by MasterTrainer alongside other models, long sequences (up to 500 bars)
    Advantage over LSTM: can use 500-bar sequences where LSTM uses 60-bar sequences
"""
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path
from typing import Dict, Optional
import threading

from core.logger import get_logger

log = get_logger("mamba_predictor")

_DEVICE   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_SAVE_PATH = Path("storage/models/mamba_predictor.pt")
_SAVE_PATH.parent.mkdir(parents=True, exist_ok=True)


# ── Selective SSM Core ────────────────────────────────────────────────────────

class SelectiveSSM(nn.Module):
    """
    Core selective state space mechanism.

    State: h ∈ R^{d_state}
    Input: x ∈ R^{d_model}
    Output: y ∈ R^{d_model}

    B, C, Δ are all functions of x (input-dependent = selective).
    A is a fixed diagonal matrix (discretized via ZOH).
    """

    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state

        # Input projections (selective parameters)
        self.in_proj  = nn.Linear(d_model, d_model * 2, bias=False)  # x + z
        self.conv1d   = nn.Conv1d(d_model, d_model, d_conv, padding=d_conv - 1,
                                   groups=d_model, bias=True)  # depthwise conv
        self.x_proj   = nn.Linear(d_model, d_state * 2 + 1, bias=False)  # B, C, Δ
        self.dt_proj  = nn.Linear(1, d_model, bias=True)  # Δ expansion

        # Fixed state matrix A (log-parameterised for stability)
        # A_i = -exp(a_i) ensures negative eigenvalues (stable dynamics)
        A = torch.arange(1, d_state + 1, dtype=torch.float32).unsqueeze(0)
        self.A_log    = nn.Parameter(torch.log(A.expand(d_model, -1)))

        # Output projection
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.D        = nn.Parameter(torch.ones(d_model))   # skip connection

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, seq_len, d_model)
        Returns: (batch, seq_len, d_model)
        """
        B, L, D = x.shape

        # Split into x and gate
        xz   = self.in_proj(x)           # (B, L, 2*D)
        x_in = xz[..., :D]               # (B, L, D)
        z    = xz[..., D:]               # (B, L, D) — gate

        # Depthwise conv (local context)
        x_c = x_in.transpose(1, 2)       # (B, D, L)
        x_c = self.conv1d(x_c)[..., :L]  # (B, D, L) — causal crop
        x_c = x_c.transpose(1, 2)        # (B, L, D)
        x_c = F.silu(x_c)

        # Compute selective parameters B, C, Δ from input
        bcd  = self.x_proj(x_c)          # (B, L, 2*d_state + 1)
        B_mat = bcd[..., :self.d_state]   # (B, L, d_state)
        C_mat = bcd[..., self.d_state:2*self.d_state]
        dt_raw = bcd[..., -1:]            # (B, L, 1)
        dt     = F.softplus(self.dt_proj(dt_raw))   # (B, L, D)

        # Discretize A: Ā = exp(Δ * A)
        A    = -torch.exp(self.A_log.float())  # (D, d_state)
        # ZOH discretization: Ā = exp(Δ · A)
        # Shape: (B, L, D, d_state)
        dA   = torch.exp(dt.unsqueeze(-1) * A.unsqueeze(0).unsqueeze(0))

        # dB: (B, L, D, d_state)
        dB   = dt.unsqueeze(-1) * B_mat.unsqueeze(2)

        # Selective scan (sequential over time, efficient in parallel via cumscan)
        h = torch.zeros(B, D, self.d_state, device=x.device, dtype=x.dtype)
        ys = []
        for t in range(L):
            # h_t = Ā_t · h_{t-1} + dB_t · x_t
            h = dA[:, t] * h + dB[:, t] * x_c[:, t].unsqueeze(-1)
            # y_t = C_t · h_t
            y_t = (h * C_mat[:, t].unsqueeze(1)).sum(-1)  # (B, D)
            ys.append(y_t)

        y = torch.stack(ys, dim=1)   # (B, L, D)

        # Add skip connection: D * x
        y = y + self.D * x_c

        # Gate and output projection
        y = y * F.silu(z)
        y = self.out_proj(y)
        return y


class MambaBlock(nn.Module):
    """Single Mamba block: LayerNorm → SelectiveSSM → residual."""
    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.ssm  = SelectiveSSM(d_model, d_state=d_state, d_conv=d_conv)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.ssm(self.norm(x))


class MambaModel(nn.Module):
    """
    Stacked Mamba model for price direction prediction.

    Architecture:
        Linear(features → d_model)
        → 2 × MambaBlock(d_model)
        → Global average pool over time dimension
        → Linear(d_model → 1) → sigmoid
    """

    def __init__(self, input_size: int, d_model: int = 64,
                 d_state: int = 16, n_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.input_proj = nn.Linear(input_size, d_model)
        self.blocks      = nn.ModuleList([
            MambaBlock(d_model=d_model, d_state=d_state)
            for _ in range(n_layers)
        ])
        self.norm_out    = nn.LayerNorm(d_model)
        self.dropout     = nn.Dropout(dropout)
        self.head        = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """x: (batch, seq_len, features)"""
        h = self.input_proj(x)      # (B, L, d_model)
        for block in self.blocks:
            h = block(h)            # selective state space
        h = self.norm_out(h)
        h = h.mean(dim=1)           # global average pool over time
        h = self.dropout(h)
        logit     = self.head(h)    # (B, 1)
        direction = torch.sigmoid(logit)
        return {"direction": direction, "magnitude": (direction - 0.5).abs() * 2}


# ── MambaTrainer ──────────────────────────────────────────────────────────────

class MambaTrainer:
    """Training + inference wrapper, compatible with MasterEnsemble voting interface."""

    def __init__(self, input_size: int, d_model: int = 64,
                 d_state: int = 16, n_layers: int = 2, lr: float = 3e-4):
        self.input_size = input_size
        self.model_name = "mamba_predictor"
        self.save_path  = _SAVE_PATH

        self.model = MambaModel(input_size=input_size, d_model=d_model,
                                 d_state=d_state, n_layers=n_layers).to(_DEVICE)
        self.optimizer  = optim.AdamW(self.model.parameters(), lr=lr,
                                       weight_decay=1e-4)
        self.loss_fn    = nn.BCELoss()
        self.is_trained = False
        self.best_val_loss = float("inf")

    # ── Training ──────────────────────────────────────────────────────────────

    def fit(self, X: np.ndarray, y_dir: np.ndarray,
            epochs: int = 60, batch_size: int = 32,
            val_split: float = 0.15) -> Dict:
        """
        X     : (N, seq_len, features) — sequences (use longer windows: 120-500 bars)
        y_dir : (N,) binary direction labels
        """
        n = len(X)
        if n < 30:
            return {}

        n_val  = max(1, int(n * val_split))
        idx    = np.random.permutation(n)
        tr, vl = idx[n_val:], idx[:n_val]

        Xtr  = torch.tensor(X[tr], dtype=torch.float32)
        ytr  = torch.tensor(y_dir[tr], dtype=torch.float32).view(-1, 1)
        Xvl  = torch.tensor(X[vl], dtype=torch.float32).to(_DEVICE)
        yvl  = torch.tensor(y_dir[vl], dtype=torch.float32).view(-1, 1).to(_DEVICE)

        loader  = DataLoader(TensorDataset(Xtr, ytr),
                              batch_size=batch_size, shuffle=True, num_workers=2)
        history = {"train_loss": [], "val_loss": [], "val_acc": []}
        patience, pc = 8, 0

        for epoch in range(epochs):
            self.model.train()
            tl = 0.0
            for xb, yb in loader:
                xb, yb = xb.to(_DEVICE), yb.to(_DEVICE)
                self.optimizer.zero_grad()
                out  = self.model(xb)
                loss = self.loss_fn(out["direction"], yb)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()
                tl += loss.item()

            self.model.eval()
            with torch.no_grad():
                out_v   = self.model(Xvl)
                vl_loss = self.loss_fn(out_v["direction"], yvl).item()
                acc     = float(((out_v["direction"] > 0.5).float() == yvl).float().mean())

            history["train_loss"].append(tl / max(len(loader), 1))
            history["val_loss"].append(vl_loss)
            history["val_acc"].append(acc)

            if vl_loss < self.best_val_loss:
                self.best_val_loss = vl_loss
                pc = 0
                self.save()
            else:
                pc += 1
                if pc >= patience:
                    break

            if epoch % 15 == 0:
                log.info(f"[Mamba] epoch {epoch}/{epochs} "
                         f"val_loss={vl_loss:.4f} acc={acc:.3f}")

        self.is_trained = True
        self.load()
        log.info(f"Mamba SSM trained on {len(tr)} sequences — "
                 f"val_acc={history['val_acc'][-1]:.3f}")
        return history

    def partial_fit(self, X: np.ndarray, y_dir: np.ndarray) -> float:
        """Single gradient step for incremental learning."""
        if not self.is_trained:
            raise NotImplementedError
        self.model.train()
        xt  = torch.tensor(X, dtype=torch.float32)
        if xt.dim() == 2:
            xt = xt.unsqueeze(1)   # (batch, 1, features)
        xt  = xt.to(_DEVICE)
        ydt = torch.tensor(y_dir, dtype=torch.float32).view(-1, 1).to(_DEVICE)
        self.optimizer.zero_grad()
        out  = self.model(xt)
        loss = self.loss_fn(out["direction"], ydt)
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        return float(loss.item())

    # ── Inference ─────────────────────────────────────────────────────────────

    def predict_single(self, x: np.ndarray) -> Dict:
        """
        x : (seq_len, features) or (features,) — single sample.
        Returns ensemble-compatible dict.
        """
        self.model.eval()
        with torch.no_grad():
            xt = torch.tensor(x, dtype=torch.float32).to(_DEVICE)
            if xt.dim() == 1:
                xt = xt.unsqueeze(0).unsqueeze(0)  # (1, 1, feat)
            elif xt.dim() == 2:
                xt = xt.unsqueeze(0)                # (1, seq, feat)
            out = self.model(xt)
        direction = float(out["direction"].cpu().item())
        return {
            "direction":  direction,
            "magnitude":  abs(direction - 0.5) * 2.0,
        }

    # ── Persistence ───────────────────────────────────────────────────────────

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
            log.info("Mamba SSM model loaded")
            return True
        except Exception as _e:
            log.error(f"Mamba load failed: {_e}")
            return False


# ── Module singleton ──────────────────────────────────────────────────────────

_mamba: Optional[MambaTrainer] = None
_mamba_lock = threading.Lock()


def get_mamba_trainer(input_size: int = 0) -> MambaTrainer:
    global _mamba
    with _mamba_lock:
        if _mamba is None:
            if input_size <= 0:
                from ml.features import get_feature_dim
                input_size = get_feature_dim() or 200
            _mamba = MambaTrainer(input_size=input_size)
            _mamba.load()
    return _mamba
