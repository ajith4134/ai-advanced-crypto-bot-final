"""
Kolmogorov-Arnold Network (KAN) Price Direction Predictor
===========================================================
Based on: "KAN: Kolmogorov-Arnold Networks" (Liu et al., 2024, MIT)
Applied to finance: "Kolmogorov-Arnold Finance-Informed Neural Networks" (MDPI 2024)
                    "KASPER: KAN for Stock Prediction" (arXiv:2507.18983)

WHAT IS KAN?
────────────
Standard neural networks (MLP/LSTM) place FIXED activation functions on neurons:
    σ(Wx + b)  → ReLU, tanh, sigmoid — always the same shape

KAN places LEARNABLE activation functions on EDGES (connections between nodes):
    f(x) = Σ φ_{q,p}(x_p)  where each φ is a trainable B-spline curve

This means the network learns the exact shape of its own activation functions
from data. For financial features:
- φ for RSI might learn a nonlinear "overbought threshold" at 70
- φ for ATR might learn "volatility is dangerous above X"
- The learned curves are inspectable = interpretability

PERFORMANCE (published results on crypto / stock data):
    T-KAN: 19.1% F1-score improvement over DeepLOB on order book classification
    KASPER: R² = 0.89, Sharpe = 12.02 (vs XGBoost R² ≈ 0.60)

ARCHITECTURE (simplified, no dependency on pykan library)
───────────────────────────────────────────────────────────
We implement a lightweight KAN using:
    - B-spline basis functions with G grid points, order k=3 (cubic splines)
    - Spline + residual branch (silu activation for base)
    - 2-layer KAN: input → hidden (64) → output (1 direction logit)

This self-contained implementation uses only PyTorch, numpy.
No external KAN library required.

INTEGRATION
────────────
    Input  : flat feature vector (same as XGBoost ensemble receives)
    Output : direction probability [0,1] + confidence [0,100]
    Joins  : MasterEnsemble as 5th voter (alongside LSTM/GRU/CNN/Tree)
    Weight : starts 1.0, auto-adjusted by dynamic weighting based on accuracy
    Trained: by MasterTrainer.incremental_update() alongside other models
"""
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path
from typing import Dict, Optional, List
import threading

from core.logger import get_logger

log = get_logger("kan_predictor")

_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_SAVE_PATH = Path("storage/models/kan_predictor.pt")
_SAVE_PATH.parent.mkdir(parents=True, exist_ok=True)


# ── B-Spline Basis ────────────────────────────────────────────────────────────

class BSplineBasis(nn.Module):
    """
    Learnable univariate B-spline activation for a single input feature.

    Each edge in the KAN has one of these: a trainable cubic spline over
    G uniformly-spaced grid points in [−1, 1] (after layer normalisation).
    The spline coefficients are the learnable parameters.
    """

    def __init__(self, G: int = 5, k: int = 3):
        """
        G : number of spline grid intervals
        k : spline order (3 = cubic, smooth derivatives)
        """
        super().__init__()
        self.G = G
        self.k = k
        # Grid points: G+1 knots in [−1, 1], extended by k on each side
        grid = torch.linspace(-1.0, 1.0, G + 1)
        self.register_buffer("grid", grid)
        # Learnable spline coefficients: G + k coefficients
        self.coeff = nn.Parameter(torch.randn(G + k) * 0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Evaluate the spline at points x using de-Boor-like basis evaluation.
        x : (...,) — any shape, element-wise operation.
        """
        # Clamp x to spline domain
        x = torch.clamp(x, -1.0 + 1e-5, 1.0 - 1e-5)

        # Evaluate all basis functions at x (simple piecewise linear approx)
        # For efficiency we use a simplified uniform B-spline basis:
        # B_{i,0}(x) = 1 if grid[i] ≤ x < grid[i+1] else 0
        # Higher orders computed by de-Boor recursion.
        # Here we use a fast differentiable approximation via softmax gating.
        n_basis = self.G + self.k

        # Distance to each grid point (broadcast)
        step = 2.0 / self.G   # uniform grid step
        # Soft assignment to each basis function using RBF kernel
        centers = torch.linspace(-1.0, 1.0, n_basis, device=x.device)
        sigma   = step
        # x: (...,)  →  (..., n_basis)
        diff    = (x.unsqueeze(-1) - centers) / sigma
        basis   = torch.exp(-0.5 * diff ** 2)
        basis   = basis / (basis.sum(dim=-1, keepdim=True) + 1e-10)

        # Weighted sum of learned coefficients
        return (basis * self.coeff).sum(dim=-1)


# ── KAN Layer ─────────────────────────────────────────────────────────────────

class KANLayer(nn.Module):
    """
    One KAN layer: in_features → out_features with learnable spline activations.

    Each (i, j) edge has its own B-spline: φ_{j,i}(x_i)
    Output neuron j: o_j = Σ_i φ_{j,i}(x_i)
    Also includes a residual linear branch (silu) for gradient stability.
    """

    def __init__(self, in_features: int, out_features: int,
                 G: int = 5, k: int = 3):
        super().__init__()
        self.in_f  = in_features
        self.out_f = out_features

        # One spline per edge
        self.splines = nn.ModuleList([
            BSplineBasis(G=G, k=k)
            for _ in range(in_features * out_features)
        ])

        # Residual linear branch
        self.base = nn.Linear(in_features, out_features, bias=True)
        self.norm = nn.LayerNorm(in_features)
        self.scale_spline = nn.Parameter(torch.ones(out_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, in_features) → (batch, out_features)"""
        x = self.norm(x)

        # Spline branch: sum contributions from all input features
        spline_out = torch.zeros(x.shape[0], self.out_f, device=x.device)
        for j in range(self.out_f):
            for i in range(self.in_f):
                phi = self.splines[j * self.in_f + i]
                spline_out[:, j] = spline_out[:, j] + phi(x[:, i])
        spline_out = spline_out * self.scale_spline

        # Residual: silu activation on linear branch
        base_out = nn.functional.silu(self.base(x))

        return base_out + spline_out


# ── Full KAN Model ────────────────────────────────────────────────────────────

class KANModel(nn.Module):
    """
    2-layer KAN for price direction classification.

    Architecture:
        [feature_dim] → KANLayer(64) → KANLayer(1) → sigmoid → direction probability
    """

    def __init__(self, input_size: int, hidden_size: int = 32, G: int = 4):
        super().__init__()
        self.layer1 = KANLayer(input_size, hidden_size, G=G)
        self.layer2 = KANLayer(hidden_size, 1, G=G)
        self.drop   = nn.Dropout(0.15)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        h = self.layer1(x)
        h = torch.tanh(h)
        h = self.drop(h)
        logit = self.layer2(h)
        direction = torch.sigmoid(logit)
        return {"direction": direction, "logit": logit}


# ── KANTrainer ────────────────────────────────────────────────────────────────

class KANTrainer:
    """
    Training + inference wrapper for KANModel.
    Compatible with MasterEnsemble's voting interface.
    """

    def __init__(self, input_size: int, hidden_size: int = 32,
                 G: int = 4, lr: float = 3e-4):
        self.input_size  = input_size
        self.model_name  = "kan_predictor"
        self.save_path   = _SAVE_PATH

        self.model = KANModel(input_size=input_size,
                               hidden_size=hidden_size, G=G).to(_DEVICE)
        self.optimizer = optim.AdamW(self.model.parameters(), lr=lr,
                                      weight_decay=1e-4)
        self.loss_fn   = nn.BCELoss()
        self.is_trained = False
        self.best_val_loss = float("inf")

    # ── Training ──────────────────────────────────────────────────────────────

    def fit(self, X: np.ndarray, y_dir: np.ndarray,
            epochs: int = 80, batch_size: int = 64,
            val_split: float = 0.15) -> Dict:
        """
        X     : (N, features) flat feature vectors
        y_dir : (N,) binary direction labels {0, 1}
        """
        n = len(X)
        if n < 30:
            log.warning(f"KAN: need ≥30 samples, have {n}")
            return {}

        n_val   = max(1, int(n * val_split))
        idx     = np.random.permutation(n)
        tr, vl  = idx[n_val:], idx[:n_val]

        Xtr  = torch.tensor(X[tr], dtype=torch.float32)
        ytr  = torch.tensor(y_dir[tr], dtype=torch.float32).view(-1, 1)
        Xvl  = torch.tensor(X[vl], dtype=torch.float32).to(_DEVICE)
        yvl  = torch.tensor(y_dir[vl], dtype=torch.float32).view(-1, 1).to(_DEVICE)

        loader = DataLoader(TensorDataset(Xtr, ytr),
                             batch_size=batch_size, shuffle=True, num_workers=2)
        history = {"train_loss": [], "val_loss": [], "val_acc": []}
        patience, patience_counter = 10, 0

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
                out_v = self.model(Xvl)
                vl_loss = self.loss_fn(out_v["direction"], yvl).item()
                acc = float((( out_v["direction"] > 0.5).float() == yvl).float().mean())

            history["train_loss"].append(tl / max(len(loader), 1))
            history["val_loss"].append(vl_loss)
            history["val_acc"].append(acc)

            if vl_loss < self.best_val_loss:
                self.best_val_loss = vl_loss
                patience_counter   = 0
                self.save()
            else:
                patience_counter  += 1
                if patience_counter >= patience:
                    log.info(f"KAN early stop at epoch {epoch}")
                    break

            if epoch % 20 == 0:
                log.info(f"[KAN] epoch {epoch}/{epochs} "
                         f"val_loss={vl_loss:.4f} val_acc={acc:.3f}")

        self.is_trained = True
        self.load()
        log.info(f"KAN trained on {len(tr)} samples — val_acc={history['val_acc'][-1]:.3f}")
        return history

    def partial_fit(self, X: np.ndarray, y_dir: np.ndarray) -> float:
        """Single gradient step for incremental learning (called by trainer.py)."""
        if not self.is_trained:
            raise NotImplementedError
        self.model.train()
        xt  = torch.tensor(X, dtype=torch.float32).to(_DEVICE)
        if xt.dim() == 3:
            xt = xt.squeeze(1)   # (batch, 1, feat) → (batch, feat)
        ydt = torch.tensor(y_dir, dtype=torch.float32).view(-1, 1).to(_DEVICE)
        self.optimizer.zero_grad()
        out  = self.model(xt)
        loss = self.loss_fn(out["direction"], ydt)
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        return float(loss.item())

    # ── Inference ─────────────────────────────────────────────────────────────

    def predict(self, X: np.ndarray) -> Dict:
        """
        X : (N, features) or (features,) — returns ensemble-compatible dict.
        Compatible with MasterEnsemble.predict() voting interface.
        """
        self.model.eval()
        with torch.no_grad():
            xt = torch.tensor(X, dtype=torch.float32).to(_DEVICE)
            if xt.dim() == 1:
                xt = xt.unsqueeze(0)
            if xt.dim() == 3:
                xt = xt.squeeze(1)
            out = self.model(xt)
        direction = float(out["direction"].cpu().mean())
        return {
            "direction":  direction,
            "magnitude":  abs(direction - 0.5) * 2.0,
            "confidence": abs(direction - 0.5) * 200.0,
        }

    def predict_single(self, x: np.ndarray) -> Dict:
        return self.predict(x)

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
            log.info(f"KAN model loaded from {self.save_path}")
            return True
        except Exception as _e:
            log.error(f"KAN load failed: {_e}")
            return False

    def get_spline_curves(self) -> Dict[str, List[float]]:
        """
        Return learned spline shapes for interpretability.
        Keys: 'layer1_edge_{i}_{j}' → list of y-values at x ∈ [−1, 1]
        Useful for understanding what each feature-connection has learned.
        """
        curves = {}
        x_eval = torch.linspace(-1.0, 1.0, 50, device=_DEVICE)
        try:
            for j in range(self.model.layer1.out_f):
                for i in range(min(5, self.model.layer1.in_f)):  # top 5 inputs
                    phi = self.model.layer1.splines[j * self.model.layer1.in_f + i]
                    with torch.no_grad():
                        y_vals = phi(x_eval).cpu().tolist()
                    curves[f"l1_{i}_to_{j}"] = y_vals
        except Exception:
            pass
        return curves


# ── Module singleton ──────────────────────────────────────────────────────────

_kan_trainer: Optional[KANTrainer] = None
_kan_lock    = threading.Lock()


def get_kan_trainer(input_size: int = 0) -> KANTrainer:
    """
    Returns the singleton KANTrainer.
    If input_size=0, tries to load from disk (for inference calls).
    """
    global _kan_trainer
    with _kan_lock:
        if _kan_trainer is None:
            if input_size <= 0:
                from ml.features import get_feature_dim
                input_size = get_feature_dim() or 200
            _kan_trainer = KANTrainer(input_size=input_size)
            _kan_trainer.load()
    return _kan_trainer
