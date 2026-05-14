"""
Graph Neural Network for modeling inter-asset correlations in crypto markets.

Design:
  - Nodes   : crypto symbols, each carrying feature vectors (returns, volume, indicators)
  - Edges   : formed when |Pearson correlation| exceeds a threshold
  - Edge features : correlation coefficient + transfer entropy proxy
  - GNN     : 3 layers of Graph Attention Network (GATv2Conv) from torch_geometric
  - Output  : per-node direction probability (long/short) for each symbol

Classes:
    CryptoCorrelationGraph  — builds PyG Data objects from a prices DataFrame
    GNNPricePredictor       — GAT-based GNN
    GNNTrainer              — training + inference wrapper
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    from torch_geometric.data import Data, Batch
    from torch_geometric.nn import GATv2Conv, global_mean_pool
    _HAS_PYGEOMETRIC = True
except ImportError:
    _HAS_PYGEOMETRIC = False
    # Graceful fallback so the rest of the codebase can import this module
    # even when torch_geometric is absent. Instantiating GNNPricePredictor
    # or GNNTrainer will raise ImportError with a clear message.

from core.logger import get_logger

log = get_logger("gnn_model")

_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _require_pyg():
    if not _HAS_PYGEOMETRIC:
        raise ImportError(
            "torch_geometric is required for GNN models. "
            "Install with: pip install torch_geometric"
        )


# ── Transfer Entropy proxy ────────────────────────────────────────────────────

def _transfer_entropy_proxy(x: np.ndarray, y: np.ndarray,
                             lag: int = 1) -> float:
    """
    Fast linear proxy for transfer entropy from x → y using cross-correlation.
    TE(X→Y) ≈ |corr(x_t, y_{t+lag})| - |corr(y_t, y_{t+lag})|  clipped to [0,1].

    This is a cheap approximation — true TE requires kernel density estimation.
    """
    if len(x) < lag + 2 or len(y) < lag + 2:
        return 0.0
    # cross-correlation: x_t → y_{t+lag}
    cross = float(np.corrcoef(x[:-lag], y[lag:])[0, 1])
    # auto-correlation: y_t → y_{t+lag}
    auto  = float(np.corrcoef(y[:-lag], y[lag:])[0, 1])
    return float(np.clip(abs(cross) - abs(auto), 0.0, 1.0))


# ── Crypto Correlation Graph Builder ─────────────────────────────────────────

class CryptoCorrelationGraph:
    """
    Builds a PyG Data object from a multi-asset price / feature DataFrame.

    Node features (per symbol, per snapshot):
        - 1-step log return
        - 5-step log return
        - 20-step log return
        - Relative volume (last / mean)
        - Rolling volatility (std of returns)
        - RSI proxy (up-fraction over 14 bars)
        - Rank-normalised price (0-1 across assets)

    Edge features:
        - Pearson correlation coefficient  (float)
        - |correlation| (for message weighting)
        - Transfer entropy proxy (float)
        - Sign indicator (+1 = positive corr, -1 = negative corr)

    Args:
        window    : number of past bars used to compute node features
        threshold : minimum |correlation| to add an edge (default 0.6)
        max_lag   : lag for transfer entropy computation
    """

    def __init__(self, window: int = 60, threshold: float = 0.6, max_lag: int = 1):
        self.window    = window
        self.threshold = threshold
        self.max_lag   = max_lag

    def _node_features(self, prices: np.ndarray,
                        volumes: Optional[np.ndarray] = None) -> np.ndarray:
        """
        prices  : (T, N) — T time steps, N assets (close prices)
        volumes : (T, N) or None
        Returns : (N, F) node feature matrix
        """
        T, N = prices.shape
        # Log returns
        ret   = np.diff(np.log(prices + 1e-10), axis=0)      # (T-1, N)
        ret1  = ret[-1]                                        # (N,)
        ret5  = ret[-5:].sum(axis=0) if T > 5  else ret.sum(axis=0)
        ret20 = ret[-20:].sum(axis=0) if T > 20 else ret.sum(axis=0)

        # Volatility
        vol   = ret[-min(20, len(ret)):].std(axis=0) + 1e-8   # (N,)

        # RSI proxy
        up_frac = np.mean(ret[-14:] > 0, axis=0) if T > 14 else np.full(N, 0.5)

        # Relative volume
        if volumes is not None:
            rel_vol = (volumes[-1] / (volumes[-20:].mean(axis=0) + 1e-8)).clip(0, 10)
        else:
            rel_vol = np.ones(N)

        # Rank-normalised price
        last_px  = prices[-1]
        rank_px  = (last_px - last_px.min()) / (last_px.ptp() + 1e-8)

        feats = np.stack([ret1, ret5, ret20, vol, up_frac, rel_vol, rank_px],
                          axis=-1)  # (N, 7)
        # Replace NaN/Inf
        feats = np.nan_to_num(feats, nan=0.0, posinf=1.0, neginf=-1.0)
        return feats.astype(np.float32)

    def build_graph(self, prices_df,
                    volumes_df=None,
                    labels: Optional[np.ndarray] = None,
                    threshold: Optional[float] = None) -> "Data":
        """
        prices_df  : pd.DataFrame of shape (T, N) — columns = symbols
        volumes_df : pd.DataFrame of shape (T, N) or None
        labels     : (N,) int array — 0/1 per node (optional, for training)
        threshold  : override self.threshold

        Returns a torch_geometric Data object.
        """
        _require_pyg()
        thresh = threshold if threshold is not None else self.threshold

        prices = prices_df.values.astype(np.float64)
        T, N   = prices.shape
        window = min(self.window, T)
        prices_w = prices[-window:]

        vols_w = None
        if volumes_df is not None:
            vols_w = volume_df.values.astype(np.float64)[-window:]

        # ── Node features ─────────────────────────────────────────────────
        node_feat = self._node_features(prices_w, vols_w)  # (N, 7)

        # ── Correlation matrix ────────────────────────────────────────────
        ret = np.diff(np.log(prices_w + 1e-10), axis=0)    # (T-1, N)
        # Pearson correlation (N, N)
        corr = np.corrcoef(ret.T)
        corr = np.nan_to_num(corr, nan=0.0)

        # ── Build edges ────────────────────────────────────────────────────
        src_list, dst_list, edge_attr_list = [], [], []
        for i in range(N):
            for j in range(N):
                if i == j:
                    continue
                c = corr[i, j]
                if abs(c) >= thresh:
                    te = _transfer_entropy_proxy(ret[:, i], ret[:, j], self.max_lag)
                    src_list.append(i)
                    dst_list.append(j)
                    edge_attr_list.append([
                        float(c),            # signed correlation
                        float(abs(c)),       # absolute correlation
                        float(te),           # transfer entropy proxy
                        float(np.sign(c)),   # sign indicator
                    ])

        if not src_list:
            # Fallback: connect each node to its most-correlated neighbour
            for i in range(N):
                j = int(np.argsort(np.abs(corr[i]))[-2])  # -1 is self
                c  = corr[i, j]
                te = _transfer_entropy_proxy(ret[:, i], ret[:, j], self.max_lag)
                src_list.append(i)
                dst_list.append(j)
                edge_attr_list.append([float(c), float(abs(c)), float(te),
                                        float(np.sign(c))])

        edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
        edge_attr  = torch.tensor(edge_attr_list, dtype=torch.float32)
        x          = torch.tensor(node_feat, dtype=torch.float32)

        data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)

        if labels is not None:
            data.y = torch.tensor(labels, dtype=torch.long)

        data.symbols = list(prices_df.columns)
        return data


# ── GNN Price Predictor ───────────────────────────────────────────────────────

class GNNPricePredictor(nn.Module):
    """
    Graph Attention Network (GATv2) for per-node direction prediction.

    Architecture:
        Input node features → Linear pre-projection
        → 3 GATv2Conv layers (each with edge features)
        → Post-aggregation MLP
        → 2-class output (long / short)

    Args:
        in_channels  : node feature dimension (default 7)
        edge_dim     : edge feature dimension  (default 4)
        hidden_dim   : hidden dimension        (default 64)
        n_heads      : number of GAT heads     (default 4)
        n_layers     : number of GAT layers    (default 3)
        dropout      : dropout probability     (default 0.2)
        n_classes    : number of output classes (default 2)
    """

    def __init__(
        self,
        in_channels: int   = 7,
        edge_dim:    int   = 4,
        hidden_dim:  int   = 64,
        n_heads:     int   = 4,
        n_layers:    int   = 3,
        dropout:     float = 0.2,
        n_classes:   int   = 2,
    ):
        _require_pyg()
        super().__init__()
        self.dropout_p = dropout

        # Pre-projection: node features → hidden_dim
        self.input_proj = nn.Sequential(
            nn.Linear(in_channels, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
        )

        # GATv2 layers
        # Output of each layer: hidden_dim * n_heads → projected back to hidden_dim
        self.gat_layers   = nn.ModuleList()
        self.proj_layers  = nn.ModuleList()
        self.norm_layers  = nn.ModuleList()

        for layer_idx in range(n_layers):
            self.gat_layers.append(
                GATv2Conv(
                    in_channels=hidden_dim,
                    out_channels=hidden_dim // n_heads,
                    heads=n_heads,
                    edge_dim=edge_dim,
                    dropout=dropout,
                    concat=True,
                )
            )
            self.proj_layers.append(
                nn.Linear(hidden_dim, hidden_dim)
            )
            self.norm_layers.append(nn.LayerNorm(hidden_dim))

        # Output MLP
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(32, n_classes),
        )

    def forward(self, data: "Data") -> Dict[str, torch.Tensor]:
        """
        data: PyG Data with x, edge_index, edge_attr
        Returns:
            logits     : (N_nodes, n_classes)
            direction  : (N_nodes,) float P(long)
            confidence : (N_nodes,) float [0,1]
        """
        x, edge_index, edge_attr = data.x, data.edge_index, data.edge_attr

        h = self.input_proj(x)

        for gat, proj, norm in zip(self.gat_layers, self.proj_layers, self.norm_layers):
            h_new = gat(h, edge_index, edge_attr=edge_attr)
            h_new = F.elu(h_new)
            h_new = F.dropout(h_new, p=self.dropout_p, training=self.training)
            # Residual + projection + layer norm
            h     = norm(proj(h_new) + h)

        logits    = self.head(h)
        probs     = torch.softmax(logits, dim=-1)
        direction = probs[:, 1]                         # P(long)
        confidence = (torch.abs(direction - 0.5) * 2).clamp(0, 1)

        return {
            "logits":     logits,
            "direction":  direction,
            "confidence": confidence,
        }


# ── GNN Trainer ──────────────────────────────────────────────────────────────

class GNNTrainer:
    """
    Training and inference wrapper for GNNPricePredictor.

    Usage:
        trainer = GNNTrainer()
        graph   = trainer.build_graph(prices_df, threshold=0.6)
        trainer.train([graph1, graph2, ...])
        preds   = trainer.predict(graph)
    """

    def __init__(
        self,
        in_channels:  int   = 7,
        edge_dim:     int   = 4,
        hidden_dim:   int   = 64,
        n_heads:      int   = 4,
        n_layers:     int   = 3,
        dropout:      float = 0.2,
        lr:           float = 1e-3,
        weight_decay: float = 1e-5,
        model_name:   str   = "gnn",
    ):
        _require_pyg()
        self.model_name  = model_name
        self.save_path   = Path(f"storage/models/{model_name}.pt")
        self.save_path.parent.mkdir(parents=True, exist_ok=True)

        self.graph_builder = CryptoCorrelationGraph()

        self.model = GNNPricePredictor(
            in_channels=in_channels, edge_dim=edge_dim,
            hidden_dim=hidden_dim, n_heads=n_heads,
            n_layers=n_layers, dropout=dropout,
        ).to(_DEVICE)

        self.optimizer = optim.AdamW(
            self.model.parameters(), lr=lr, weight_decay=weight_decay
        )
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=50, eta_min=1e-6
        )
        self.loss_fn       = nn.CrossEntropyLoss()
        self.best_val_loss = float("inf")
        self.is_trained    = False

    # ── Graph construction ─────────────────────────────────────────────────

    def build_graph(self, prices_df, volumes_df=None,
                    labels: Optional[np.ndarray] = None,
                    threshold: float = 0.6) -> "Data":
        """
        Convenience wrapper around CryptoCorrelationGraph.build_graph.

        prices_df : pd.DataFrame (T, N)  — close prices, columns = symbols
        volumes_df: pd.DataFrame (T, N)  — volumes (optional)
        labels    : (N,) int array 0/1   — for training (optional)
        threshold : |correlation| cutoff for edge creation
        """
        return self.graph_builder.build_graph(
            prices_df=prices_df, volumes_df=volumes_df,
            labels=labels, threshold=threshold,
        )

    # ── Training ──────────────────────────────────────────────────────────

    def train(
        self,
        graph_data: List["Data"],     # list of labelled Data objects
        epochs:     int   = 100,
        val_split:  float = 0.2,
        patience:   int   = 15,
    ) -> Dict:
        """
        graph_data: list of PyG Data objects, each with `.y` (node labels).
        """
        if not graph_data:
            raise ValueError("graph_data must contain at least one Data object.")

        N       = len(graph_data)
        n_val   = max(1, int(N * val_split))
        idx     = np.random.permutation(N)
        t_idx   = idx[n_val:].tolist()
        v_idx   = idx[:n_val].tolist()

        train_graphs = [graph_data[i] for i in t_idx]
        val_graphs   = [graph_data[i] for i in v_idx]

        history    = {"train_loss": [], "val_loss": [], "val_acc": []}
        no_improve = 0

        for epoch in range(epochs):
            # ── Train ──────────────────────────────────────────────────────
            self.model.train()
            train_loss = 0.0
            np.random.shuffle(train_graphs)
            for g in train_graphs:
                g_dev = g.to(_DEVICE)
                self.optimizer.zero_grad()
                out  = self.model(g_dev)
                loss = self.loss_fn(out["logits"], g_dev.y)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()
                train_loss += loss.item()

            # ── Validate ───────────────────────────────────────────────────
            self.model.eval()
            val_loss = 0.0
            correct  = 0
            total    = 0
            with torch.no_grad():
                for g in val_graphs:
                    g_dev = g.to(_DEVICE)
                    out   = self.model(g_dev)
                    val_loss += self.loss_fn(out["logits"], g_dev.y).item()
                    preds    = out["logits"].argmax(dim=-1)
                    correct  += (preds == g_dev.y).sum().item()
                    total    += g_dev.y.size(0)

            self.scheduler.step()
            avg_train = train_loss / max(len(train_graphs), 1)
            avg_val   = val_loss   / max(len(val_graphs),   1)
            val_acc   = correct / max(total, 1)
            history["train_loss"].append(avg_train)
            history["val_loss"].append(avg_val)
            history["val_acc"].append(val_acc)

            if epoch % 10 == 0:
                log.info(f"[GNN] Epoch {epoch}/{epochs} "
                         f"train={avg_train:.4f} val={avg_val:.4f} acc={val_acc:.3f}")

            if avg_val < self.best_val_loss:
                self.best_val_loss = avg_val
                self.save()
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    log.info(f"[GNN] Early stop at epoch {epoch}")
                    break

        self.is_trained = True
        self.load()
        return history

    # ── Inference ─────────────────────────────────────────────────────────

    def predict(self, graph_data: "Data") -> Dict:
        """
        graph_data: a single PyG Data object (no label required).
        Returns:
            direction   : np.ndarray (N_nodes,)  — P(long) per symbol
            confidence  : np.ndarray (N_nodes,)  — 0-100 per symbol
            signal      : np.ndarray (N_nodes,)  — {-1, 0, 1} per symbol
            symbols     : list[str] if available
        """
        self.model.eval()
        g_dev = graph_data.to(_DEVICE)
        with torch.no_grad():
            out = self.model(g_dev)

        direction  = out["direction"].cpu().numpy()
        confidence = out["confidence"].cpu().numpy() * 100
        signal     = np.where(direction > 0.6, 1, np.where(direction < 0.4, -1, 0))

        result = {
            "direction":  direction,
            "confidence": confidence,
            "signal":     signal,
        }
        if hasattr(graph_data, "symbols"):
            result["symbols"] = graph_data.symbols

        return result

    # ── Persistence ───────────────────────────────────────────────────────

    def save(self) -> None:
        torch.save({
            "model_state":    self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "best_val_loss":  self.best_val_loss,
        }, self.save_path)

    def load(self) -> bool:
        if not self.save_path.exists():
            return False
        try:
            ckpt = torch.load(self.save_path, map_location=_DEVICE)
            self.model.load_state_dict(ckpt["model_state"])
            self.best_val_loss = ckpt.get("best_val_loss", float("inf"))
            self.is_trained    = True
            log.info(f"[GNN] Loaded from {self.save_path}")
            return True
        except Exception as e:
            log.error(f"[GNN] Load failed: {e}")
            return False
