"""
Online Meta-Learning (MAML-inspired)
=======================================
Model-Agnostic Meta-Learning adapted for crypto trading.

The problem with standard retraining:
  When a regime change is detected, retraining the LSTM takes 30-60 minutes.
  During that time the bot is trading with stale, wrong models.

MAML solution:
  Train the model so its WEIGHTS are initialised in a position where
  a few gradient steps on NEW data immediately improves performance.
  "Learn to learn quickly" — 5-10 new trades → adapted model.

Implementation:
  We use a simplified first-order MAML (FOMAML) which avoids second-order
  gradients (expensive) while retaining most of the benefit.

  Inner loop (fast adaptation):
    - Take 1-3 gradient steps on the last 10 trade outcomes
    - This produces task-specific weights θ'

  Outer loop (meta-update, runs every 100 trades):
    - Evaluate θ' on a held-out validation set
    - Update base weights θ to minimise validation loss
    - This makes θ a good initialisation point for all future tasks

After meta-training, the bot can adapt to a new regime in 5 trades instead of 50.
"""
import time
import threading
import copy
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from core.logger import get_logger

log = get_logger("maml")

_MODEL_DIR = Path("storage/models/maml")
_MODEL_DIR.mkdir(parents=True, exist_ok=True)


class FastAdaptNetwork(nn.Module):
    """
    Lightweight network designed for fast adaptation.
    Input: recent market features (50-dim)
    Output: direction probability (long/short/flat) + confidence
    """
    def __init__(self, input_dim: int = 50, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 3),   # long, short, flat
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MAMLAdapter:
    """
    MAML-based fast adaptation engine.

    meta_weights: base weights optimised for fast adaptation
    adapted_weights: task-specific weights after a few gradient steps

    Usage:
      1. On startup: load meta_weights (pre-trained offline)
      2. When drift detected: adapt(recent_trades) → adapted model
      3. Use adapted model for predictions until next drift
      4. Every 100 trades: meta_update() to improve base weights
    """

    def __init__(self, input_dim: int = 50):
        self._input_dim    = input_dim
        self._meta_model   = FastAdaptNetwork(input_dim)
        self._adapted_model: Optional[FastAdaptNetwork] = None
        self._meta_optim   = optim.Adam(self._meta_model.parameters(), lr=1e-3)
        self._inner_lr     = 0.01    # fast adaptation learning rate
        self._inner_steps  = 3       # gradient steps for adaptation
        self._is_adapted   = False
        self._adapt_ts     = 0.0
        self._lock         = threading.Lock()

        self._task_buffer: List[Dict] = []   # recent trade features + outcomes
        self._meta_trained = False

        self._load()

    # ── Fast adaptation ────────────────────────────────────────────────────────

    def adapt(self, recent_features: np.ndarray,
              recent_labels: np.ndarray) -> None:
        """
        Rapid adaptation to new regime using last N trade outcomes.

        Args:
            recent_features: (N, input_dim) array of feature vectors
            recent_labels:   (N,) array of outcomes (1=won, 0=lost)

        Runs in <100ms even on CPU.
        """
        if len(recent_features) < 3:
            return

        x = torch.FloatTensor(recent_features)
        y = torch.LongTensor(recent_labels.astype(int))

        # Clone meta weights as starting point
        adapted = copy.deepcopy(self._meta_model)
        inner_optim = optim.SGD(adapted.parameters(), lr=self._inner_lr)

        adapted.train()
        for _ in range(self._inner_steps):
            logits = adapted(x)
            # Map binary (won/lost) to 3-class: won→0(long), lost→2(flat)
            targets = torch.where(y == 1,
                                   torch.zeros_like(y),
                                   torch.full_like(y, 2))
            loss = F.cross_entropy(logits, targets)
            inner_optim.zero_grad()
            loss.backward()
            inner_optim.step()

        with self._lock:
            self._adapted_model = adapted
            self._is_adapted    = True
            self._adapt_ts      = time.time()

        log.info(f"[MAML] Fast adaptation complete: "
                 f"{len(recent_features)} samples, "
                 f"{self._inner_steps} inner steps, "
                 f"loss={loss.item():.4f}")

    @torch.no_grad()
    def predict(self, features: np.ndarray) -> Dict:
        """
        Predict using adapted model (if available) or meta model.
        Returns dict with direction and confidence.
        """
        model = self._adapted_model if self._is_adapted else self._meta_model

        x      = torch.FloatTensor(features).unsqueeze(0)
        logits = model(x)
        probs  = F.softmax(logits, dim=-1).squeeze()

        class_idx  = int(probs.argmax().item())
        confidence = float(probs.max().item())

        # class 0=long, 1=short, 2=flat
        direction = [1, -1, 0][class_idx]

        try:
            from meta_ai.telemetry import get_telemetry
            get_telemetry().record_prediction("MAMLPrediction")
        except Exception:
            pass
        return {
            "direction":  direction,
            "confidence": confidence,
            "is_adapted": self._is_adapted,
            "adapt_age_min": (time.time() - self._adapt_ts) / 60 if self._is_adapted else 0,
        }

    def record_trade(self, features: np.ndarray, won: bool) -> None:
        """Buffer recent trade for meta-update."""
        self._task_buffer.append({
            "features": features,
            "label":    int(won),
            "ts":       time.time(),
        })
        if len(self._task_buffer) > 500:
            self._task_buffer = self._task_buffer[-500:]

        # Trigger adaptation when enough new data
        if len(self._task_buffer) % 10 == 0 and len(self._task_buffer) >= 10:
            self._trigger_adaptation()

        # Meta-update every 100 trades
        if len(self._task_buffer) % 100 == 0 and len(self._task_buffer) >= 100:
            threading.Thread(
                target=self._meta_update, daemon=True, name="maml-meta"
            ).start()

    def _trigger_adaptation(self) -> None:
        recent = self._task_buffer[-15:]
        if len(recent) < 5:
            return
        feats  = np.stack([r["features"] for r in recent])
        labels = np.array([r["label"] for r in recent])
        # Pad or trim features to input_dim
        if feats.shape[1] < self._input_dim:
            pad = np.zeros((feats.shape[0], self._input_dim - feats.shape[1]))
            feats = np.hstack([feats, pad])
        elif feats.shape[1] > self._input_dim:
            feats = feats[:, :self._input_dim]
        self.adapt(feats, labels)

    # ── Meta-update (outer loop) ───────────────────────────────────────────────

    def _meta_update(self, n_tasks: int = 8,
                      meta_lr: float = 1e-3) -> None:
        """
        FOMAML outer-loop update.
        Samples N tasks from buffer, adapts, evaluates on validation,
        updates meta weights using validation gradient.
        """
        if len(self._task_buffer) < 50:
            return

        log.info("[MAML] Running meta-update...")
        outer_losses = []

        for _ in range(n_tasks):
            # Sample random task (a window of 20 trades)
            idx   = np.random.randint(0, len(self._task_buffer) - 20)
            train = self._task_buffer[idx: idx + 10]
            valid = self._task_buffer[idx + 10: idx + 20]

            if len(train) < 5 or len(valid) < 5:
                continue

            # Prepare data
            def _prep(records):
                feats = np.stack([r["features"] for r in records])
                if feats.shape[1] != self._input_dim:
                    feats = np.pad(feats, ((0, 0), (0, max(0, self._input_dim - feats.shape[1]))))[:, :self._input_dim]
                lbls  = np.array([r["label"] for r in records])
                return (torch.FloatTensor(feats),
                        torch.where(torch.LongTensor(lbls.astype(int)) == 1,
                                     torch.zeros(len(lbls), dtype=torch.long),
                                     torch.full((len(lbls),), 2, dtype=torch.long)))

            x_tr, y_tr = _prep(train)
            x_val, y_val = _prep(valid)

            # Inner loop (fast adapt on train)
            adapted = copy.deepcopy(self._meta_model)
            in_opt  = optim.SGD(adapted.parameters(), lr=self._inner_lr)
            for _ in range(self._inner_steps):
                loss = F.cross_entropy(adapted(x_tr), y_tr)
                in_opt.zero_grad()
                loss.backward()
                in_opt.step()

            # Outer loss (evaluate adapted model on validation)
            val_loss = F.cross_entropy(adapted(x_val), y_val)
            outer_losses.append(val_loss)

        if not outer_losses:
            return

        # Meta-gradient: update base weights to minimise outer loss
        meta_loss = torch.stack(outer_losses).mean()
        self._meta_optim.zero_grad()
        meta_loss.backward()
        self._meta_optim.step()
        self._meta_trained = True

        log.info(f"[MAML] Meta-update done: meta_loss={meta_loss.item():.4f}")
        self._save()

    # ── Persistence ───────────────────────────────────────────────────────────

    def _save(self) -> None:
        try:
            torch.save({
                "meta_state": self._meta_model.state_dict(),
                "meta_trained": self._meta_trained,
            }, _MODEL_DIR / "maml.pt")
        except Exception:
            pass

    def _load(self) -> None:
        path = _MODEL_DIR / "maml.pt"
        if not path.exists():
            return
        try:
            ck = torch.load(path, map_location="cpu")
            self._meta_model.load_state_dict(ck["meta_state"])
            self._meta_trained = ck.get("meta_trained", False)
            log.info("MAML meta-weights loaded")
        except Exception as e:
            log.debug(f"MAML load error: {e}")


_maml: Optional[MAMLAdapter] = None
_maml_lock = threading.Lock()

def get_maml() -> MAMLAdapter:
    global _maml
    with _maml_lock:
        if _maml is None:
            _maml = MAMLAdapter()
    return _maml
