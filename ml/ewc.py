"""
Elastic Weight Consolidation (EWC)
====================================
Kirkpatrick et al. (2017) — "Overcoming Catastrophic Forgetting in Neural Networks"
Nature, 487 citations.

Problem: When the bot retrains on new market data (bull regime), it forgets what it
learned from old data (bear regime). This is catastrophic forgetting — a well-known
failure mode for continual learning in neural networks.

Solution: EWC adds a regularisation penalty to the loss function that resists changing
weights that were important for past tasks. Importance is measured by the diagonal of
the Fisher Information Matrix (FIM) — how much the loss changes when each weight changes.

L_EWC(θ) = L_new(θ)  +  (λ/2) · Σ_i  F_i · (θ_i − θ*_i)²
            ↑ new data      ↑ remember important old weights

Where:
    F_i  = diagonal Fisher Information for weight i  (≈ squared gradient)
    θ*_i = weight i after training on past data (the "anchor")
    λ    = importance of remembering past data (default 400 — from original paper)

Integration:
    Called from ml/trainer.py after every incremental_update().
    Applied inside lstm_model.py / cnn_bilstm_model.py partial_fit() calls.
"""
import torch
import torch.nn as nn
import numpy as np
from typing import Optional, Dict, List
from pathlib import Path
import threading

from core.logger import get_logger

log = get_logger("ewc")

_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class EWCRegularizer:
    """
    Diagonal EWC regulariser attached to a single PyTorch nn.Module.

    Usage:
        ewc = EWCRegularizer(model, lambda_=400)
        # After training on old data:
        ewc.register_task(model, X_tensor, y_loss_fn)
        # During new training, add ewc.penalty(model) to your loss.
    """

    def __init__(self, lambda_: float = 400.0):
        self._lambda       = lambda_
        self._fisher:      Dict[str, torch.Tensor] = {}  # diagonal FIM per param name
        self._optimal:     Dict[str, torch.Tensor] = {}  # θ* per param name
        self._n_tasks      = 0
        self._lock         = threading.Lock()

    def register_task(self, model: nn.Module,
                       X: torch.Tensor,
                       loss_fn,
                       n_samples: int = 200) -> None:
        """
        Compute diagonal Fisher Information and store optimal weights.

        Call this AFTER finishing training on the current data batch.
        It samples up to n_samples points and accumulates the squared
        gradient of the loss w.r.t. each parameter.

        Args:
            model    : the PyTorch model just trained
            X        : input tensor (batch, seq_len, features)
            loss_fn  : callable(output) → scalar loss  (e.g. BCELoss on direction)
            n_samples: how many samples to use for FIM estimation
        """
        model.eval()
        new_fisher: Dict[str, torch.Tensor] = {}

        # Initialise accumulators
        for name, param in model.named_parameters():
            if param.requires_grad:
                new_fisher[name] = torch.zeros_like(param.data)

        # Subsample for efficiency
        n = min(len(X), n_samples)
        indices = torch.randperm(len(X))[:n]
        X_sub = X[indices].to(_DEVICE)

        for i in range(n):
            model.zero_grad()
            x_i = X_sub[i:i+1]
            try:
                out = model(x_i)
                loss = loss_fn(out)
                loss.backward()
                for name, param in model.named_parameters():
                    if param.requires_grad and param.grad is not None:
                        new_fisher[name] += param.grad.data.pow(2)
            except Exception as _e:
                log.debug(f"EWC Fisher sample error: {_e}")

        # Average over samples
        for name in new_fisher:
            new_fisher[name] /= max(n, 1)

        # Online accumulation: combine with previous task Fisher (running average)
        with self._lock:
            if self._n_tasks == 0:
                self._fisher = {k: v.clone() for k, v in new_fisher.items()}
            else:
                for name in new_fisher:
                    if name in self._fisher:
                        # Running average across tasks
                        t = self._n_tasks
                        self._fisher[name] = (self._fisher[name] * t + new_fisher[name]) / (t + 1)
                    else:
                        self._fisher[name] = new_fisher[name].clone()

            # Store optimal parameters (anchor)
            self._optimal = {name: param.data.clone()
                             for name, param in model.named_parameters()
                             if param.requires_grad}
            self._n_tasks += 1

        log.info(f"EWC: registered task {self._n_tasks} — "
                 f"Fisher computed on {n} samples, "
                 f"{len(new_fisher)} param tensors")

    def penalty(self, model: nn.Module) -> torch.Tensor:
        """
        Compute the EWC regularisation penalty.

        Returns: scalar tensor = (λ/2) · Σ F_i · (θ_i − θ*_i)²
        Add this to your main loss before calling loss.backward().
        Returns zero if no tasks have been registered yet.
        """
        if self._n_tasks == 0:
            return torch.tensor(0.0, device=_DEVICE)

        loss = torch.tensor(0.0, device=_DEVICE)
        with self._lock:
            for name, param in model.named_parameters():
                if param.requires_grad and name in self._fisher and name in self._optimal:
                    fisher  = self._fisher[name].to(_DEVICE)
                    optimal = self._optimal[name].to(_DEVICE)
                    loss   += (fisher * (param - optimal).pow(2)).sum()

        return (self._lambda / 2.0) * loss

    def save(self, path: str) -> None:
        """Persist Fisher info and optimal params to disk."""
        try:
            import joblib
            joblib.dump({
                "fisher":   {k: v.cpu() for k, v in self._fisher.items()},
                "optimal":  {k: v.cpu() for k, v in self._optimal.items()},
                "n_tasks":  self._n_tasks,
                "lambda":   self._lambda,
            }, path)
            log.info(f"EWC state saved → {path}")
        except Exception as _e:
            log.debug(f"EWC save error: {_e}")

    def load(self, path: str) -> bool:
        """Restore Fisher info and optimal params from disk."""
        try:
            import joblib
            data = joblib.load(path)
            with self._lock:
                self._fisher   = {k: v for k, v in data["fisher"].items()}
                self._optimal  = {k: v for k, v in data["optimal"].items()}
                self._n_tasks  = data.get("n_tasks", 1)
                self._lambda   = data.get("lambda", self._lambda)
            log.info(f"EWC state loaded from {path} — {self._n_tasks} tasks")
            return True
        except Exception:
            return False

    @property
    def is_registered(self) -> bool:
        return self._n_tasks > 0
