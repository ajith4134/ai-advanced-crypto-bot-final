"""
Neural ODEs for Crypto Price Dynamics
======================================
(Chen et al., 2018 — "Neural Ordinary Differential Equations")

Why Neural ODEs for crypto trading:
  - LSTM processes data in discrete steps: x[t], x[t+1], x[t+2]...
  - But markets are CONTINUOUS: price changes happen every millisecond
  - Neural ODE models price as: dx/dt = f(x, t; θ)
    where f is a neural network and the solution is a continuous trajectory

  Benefits over LSTM:
    1. Handles irregular time intervals naturally (15m candles vs 1h candles)
    2. Can interpolate between candle closes for tick-level precision
    3. Captures smooth market dynamics (trends, momentum curves)
    4. Constant memory regardless of sequence length
    5. Adjoint method for memory-efficient backprop through time

  The Latent ODE variant:
    - Encodes market history → latent initial state z₀
    - ODE evolves z₀ forward in time: z(t) = z₀ + ∫f(z,t)dt
    - Decoder: z(t) → predicted price, direction, volatility
    - Variational: models UNCERTAINTY in price trajectory

Architecture:
  Encoder (BiLSTM) → z₀ (latent initial state)
      ↓
  ODE Solver: dz/dt = ODEFunc(z, t)    [continuous dynamics]
      ↓
  Decoder → direction, magnitude, vol forecast

Uses torchdiffeq if available, falls back to our Runge-Kutta 4 implementation.
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributions as D
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import threading

from core.logger import get_logger

log = get_logger("neural_ode")

_DEVICE    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_MODEL_DIR = Path("storage/models/neural_ode")
_MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Try torchdiffeq (best ODE solver library for PyTorch)
try:
    from torchdiffeq import odeint, odeint_adjoint
    _TORCHDIFFEQ = True
    log.debug("torchdiffeq available — adjoint ODE solver enabled")
except ImportError:
    _TORCHDIFFEQ = False
    log.debug("torchdiffeq not installed — using built-in RK4 solver")


# ── Built-in ODE Solvers (fallback when torchdiffeq not available) ────────────

def _rk4_step(func, t: torch.Tensor, dt: float,
               y: torch.Tensor) -> torch.Tensor:
    """Single Runge-Kutta 4 step."""
    k1 = func(t,         y)
    k2 = func(t + dt/2,  y + dt/2 * k1)
    k3 = func(t + dt/2,  y + dt/2 * k2)
    k4 = func(t + dt,    y + dt    * k3)
    return y + (dt / 6) * (k1 + 2*k2 + 2*k3 + k4)


def _odeint_rk4(func, y0: torch.Tensor,
                 t: torch.Tensor) -> torch.Tensor:
    """
    Simple RK4 ODE integrator.
    Integrates dy/dt = func(t, y) from t[0] to t[-1].
    Returns trajectory at each time point in t.
    """
    ys = [y0]
    for i in range(len(t) - 1):
        dt = float(t[i+1] - t[i])
        y_next = _rk4_step(func, t[i], dt, ys[-1])
        ys.append(y_next)
    return torch.stack(ys, dim=0)


def _odeint_euler(func, y0: torch.Tensor,
                   t: torch.Tensor) -> torch.Tensor:
    """Simple Euler integrator (faster, less accurate)."""
    ys = [y0]
    for i in range(len(t) - 1):
        dt  = float(t[i+1] - t[i])
        dy  = func(t[i], ys[-1])
        ys.append(ys[-1] + dt * dy)
    return torch.stack(ys, dim=0)


def odeint(func, y0: torch.Tensor, t: torch.Tensor,
            method: str = "rk4") -> torch.Tensor:
    """
    Unified ODE integrator.
    Uses torchdiffeq if available (better), otherwise RK4.
    """
    if _TORCHDIFFEQ:
        try:
            from torchdiffeq import odeint as _odeint_td
            return _odeint_td(func, y0, t, method=method)
        except Exception:
            pass
    if method == "euler":
        return _odeint_euler(func, y0, t)
    return _odeint_rk4(func, y0, t)


# ── ODEFunc — the neural network inside the ODE ───────────────────────────────

class ODEFunc(nn.Module):
    """
    The neural network f(z, t) that defines dz/dt = f(z, t).
    This is the "dynamics function" — learns how the latent market
    state evolves continuously over time.

    Key design choices:
    - Time-aware: includes t as input so it can model non-stationary dynamics
    - Tanh activations keep dynamics bounded (prevents exploding gradients)
    - LayerNorm for stability in continuous dynamics
    """

    def __init__(self, latent_dim: int = 32, hidden_dim: int = 128):
        super().__init__()
        self.latent_dim = latent_dim

        self.net = nn.Sequential(
            nn.Linear(latent_dim + 1, hidden_dim),   # +1 for time input
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, latent_dim),
        )
        # Initialize to small values for stability
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.orthogonal_(p, gain=0.1)

    def forward(self, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """
        dz/dt = f(z, t)
        t: scalar time
        z: (batch, latent_dim) latent state
        """
        # Broadcast time to batch dimension
        if t.dim() == 0:
            t_feat = t.expand(z.shape[0], 1)
        else:
            t_feat = t.view(-1, 1).expand(z.shape[0], 1)

        inp = torch.cat([z, t_feat], dim=-1)
        return self.net(inp)


# ── Latent ODE — full variational model ──────────────────────────────────────

class RecognitionNet(nn.Module):
    """
    Encodes a sequence of observations → initial latent state z₀.
    Uses BiLSTM so it sees the full history before encoding.
    Returns mean and log-variance for variational inference.
    """

    def __init__(self, obs_dim: int, latent_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.lstm = nn.LSTM(obs_dim, hidden_dim, batch_first=True,
                            bidirectional=True, num_layers=2)
        self.mu_net  = nn.Linear(hidden_dim * 2, latent_dim)
        self.std_net = nn.Linear(hidden_dim * 2, latent_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """x: (batch, seq_len, obs_dim) → (mu, log_std) each (batch, latent_dim)"""
        _, (h_n, _) = self.lstm(x)
        # Concatenate forward + backward final hidden states
        h = torch.cat([h_n[-2], h_n[-1]], dim=-1)   # (batch, hidden*2)
        mu      = self.mu_net(h)
        log_std = torch.clamp(self.std_net(h), -5, 2)
        return mu, log_std


class DecoderNet(nn.Module):
    """
    Decodes latent state z(t) → reconstructed observation + prediction heads.
    """

    def __init__(self, latent_dim: int, obs_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.recon   = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, obs_dim),
        )
        self.direction_head = nn.Sequential(
            nn.Linear(latent_dim, 64), nn.SiLU(),
            nn.Linear(64, 1), nn.Sigmoid(),
        )
        self.magnitude_head = nn.Sequential(
            nn.Linear(latent_dim, 64), nn.SiLU(),
            nn.Linear(64, 1),
        )
        self.vol_head = nn.Sequential(
            nn.Linear(latent_dim, 64), nn.SiLU(),
            nn.Linear(64, 1), nn.Softplus(),
        )

    def forward(self, z: torch.Tensor) -> Dict[str, torch.Tensor]:
        return {
            "recon":     self.recon(z),
            "direction": self.direction_head(z).squeeze(-1),
            "magnitude": self.magnitude_head(z).squeeze(-1),
            "vol":       self.vol_head(z).squeeze(-1),
        }


class LatentODE(nn.Module):
    """
    Full Latent ODE model for market dynamics.

    Training:
      1. Encode historical observations → z₀ (variational posterior)
      2. ODE solver evolves z₀ → z(t₁), z(t₂), ..., z(t_future)
      3. Decode z(t_future) → predicted direction, magnitude, vol
      4. Loss = reconstruction + KL divergence + prediction accuracy

    Inference:
      1. Encode recent history → z₀
      2. ODE solver evolves z₀ for H time steps
      3. Decode → direction probability, expected return, uncertainty

    The continuous nature means you can query any time point,
    not just the discrete candle closes.
    """

    def __init__(self, obs_dim: int = 50, latent_dim: int = 32,
                 hidden_dim: int = 128):
        super().__init__()
        self.obs_dim    = obs_dim
        self.latent_dim = latent_dim

        self.recognition = RecognitionNet(obs_dim, latent_dim, hidden_dim)
        self.ode_func    = ODEFunc(latent_dim, hidden_dim)
        self.decoder     = DecoderNet(latent_dim, obs_dim, hidden_dim)

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode sequence → (z0_mean, z0_log_std)."""
        return self.recognition(x)

    def reparameterize(self, mu: torch.Tensor,
                        log_std: torch.Tensor) -> torch.Tensor:
        """Sample z₀ ~ N(mu, std²) using reparameterization trick."""
        if self.training:
            std = torch.exp(log_std)
            eps = torch.randn_like(std)
            return mu + eps * std
        return mu

    def solve_ode(self, z0: torch.Tensor,
                   t: torch.Tensor) -> torch.Tensor:
        """
        Solve dz/dt = f(z, t) from t[0] to t[-1].
        Returns latent trajectory z(t) at each time point.
        z0: (batch, latent_dim)
        t:  (n_steps,) time points
        Returns: (n_steps, batch, latent_dim)
        """
        return odeint(self.ode_func, z0, t, method="rk4")

    def forward(self, x_hist: torch.Tensor,
                 t_future: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        x_hist:   (batch, seq_len, obs_dim) — historical observations
        t_future: (n_steps,)                — future time points to predict
        Returns predictions at each future time point.
        """
        # Encode history → initial latent state
        mu, log_std = self.encode(x_hist)
        z0          = self.reparameterize(mu, log_std)

        # Evolve ODE from t=0 to t_future
        t_all  = torch.cat([torch.zeros(1, device=z0.device), t_future])
        z_traj = self.solve_ode(z0, t_all)   # (n_steps+1, batch, latent)

        # Decode predictions at future time points
        z_future = z_traj[1:]   # skip t=0 (initial state)
        T, B, D  = z_future.shape
        preds    = self.decoder(z_future.reshape(T * B, D))

        return {
            "direction": preds["direction"].reshape(T, B),
            "magnitude": preds["magnitude"].reshape(T, B),
            "vol":       preds["vol"].reshape(T, B),
            "z_traj":    z_traj,
            "z0_mu":     mu,
            "z0_log_std": log_std,
        }

    def predict_at_horizon(self, x_hist: torch.Tensor,
                            horizon: int = 4) -> Dict[str, torch.Tensor]:
        """Convenience: predict at a specific horizon (bars ahead)."""
        t = torch.linspace(0.0, float(horizon), horizon + 1,
                           device=x_hist.device)[1:]
        with torch.no_grad():
            return self.forward(x_hist, t)


# ── NeuralODETrainer ──────────────────────────────────────────────────────────

class NeuralODETrainer:
    """
    Training and inference pipeline for the LatentODE model.
    Handles data preparation, training loop, and prediction interface.
    """

    def __init__(self, obs_dim: int = 50, latent_dim: int = 32,
                 seq_len: int = 60, forecast_horizon: int = 4):
        self.obs_dim   = obs_dim
        self.latent_dim = latent_dim
        self.seq_len   = seq_len
        self.horizon   = forecast_horizon

        self.model     = LatentODE(obs_dim, latent_dim).to(_DEVICE)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-3)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=100)

        self.is_trained = False
        self._train_losses: List[float] = []

    def build_sequences(self, features: np.ndarray,
                         targets: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
        """Build (seq, target) pairs from feature matrix."""
        X_seqs, y_seqs = [], []
        for i in range(self.seq_len, len(features) - self.horizon):
            seq = features[i - self.seq_len:i]
            tgt = targets[i:i + self.horizon]
            X_seqs.append(seq)
            y_seqs.append(tgt)

        X = torch.tensor(np.array(X_seqs), dtype=torch.float32)
        y = torch.tensor(np.array(y_seqs), dtype=torch.float32)
        return X, y

    def train(self, features: np.ndarray, targets: np.ndarray,
               epochs: int = 50, batch_size: int = 32) -> Dict:
        """
        Train the Latent ODE on market data.
        features: (N, obs_dim) normalized feature matrix
        targets:  (N,) forward returns
        """
        # Clip and normalize
        features = np.clip(features, -5, 5).astype(np.float32)
        targets  = np.clip(targets, -0.2, 0.2).astype(np.float32)

        # Pad features to obs_dim
        if features.shape[1] < self.obs_dim:
            pad    = np.zeros((features.shape[0], self.obs_dim - features.shape[1]))
            features = np.hstack([features, pad])
        elif features.shape[1] > self.obs_dim:
            features = features[:, :self.obs_dim]

        X, y = self.build_sequences(features, targets)
        if len(X) < batch_size * 2:
            log.warning(f"NeuralODE: insufficient data ({len(X)} sequences)")
            return {"status": "insufficient_data"}

        # Train/val split
        split  = int(len(X) * 0.85)
        X_tr, y_tr = X[:split].to(_DEVICE), y[:split].to(_DEVICE)
        X_val, y_val = X[split:].to(_DEVICE), y[split:].to(_DEVICE)

        t_future = torch.linspace(0.1, float(self.horizon),
                                   self.horizon, device=_DEVICE)

        best_val_loss = float("inf")
        best_state    = None

        log.info(f"Training NeuralODE: {epochs} epochs, {len(X_tr)} sequences")

        for epoch in range(epochs):
            self.model.train()
            idx     = torch.randperm(len(X_tr))
            ep_loss = 0.0
            n_batches = 0

            for i in range(0, len(X_tr) - batch_size, batch_size):
                batch_X = X_tr[idx[i:i + batch_size]]
                batch_y = y_tr[idx[i:i + batch_size]]

                self.optimizer.zero_grad()

                outputs = self.model(batch_X, t_future)

                # Prediction loss: MSE on magnitude at horizon
                pred_mag = outputs["magnitude"][-1]   # last time step
                pred_dir = outputs["direction"][-1]

                # Direction label: is forward return positive?
                y_last   = batch_y[:, -1]
                dir_label = (y_last > 0).float()

                mag_loss = F.mse_loss(pred_mag, y_last)
                dir_loss = F.binary_cross_entropy(pred_dir, dir_label)

                # KL divergence loss (variational regularization)
                mu, log_std = outputs["z0_mu"], outputs["z0_log_std"]
                kl_loss = -0.5 * torch.mean(
                    1 + 2 * log_std - mu.pow(2) - (2 * log_std).exp())
                kl_loss = torch.clamp(kl_loss, min=0.0)

                loss = mag_loss + 0.5 * dir_loss + 0.01 * kl_loss
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                self.optimizer.step()

                ep_loss += float(loss)
                n_batches += 1

            # Validation
            self.model.eval()
            with torch.no_grad():
                val_out   = self.model(X_val[:batch_size], t_future)
                val_pred  = val_out["magnitude"][-1]
                val_loss  = float(F.mse_loss(val_pred, y_val[:batch_size, -1]))

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state    = {k: v.clone() for k, v in
                                 self.model.state_dict().items()}

            self.scheduler.step()
            avg_loss = ep_loss / max(n_batches, 1)
            self._train_losses.append(avg_loss)

            if (epoch + 1) % 10 == 0:
                log.info(f"  NeuralODE epoch {epoch+1}/{epochs}: "
                         f"loss={avg_loss:.4f} val={val_loss:.4f}")

        if best_state:
            self.model.load_state_dict(best_state)

        self.is_trained = True
        self.save()
        log.info(f"NeuralODE training complete. Best val loss: {best_val_loss:.4f}")
        return {"status": "success", "val_loss": best_val_loss,
                "epochs": epochs, "sequences": len(X_tr)}

    def predict(self, recent_features: np.ndarray) -> Dict:
        """
        Predict direction and magnitude using Neural ODE.
        recent_features: (seq_len, n_features) last N bars of features
        """
        if not self.is_trained:
            return {"direction": 0, "confidence": 0.0,
                    "magnitude": 0.0, "source": "untrained"}

        try:
            feat = np.clip(recent_features, -5, 5).astype(np.float32)
            if feat.shape[1] < self.obs_dim:
                pad  = np.zeros((feat.shape[0], self.obs_dim - feat.shape[1]))
                feat = np.hstack([feat, pad])
            elif feat.shape[1] > self.obs_dim:
                feat = feat[:, :self.obs_dim]

            # Use last seq_len bars
            seq = feat[-self.seq_len:]
            if len(seq) < self.seq_len:
                pad  = np.zeros((self.seq_len - len(seq), self.obs_dim))
                seq  = np.vstack([pad, seq])

            x = torch.tensor(seq, dtype=torch.float32).unsqueeze(0).to(_DEVICE)

            self.model.eval()
            with torch.no_grad():
                out = self.model.predict_at_horizon(x, horizon=self.horizon)

            dir_prob  = float(out["direction"][-1, 0])   # at forecast horizon
            magnitude = float(out["magnitude"][-1, 0])
            vol       = float(out["vol"][-1, 0])

            # Direction and confidence
            direction  = 1 if dir_prob > 0.55 else (-1 if dir_prob < 0.45 else 0)
            confidence = abs(dir_prob - 0.5) * 2   # 0-1

            # Uncertainty: use vol head as proxy for prediction certainty
            uncertainty = float(np.clip(vol, 0, 1))

            return {
                "direction":    direction,
                "direction_prob": dir_prob,
                "confidence":   float(confidence),
                "magnitude":    float(magnitude),
                "uncertainty":  uncertainty,
                "signal":       direction if confidence > 0.3 else 0,
                "source":       "neural_ode",
                # Continuous trajectory — available for MFE prediction
                "trajectory_available": True,
            }
        except Exception as e:
            log.debug(f"NeuralODE predict error: {e}")
            return {"direction": 0, "confidence": 0.0, "source": "error"}

    def predict_price_trajectory(self, recent_features: np.ndarray,
                                  steps: int = 20) -> Optional[np.ndarray]:
        """
        Predict a continuous price trajectory for the next `steps` bars.
        Returns array of shape (steps,) with relative price changes.
        Useful for: visualizing expected price path, setting dynamic SL/TP.
        """
        if not self.is_trained:
            return None
        try:
            feat = np.clip(recent_features[-self.seq_len:], -5, 5).astype(np.float32)
            if feat.shape[1] != self.obs_dim:
                feat = np.pad(feat, ((0,0),(0, max(0, self.obs_dim - feat.shape[1]))))[:, :self.obs_dim]

            x        = torch.tensor(feat, dtype=torch.float32).unsqueeze(0).to(_DEVICE)
            t_future = torch.linspace(0.1, float(steps), steps, device=_DEVICE)

            self.model.eval()
            with torch.no_grad():
                out  = self.model(x, t_future)
                traj = out["magnitude"][:, 0].cpu().numpy()   # (steps,)

            return traj
        except Exception:
            return None

    def save(self, path: Path = _MODEL_DIR) -> None:
        try:
            torch.save({
                "model":       self.model.state_dict(),
                "obs_dim":     self.obs_dim,
                "latent_dim":  self.latent_dim,
                "seq_len":     self.seq_len,
                "horizon":     self.horizon,
                "is_trained":  self.is_trained,
            }, path / "neural_ode.pt")
            log.info("NeuralODE saved")
        except Exception as e:
            log.debug(f"NeuralODE save error: {e}")

    def load(self, path: Path = _MODEL_DIR) -> bool:
        try:
            ckpt = torch.load(path / "neural_ode.pt",
                              map_location=_DEVICE, weights_only=True)
            self.model.load_state_dict(ckpt["model"])
            self.is_trained = ckpt.get("is_trained", False)
            log.info("NeuralODE loaded")
            return True
        except Exception as e:
            log.debug(f"NeuralODE load error: {e}")
            return False


# ── Module singleton ──────────────────────────────────────────────────────────

_ode_trainer:  Optional[NeuralODETrainer] = None
_ode_lock = threading.Lock()


def get_neural_ode_trainer(obs_dim: int = 50) -> NeuralODETrainer:
    global _ode_trainer
    with _ode_lock:
        if _ode_trainer is None:
            _ode_trainer = NeuralODETrainer(obs_dim=obs_dim)
            _ode_trainer.load()
    return _ode_trainer
