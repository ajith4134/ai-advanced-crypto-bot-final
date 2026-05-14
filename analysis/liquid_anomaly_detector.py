"""
Liquid Neural Network (LNN) — Anomaly Detector
================================================
Based on: "Liquid Time-Constant Networks" (Hasani et al., MIT CSAIL, 2021)
Applied:  "Liquidt: Stock Market Analysis using LTC Networks" (Springer IT 2023)
          "Anomaly Detection using Liquid Neural Networks" (Umu.diva-portal)

WHAT IS A LIQUID NEURAL NETWORK?
──────────────────────────────────
Standard RNNs (LSTM, GRU) use DISCRETE time steps with fixed gating.
They assume your data arrives at uniform intervals — wrong for crypto tick data
where some seconds have 50 trades and others have 0.

Liquid Time-Constant (LTC) neurons use CONTINUOUS-TIME ODE dynamics:

    dh/dt = -h/τ(x,t)  +  f(x, h, t)

Where τ(x,t) is an INPUT-DEPENDENT time constant:
  τ(x) = τ₀ · sigmoid(W_τ · x + b_τ)

This means:
  - During volatile, fast-moving markets → τ becomes small → state changes fast
  - During quiet, ranging markets → τ becomes large → state changes slowly
  - The network "flows" at the natural speed of the market

WHY USE LNN FOR ANOMALY DETECTION?
────────────────────────────────────
Anomalies in crypto trading: wash trading, spoofing, flash crashes, stop hunts,
whale accumulation, exchange manipulation.

These events share a key signature: the PATTERN of trades is temporally unusual.
Normal trading has certain statistical rhythms. Anomalies violate those rhythms.

LNNs are particularly good at this because:
1. They handle IRREGULAR TIME INTERVALS naturally (no padding needed)
2. The ODE state captures the "expected rhythm" of the market
3. Large deviation between ODE-predicted state and actual state = anomaly

IMPLEMENTATION
───────────────
Pure PyTorch. No external LTC library required.
Simplified Euler discretization of the ODE (stable for dt ≈ 0.01-1.0s).

Architecture:
    Features at time t → LTCCell (hidden=32) → anomaly head → score [0,1]
    Trained in online fashion on recent OHLCV windows.
    Anomaly = reconstruction error > rolling 95th percentile threshold.

DATA FLOW
──────────
Source: OHLCV bars (primary timeframe, rolling 60-bar window)
Output: anomaly_score [0,1] → features.py feature vector (1 dimension)
        anomaly_gate  [bool] → paper_trader/_evaluate_symbol() — high anomaly blocks trade
Retrain: self-supervised (no labels needed) — trains to reconstruct normal market patterns
"""
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
from typing import Dict, Optional, Deque
from collections import deque
import threading
import time

from core.logger import get_logger

log = get_logger("liquid_anomaly")

_DEVICE    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_SAVE_PATH = Path("storage/models/liquid_anomaly.pt")
_SAVE_PATH.parent.mkdir(parents=True, exist_ok=True)


# ── LTC Cell ──────────────────────────────────────────────────────────────────

class LTCCell(nn.Module):
    """
    Single Liquid Time-Constant cell.

    Computes one step of the ODE:
        τ(x) = τ_min + (τ_max - τ_min) · sigmoid(W_τ · x + b_τ)
        A(x,h) = tanh(W_h · h + W_x · x + b)
        dh = (A - h) / τ  · dt
        h_new = h + dh

    Euler discretization with dt normalised to [0,1].
    """

    def __init__(self, input_size: int, hidden_size: int,
                 tau_min: float = 0.01, tau_max: float = 2.0):
        super().__init__()
        self.hidden_size = hidden_size
        self.tau_min     = tau_min
        self.tau_max     = tau_max

        # Input + recurrent projections
        self.W_x  = nn.Linear(input_size,  hidden_size, bias=True)
        self.W_h  = nn.Linear(hidden_size, hidden_size, bias=False)

        # Time-constant gate (input-dependent τ)
        self.W_tau = nn.Linear(input_size, hidden_size, bias=True)

        # Layer norm for stability
        self.norm = nn.LayerNorm(hidden_size)

    def forward(self, x: torch.Tensor, h: torch.Tensor,
                dt: float = 1.0) -> torch.Tensor:
        """
        x  : (batch, input_size)
        h  : (batch, hidden_size) — current state
        dt : elapsed time since last step (normalised)

        Returns h_new: (batch, hidden_size)
        """
        # Compute input-dependent time constant
        tau = self.tau_min + (self.tau_max - self.tau_min) * torch.sigmoid(
            self.W_tau(x))   # (batch, hidden)

        # Target activation (where state is "pulled" towards)
        A = torch.tanh(self.W_x(x) + self.W_h(h))   # (batch, hidden)

        # Euler ODE step: dh = (A - h) / tau * dt
        dh    = (A - h) / (tau + 1e-8) * dt
        h_new = h + dh
        h_new = self.norm(h_new)
        return h_new


# ── Liquid Autoencoder for Anomaly Detection ──────────────────────────────────

class LiquidAutoencoder(nn.Module):
    """
    LTC-based autoencoder:
        Encoder: 3 LTC steps over rolling window → compressed state
        Decoder: linear projection → reconstruct last input features
    Anomaly score = reconstruction error
    """

    def __init__(self, input_size: int, hidden_size: int = 32):
        super().__init__()
        self.hidden_size = hidden_size
        self.encoder     = LTCCell(input_size, hidden_size)
        self.decoder     = nn.Linear(hidden_size, input_size)

    def forward(self, x_seq: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        x_seq: (batch, seq_len, input_size)
        Returns: reconstructed last frame + hidden state
        """
        batch = x_seq.shape[0]
        h = torch.zeros(batch, self.hidden_size, device=x_seq.device)

        # Encode by rolling through sequence
        for t in range(x_seq.shape[1]):
            h = self.encoder(x_seq[:, t, :], h, dt=1.0)

        # Decode: reconstruct the last observed frame
        recon = self.decoder(h)   # (batch, input_size)
        return {"hidden": h, "reconstruction": recon}


# ── LiquidAnomalyDetector ─────────────────────────────────────────────────────

class LiquidAnomalyDetector:
    """
    Trains an LTC autoencoder on normal market OHLCV patterns.
    Anomaly score = reconstruction error relative to rolling 95th-percentile baseline.

    Self-supervised: no labels needed. Just expose it to normal trading data.
    High score (>0.7) → unusual market behavior → circuit breaker caution mode.
    """

    def __init__(self, input_size: int = 10, hidden_size: int = 32,
                 window: int = 20, anomaly_percentile: float = 95.0):
        self.input_size         = input_size
        self.hidden_size        = hidden_size
        self.window             = window
        self.anomaly_percentile = anomaly_percentile

        self.model    = LiquidAutoencoder(input_size, hidden_size).to(_DEVICE)
        self.optimizer = optim.Adam(self.model.parameters(), lr=1e-3)
        self.loss_fn  = nn.MSELoss()

        self.is_trained = False
        # Rolling error buffer to compute dynamic threshold
        self._error_buf: Deque[float] = deque(maxlen=500)
        self._threshold = 1.0          # updated after each prediction
        self._lock      = threading.Lock()

    # ── Feature extraction ────────────────────────────────────────────────────

    @staticmethod
    def extract_features(df) -> Optional[np.ndarray]:
        """
        Extract 10 normalised features from an OHLCV DataFrame.
        Returns (seq_len, 10) float32 array or None if df too short.
        """
        if df is None or len(df) < 5:
            return None

        close  = df["close"].values.astype(float)
        high   = df["high"].values.astype(float)
        low    = df["low"].values.astype(float)
        volume = df["volume"].values.astype(float)

        # Normalise: z-score each feature over the window
        def _znorm(arr):
            std = arr.std() + 1e-10
            return (arr - arr.mean()) / std

        ret    = np.diff(close, prepend=close[0]) / (close + 1e-10)
        hl_rng = (high - low) / (close + 1e-10)
        vol_r  = volume / (volume.mean() + 1e-10)
        body   = np.abs(close - df["open"].values.astype(float)) / (hl_rng + 1e-10)
        upper  = (high - np.maximum(close, df["open"].values.astype(float))) / (hl_rng + 1e-10)
        lower  = (np.minimum(close, df["open"].values.astype(float)) - low) / (hl_rng + 1e-10)

        # Rolling std (volatility context)
        roll_std = np.array([ret[max(0, i-5):i+1].std() for i in range(len(ret))])

        feats = np.column_stack([
            _znorm(ret),
            _znorm(hl_rng),
            _znorm(vol_r),
            _znorm(body.clip(0, 1)),
            _znorm(upper.clip(0, 1)),
            _znorm(lower.clip(0, 1)),
            _znorm(roll_std),
            # Lag features
            np.roll(ret, 1),
            np.roll(ret, 2),
            np.roll(vol_r, 1),
        ])
        return np.nan_to_num(feats, 0.0).astype(np.float32)

    # ── Training ──────────────────────────────────────────────────────────────

    def train_on_window(self, df, n_steps: int = 30) -> float:
        """
        Train on a single window of OHLCV data.
        Runs n_steps gradient steps of self-supervised reconstruction.
        Returns mean training loss.
        """
        feats = self.extract_features(df)
        if feats is None or len(feats) < self.window + 2:
            return 0.0

        self.model.train()
        total_loss = 0.0
        n = 0

        for start in range(0, max(1, len(feats) - self.window), self.window // 2):
            seq = feats[start:start + self.window]
            if len(seq) < self.window:
                break

            x  = torch.tensor(seq, dtype=torch.float32).unsqueeze(0).to(_DEVICE)
            self.optimizer.zero_grad()
            out  = self.model(x)
            # Reconstruct last frame
            loss = self.loss_fn(out["reconstruction"], x[:, -1, :])
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            total_loss += loss.item()
            n += 1

        if n > 0:
            self.is_trained = True
        return total_loss / max(n, 1)

    # ── Inference ─────────────────────────────────────────────────────────────

    def score(self, df) -> Dict[str, float]:
        """
        Compute anomaly score for the latest bar.

        Returns:
            anomaly_score : [0, 1]  — 0 = perfectly normal, 1 = extreme anomaly
            anomaly_gate  : bool    — True if anomaly score exceeds threshold
            recon_error   : raw MSE reconstruction error (for logging)
        """
        if not self.is_trained:
            return {"anomaly_score": 0.0, "anomaly_gate": False, "recon_error": 0.0}

        feats = self.extract_features(df)
        if feats is None or len(feats) < self.window:
            return {"anomaly_score": 0.0, "anomaly_gate": False, "recon_error": 0.0}

        seq = feats[-self.window:]
        x   = torch.tensor(seq, dtype=torch.float32).unsqueeze(0).to(_DEVICE)

        self.model.eval()
        with torch.no_grad():
            out  = self.model(x)
            err  = float(self.loss_fn(out["reconstruction"], x[:, -1, :]).item())

        # Update rolling error buffer
        with self._lock:
            self._error_buf.append(err)
            if len(self._error_buf) >= 20:
                self._threshold = float(
                    np.percentile(list(self._error_buf), self.anomaly_percentile))

        # Normalise: sigmoid of (err - threshold) / threshold
        # score = 0 when err << threshold, score → 1 when err >> threshold
        ratio = err / (self._threshold + 1e-10)
        score = float(np.clip(2.0 / (1.0 + np.exp(-2.0 * (ratio - 1.0))) - 1.0,
                               0.0, 1.0))

        return {
            "anomaly_score": score,
            "anomaly_gate":  score > 0.75,   # block trade if extreme anomaly
            "recon_error":   err,
        }

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self) -> None:
        try:
            torch.save({
                "model_state": self.model.state_dict(),
                "error_buf":   list(self._error_buf),
                "threshold":   self._threshold,
                "input_size":  self.input_size,
                "is_trained":  self.is_trained,
            }, _SAVE_PATH)
        except Exception as _e:
            log.debug(f"LiquidAnomaly save error: {_e}")

    def load(self) -> bool:
        try:
            if not _SAVE_PATH.exists():
                return False
            ckpt = torch.load(_SAVE_PATH, map_location=_DEVICE)
            self.model.load_state_dict(ckpt["model_state"])
            self._error_buf = deque(ckpt.get("error_buf", []), maxlen=500)
            self._threshold = ckpt.get("threshold", 1.0)
            self.is_trained = ckpt.get("is_trained", False)
            log.info("LiquidAnomaly model loaded")
            return True
        except Exception as _e:
            log.debug(f"LiquidAnomaly load error: {_e}")
            return False


# ── Module singleton ──────────────────────────────────────────────────────────

_detector: Optional[LiquidAnomalyDetector] = None
_det_lock  = threading.Lock()


def get_liquid_anomaly_detector() -> LiquidAnomalyDetector:
    """Returns the singleton LiquidAnomalyDetector, loading from disk if available."""
    global _detector
    with _det_lock:
        if _detector is None:
            _detector = LiquidAnomalyDetector(input_size=10, hidden_size=32,
                                               window=20)
            _detector.load()
    return _detector


def train_on_ohlcv(df) -> None:
    """
    Called from trainer.py incremental_update() after each training cycle.
    Trains the LNN autoencoder on the latest OHLCV window (self-supervised, no labels).
    """
    try:
        det  = get_liquid_anomaly_detector()
        loss = det.train_on_window(df, n_steps=20)
        if loss > 0:
            det.save()
            log.info(f"LiquidAnomaly trained — recon_loss={loss:.5f}")
    except Exception as _e:
        log.debug(f"LiquidAnomaly train error: {_e}")


def get_anomaly_score(symbol: str, df) -> Dict[str, float]:
    """Module-level shortcut used by features.py and paper_trader.py."""
    try:
        return get_liquid_anomaly_detector().score(df)
    except Exception as _e:
        log.debug(f"LiquidAnomaly score error [{symbol}]: {_e}")
        return {"anomaly_score": 0.0, "anomaly_gate": False, "recon_error": 0.0}
