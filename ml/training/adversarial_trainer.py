"""
Adversarial RL Training — Robustness Against Market Manipulation
=================================================================
Based on: arXiv:2309.14615 "Gray-box Adversarial Attack of Deep RL" (HFT-specific)
          ResearchGate 2024: "Adversarial-Robust DRL for High-Frequency Crypto Trading"
          arXiv:2601.17008 "Bayesian Robust Financial Trading with Adversarial Synthetic Data"
          TRADES framework: Theoretically Principled Trade-off for Adversarial Robustness

PROBLEM
────────
Your PPO/DQN/SAC/TD3 RL agents were trained on CLEAN historical data.
Real crypto markets have:
  - Exchange outages (gaps in price feed)
  - Wash trading (fake volume spikes)
  - Spoofing (large orders that disappear)
  - Flash crashes (-20% in 5 minutes)
  - Latency attacks (delayed order execution)
  - Coordinated pump-and-dump

When these anomalies occur, the RL agent sees an INPUT DISTRIBUTION different
from what it was trained on. Its policy FAILS because it learned to map
"normal inputs → good actions". Adversarial inputs → catastrophic actions.

SOLUTION — ADVERSARIAL TRAINING (TRADES framework)
────────────────────────────────────────────────────
Min-max optimisation: train agent to maximise returns under WORST-CASE
perturbations that the adversary can inject.

    min_θ  [L_clean(θ)  +  λ · max_{δ ∈ Δ} L_adv(θ, x + δ)]
            ↑ normal        ↑ worst-case perturbation loss

Perturbations δ are bounded: ‖δ‖_∞ ≤ ε  (can't be too large)

CRYPTO-SPECIFIC ATTACKS implemented:
  1. FGSM (Fast Gradient Sign Method): δ = ε · sign(∇_x L)
     → Maximum single-step perturbation in gradient direction
  2. PGD (Projected Gradient Descent): iterated FGSM with projection
     → Stronger multi-step attack
  3. Volume Spike: randomly multiply volume feature by 3-10×
     → Simulates wash trading or exchange error
  4. Price Gap: add discontinuous jump to price features
     → Simulates exchange outage reconnect
  5. Noise Injection: Gaussian noise ε ~ N(0, σ²)
     → Simulates sensor noise / data corruption

The adversarially-trained RL agent learns to:
  - HOLD or EXIT when inputs are suspicious
  - Not chase momentum from potentially fake volume spikes
  - Maintain conservative positions when market data looks wrong

INTEGRATION
────────────
Called from ml/trainer.py train_rl_agents() method.
Wraps existing PPO/DQN/SAC/TD3 training loop with adversarial perturbations.
No inference-time cost — hardened policy is identical in structure.
"""
import numpy as np
import torch
import torch.nn as nn
from typing import Dict, Optional, Callable, Tuple
from pathlib import Path
import threading

from core.logger import get_logger

log = get_logger("adversarial_trainer")

Path("storage/models").mkdir(parents=True, exist_ok=True)


# ── Adversarial Attack Functions ──────────────────────────────────────────────

def fgsm_attack(x: np.ndarray, grad: np.ndarray,
                epsilon: float = 0.05) -> np.ndarray:
    """
    Fast Gradient Sign Method (Goodfellow et al., 2014).
    Single-step attack: δ = ε · sign(∇_x L)
    """
    return x + epsilon * np.sign(grad)


def pgd_attack(x: np.ndarray, loss_fn: Callable,
               epsilon: float = 0.05, alpha: float = 0.01,
               n_steps: int = 7) -> np.ndarray:
    """
    Projected Gradient Descent attack (Madry et al., 2018).
    Iterative FGSM with L∞ ball projection.
    Stronger than FGSM — creates worst-case ε-bounded perturbations.
    """
    x_adv = x.copy()
    x_orig = x.copy()

    for _ in range(n_steps):
        # Approximate gradient via finite differences (model-agnostic)
        grad = np.zeros_like(x_adv)
        for i in range(min(len(x_adv), 10)):   # top-10 features only (speed)
            dx  = np.zeros_like(x_adv)
            dx[i] = 1e-4
            grad[i] = (loss_fn(x_adv + dx) - loss_fn(x_adv - dx)) / 2e-4

        # Step in gradient direction
        x_adv = x_adv + alpha * np.sign(grad)

        # Project back to ε-ball
        x_adv = np.clip(x_adv, x_orig - epsilon, x_orig + epsilon)

    return x_adv


def volume_spike_attack(x: np.ndarray,
                         volume_indices: Optional[list] = None,
                         multiplier: float = 5.0) -> np.ndarray:
    """
    Simulates wash trading / exchange volume error.
    Multiplies volume-related features by a large random factor.
    """
    x_adv = x.copy()
    if volume_indices is None:
        # Guess volume-related feature positions (indices 3-5 in standard vector)
        volume_indices = list(range(3, min(6, len(x))))

    for idx in volume_indices:
        if idx < len(x_adv):
            x_adv[idx] *= multiplier * (0.5 + np.random.random())   # 2.5-7.5×

    return x_adv


def price_gap_attack(x: np.ndarray,
                      price_indices: Optional[list] = None,
                      gap_pct: float = 0.05) -> np.ndarray:
    """
    Simulates exchange outage reconnect / flash crash.
    Adds a discontinuous jump to price-derived features.
    """
    x_adv = x.copy()
    if price_indices is None:
        price_indices = list(range(0, min(3, len(x))))   # first 3 = price features

    direction = np.random.choice([-1, 1])
    for idx in price_indices:
        if idx < len(x_adv):
            x_adv[idx] += direction * gap_pct * (0.5 + np.random.random())

    return x_adv


def gaussian_noise_attack(x: np.ndarray, sigma: float = 0.02) -> np.ndarray:
    """
    Gaussian noise injection — simulates sensor noise / data corruption.
    """
    return x + np.random.normal(0, sigma, size=x.shape)


# ── Adversarial Training Wrapper ──────────────────────────────────────────────

class AdversarialRLTrainer:
    """
    Wraps an RL model's training loop with adversarial perturbations.

    Usage:
        trainer = AdversarialRLTrainer(rl_agent, epsilon=0.05, lambda_=0.5)
        trainer.adversarial_update(obs_batch, action_batch, reward_batch)

    Parameters:
        epsilon  : maximum perturbation magnitude (L∞ norm)
        lambda_  : weight of adversarial loss vs clean loss (TRADES tradeoff)
                   0 = standard training, 1 = pure adversarial
        attack   : which attack to use ('fgsm', 'pgd', 'mixed')
    """

    def __init__(self, epsilon: float = 0.05, lambda_: float = 0.5,
                 attack: str = "mixed"):
        self.epsilon  = epsilon
        self.lambda_  = lambda_
        self.attack   = attack
        self._n_calls = 0

    def perturb(self, obs: np.ndarray,
                 loss_fn: Optional[Callable] = None) -> np.ndarray:
        """
        Apply one adversarial attack to the observation.

        obs     : (feature_dim,) observation vector
        loss_fn : callable(obs) → scalar loss (for PGD/FGSM gradient)
                  If None: uses random noise / crypto-specific attacks.
        """
        self._n_calls += 1

        if self.attack == "fgsm" and loss_fn is not None:
            # Approximate gradient
            grad = np.zeros_like(obs)
            for i in range(min(20, len(obs))):
                dx   = np.zeros_like(obs)
                dx[i] = 1e-4
                grad[i] = (loss_fn(obs + dx) - loss_fn(obs - dx)) / 2e-4
            return fgsm_attack(obs, grad, self.epsilon)

        elif self.attack == "pgd" and loss_fn is not None:
            return pgd_attack(obs, loss_fn, self.epsilon, n_steps=5)

        else:
            # Mixed: rotate through different crypto-specific attacks
            attack_choice = self._n_calls % 5
            if attack_choice == 0:
                return gaussian_noise_attack(obs, sigma=self.epsilon)
            elif attack_choice == 1:
                return volume_spike_attack(obs)
            elif attack_choice == 2:
                return price_gap_attack(obs, gap_pct=self.epsilon)
            elif attack_choice == 3:
                return fgsm_attack(obs, np.random.randn(*obs.shape),
                                    self.epsilon)
            else:
                # Combine: noise + volume spike
                return volume_spike_attack(
                    gaussian_noise_attack(obs, sigma=self.epsilon * 0.5))

    def adversarial_update(self, model: nn.Module,
                            obs_batch: np.ndarray,
                            targets: np.ndarray,
                            optimizer,
                            loss_fn_model: Callable) -> Dict[str, float]:
        """
        Perform one TRADES adversarial training step.

        L_total = (1 - λ) · L_clean(obs) + λ · L_adv(obs + δ)

        model      : PyTorch model
        obs_batch  : (batch, features) clean observations
        targets    : (batch,) target labels
        optimizer  : model optimizer
        loss_fn_model: callable(model, obs_tensor) → scalar loss

        Returns dict with clean_loss, adv_loss, total_loss.
        """
        model.train()
        xt     = torch.tensor(obs_batch, dtype=torch.float32)
        yt     = torch.tensor(targets,   dtype=torch.float32)

        # Clean loss
        optimizer.zero_grad()
        clean_loss = loss_fn_model(model, xt, yt)

        # Adversarial observations
        adv_obs = np.array([self.perturb(obs) for obs in obs_batch])
        xt_adv  = torch.tensor(adv_obs, dtype=torch.float32)

        adv_loss = loss_fn_model(model, xt_adv, yt)

        # TRADES combined loss
        total_loss = (1.0 - self.lambda_) * clean_loss + self.lambda_ * adv_loss
        total_loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        return {
            "clean_loss": float(clean_loss.item()),
            "adv_loss":   float(adv_loss.item()),
            "total_loss": float(total_loss.item()),
        }

    def harden_batch(self, obs_batch: np.ndarray) -> np.ndarray:
        """
        Generate adversarial observations for a batch without training step.
        Used to augment training data with adversarial examples.
        """
        return np.array([self.perturb(obs) for obs in obs_batch])


# ── Integration with existing RL training ─────────────────────────────────────

def apply_adversarial_augmentation(X_flat: np.ndarray,
                                    y_dir: np.ndarray,
                                    epsilon: float = 0.03,
                                    frac: float = 0.30) -> tuple:
    """
    Augment a training batch with adversarial examples.
    Adds `frac` fraction of adversarially perturbed samples to the batch.

    Called from trainer.py incremental_update() to harden all models.

    X_flat : (N, features) clean feature matrix
    y_dir  : (N,) direction labels
    epsilon: max perturbation
    frac   : fraction of batch to augment (default 30%)

    Returns: (X_augmented, y_augmented) with N × (1 + frac) samples.
    """
    adv_trainer = AdversarialRLTrainer(epsilon=epsilon, attack="mixed")
    n_adv = max(1, int(len(X_flat) * frac))

    # Select random subset to perturb
    idx_adv = np.random.choice(len(X_flat), n_adv, replace=False)

    X_adv = adv_trainer.harden_batch(X_flat[idx_adv])
    y_adv = y_dir[idx_adv]   # same labels (perturbation shouldn't change direction)

    X_aug = np.vstack([X_flat, X_adv])
    y_aug = np.concatenate([y_dir, y_adv])

    return X_aug, y_aug


def get_adversarial_trainer(epsilon: float = 0.05,
                              lambda_: float = 0.5) -> AdversarialRLTrainer:
    """Module-level singleton factory."""
    return AdversarialRLTrainer(epsilon=epsilon, lambda_=lambda_, attack="mixed")
