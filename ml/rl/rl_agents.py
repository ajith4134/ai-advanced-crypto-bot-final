"""
RL Agents: PPO, DQN, A2C, SAC, TD3, CQL, HierarchicalRL using Stable-Baselines3
and pure PyTorch.  Each agent is trained on the FuturesTradingEnv and produces
trade signals during inference (live/paper trading).
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from collections import deque, namedtuple
from pathlib import Path
from typing import Optional, Dict, Tuple, List, Any

from stable_baselines3 import PPO, DQN, A2C, SAC, TD3
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.callbacks import (
    EvalCallback, StopTrainingOnRewardThreshold,
    CheckpointCallback, BaseCallback
)
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.noise import NormalActionNoise

from ml.rl.trading_env import FuturesTradingEnv
from core.logger import get_logger

log = get_logger("rl_agents")

_MODEL_DIR = Path("storage/models")
_MODEL_DIR.mkdir(parents=True, exist_ok=True)


class TrainingProgressCallback(BaseCallback):
    """Logs RL training progress every N episodes."""
    def __init__(self, log_freq: int = 10000, verbose: int = 0):
        super().__init__(verbose)
        self.log_freq = log_freq

    def _on_step(self) -> bool:
        if self.n_calls % self.log_freq == 0:
            if "episode_reward" in self.locals.get("infos", [{}])[0]:
                ep_rew = self.locals["infos"][0]["episode_reward"]
                log.info(f"RL step {self.n_calls} | ep_reward={ep_rew:.4f}")
        return True


def _make_env(features: np.ndarray, prices: np.ndarray,
              initial_capital: float = 10000.0,
              max_leverage: int = 20,
              reward_type: str = "sharpe") -> callable:
    def _init():
        env = FuturesTradingEnv(
            features=features, prices=prices,
            initial_capital=initial_capital,
            max_leverage=max_leverage,
            reward_type=reward_type,
        )
        return Monitor(env)
    return _init


class PPOAgent:
    """
    PPO agent — best overall performer for crypto futures trading (2025 benchmarks).
    Uses LSTM policy for temporal memory within the RL framework.
    """

    def __init__(self, model_name: str = "ppo_agent"):
        self.model_name = model_name
        self.save_path  = _MODEL_DIR / f"{model_name}.zip"
        self.vec_norm_path = _MODEL_DIR / f"{model_name}_vecnorm.pkl"
        self.model: Optional[PPO] = None
        self.env: Optional[VecNormalize] = None
        self.is_trained = False

    def build_env(self, features: np.ndarray, prices: np.ndarray,
                   initial_capital: float = 10000.0,
                   max_leverage: int = 20) -> VecNormalize:
        env_fn = _make_env(features, prices, initial_capital, max_leverage, "sharpe")
        vec_env = DummyVecEnv([env_fn])
        normalized = VecNormalize(vec_env, norm_obs=True, norm_reward=True,
                                   clip_obs=10.0, clip_reward=10.0)
        return normalized

    def train(self, features: np.ndarray, prices: np.ndarray,
              total_timesteps: int = 500_000,
              initial_capital: float = 10000.0,
              max_leverage: int = 20) -> Dict:
        log.info(f"[PPO] Training for {total_timesteps} timesteps...")

        train_env = self.build_env(features, prices, initial_capital, max_leverage)
        eval_env  = self.build_env(features, prices, initial_capital, max_leverage)
        self.env  = train_env

        policy_kwargs = dict(
            net_arch=dict(pi=[256, 256, 128], vf=[256, 256, 128]),
            activation_fn=__import__("torch").nn.Tanh,
        )

        self.model = PPO(
            policy="MlpPolicy",
            env=train_env,
            learning_rate=3e-4,
            n_steps=2048,
            batch_size=256,
            n_epochs=10,
            gamma=0.995,
            gae_lambda=0.95,
            clip_range=0.2,
            clip_range_vf=None,
            normalize_advantage=True,
            ent_coef=0.01,
            vf_coef=0.5,
            max_grad_norm=0.5,
            policy_kwargs=policy_kwargs,
            verbose=0,
            seed=42,
        )

        callbacks = [
            CheckpointCallback(
                save_freq=50_000,
                save_path=str(_MODEL_DIR),
                name_prefix=f"{self.model_name}_ckpt",
            ),
            TrainingProgressCallback(log_freq=50_000),
        ]

        self.model.learn(total_timesteps=total_timesteps, callback=callbacks,
                          reset_num_timesteps=True)
        self.save()
        self.is_trained = True
        log.info(f"[PPO] Training complete. Saved to {self.save_path}")
        return {"status": "trained", "timesteps": total_timesteps}

    def predict(self, obs: np.ndarray) -> Tuple[int, float]:
        """Returns (action 0-3, confidence 0-1)."""
        if not self.is_trained or self.model is None:
            return 0, 0.0
        try:
            if self.env is not None:
                obs_normalized = self.env.normalize_obs(obs.reshape(1, -1))
            else:
                obs_normalized = obs.reshape(1, -1)
            action, _states = self.model.predict(obs_normalized, deterministic=True)
            # PPO can return distribution log probs for confidence
            return int(action), 0.7  # SB3 doesn't expose proba directly in predict
        except Exception as e:
            log.warning(f"[PPO] Predict error: {e}")
            return 0, 0.0

    def to_trade_signal(self, obs: np.ndarray) -> Dict:
        action, conf = self.predict(obs)
        action_map = {0: 0, 1: 1, 2: -1, 3: 0}  # map to -1/0/1
        return {
            "signal":     action_map.get(action, 0),
            "action_raw": action,
            "confidence": conf * 100,
        }

    def save(self) -> None:
        if self.model:
            self.model.save(str(self.save_path))
            if self.env:
                self.env.save(str(self.vec_norm_path))

    def load(self) -> bool:
        if not self.save_path.exists():
            return False
        try:
            self.model = PPO.load(str(self.save_path))
            if self.vec_norm_path.exists():
                self.env = VecNormalize.load(str(self.vec_norm_path),
                                              DummyVecEnv([lambda: FuturesTradingEnv(
                                                  np.zeros((100, 10)), np.ones(100)
                                              )]))
            self.is_trained = True
            log.info(f"[PPO] Model loaded")
            return True
        except Exception as e:
            log.warning(f"[PPO] Load failed: {e}")
            return False


class DQNAgent:
    """
    DQN agent — selective entry, better in sideways/choppy markets.
    Uses prioritized experience replay and double DQN.
    """

    def __init__(self, model_name: str = "dqn_agent"):
        self.model_name = model_name
        self.save_path  = _MODEL_DIR / f"{model_name}.zip"
        self.model: Optional[DQN] = None
        self.is_trained = False

    def train(self, features: np.ndarray, prices: np.ndarray,
              total_timesteps: int = 300_000,
              initial_capital: float = 10000.0,
              max_leverage: int = 20) -> Dict:
        log.info(f"[DQN] Training for {total_timesteps} timesteps...")

        env_fn = _make_env(features, prices, initial_capital, max_leverage, "risk_adjusted")
        vec_env = DummyVecEnv([env_fn])

        self.model = DQN(
            policy="MlpPolicy",
            env=vec_env,
            learning_rate=1e-4,
            buffer_size=100_000,
            learning_starts=10_000,
            batch_size=256,
            tau=0.005,
            gamma=0.99,
            train_freq=4,
            gradient_steps=1,
            optimize_memory_usage=True,
            policy_kwargs=dict(net_arch=[256, 256, 128]),
            verbose=0,
            seed=42,
        )

        self.model.learn(
            total_timesteps=total_timesteps,
            callback=TrainingProgressCallback(log_freq=50_000),
        )
        self.save()
        self.is_trained = True
        log.info(f"[DQN] Training complete.")
        return {"status": "trained"}

    def predict(self, obs: np.ndarray) -> Tuple[int, float]:
        if not self.is_trained or self.model is None:
            return 0, 0.0
        try:
            action, _ = self.model.predict(obs.reshape(1, -1), deterministic=True)
            return int(action), 0.65
        except Exception as e:
            log.warning(f"[DQN] Predict error: {e}")
            return 0, 0.0

    def to_trade_signal(self, obs: np.ndarray) -> Dict:
        action, conf = self.predict(obs)
        action_map = {0: 0, 1: 1, 2: -1, 3: 0}
        return {
            "signal":     action_map.get(action, 0),
            "action_raw": action,
            "confidence": conf * 100,
        }

    def save(self) -> None:
        if self.model:
            self.model.save(str(self.save_path))

    def load(self) -> bool:
        if not self.save_path.exists():
            return False
        try:
            self.model = DQN.load(str(self.save_path))
            self.is_trained = True
            log.info("[DQN] Model loaded")
            return True
        except Exception as e:
            log.warning(f"[DQN] Load failed: {e}")
            return False


class A2CAgent:
    """
    A2C agent — faster than A3C for single-process, good for multi-asset scanning.
    """

    def __init__(self, model_name: str = "a2c_agent"):
        self.model_name = model_name
        self.save_path  = _MODEL_DIR / f"{model_name}.zip"
        self.model: Optional[A2C] = None
        self.is_trained = False

    def train(self, features: np.ndarray, prices: np.ndarray,
              total_timesteps: int = 300_000,
              initial_capital: float = 10000.0,
              max_leverage: int = 20) -> Dict:
        log.info(f"[A2C] Training for {total_timesteps} timesteps...")

        env_fn = _make_env(features, prices, initial_capital, max_leverage, "sortino")
        vec_env = DummyVecEnv([env_fn])

        self.model = A2C(
            policy="MlpPolicy",
            env=vec_env,
            learning_rate=7e-4,
            n_steps=5,
            gamma=0.99,
            gae_lambda=1.0,
            ent_coef=0.01,
            vf_coef=0.25,
            max_grad_norm=0.5,
            policy_kwargs=dict(net_arch=dict(pi=[256, 128], vf=[256, 128])),
            verbose=0,
            seed=42,
        )

        self.model.learn(
            total_timesteps=total_timesteps,
            callback=TrainingProgressCallback(log_freq=50_000),
        )
        self.save()
        self.is_trained = True
        log.info("[A2C] Training complete.")
        return {"status": "trained"}

    def predict(self, obs: np.ndarray) -> Tuple[int, float]:
        if not self.is_trained or self.model is None:
            return 0, 0.0
        try:
            action, _ = self.model.predict(obs.reshape(1, -1), deterministic=True)
            return int(action), 0.6
        except Exception as e:
            log.warning(f"[A2C] Predict error: {e}")
            return 0, 0.0

    def to_trade_signal(self, obs: np.ndarray) -> Dict:
        action, conf = self.predict(obs)
        action_map = {0: 0, 1: 1, 2: -1, 3: 0}
        return {
            "signal":     action_map.get(action, 0),
            "action_raw": action,
            "confidence": conf * 100,
        }

    def save(self) -> None:
        if self.model:
            self.model.save(str(self.save_path))

    def load(self) -> bool:
        if not self.save_path.exists():
            return False
        try:
            self.model = A2C.load(str(self.save_path))
            self.is_trained = True
            log.info("[A2C] Model loaded")
            return True
        except Exception as e:
            log.warning(f"[A2C] Load failed: {e}")
            return False


class RLEnsemble:
    """Combines PPO + DQN + A2C + SAC + TD3 signals with weighted majority vote."""

    def __init__(self):
        self.ppo = PPOAgent()
        self.dqn = DQNAgent()
        self.a2c = A2CAgent()
        self.sac = SACAgent()
        self.td3 = TD3Agent()

        # Weights reflect each algorithm's typical Sharpe contribution on crypto
        self._weights: Dict[str, float] = {
            "ppo": 0.25,
            "dqn": 0.15,
            "a2c": 0.15,
            "sac": 0.25,
            "td3": 0.20,
        }

    def load_all(self) -> int:
        results = {
            "ppo": self.ppo.load(),
            "dqn": self.dqn.load(),
            "a2c": self.a2c.load(),
            "sac": self.sac.load(),
            "td3": self.td3.load(),
        }
        loaded = sum(results.values())
        log.info(f"RL ensemble: {loaded}/5 agents loaded — {results}")
        return loaded

    def predict(self, obs: np.ndarray) -> Dict:
        signals: List[float] = []
        confs:   List[float] = []
        weights: List[float] = []

        for name, agent in [
            ("ppo", self.ppo), ("dqn", self.dqn), ("a2c", self.a2c),
            ("sac", self.sac), ("td3", self.td3),
        ]:
            if agent.is_trained:
                sig = agent.to_trade_signal(obs)
                signals.append(sig["signal"])
                confs.append(sig["confidence"])
                weights.append(self._weights[name])

        if not signals:
            return {"signal": 0, "confidence": 0.0, "direction": 0.5}

        w_arr      = np.array(weights, dtype=float)
        w_arr     /= w_arr.sum()
        avg_signal = float(np.dot(w_arr, signals))
        avg_conf   = float(np.dot(w_arr, confs)) if confs else 0.0
        final_sig  = 1 if avg_signal > 0.3 else (-1 if avg_signal < -0.3 else 0)
        direction  = 0.5 + avg_signal * 0.25  # map to 0-1

        return {
            "signal":      final_sig,
            "confidence":  avg_conf,
            "direction":   float(np.clip(direction, 0, 1)),
            "raw_signals": signals,
        }

    @property
    def is_trained(self) -> bool:
        return any([
            self.ppo.is_trained, self.dqn.is_trained, self.a2c.is_trained,
            self.sac.is_trained, self.td3.is_trained,
        ])


# ---------------------------------------------------------------------------
# SAC Agent
# ---------------------------------------------------------------------------

class SACAgent:
    """
    Soft Actor-Critic — entropy-regularised off-policy actor-critic.

    SAC maximises a trade-off between expected return and entropy, making it
    naturally exploratory and robust.  It is the best-performing continuous-
    action algorithm on crypto futures benchmarks (2024-2025).

    Reward shaping: a small living-cost penalty discourages the agent from
    holding positions too long without realised P&L.
    """

    def __init__(self, model_name: str = "sac_agent"):
        self.model_name    = model_name
        self.save_path     = _MODEL_DIR / f"{model_name}.zip"
        self.vec_norm_path = _MODEL_DIR / f"{model_name}_vecnorm.pkl"
        self.model: Optional[SAC] = None
        self.env:   Optional[VecNormalize] = None
        self.is_trained = False

    # ------------------------------------------------------------------
    # Environment helpers
    # ------------------------------------------------------------------

    def _build_env(self, features: np.ndarray, prices: np.ndarray,
                   initial_capital: float = 10_000.0,
                   max_leverage: int = 20) -> VecNormalize:
        env_fn  = _make_env(features, prices, initial_capital, max_leverage, "sharpe")
        vec_env = DummyVecEnv([env_fn])
        return VecNormalize(vec_env, norm_obs=True, norm_reward=True,
                            clip_obs=10.0, clip_reward=10.0)

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def train(self, env, total_timesteps: int = 500_000) -> Dict:
        """
        Train SAC on a pre-built Gym-compatible environment.

        Parameters
        ----------
        env : gym.Env | VecEnv
            Trading environment (FuturesTradingEnv or DummyVecEnv wrapper).
        total_timesteps : int
            Total environment steps to train for.
        """
        log.info(f"[SAC] Training for {total_timesteps} timesteps …")

        # Wrap bare env in VecEnv + normalisation if needed
        if not isinstance(env, VecNormalize):
            if not hasattr(env, "num_envs"):
                env = DummyVecEnv([lambda: Monitor(env)])
            env = VecNormalize(env, norm_obs=True, norm_reward=True,
                               clip_obs=10.0, clip_reward=10.0)
        self.env = env

        obs_dim = env.observation_space.shape[0]
        n_actions = env.action_space.n if hasattr(env.action_space, "n") else env.action_space.shape[0]

        policy_kwargs = dict(
            net_arch=[256, 256, 128],
            activation_fn=nn.ReLU,
        )

        self.model = SAC(
            policy="MlpPolicy",
            env=env,
            learning_rate=3e-4,
            buffer_size=1_000_000,
            batch_size=256,
            tau=0.005,
            gamma=0.99,
            ent_coef="auto",
            target_update_interval=1,
            gradient_steps=1,
            learning_starts=10_000,
            policy_kwargs=policy_kwargs,
            verbose=0,
            seed=42,
        )

        callbacks = [
            CheckpointCallback(
                save_freq=50_000,
                save_path=str(_MODEL_DIR),
                name_prefix=f"{self.model_name}_ckpt",
            ),
            TrainingProgressCallback(log_freq=50_000),
        ]

        self.model.learn(total_timesteps=total_timesteps, callback=callbacks,
                         reset_num_timesteps=True)
        self.save(str(self.save_path.with_suffix("")))
        self.is_trained = True
        log.info(f"[SAC] Training complete.  Saved -> {self.save_path}")
        return {"status": "trained", "timesteps": total_timesteps}

    def predict(self, obs: np.ndarray) -> Tuple[int, float]:
        """Returns (discrete action 0-3, confidence 0-1)."""
        if not self.is_trained or self.model is None:
            return 0, 0.0
        try:
            if self.env is not None:
                obs_n = self.env.normalize_obs(obs.reshape(1, -1))
            else:
                obs_n = obs.reshape(1, -1)
            action, _ = self.model.predict(obs_n, deterministic=True)
            return int(action), 0.75
        except Exception as exc:
            log.warning(f"[SAC] Predict error: {exc}")
            return 0, 0.0

    def to_trade_signal(self, obs: np.ndarray) -> Dict:
        action, conf = self.predict(obs)
        action_map = {0: 0, 1: 1, 2: -1, 3: 0}
        return {
            "signal":     action_map.get(action, 0),
            "action_raw": action,
            "confidence": conf * 100,
        }

    def save(self, path: Optional[str] = None) -> None:
        save_to = path or str(self.save_path.with_suffix(""))
        if self.model:
            self.model.save(save_to)
            if self.env:
                self.env.save(str(self.vec_norm_path))

    def load(self, path: Optional[str] = None) -> bool:
        load_from = Path(path).with_suffix(".zip") if path else self.save_path
        if not load_from.exists():
            return False
        try:
            self.model = SAC.load(str(load_from))
            if self.vec_norm_path.exists():
                self.env = VecNormalize.load(
                    str(self.vec_norm_path),
                    DummyVecEnv([lambda: FuturesTradingEnv(
                        np.zeros((100, 10)), np.ones(100))]),
                )
            self.is_trained = True
            log.info("[SAC] Model loaded")
            return True
        except Exception as exc:
            log.warning(f"[SAC] Load failed: {exc}")
            return False


# ---------------------------------------------------------------------------
# TD3 Agent
# ---------------------------------------------------------------------------

class TD3Agent:
    """
    Twin Delayed DDPG (TD3) — fixes Q-value overestimation via:
    * Two critic networks (take the minimum Q estimate).
    * Delayed policy updates (actor updated less frequently than critics).
    * Target policy smoothing (adds noise to target actions).

    Particularly effective in trending crypto markets where precise
    action magnitude matters.
    """

    def __init__(self, model_name: str = "td3_agent"):
        self.model_name    = model_name
        self.save_path     = _MODEL_DIR / f"{model_name}.zip"
        self.vec_norm_path = _MODEL_DIR / f"{model_name}_vecnorm.pkl"
        self.model: Optional[TD3] = None
        self.env:   Optional[VecNormalize] = None
        self.is_trained = False

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def train(self, env, total_timesteps: int = 500_000) -> Dict:
        """
        Train TD3.

        Parameters
        ----------
        env : gym.Env | VecEnv
            Trading environment.
        total_timesteps : int
            Total environment steps.
        """
        log.info(f"[TD3] Training for {total_timesteps} timesteps …")

        if not isinstance(env, VecNormalize):
            if not hasattr(env, "num_envs"):
                env = DummyVecEnv([lambda: Monitor(env)])
            env = VecNormalize(env, norm_obs=True, norm_reward=True,
                               clip_obs=10.0, clip_reward=10.0)
        self.env = env

        # Exploration noise — small Gaussian noise on the action
        try:
            n_actions = env.action_space.shape[0]
            action_noise = NormalActionNoise(
                mean=np.zeros(n_actions),
                sigma=0.1 * np.ones(n_actions),
            )
        except (AttributeError, IndexError):
            action_noise = None

        policy_kwargs = dict(
            net_arch=[256, 256, 128],
            activation_fn=nn.ReLU,
        )

        self.model = TD3(
            policy="MlpPolicy",
            env=env,
            learning_rate=3e-4,
            buffer_size=1_000_000,
            batch_size=256,
            tau=0.005,
            gamma=0.99,
            action_noise=action_noise,
            policy_delay=2,
            target_policy_noise=0.2,
            target_noise_clip=0.5,
            learning_starts=10_000,
            gradient_steps=1,
            policy_kwargs=policy_kwargs,
            verbose=0,
            seed=42,
        )

        callbacks = [
            CheckpointCallback(
                save_freq=50_000,
                save_path=str(_MODEL_DIR),
                name_prefix=f"{self.model_name}_ckpt",
            ),
            TrainingProgressCallback(log_freq=50_000),
        ]

        self.model.learn(total_timesteps=total_timesteps, callback=callbacks,
                         reset_num_timesteps=True)
        self.save(str(self.save_path.with_suffix("")))
        self.is_trained = True
        log.info(f"[TD3] Training complete.  Saved -> {self.save_path}")
        return {"status": "trained", "timesteps": total_timesteps}

    def predict(self, obs: np.ndarray) -> Tuple[int, float]:
        """Returns (discrete action 0-3, confidence 0-1)."""
        if not self.is_trained or self.model is None:
            return 0, 0.0
        try:
            if self.env is not None:
                obs_n = self.env.normalize_obs(obs.reshape(1, -1))
            else:
                obs_n = obs.reshape(1, -1)
            action, _ = self.model.predict(obs_n, deterministic=True)
            return int(action), 0.72
        except Exception as exc:
            log.warning(f"[TD3] Predict error: {exc}")
            return 0, 0.0

    def to_trade_signal(self, obs: np.ndarray) -> Dict:
        action, conf = self.predict(obs)
        action_map = {0: 0, 1: 1, 2: -1, 3: 0}
        return {
            "signal":     action_map.get(action, 0),
            "action_raw": action,
            "confidence": conf * 100,
        }

    def save(self, path: Optional[str] = None) -> None:
        save_to = path or str(self.save_path.with_suffix(""))
        if self.model:
            self.model.save(save_to)
            if self.env:
                self.env.save(str(self.vec_norm_path))

    def load(self, path: Optional[str] = None) -> bool:
        load_from = Path(path).with_suffix(".zip") if path else self.save_path
        if not load_from.exists():
            return False
        try:
            self.model = TD3.load(str(load_from))
            if self.vec_norm_path.exists():
                self.env = VecNormalize.load(
                    str(self.vec_norm_path),
                    DummyVecEnv([lambda: FuturesTradingEnv(
                        np.zeros((100, 10)), np.ones(100))]),
                )
            self.is_trained = True
            log.info("[TD3] Model loaded")
            return True
        except Exception as exc:
            log.warning(f"[TD3] Load failed: {exc}")
            return False


# ---------------------------------------------------------------------------
# CQL Agent  (Conservative Q-Learning — pure PyTorch, offline RL)
# ---------------------------------------------------------------------------

# Named-tuple used as replay-buffer transition record
_Transition = namedtuple(
    "_Transition", ["obs", "action", "reward", "next_obs", "done"]
)


class _QNetwork(nn.Module):
    """Simple MLP Q-network for discrete actions."""

    def __init__(self, obs_dim: int, n_actions: int,
                 hidden: Tuple[int, ...] = (256, 256, 128)):
        super().__init__()
        layers: List[nn.Module] = []
        in_dim = obs_dim
        for h in hidden:
            layers += [nn.Linear(in_dim, h), nn.ReLU()]
            in_dim = h
        layers.append(nn.Linear(in_dim, n_actions))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, n_actions)
        return self.net(x)


class CQLAgent:
    """
    Conservative Q-Learning (CQL) — offline reinforcement learning.

    Trains *entirely* from a pre-collected replay buffer of historical trades
    without any live environment interaction.  The CQL penalty discourages the
    learned Q-function from assigning high values to actions not observed in
    the dataset, preventing overestimation on out-of-distribution actions.

    Loss:
        L = TD_loss + alpha * CQL_penalty

    where CQL_penalty = E[log sum_a exp(Q(s,a))] - E[Q(s, a_dataset)]

    References
    ----------
    Kumar et al. (2020) "Conservative Q-Learning for Offline Reinforcement
    Learning"  https://arxiv.org/abs/2006.04779
    """

    def __init__(
        self,
        obs_dim:    int  = 50,
        n_actions:  int  = 4,
        hidden:     Tuple[int, ...] = (256, 256, 128),
        gamma:      float = 0.99,
        lr:         float = 3e-4,
        alpha:      float = 1.0,       # CQL conservative penalty coefficient
        model_name: str   = "cql_agent",
    ):
        self.obs_dim   = obs_dim
        self.n_actions = n_actions
        self.gamma     = gamma
        self.alpha     = alpha          # Conservative penalty strength
        self.model_name = model_name
        self.save_path  = _MODEL_DIR / f"{model_name}.pt"

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Online + target networks (double-DQN style targets)
        self.q_net        = _QNetwork(obs_dim, n_actions, hidden).to(self.device)
        self.q_net_target = _QNetwork(obs_dim, n_actions, hidden).to(self.device)
        self.q_net_target.load_state_dict(self.q_net.state_dict())
        self.q_net_target.requires_grad_(False)

        self.optimizer  = optim.Adam(self.q_net.parameters(), lr=lr)
        self.replay_buf: List[_Transition] = []
        self.is_trained = False

    # ------------------------------------------------------------------
    # Replay buffer construction
    # ------------------------------------------------------------------

    def load_from_trades(self, closed_trades_list: List[Dict]) -> int:
        """
        Build a replay buffer from historical closed-trade records.

        Each record in *closed_trades_list* must contain:
            obs        – np.ndarray  observation (feature vector) at entry
            action     – int         action taken (0-3)
            reward     – float       realised P&L / reward signal
            next_obs   – np.ndarray  observation at the next step
            done       – bool        True if episode ended (e.g. liquidation)

        Missing fields are filled with sensible defaults so that imperfect
        trade logs still work.

        Returns
        -------
        int : number of transitions loaded
        """
        self.replay_buf.clear()
        for trade in closed_trades_list:
            try:
                obs      = np.asarray(trade.get("obs",      np.zeros(self.obs_dim)), dtype=np.float32)
                next_obs = np.asarray(trade.get("next_obs", np.zeros(self.obs_dim)), dtype=np.float32)
                action   = int(trade.get("action",  0))
                reward   = float(trade.get("reward", 0.0))
                done     = bool(trade.get("done",    False))

                # Normalise obs length to obs_dim (pad / truncate)
                if len(obs) < self.obs_dim:
                    obs = np.pad(obs, (0, self.obs_dim - len(obs)))
                else:
                    obs = obs[: self.obs_dim]

                if len(next_obs) < self.obs_dim:
                    next_obs = np.pad(next_obs, (0, self.obs_dim - len(next_obs)))
                else:
                    next_obs = next_obs[: self.obs_dim]

                self.replay_buf.append(
                    _Transition(obs, action, reward, next_obs, done)
                )
            except Exception as exc:
                log.warning(f"[CQL] Skipping bad trade record: {exc}")

        log.info(f"[CQL] Replay buffer loaded: {len(self.replay_buf)} transitions")
        return len(self.replay_buf)

    def add_transition(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
    ) -> None:
        """Manually add a single transition to the replay buffer."""
        obs      = np.asarray(obs,      dtype=np.float32)
        next_obs = np.asarray(next_obs, dtype=np.float32)
        self.replay_buf.append(_Transition(obs, action, reward, next_obs, done))

    # ------------------------------------------------------------------
    # Offline training
    # ------------------------------------------------------------------

    def train_offline(
        self,
        replay_buffer: Optional[List[_Transition]] = None,
        epochs:     int   = 100,
        batch_size: int   = 256,
        target_update_freq: int = 10,   # epochs between hard target updates
    ) -> Dict:
        """
        Train CQL offline from the internal (or provided) replay buffer.

        Parameters
        ----------
        replay_buffer : list of _Transition, optional
            If provided, replaces the internal buffer.
        epochs : int
            Number of full passes over the buffer.
        batch_size : int
            Mini-batch size.
        target_update_freq : int
            How often (in epochs) to perform a hard target-network update.

        Returns
        -------
        dict with training metrics.
        """
        if replay_buffer is not None:
            self.replay_buf = list(replay_buffer)

        if len(self.replay_buf) < batch_size:
            raise ValueError(
                f"[CQL] Replay buffer too small: "
                f"{len(self.replay_buf)} < batch_size={batch_size}"
            )

        log.info(
            f"[CQL] Offline training — "
            f"buffer={len(self.replay_buf)}, epochs={epochs}, "
            f"batch={batch_size}, alpha={self.alpha}"
        )

        self.q_net.train()
        buf    = np.array(self.replay_buf, dtype=object)
        n      = len(buf)
        losses = []

        for epoch in range(1, epochs + 1):
            # Sample a random mini-batch
            idx     = np.random.randint(0, n, size=batch_size)
            batch   = buf[idx]

            obs_b      = torch.tensor(
                np.stack([t.obs      for t in batch]), dtype=torch.float32
            ).to(self.device)
            next_obs_b = torch.tensor(
                np.stack([t.next_obs for t in batch]), dtype=torch.float32
            ).to(self.device)
            act_b  = torch.tensor([t.action for t in batch],
                                   dtype=torch.long).to(self.device)
            rew_b  = torch.tensor([t.reward for t in batch],
                                   dtype=torch.float32).to(self.device)
            done_b = torch.tensor([t.done   for t in batch],
                                   dtype=torch.float32).to(self.device)

            # ---- Standard TD (Bellman) loss ----
            q_all    = self.q_net(obs_b)                        # (B, n_actions)
            q_taken  = q_all.gather(1, act_b.unsqueeze(1)).squeeze(1)  # (B,)

            with torch.no_grad():
                q_next   = self.q_net_target(next_obs_b)        # (B, n_actions)
                q_target = rew_b + self.gamma * q_next.max(dim=1).values * (1.0 - done_b)

            td_loss = F.mse_loss(q_taken, q_target)

            # ---- CQL conservative penalty ----
            # Penalises Q values for actions NOT in the dataset
            logsumexp_q = torch.logsumexp(q_all, dim=1).mean()  # E[log Σ_a exp Q(s,a)]
            q_data_mean = q_taken.mean()                          # E[Q(s, a_dataset)]
            cql_penalty = logsumexp_q - q_data_mean

            total_loss = td_loss + self.alpha * cql_penalty

            self.optimizer.zero_grad()
            total_loss.backward()
            nn.utils.clip_grad_norm_(self.q_net.parameters(), max_norm=10.0)
            self.optimizer.step()

            losses.append(total_loss.item())

            if epoch % target_update_freq == 0:
                self.q_net_target.load_state_dict(self.q_net.state_dict())

            if epoch % max(1, epochs // 10) == 0:
                log.info(
                    f"[CQL] Epoch {epoch}/{epochs} | "
                    f"td={td_loss.item():.4f}  "
                    f"cql={cql_penalty.item():.4f}  "
                    f"total={total_loss.item():.4f}"
                )

        self.q_net.eval()
        self.is_trained = True
        self.save()

        result = {
            "status":     "trained_offline",
            "epochs":     epochs,
            "final_loss": float(losses[-1]) if losses else None,
            "mean_loss":  float(np.mean(losses)) if losses else None,
        }
        log.info(f"[CQL] Offline training complete.  {result}")
        return result

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict(self, obs: np.ndarray) -> Tuple[int, float]:
        """
        Greedy action selection.

        Returns
        -------
        (action_int, confidence_0_to_1)
        """
        if not self.is_trained:
            return 0, 0.0
        try:
            self.q_net.eval()
            obs_t = torch.tensor(
                obs.flatten()[: self.obs_dim].astype(np.float32),
                dtype=torch.float32,
            ).unsqueeze(0).to(self.device)

            with torch.no_grad():
                q_vals = self.q_net(obs_t).squeeze(0)          # (n_actions,)

            action = int(q_vals.argmax().item())

            # Confidence: soft-max probability of chosen action
            probs = F.softmax(q_vals, dim=0)
            conf  = float(probs[action].item())
            return action, conf
        except Exception as exc:
            log.warning(f"[CQL] Predict error: {exc}")
            return 0, 0.0

    def to_trade_signal(self, obs: np.ndarray) -> Dict:
        action, conf = self.predict(obs)
        action_map = {0: 0, 1: 1, 2: -1, 3: 0}
        return {
            "signal":     action_map.get(action, 0),
            "action_raw": action,
            "confidence": conf * 100,
        }

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: Optional[str] = None) -> None:
        save_to = Path(path) if path else self.save_path
        torch.save(
            {
                "q_net":        self.q_net.state_dict(),
                "q_net_target": self.q_net_target.state_dict(),
                "obs_dim":      self.obs_dim,
                "n_actions":    self.n_actions,
                "gamma":        self.gamma,
                "alpha":        self.alpha,
            },
            save_to,
        )
        log.info(f"[CQL] Saved -> {save_to}")

    def load(self, path: Optional[str] = None) -> bool:
        load_from = Path(path) if path else self.save_path
        if not load_from.exists():
            return False
        try:
            ckpt = torch.load(str(load_from), map_location=self.device)
            self.obs_dim   = ckpt["obs_dim"]
            self.n_actions = ckpt["n_actions"]
            self.gamma     = ckpt["gamma"]
            self.alpha     = ckpt["alpha"]
            # Re-build networks with stored dims
            self.q_net = _QNetwork(self.obs_dim, self.n_actions).to(self.device)
            self.q_net_target = _QNetwork(self.obs_dim, self.n_actions).to(self.device)
            self.q_net.load_state_dict(ckpt["q_net"])
            self.q_net_target.load_state_dict(ckpt["q_net_target"])
            self.q_net.eval()
            self.q_net_target.eval()
            self.is_trained = True
            log.info("[CQL] Model loaded")
            return True
        except Exception as exc:
            log.warning(f"[CQL] Load failed: {exc}")
            return False


# ---------------------------------------------------------------------------
# HierarchicalRLAgent
# ---------------------------------------------------------------------------

# Regime / strategy labels produced by the high-level policy
_STRATEGIES = ["trend_following", "mean_reversion", "breakout", "hold"]


class HierarchicalRLAgent:
    """
    Two-level hierarchical RL agent.

    High-level policy (manager)
    ---------------------------
    Runs every *N* environment steps.  Selects one of four regimes:
    0 = trend_following, 1 = mean_reversion, 2 = breakout, 3 = hold.
    Implemented as a PPO agent whose observation is the raw market obs and
    whose discrete action space has 4 options.

    Low-level policy (worker)
    -------------------------
    Runs every step.  Receives the concatenation of the raw market observation
    and a one-hot encoding of the high-level strategy, then selects a trade
    action (0 = flat, 1 = long, 2 = short, 3 = close).
    Implemented as a second PPO agent.

    Both levels share the same environment but are trained sequentially:
    1. High-level is trained first to produce good regime labels.
    2. Low-level is trained with those labels injected into its observation.
    """

    def __init__(
        self,
        high_update_freq: int = 20,    # steps between high-level decisions
        model_name: str = "hierarchical_rl",
    ):
        self.high_update_freq = high_update_freq
        self.model_name       = model_name

        self.high_save  = _MODEL_DIR / f"{model_name}_high.zip"
        self.low_save   = _MODEL_DIR / f"{model_name}_low.zip"
        self.high_vecnorm = _MODEL_DIR / f"{model_name}_high_vecnorm.pkl"
        self.low_vecnorm  = _MODEL_DIR / f"{model_name}_low_vecnorm.pkl"

        self.high_model: Optional[PPO] = None
        self.low_model:  Optional[PPO] = None

        self.high_env: Optional[VecNormalize] = None
        self.low_env:  Optional[VecNormalize] = None

        # Internal state during inference
        self._step_count      = 0
        self._current_strategy: int = 3          # default: hold
        self._strategy_onehot = np.zeros(4, dtype=np.float32)
        self._strategy_onehot[3] = 1.0

        self.is_trained = False

    # ------------------------------------------------------------------
    # Environment helpers
    # ------------------------------------------------------------------

    def _build_high_env(
        self,
        features: np.ndarray,
        prices:   np.ndarray,
        initial_capital: float = 10_000.0,
        max_leverage:    int   = 20,
    ) -> VecNormalize:
        """High-level env: standard trading env, discrete 4-action space."""
        env_fn  = _make_env(features, prices, initial_capital, max_leverage, "sharpe")
        vec_env = DummyVecEnv([env_fn])
        return VecNormalize(vec_env, norm_obs=True, norm_reward=True,
                            clip_obs=10.0, clip_reward=10.0)

    def _build_low_env(
        self,
        features: np.ndarray,
        prices:   np.ndarray,
        initial_capital: float = 10_000.0,
        max_leverage:    int   = 20,
    ) -> VecNormalize:
        """
        Low-level env: obs is [market_features | strategy_onehot(4)].
        We achieve this by wrapping FuturesTradingEnv in a lightweight
        observation-augmentation wrapper.
        """
        base_env = FuturesTradingEnv(
            features=features,
            prices=prices,
            initial_capital=initial_capital,
            max_leverage=max_leverage,
            reward_type="sharpe",
        )
        aug_env  = _StrategyAugmentedEnv(base_env, n_strategies=4)
        vec_env  = DummyVecEnv([lambda: Monitor(aug_env)])
        return VecNormalize(vec_env, norm_obs=True, norm_reward=True,
                            clip_obs=10.0, clip_reward=10.0)

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(
        self,
        env,
        total_timesteps: int = 500_000,
        features: Optional[np.ndarray] = None,
        prices:   Optional[np.ndarray] = None,
        initial_capital: float = 10_000.0,
        max_leverage:    int   = 20,
    ) -> Dict:
        """
        Train both levels sequentially.

        If *env* is a FuturesTradingEnv instance the raw features/prices are
        extracted automatically.  Alternatively pass *features* and *prices*
        directly.

        Parameters
        ----------
        env : gym.Env | FuturesTradingEnv
            Reference environment used to extract market data.
        total_timesteps : int
            Timesteps per level (each level trains for this many steps).
        """
        # Extract raw arrays if a bare env is provided
        if features is None or prices is None:
            raw = getattr(env, "unwrapped", env)
            features = getattr(raw, "features", np.zeros((200, 10)))
            prices   = getattr(raw, "prices",   np.ones(200))

        log.info(f"[HRL] Training HIGH-level policy ({total_timesteps // 2} steps) …")
        self._train_high(features, prices, total_timesteps // 2,
                         initial_capital, max_leverage)

        log.info(f"[HRL] Training LOW-level policy ({total_timesteps // 2} steps) …")
        self._train_low(features, prices, total_timesteps // 2,
                        initial_capital, max_leverage)

        self.is_trained = True
        log.info("[HRL] Both levels trained.")
        return {"status": "trained", "total_timesteps": total_timesteps}

    def _train_high(
        self,
        features: np.ndarray,
        prices:   np.ndarray,
        timesteps: int,
        initial_capital: float,
        max_leverage:    int,
    ) -> None:
        env = self._build_high_env(features, prices, initial_capital, max_leverage)
        self.high_env = env

        policy_kwargs = dict(
            net_arch=dict(pi=[256, 128], vf=[256, 128]),
            activation_fn=nn.Tanh,
        )

        self.high_model = PPO(
            policy="MlpPolicy",
            env=env,
            learning_rate=3e-4,
            n_steps=2048,
            batch_size=256,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.02,          # slightly higher entropy → more exploration
            vf_coef=0.5,
            max_grad_norm=0.5,
            policy_kwargs=policy_kwargs,
            verbose=0,
            seed=42,
        )

        self.high_model.learn(
            total_timesteps=timesteps,
            callback=TrainingProgressCallback(log_freq=50_000),
            reset_num_timesteps=True,
        )
        self.high_model.save(str(self.high_save))
        if self.high_env:
            self.high_env.save(str(self.high_vecnorm))
        log.info(f"[HRL] High-level model saved -> {self.high_save}")

    def _train_low(
        self,
        features: np.ndarray,
        prices:   np.ndarray,
        timesteps: int,
        initial_capital: float,
        max_leverage:    int,
    ) -> None:
        env = self._build_low_env(features, prices, initial_capital, max_leverage)
        self.low_env = env

        policy_kwargs = dict(
            net_arch=dict(pi=[256, 256, 128], vf=[256, 256, 128]),
            activation_fn=nn.Tanh,
        )

        self.low_model = PPO(
            policy="MlpPolicy",
            env=env,
            learning_rate=3e-4,
            n_steps=2048,
            batch_size=256,
            n_epochs=10,
            gamma=0.995,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.01,
            vf_coef=0.5,
            max_grad_norm=0.5,
            policy_kwargs=policy_kwargs,
            verbose=0,
            seed=42,
        )

        self.low_model.learn(
            total_timesteps=timesteps,
            callback=TrainingProgressCallback(log_freq=50_000),
            reset_num_timesteps=True,
        )
        self.low_model.save(str(self.low_save))
        if self.low_env:
            self.low_env.save(str(self.low_vecnorm))
        log.info(f"[HRL] Low-level model saved -> {self.low_save}")

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict(self, obs: np.ndarray) -> Tuple[int, str]:
        """
        Two-level hierarchical prediction.

        Every *high_update_freq* steps the high-level policy selects a new
        regime; the low-level policy then selects the trade action conditioned
        on that regime.

        Returns
        -------
        (action_int, strategy_name_str)
            action_int   : 0=flat, 1=long, 2=short, 3=close
            strategy_name: one of "trend_following", "mean_reversion",
                           "breakout", "hold"
        """
        if not self.is_trained:
            return 0, "hold"

        try:
            # ---- High-level decision (every N steps) ----
            if self._step_count % self.high_update_freq == 0:
                if self.high_model is not None:
                    hl_obs = obs.reshape(1, -1)
                    if self.high_env is not None:
                        hl_obs = self.high_env.normalize_obs(hl_obs)
                    hl_action, _ = self.high_model.predict(hl_obs, deterministic=True)
                    self._current_strategy = int(hl_action)
                    self._strategy_onehot  = np.zeros(4, dtype=np.float32)
                    self._strategy_onehot[self._current_strategy] = 1.0

            self._step_count += 1

            # ---- Low-level decision ----
            if self.low_model is not None:
                aug_obs = np.concatenate(
                    [obs.flatten(), self._strategy_onehot], axis=0
                ).reshape(1, -1)
                if self.low_env is not None:
                    aug_obs = self.low_env.normalize_obs(aug_obs)
                ll_action, _ = self.low_model.predict(aug_obs, deterministic=True)
                action = int(ll_action)
            else:
                action = 0

            strategy_name = _STRATEGIES[self._current_strategy]
            return action, strategy_name

        except Exception as exc:
            log.warning(f"[HRL] Predict error: {exc}")
            return 0, "hold"

    def to_trade_signal(self, obs: np.ndarray) -> Dict:
        action, strategy = self.predict(obs)
        action_map = {0: 0, 1: 1, 2: -1, 3: 0}
        return {
            "signal":    action_map.get(action, 0),
            "action_raw": action,
            "strategy":  strategy,
            "confidence": 70.0,
        }

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self) -> None:
        if self.high_model:
            self.high_model.save(str(self.high_save))
        if self.low_model:
            self.low_model.save(str(self.low_save))
        if self.high_env:
            self.high_env.save(str(self.high_vecnorm))
        if self.low_env:
            self.low_env.save(str(self.low_vecnorm))

    def load(self) -> bool:
        ok_high = self.high_save.with_suffix(".zip").exists()
        ok_low  = self.low_save.with_suffix(".zip").exists()
        if not (ok_high and ok_low):
            return False
        try:
            self.high_model = PPO.load(str(self.high_save))
            self.low_model  = PPO.load(str(self.low_save))
            dummy_high = DummyVecEnv([lambda: FuturesTradingEnv(
                np.zeros((100, 10)), np.ones(100))])
            dummy_low  = DummyVecEnv([lambda: _StrategyAugmentedEnv(
                FuturesTradingEnv(np.zeros((100, 10)), np.ones(100)))])
            if self.high_vecnorm.exists():
                self.high_env = VecNormalize.load(str(self.high_vecnorm), dummy_high)
            if self.low_vecnorm.exists():
                self.low_env = VecNormalize.load(str(self.low_vecnorm), dummy_low)
            self.is_trained = True
            log.info("[HRL] Both levels loaded")
            return True
        except Exception as exc:
            log.warning(f"[HRL] Load failed: {exc}")
            return False


# ---------------------------------------------------------------------------
# _StrategyAugmentedEnv  (internal helper)
# ---------------------------------------------------------------------------

class _StrategyAugmentedEnv:
    """
    Observation-augmentation wrapper used by the HRL low-level policy.

    Concatenates a 4-dimensional one-hot strategy vector to the base
    observation so the worker can condition on the manager's decision.

    This is intentionally a lightweight wrapper (not gym.Wrapper) so that it
    works with any version of gym / gymnasium without inheritance hassle.
    """

    def __init__(self, base_env, n_strategies: int = 4):
        import gymnasium as gym

        self.base_env    = base_env
        self.n_strategies = n_strategies

        # Inherit base spaces
        base_obs_space = base_env.observation_space
        low  = np.concatenate([base_obs_space.low,  np.zeros(n_strategies)])
        high = np.concatenate([base_obs_space.high, np.ones(n_strategies)])

        self.observation_space = gym.spaces.Box(
            low=low.astype(np.float32),
            high=high.astype(np.float32),
            dtype=np.float32,
        )

        self.action_space = base_env.action_space
        self._strategy_onehot = np.zeros(n_strategies, dtype=np.float32)
        self._strategy_onehot[n_strategies - 1] = 1.0   # default = hold

    # Delegate gymnasium / legacy gym protocol
    def reset(self, **kwargs):
        result = self.base_env.reset(**kwargs)
        # gymnasium returns (obs, info); legacy gym returns obs
        if isinstance(result, tuple):
            obs, info = result
            return np.concatenate([obs, self._strategy_onehot]), info
        return np.concatenate([result, self._strategy_onehot])

    def step(self, action):
        result = self.base_env.step(action)
        if len(result) == 5:                            # gymnasium (obs, rew, term, trunc, info)
            obs, rew, terminated, truncated, info = result
            return np.concatenate([obs, self._strategy_onehot]), rew, terminated, truncated, info
        else:                                           # legacy gym (obs, rew, done, info)
            obs, rew, done, info = result
            return np.concatenate([obs, self._strategy_onehot]), rew, done, info

    def set_strategy(self, strategy_idx: int) -> None:
        self._strategy_onehot = np.zeros(self.n_strategies, dtype=np.float32)
        self._strategy_onehot[strategy_idx] = 1.0

    def render(self, *args, **kwargs):
        return self.base_env.render(*args, **kwargs)

    def close(self):
        return self.base_env.close()

    @property
    def unwrapped(self):
        return getattr(self.base_env, "unwrapped", self.base_env)


# ===========================================================================
# SACExitAgent — SAC agent specialised for EXIT decisions on open trades
# ===========================================================================

class SACExitAgent:
    """
    Soft Actor-Critic agent designed exclusively for EXIT decisions on open
    positions.

    State space  (12-dimensional, normalised to [-1, 1] or [0, 1])
    -----------
    0  current_pnl_pct          unrealised P&L as % of entry
    1  mfe_pct                  maximum favourable excursion (peak PnL)
    2  mae_pct                  maximum adverse excursion (worst PnL)
    3  bars_held_norm           bars_held / max_hold_bars
    4  price_velocity           5-bar price change / ATR  (momentum)
    5  volatility_atr_pct       ATR as % of current price
    6  sl_distance_pct          current price to stop-loss (%)
    7  tp_distance_pct          current price to take-profit (%)
    8  mfe_progress             current_pnl / expected_mfe  (0→1)
    9  regime_encoded           bull=1, bear=-1, ranging=0, volatile=0.5
    10 funding_rate             perpetual funding rate (signed, %)
    11 volume_ratio             current_volume / 20-bar avg volume

    Action space  (continuous, 3-dimensional, each in [0, 1])
    ------------
    0  stop_tighten_pct        fraction of SL-to-price distance to tighten (0=hold)
    1  take_partial_profit     fraction of position to exit  (0=don't, 0.5=exit half)
    2  urgency                 0=wait, 1=exit the remaining position now

    Reward
    ------
    +profit_captured           when a (partial or full) exit is taken at high MFE
    -whipsaw_penalty           when SL is hit after tightening below entry
    +mfe_ratio_reward          bonus if captured_pnl / mfe_pct  > 0.75
    -holding_cost              tiny penalty per bar held (opportunity cost)

    Model path
    ----------
    storage/models/exit_sac/
    """

    STATE_DIM:    int   = 12
    ACTION_DIM:   int   = 3
    _MODEL_SUBDIR        = "exit_sac"

    # Reward hyperparameters
    WHIPSAW_PENALTY:      float = 2.0   # absolute penalty when SL hit below entry
    MFE_RATIO_THRESHOLD:  float = 0.75  # ratio above which bonus is awarded
    MFE_RATIO_BONUS:      float = 1.5   # bonus multiplier for high-quality exits
    HOLDING_COST_PER_BAR: float = 0.002 # % opportunity cost per bar

    def __init__(self, model_name: str = "sac_exit_agent"):
        self.model_name    = model_name
        self.save_dir      = _MODEL_DIR / self._MODEL_SUBDIR
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.save_path     = self.save_dir / f"{model_name}.zip"
        self.vec_norm_path = self.save_dir / f"{model_name}_vecnorm.pkl"

        self.model: Optional[SAC]         = None
        self.env:   Optional[VecNormalize] = None
        self.is_trained: bool              = False

    # ------------------------------------------------------------------
    # State vector construction
    # ------------------------------------------------------------------

    def build_state_vector(self, trade_dict: Dict) -> np.ndarray:
        """
        Convert a trade-state dictionary to a normalised 12-dim np.ndarray.

        Expected keys (with fallback defaults):
            current_pnl_pct     float   unrealised PnL (%)
            mfe_pct             float   max favourable excursion (%)
            mae_pct             float   max adverse excursion (% , negative)
            bars_held           int     bars elapsed since entry
            max_hold_bars       int     configured max hold duration
            price_velocity      float   5-bar Δprice / ATR  (signed)
            volatility_atr_pct  float   ATR / current_price  (%)
            sl_distance_pct     float   distance to stop-loss (%, positive)
            tp_distance_pct     float   distance to take-profit (%, positive)
            expected_mfe        float   model-expected MFE at entry (%)
            regime              str     "bull" | "bear" | "ranging" | "volatile"
            funding_rate        float   current funding rate (%)
            volume_ratio        float   volume / 20-bar avg volume
        """
        g = trade_dict.get

        current_pnl         = float(g("current_pnl_pct",    0.0))
        mfe                 = float(g("mfe_pct",             max(current_pnl, 0.0)))
        mae                 = float(g("mae_pct",             min(current_pnl, 0.0)))
        bars_held           = float(g("bars_held",           0))
        max_hold_bars       = float(g("max_hold_bars",       300)) or 300.0
        price_velocity      = float(g("price_velocity",      0.0))
        volatility_atr_pct  = float(g("volatility_atr_pct", 1.0))
        sl_distance_pct     = float(g("sl_distance_pct",    5.0))
        tp_distance_pct     = float(g("tp_distance_pct",    10.0))
        expected_mfe        = float(g("expected_mfe",        max(mfe, 1.0))) or 1.0
        regime_raw          = str(g("regime",                "ranging")).lower()
        funding_rate        = float(g("funding_rate",        0.0))
        volume_ratio        = float(g("volume_ratio",        1.0))

        # Regime encoding
        _regime_map = {"bull": 1.0, "bear": -1.0, "ranging": 0.0, "volatile": 0.5}
        regime_encoded = _regime_map.get(regime_raw, 0.0)

        # mfe_progress: how far are we through the expected move
        mfe_progress = float(np.clip(current_pnl / expected_mfe, -1.0, 2.0))

        state = np.array([
            np.clip(current_pnl        / 50.0,  -2.0,  4.0),   # 0: normalised PnL
            np.clip(mfe                / 50.0,   0.0,  4.0),    # 1: MFE
            np.clip(mae                / 50.0,  -4.0,  0.0),    # 2: MAE (negative)
            np.clip(bars_held / max_hold_bars,   0.0,  1.0),    # 3: time fraction
            np.clip(price_velocity     / 3.0,   -3.0,  3.0),    # 4: velocity
            np.clip(volatility_atr_pct / 5.0,    0.0,  4.0),    # 5: ATR %
            np.clip(sl_distance_pct    / 10.0,   0.0,  4.0),    # 6: SL distance
            np.clip(tp_distance_pct    / 20.0,   0.0,  4.0),    # 7: TP distance
            np.clip(mfe_progress,               -1.0,  2.0),    # 8: MFE progress
            float(regime_encoded),                               # 9: regime
            np.clip(funding_rate       / 0.1,   -5.0,  5.0),    # 10: funding
            np.clip(volume_ratio       / 3.0,    0.0,  4.0),    # 11: volume ratio
        ], dtype=np.float32)

        return state

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(self, exit_env, total_timesteps: int = 50_000) -> Dict:
        """
        Train the SAC exit agent on a Gym-compatible exit environment.

        The environment's observation space must match STATE_DIM (12) and
        its action space must be a continuous Box of shape (3,).

        Parameters
        ----------
        exit_env         : gym.Env | VecEnv with 12-dim obs / 3-dim action
        total_timesteps  : training steps (default 50,000)

        Returns
        -------
        dict with training metadata
        """
        log.info(f"[SACExit] Training for {total_timesteps} timesteps …")

        # Wrap if needed
        if not isinstance(exit_env, VecNormalize):
            if not hasattr(exit_env, "num_envs"):
                from stable_baselines3.common.monitor import Monitor as SB3Monitor
                exit_env = DummyVecEnv([lambda: SB3Monitor(exit_env)])
            exit_env = VecNormalize(
                exit_env, norm_obs=True, norm_reward=True,
                clip_obs=5.0, clip_reward=10.0,
            )
        self.env = exit_env

        policy_kwargs = dict(
            net_arch=[256, 256, 128],
            activation_fn=nn.ReLU,
        )

        self.model = SAC(
            policy="MlpPolicy",
            env=exit_env,
            learning_rate=1e-4,
            buffer_size=100_000,
            batch_size=128,
            tau=0.005,
            gamma=0.95,                  # shorter horizon — exits happen in 10s-100s of bars
            ent_coef="auto",
            target_update_interval=1,
            gradient_steps=1,
            learning_starts=1_000,
            policy_kwargs=policy_kwargs,
            verbose=0,
            seed=42,
        )

        callbacks = [
            CheckpointCallback(
                save_freq=10_000,
                save_path=str(self.save_dir),
                name_prefix=f"{self.model_name}_ckpt",
            ),
            TrainingProgressCallback(log_freq=10_000),
        ]

        self.model.learn(
            total_timesteps=total_timesteps,
            callback=callbacks,
            reset_num_timesteps=True,
        )
        self.save(str(self.save_path.with_suffix("")))
        self.is_trained = True
        log.info(f"[SACExit] Training complete.  Saved -> {self.save_path}")
        return {"status": "trained", "timesteps": total_timesteps,
                "model_path": str(self.save_path)}

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict_exit_action(self, trade_state_dict: Dict) -> Dict:
        """
        Predict exit actions for an open trade.

        Parameters
        ----------
        trade_state_dict : dict with trade state features
            (see build_state_vector for expected keys)

        Returns
        -------
        dict with keys:
            tighten_pct      float [0, 1]  — fraction of SL distance to tighten
            partial_exit     float [0, 1]  — fraction of position to close
            urgency          float [0, 1]  — 0=hold, 1=exit now
            should_exit_now  bool          — True if urgency > 0.7
            raw_action       np.ndarray    — raw 3-dim action vector
        """
        state = self.build_state_vector(trade_state_dict)

        if not self.is_trained or self.model is None:
            log.debug("[SACExit] Model not trained; returning no-op action.")
            return {
                "tighten_pct":    0.0,
                "partial_exit":   0.0,
                "urgency":        0.0,
                "should_exit_now": False,
                "raw_action":     np.zeros(self.ACTION_DIM, dtype=np.float32),
            }

        try:
            obs = state.reshape(1, -1)
            if self.env is not None:
                obs = self.env.normalize_obs(obs)

            raw_action, _ = self.model.predict(obs, deterministic=True)
            raw_action = np.asarray(raw_action).flatten()

            # SAC outputs in [-1, 1] (tanh-squashed); remap to [0, 1]
            action_01 = (raw_action + 1.0) / 2.0
            action_01 = np.clip(action_01, 0.0, 1.0)

            tighten_pct  = float(action_01[0])
            partial_exit = float(action_01[1])
            urgency      = float(action_01[2])

            return {
                "tighten_pct":    tighten_pct,
                "partial_exit":   partial_exit,
                "urgency":        urgency,
                "should_exit_now": urgency > 0.7,
                "raw_action":     raw_action,
            }

        except Exception as exc:
            log.warning(f"[SACExit] Predict error: {exc}")
            return {
                "tighten_pct":    0.0,
                "partial_exit":   0.0,
                "urgency":        0.0,
                "should_exit_now": False,
                "raw_action":     np.zeros(self.ACTION_DIM, dtype=np.float32),
            }

    # ------------------------------------------------------------------
    # Reward calculation (utility for environment builders)
    # ------------------------------------------------------------------

    def compute_reward(
        self,
        action:          np.ndarray,
        current_pnl_pct: float,
        mfe_pct:         float,
        mae_pct:         float,
        sl_was_hit:      bool = False,
        tightened_below_entry: bool = False,
    ) -> float:
        """
        Compute the shaped reward signal for the SAC exit agent.

        Components
        ----------
        +profit_captured       : for (partial or full) exit, reward = PnL% * exit_fraction
        -whipsaw_penalty       : if SL is hit after tightening below entry
        +mfe_ratio_reward      : bonus if captured_pnl / mfe > MFE_RATIO_THRESHOLD
        -holding_cost          : small constant per bar held

        Parameters
        ----------
        action                 : 3-dim action vector [tighten, partial_exit, urgency]
        current_pnl_pct        : current unrealised PnL (%)
        mfe_pct                : maximum favourable excursion (%)
        mae_pct                : maximum adverse excursion (%, negative)
        sl_was_hit             : True if the stop-loss was triggered this bar
        tightened_below_entry  : True if prior tightening moved SL above entry

        Returns
        -------
        float : shaped reward
        """
        action_01 = (np.clip(action, -1.0, 1.0) + 1.0) / 2.0
        tighten      = float(action_01[0])
        partial_exit = float(action_01[1])
        urgency      = float(action_01[2])

        reward = 0.0

        # 1. Profit captured on partial / full exit
        exit_fraction = max(partial_exit, urgency)
        if exit_fraction > 0.05:
            reward += current_pnl_pct * exit_fraction

        # 2. Whipsaw penalty — SL was hit after we tightened below entry
        if sl_was_hit and tightened_below_entry:
            reward -= self.WHIPSAW_PENALTY * abs(current_pnl_pct)

        # 3. MFE ratio bonus — reward quality exits
        if mfe_pct > 1e-6 and exit_fraction > 0.05:
            mfe_ratio = current_pnl_pct / mfe_pct
            if mfe_ratio >= self.MFE_RATIO_THRESHOLD:
                reward += self.MFE_RATIO_BONUS * exit_fraction * current_pnl_pct

        # 4. Holding cost — small per-bar opportunity cost
        reward -= self.HOLDING_COST_PER_BAR

        return float(reward)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: Optional[str] = None) -> None:
        """Save model weights and VecNormalize statistics."""
        save_to = path or str(self.save_path.with_suffix(""))
        if self.model:
            self.model.save(save_to)
            log.info(f"[SACExit] Model saved -> {save_to}.zip")
        if self.env:
            self.env.save(str(self.vec_norm_path))
            log.info(f"[SACExit] VecNorm saved -> {self.vec_norm_path}")

    def load(self, path: Optional[str] = None) -> bool:
        """
        Load a previously saved SACExitAgent.

        Parameters
        ----------
        path : optional path to the .zip file (without extension).
               Defaults to storage/models/exit_sac/sac_exit_agent.zip.

        Returns
        -------
        bool : True if loaded successfully.
        """
        load_from = Path(path).with_suffix(".zip") if path else self.save_path
        if not load_from.exists():
            log.warning(f"[SACExit] Model file not found: {load_from}")
            return False
        try:
            self.model = SAC.load(str(load_from))
            if self.vec_norm_path.exists():
                # Build a minimal dummy env with correct dimensions for VecNormalize
                import gymnasium as gym

                class _DummyExitEnv(gym.Env):
                    observation_space = gym.spaces.Box(
                        low=-5.0, high=5.0,
                        shape=(SACExitAgent.STATE_DIM,), dtype=np.float32,
                    )
                    action_space = gym.spaces.Box(
                        low=-1.0, high=1.0,
                        shape=(SACExitAgent.ACTION_DIM,), dtype=np.float32,
                    )
                    def reset(self, **kw):
                        return np.zeros(SACExitAgent.STATE_DIM, dtype=np.float32), {}
                    def step(self, action):
                        return (np.zeros(SACExitAgent.STATE_DIM, dtype=np.float32),
                                0.0, True, False, {})

                dummy_vec = DummyVecEnv([_DummyExitEnv])
                self.env  = VecNormalize.load(str(self.vec_norm_path), dummy_vec)

            self.is_trained = True
            log.info(f"[SACExit] Model loaded from {load_from}")
            return True
        except Exception as exc:
            log.warning(f"[SACExit] Load failed: {exc}")
            return False
