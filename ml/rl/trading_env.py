"""
Gymnasium trading environment for RL agents (PPO, DQN, A3C).
Simulates futures trading with leverage, realistic P&L,
transaction costs, and proper reward shaping.

Observation space: feature vector + portfolio state
Action space: {0: hold, 1: long, 2: short, 3: close}
Reward: risk-adjusted return with drawdown penalty
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from typing import Optional, Tuple, Dict, List
import gymnasium as gym
from gymnasium import spaces

from core.logger import get_logger

log = get_logger("trading_env")


class FuturesTradingEnv(gym.Env):
    """
    Futures trading environment.

    Features:
      - Variable leverage (1x to max_leverage)
      - Long and short positions
      - Transaction costs (fee_rate)
      - Slippage simulation
      - Drawdown penalty to discourage large losses
      - Sharpe-based reward shaping
      - Episode termination on capital wipeout
    """

    metadata = {"render_modes": ["human"]}

    def __init__(self, features: np.ndarray, prices: np.ndarray,
                 initial_capital: float = 10000.0,
                 max_leverage: int = 20,
                 fee_rate: float = 0.0004,
                 slippage_pct: float = 0.0002,
                 max_steps: int = 1440,
                 reward_type: str = "sharpe"):
        """
        Args:
            features:  (T, n_features) normalized feature matrix
            prices:    (T,) close prices
            reward_type: "sharpe" | "sortino" | "pnl" | "risk_adjusted"
        """
        super().__init__()
        assert len(features) == len(prices), "features/prices length mismatch"

        self.features       = features.astype(np.float32)
        self.prices         = prices.astype(np.float64)
        self.initial_capital = initial_capital
        self.max_leverage   = max_leverage
        self.fee_rate       = fee_rate
        self.slippage_pct   = slippage_pct
        self.max_steps      = min(max_steps, len(features) - 1)
        self.reward_type    = reward_type

        n_features = features.shape[1]

        # Action: 0=hold, 1=long, 2=short, 3=close_position
        self.action_space = spaces.Discrete(4)

        # Observation: features + portfolio state (6 extra dims)
        # portfolio state: [position_type, leverage, unrealized_pnl_pct,
        #                   portfolio_return, max_drawdown, steps_in_trade]
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(n_features + 6,), dtype=np.float32
        )

        # State
        self._reset_state()

    def _reset_state(self) -> None:
        self.step_idx      = 0
        self.capital       = self.initial_capital
        self.position      = 0          # 0=none, 1=long, -1=short
        self.entry_price   = 0.0
        self.leverage      = 1
        self.position_size = 0.0        # notional
        self.entry_capital = 0.0        # capital allocated to trade
        self.peak_capital  = self.initial_capital
        self.max_drawdown  = 0.0
        self.returns: List[float] = []
        self.steps_in_trade = 0
        self.trade_count   = 0
        self.win_count     = 0

    def reset(self, seed=None, options=None) -> Tuple[np.ndarray, Dict]:
        super().reset(seed=seed)
        self._reset_state()
        obs = self._get_obs()
        return obs, {}

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        assert 0 <= action <= 3

        prev_capital = self.capital
        current_price = float(self.prices[self.step_idx])
        next_price    = float(self.prices[min(self.step_idx + 1, len(self.prices) - 1)])

        reward = 0.0
        trade_info = {}

        # ── Execute action ──────────────────────────────────────────────────
        if action == 3 and self.position != 0:
            reward = self._close_position(current_price)
            trade_info["action"] = "close"

        elif action == 1 and self.position != 1:
            if self.position == -1:
                self._close_position(current_price)  # close short first
            reward += self._open_position(1, current_price)
            trade_info["action"] = "long"

        elif action == 2 and self.position != -1:
            if self.position == 1:
                self._close_position(current_price)  # close long first
            reward += self._open_position(-1, current_price)
            trade_info["action"] = "short"

        else:
            trade_info["action"] = "hold"

        # ── Update unrealized P&L if position open ──────────────────────────
        if self.position != 0:
            upnl_pct = ((next_price - self.entry_price) / self.entry_price
                        * self.position * self.leverage)
            current_equity = self.entry_capital * (1 + upnl_pct)
            equity_change = current_equity - self.entry_capital

            if self.position != 0:
                self.steps_in_trade += 1
                # Small time-in-trade penalty to discourage holding losers
                if upnl_pct < -0.005:
                    reward -= 0.0001 * self.steps_in_trade

        # ── Update peak and drawdown ────────────────────────────────────────
        current_total = self._get_total_equity(next_price)
        if current_total > self.peak_capital:
            self.peak_capital = current_total
        dd = (self.peak_capital - current_total) / max(self.peak_capital, 1)
        self.max_drawdown = max(self.max_drawdown, dd)

        ret = (current_total - prev_capital) / max(prev_capital, 1)
        self.returns.append(ret)

        self.step_idx += 1

        # ── Compute final reward ────────────────────────────────────────────
        reward += self._compute_reward(ret)

        # ── Check termination ───────────────────────────────────────────────
        terminated = False
        if current_total < self.initial_capital * 0.1:
            terminated = True
            reward -= 10.0  # heavy penalty for blowing up

        truncated = self.step_idx >= self.max_steps

        obs = self._get_obs()
        info = {
            "capital":      current_total,
            "position":     self.position,
            "max_drawdown": self.max_drawdown,
            "trade_count":  self.trade_count,
            **trade_info,
        }
        return obs, reward, terminated, truncated, info

    def _open_position(self, direction: int, price: float) -> float:
        leverage = min(self.max_leverage,
                       max(1, int(self.max_leverage * (self.capital / self.initial_capital))))
        position_capital = self.capital * 0.9
        slipped_price = price * (1 + direction * self.slippage_pct)
        fee = position_capital * self.fee_rate * leverage
        self.capital -= fee

        self.position      = direction
        self.leverage      = leverage
        self.entry_price   = slipped_price
        self.entry_capital = position_capital
        self.position_size = position_capital * leverage / slipped_price
        self.steps_in_trade = 0
        return -fee / max(self.capital, 1)  # small immediate cost

    def _close_position(self, price: float) -> float:
        if self.position == 0:
            return 0.0

        slipped_price = price * (1 - self.position * self.slippage_pct)
        pnl_pct = (slipped_price - self.entry_price) / self.entry_price * self.position
        pnl = self.entry_capital * pnl_pct * self.leverage
        fee = self.entry_capital * self.fee_rate * self.leverage

        pnl -= fee
        self.capital = max(0.0, self.capital + pnl)

        won = pnl > 0
        if won:
            self.win_count += 1
        self.trade_count += 1
        self.position      = 0
        self.entry_price   = 0.0
        self.entry_capital = 0.0
        self.position_size = 0.0
        self.steps_in_trade = 0

        return float(pnl_pct * self.leverage)

    def _compute_reward(self, step_return: float) -> float:
        if self.reward_type == "pnl":
            return float(step_return * 100)

        if len(self.returns) < 2:
            return float(step_return * 10)

        recent = self.returns[-min(50, len(self.returns)):]
        mean_r = float(np.mean(recent))
        std_r  = float(np.std(recent)) + 1e-8

        if self.reward_type == "sharpe":
            return float((mean_r / std_r) * 0.1)

        if self.reward_type == "sortino":
            neg = [r for r in recent if r < 0]
            downside = float(np.std(neg)) + 1e-8 if neg else 1e-8
            return float((mean_r / downside) * 0.1)

        # risk_adjusted: penalize drawdown
        dd_penalty = self.max_drawdown * 0.5
        return float((mean_r / std_r) * 0.1 - dd_penalty)

    def _get_total_equity(self, price: float) -> float:
        if self.position == 0:
            return self.capital
        upnl_pct = ((price - self.entry_price) / self.entry_price
                    * self.position * self.leverage)
        return self.capital + self.entry_capital * upnl_pct

    def _get_obs(self) -> np.ndarray:
        feat = self.features[min(self.step_idx, len(self.features) - 1)]
        current_price = float(self.prices[min(self.step_idx, len(self.prices) - 1)])

        upnl_pct = 0.0
        if self.position != 0 and self.entry_price > 0:
            upnl_pct = ((current_price - self.entry_price) / self.entry_price
                        * self.position * self.leverage)

        portfolio_return = (self.capital - self.initial_capital) / self.initial_capital

        portfolio_state = np.array([
            float(self.position),
            float(self.leverage) / self.max_leverage,
            float(upnl_pct),
            float(portfolio_return),
            float(self.max_drawdown),
            float(self.steps_in_trade) / 100.0,
        ], dtype=np.float32)

        obs = np.concatenate([feat, portfolio_state])
        return np.nan_to_num(obs, nan=0.0, posinf=1.0, neginf=-1.0)

    def render(self) -> None:
        equity = self._get_total_equity(float(self.prices[min(self.step_idx, len(self.prices)-1)]))
        log.info(f"Step {self.step_idx} | Capital={equity:.2f} | "
                 f"Pos={self.position} | DD={self.max_drawdown:.3f} | "
                 f"Trades={self.trade_count} | WR={self.win_count/max(self.trade_count,1):.2f}")

    def get_episode_stats(self) -> Dict:
        final_equity = self._get_total_equity(float(self.prices[-1]))
        total_return = (final_equity - self.initial_capital) / self.initial_capital
        returns_arr  = np.array(self.returns)
        sharpe = float(np.mean(returns_arr) / (np.std(returns_arr) + 1e-8) * np.sqrt(252 * 24))
        return {
            "total_return":  float(total_return),
            "final_equity":  float(final_equity),
            "sharpe_ratio":  sharpe,
            "max_drawdown":  float(self.max_drawdown),
            "trade_count":   self.trade_count,
            "win_rate":      float(self.win_count / max(self.trade_count, 1)),
        }
