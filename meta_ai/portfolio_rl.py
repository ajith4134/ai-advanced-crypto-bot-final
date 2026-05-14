"""
Portfolio-Level RL Agent
==========================
While per-symbol RL agents decide whether to ENTER individual trades,
the Portfolio RL Agent manages ALL OPEN POSITIONS simultaneously.

Per-symbol agents ask: "Should I enter this trade?"
Portfolio RL asks:     "Given everything currently open, what should I do NOW?"

Actions available at every bar:
  - For each open position: HOLD / CLOSE_NOW / TIGHTEN_STOP / MOVE_TP
  - Portfolio-level: HEDGE_BTC / REDUCE_LEVERAGE / PAUSE_NEW_ENTRIES

Why this matters:
  - If BTCUSDT is long and ETHUSDT is long, that's NOT diversification
  - If BTC drops 5%, both lose simultaneously — correlation risk
  - Portfolio RL sees this and can close the lower-confidence position

State: concatenation of all open trade states + portfolio metrics
Reward: portfolio Sharpe improvement after each decision

Architecture: Multi-head attention over open positions (handles variable N)
  + portfolio context → policy for each position + global policy
"""
import time
import threading
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from core.logger import get_logger

log = get_logger("portfolio_rl")

_MODEL_DIR = Path("storage/models/portfolio_rl")
_MODEL_DIR.mkdir(parents=True, exist_ok=True)

_MAX_POSITIONS = 10    # max simultaneous open positions
_TRADE_FEAT_DIM = 12   # features per open trade
_PORTFOLIO_DIM  = 8    # portfolio-level features


@dataclass
class TradeState:
    """Current state of one open trade."""
    symbol:         str
    trade_id:       str
    direction:      int     # 1 or -1
    unrealized_pnl: float   # %
    time_held_bars: int
    distance_to_sl: float   # % from current price
    distance_to_tp: float   # % from current price
    mfe_pct:        float   # max favorable excursion so far
    mae_pct:        float   # max adverse excursion so far
    confidence:     float   # original entry confidence
    regime:         str
    strategy:       str

    def to_features(self) -> np.ndarray:
        regime_enc = {"bull": 0.8, "bear": -0.8, "ranging": 0.0,
                      "high_volatility": 0.5, "unknown": 0.0}
        return np.array([
            self.direction,
            self.unrealized_pnl / 10.0,
            self.time_held_bars / 100.0,
            self.distance_to_sl / 5.0,
            self.distance_to_tp / 5.0,
            self.mfe_pct / 10.0,
            self.mae_pct / 10.0,
            self.confidence / 100.0,
            regime_enc.get(self.regime, 0.0),
            min(self.time_held_bars / 50.0, 1.0),   # age normalised
            float(self.unrealized_pnl > 0),          # is profitable
            float(self.unrealized_pnl > self.mfe_pct * 0.5),  # holding above midpoint
        ], dtype=np.float32)


@dataclass
class PortfolioAction:
    """Decision for one open position."""
    trade_id:    str
    action:      str    # "hold", "close", "tighten_stop", "extend_tp"
    urgency:     float  # 0-1 (1 = close immediately)
    reason:      str    = ""


class PositionAttentionNet(nn.Module):
    """
    Multi-head attention over all open positions.
    Handles variable number of positions (1 to MAX_POSITIONS).
    """
    def __init__(self, trade_dim: int = _TRADE_FEAT_DIM,
                 portfolio_dim: int = _PORTFOLIO_DIM,
                 d_model: int = 64, n_heads: int = 4):
        super().__init__()
        self.trade_proj   = nn.Linear(trade_dim, d_model)
        self.port_proj    = nn.Linear(portfolio_dim, d_model)
        attn_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=128,
            dropout=0.1, batch_first=True)
        self.attn = nn.TransformerEncoder(attn_layer, num_layers=2)

        # Per-position action head
        self.action_head = nn.Sequential(
            nn.Linear(d_model * 2, 64),
            nn.GELU(),
            nn.Linear(64, 4),   # hold / close / tighten_stop / extend_tp
        )
        # Portfolio-level action head
        self.portfolio_head = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.GELU(),
            nn.Linear(32, 3),   # normal / pause_entries / reduce_leverage
        )
        # Value head
        self.value_head = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

    def forward(self, trade_feats: torch.Tensor,
                portfolio_feats: torch.Tensor,
                mask: torch.Tensor = None):
        """
        trade_feats:     (batch, n_positions, trade_dim)
        portfolio_feats: (batch, portfolio_dim)
        Returns: (per_trade_logits, portfolio_logits, value)
        """
        t_enc  = self.trade_proj(trade_feats)        # (B, N, d_model)
        p_enc  = self.port_proj(portfolio_feats)      # (B, d_model)
        p_tok  = p_enc.unsqueeze(1)                   # (B, 1, d_model)

        # Attend trades + portfolio context
        seq    = torch.cat([p_tok, t_enc], dim=1)     # (B, N+1, d_model)
        out    = self.attn(seq, src_key_padding_mask=mask)

        p_out  = out[:, 0, :]                         # portfolio context
        t_out  = out[:, 1:, :]                        # per-trade outputs

        # Expand portfolio context for each trade
        p_exp  = p_out.unsqueeze(1).expand_as(t_out)
        fused  = torch.cat([t_out, p_exp], dim=-1)    # (B, N, d_model*2)

        trade_logits  = self.action_head(fused)        # (B, N, 4)
        port_logits   = self.portfolio_head(p_out)     # (B, 3)
        value         = self.value_head(p_out)         # (B, 1)

        return trade_logits, port_logits, value


class PortfolioRLAgent:
    """
    Portfolio-level RL agent — manages all open positions simultaneously.

    Called every bar for all open positions.
    Uses PPO-style training on collected experiences.
    """

    _TRADE_ACTIONS   = ["hold", "close", "tighten_stop", "extend_tp"]
    _PORT_ACTIONS    = ["normal", "pause_entries", "reduce_leverage"]

    def __init__(self):
        self._net    = PositionAttentionNet()
        self._optim  = optim.AdamW(self._net.parameters(), lr=3e-4)
        self._buffer: deque = deque(maxlen=2048)
        self._lock   = threading.Lock()
        self.is_trained = False
        self._train_steps = 0
        self._load()
        self._start_trainer()

    @torch.no_grad()
    def decide(self, trade_states: List[TradeState],
               portfolio_feats: np.ndarray) -> List[PortfolioAction]:
        """
        Given all open trades, decide what to do with each.

        Args:
            trade_states:    list of TradeState for each open position
            portfolio_feats: (portfolio_dim,) array

        Returns:
            List of PortfolioAction, one per open trade.
        """
        if not trade_states:
            return []

        if not self.is_trained:
            # Not trained: use simple heuristics
            return self._heuristic_decisions(trade_states)

        n = min(len(trade_states), _MAX_POSITIONS)
        trade_states = trade_states[:n]

        # Build tensors
        t_arr = np.zeros((_MAX_POSITIONS, _TRADE_FEAT_DIM), dtype=np.float32)
        for i, ts in enumerate(trade_states):
            t_arr[i] = ts.to_features()

        p_arr = portfolio_feats.astype(np.float32)

        t_t = torch.FloatTensor(t_arr).unsqueeze(0)   # (1, MAX, TRADE_DIM)
        p_t = torch.FloatTensor(p_arr).unsqueeze(0)   # (1, PORT_DIM)

        # Mask padding positions
        mask = torch.zeros(1, _MAX_POSITIONS + 1, dtype=torch.bool)
        for i in range(n, _MAX_POSITIONS):
            mask[0, i + 1] = True   # +1 for portfolio token

        self._net.eval()
        trade_logits, port_logits, value = self._net(t_t, p_t, mask)

        actions = []
        for i, ts in enumerate(trade_states):
            logits  = trade_logits[0, i]
            act_idx = int(logits.argmax().item())
            urgency = float(F.softmax(logits, dim=-1)[act_idx].item())

            action_name = self._TRADE_ACTIONS[act_idx]

            # Override: close any position with unrealised PnL < -8%
            if ts.unrealized_pnl < -8.0:
                action_name = "close"
                urgency     = 1.0

            actions.append(PortfolioAction(
                trade_id = ts.trade_id,
                action   = action_name,
                urgency  = urgency,
                reason   = f"PortfolioRL: {action_name} (v={float(value.item()):.3f})",
            ))

        try:
            from meta_ai.telemetry import get_telemetry
            get_telemetry().record_prediction("PortfolioRLDecide")
        except Exception:
            pass
        return actions

    def _heuristic_decisions(self,
                              trade_states: List[TradeState]) -> List[PortfolioAction]:
        """Simple heuristic portfolio management when RL not trained."""
        actions = []
        for ts in trade_states:
            if ts.unrealized_pnl < -7.0:
                actions.append(PortfolioAction(ts.trade_id, "close", 1.0,
                    "Heuristic: emergency SL"))
            elif ts.unrealized_pnl > ts.mfe_pct * 0.8 and ts.mfe_pct > 3.0:
                actions.append(PortfolioAction(ts.trade_id, "tighten_stop", 0.7,
                    "Heuristic: protect MFE"))
            else:
                actions.append(PortfolioAction(ts.trade_id, "hold", 0.3,
                    "Heuristic: hold"))
        return actions

    def record_outcome(self, trade_states_before: List[TradeState],
                        portfolio_feats: np.ndarray,
                        actions_taken: List[int],
                        reward: float) -> None:
        """Store experience for training."""
        if not trade_states_before:
            return
        n = min(len(trade_states_before), _MAX_POSITIONS)
        t_arr = np.zeros((_MAX_POSITIONS, _TRADE_FEAT_DIM), dtype=np.float32)
        for i, ts in enumerate(trade_states_before[:n]):
            t_arr[i] = ts.to_features()

        self._buffer.append({
            "trade_feats":  t_arr,
            "port_feats":   portfolio_feats.astype(np.float32),
            "actions":      actions_taken[:n],
            "n_positions":  n,
            "reward":       reward,
        })

    def _start_trainer(self) -> None:
        threading.Thread(
            target=self._train_loop, daemon=True, name="portfolio-rl-trainer"
        ).start()

    def _train_loop(self) -> None:
        while True:
            time.sleep(60)
            if len(self._buffer) >= 32:
                try:
                    self._update()
                except Exception as e:
                    log.debug(f"Portfolio RL train error: {e}")

    def _update(self) -> None:
        """Simple policy gradient update."""
        batch = list(self._buffer)[-64:]
        t_batch = torch.FloatTensor(np.stack([b["trade_feats"] for b in batch]))
        p_batch = torch.FloatTensor(np.stack([b["port_feats"]  for b in batch]))
        r_batch = torch.FloatTensor([b["reward"] for b in batch])

        self._net.train()
        trade_logits, port_logits, values = self._net(t_batch, p_batch)

        # Simplified policy gradient loss
        baseline = values.squeeze().detach()
        advantage= r_batch - baseline
        # Use first position's action as representative
        dist = torch.distributions.Categorical(logits=trade_logits[:, 0, :])
        acts = torch.zeros(len(batch), dtype=torch.long)
        for i, b in enumerate(batch):
            if b["actions"]:
                acts[i] = b["actions"][0] if b["actions"][0] < 4 else 0
        policy_loss = -(dist.log_prob(acts) * advantage).mean()
        value_loss  = F.mse_loss(values.squeeze(), r_batch)
        loss        = policy_loss + 0.5 * value_loss

        self._optim.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self._net.parameters(), 0.5)
        self._optim.step()

        self._train_steps += 1
        self.is_trained = True
        if self._train_steps % 20 == 0:
            self._save()
            log.info(f"[PortfolioRL] Step {self._train_steps} loss={loss.item():.4f}")

    def _save(self) -> None:
        try:
            torch.save({"net": self._net.state_dict(),
                        "steps": self._train_steps}, _MODEL_DIR / "portfolio_rl.pt")
        except Exception:
            pass

    def _load(self) -> None:
        path = _MODEL_DIR / "portfolio_rl.pt"
        if not path.exists():
            return
        try:
            ck = torch.load(path, map_location="cpu")
            self._net.load_state_dict(ck["net"])
            self._train_steps = ck.get("steps", 0)
            self.is_trained   = self._train_steps > 0
            log.info(f"Portfolio RL loaded ({self._train_steps} steps)")
        except Exception as e:
            log.debug(f"Portfolio RL load error: {e}")


_portfolio_rl: Optional[PortfolioRLAgent] = None
_prl_lock = threading.Lock()

def get_portfolio_rl() -> PortfolioRLAgent:
    global _portfolio_rl
    with _prl_lock:
        if _portfolio_rl is None:
            _portfolio_rl = PortfolioRLAgent()
    return _portfolio_rl
