"""
World Model + Self-Awareness — the "when NOT to trade" layer.

Composes four sub-models:
  RegimeView       — current regime + confidence + continuation prob
  LiquidityModel   — kyle / amihud / OFI -> normalized liquidity_health
  FearGreedModel   — drawdown + heat + tail-event clusters -> [-1, +1]
  SelfAwareness    — the integrator: trade_normally / trade_reduced / abstain

WorldModel exposes a single composite snapshot. v1 reads everything available
through ai_civilization.data_bus.bot_reader (which fans into bot intelligence
features) and through reflection / meta-council outputs. Where data isn't
wired yet, sub-models fall back to neutral 0.5 / 0 and SelfAwareness reflects
that as additional uncertainty.
"""
from ai_civilization.world_model.regime_view      import RegimeView
from ai_civilization.world_model.liquidity_model  import LiquidityModel
from ai_civilization.world_model.fear_greed_model import FearGreedModel
from ai_civilization.world_model.self_awareness   import (
    SelfAwareness, AwarenessVerdict,
    REC_TRADE_NORMALLY, REC_TRADE_REDUCED, REC_ABSTAIN,
)
from ai_civilization.world_model.world_model      import (
    WorldModel, WorldSnapshot,
    get_world_model,
)

__all__ = [
    "RegimeView", "LiquidityModel", "FearGreedModel",
    "SelfAwareness", "AwarenessVerdict",
    "REC_TRADE_NORMALLY", "REC_TRADE_REDUCED", "REC_ABSTAIN",
    "WorldModel", "WorldSnapshot",
    "get_world_model",
]
