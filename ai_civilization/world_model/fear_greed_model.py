"""
FearGreedModel — derives a scalar in [-1, +1].

  -1.0 .. -0.5  : panic / capitulation
  -0.5 ..  0.0  : fear
   0.0 ..  0.5  : greed
   0.5 ..  1.0  : euphoria

Derived from local civilization signals (no external sentiment API):
  drawdown_pct       (negative pulls toward fear)
  capital_heat       (high heat under losses pulls toward fear)
  recent_loss_cluster_count   (episodic memory)
  recent_win_cluster_count    (episodic memory)
  consecutive_losses  (short-term memory)

Step v2 (deferred) plugs in real sentiment / on-chain feeds.
"""
from dataclasses import dataclass

import numpy as np

from core.logger import get_logger
from ai_civilization.data_bus.bot_reader import get_bot_reader
from ai_civilization.memory.short_term   import get_short_term
from ai_civilization.memory.episodic     import get_episodic

log = get_logger("civ.world.fear_greed")


@dataclass
class FearGreedReading:
    fear_greed:           float = 0.0
    drawdown_pct:         float = 0.0
    capital_heat:         float = 0.0
    recent_losses:        int   = 0
    recent_wins:          int   = 0
    consecutive_losses:   int   = 0
    label:                str   = "neutral"


class FearGreedModel:

    def read(self) -> FearGreedReading:
        # Capital state
        cap_state = {}
        try:
            cap_state = get_bot_reader().get_capital_state() or {}
        except Exception:
            pass
        cap = cap_state.get("capital")
        ini = cap_state.get("initial_capital")
        heat = float(cap_state.get("heat") or 0.0)
        dd = 0.0
        if cap is not None and ini is not None and ini > 0:
            dd = max(0.0, (float(ini) - float(cap)) / float(ini))

        # Episodic recent loss / win clusters (last ~50 events)
        recent_losses = recent_wins = 0
        try:
            ep = get_episodic()
            for e in ep.find_similar(limit=50):
                k = e.get("event_kind", "")
                if k == "trade_loss" and float(e.get("importance", 0)) >= 1.5:
                    recent_losses += 1
                elif k == "trade_win" and float(e.get("importance", 0)) >= 1.5:
                    recent_wins += 1
        except Exception:
            pass

        # Consecutive losses from short-term memory's post_mortem entries
        consec = 0
        try:
            st = get_short_term()
            recent = st.recent(kind="post_mortem", limit=20)
            for r in recent:                                # newest first
                if r["content"].get("won") is False:
                    consec += 1
                else:
                    break
        except Exception:
            pass

        # ── Aggregate to [-1, +1] ────────────────────────────────────────────
        score = 0.0
        # Drawdown pulls down
        score -= min(dd * 2.5, 1.0)
        # Heat under losses pulls down
        if heat > 0.6 and (recent_losses > recent_wins):
            score -= 0.2
        # Loss / win clusters
        if recent_losses + recent_wins > 0:
            cluster = (recent_wins - recent_losses) / max(recent_losses + recent_wins, 1)
            score += cluster * 0.4
        # Consecutive losses
        if consec >= 3:
            score -= 0.2
        elif consec >= 5:
            score -= 0.4
        score = float(np.clip(score, -1.0, 1.0))

        label = (
            "panic"     if score <= -0.7 else
            "fear"      if score <= -0.3 else
            "neutral"   if score <   0.3 else
            "greed"     if score <   0.7 else
            "euphoria"
        )

        return FearGreedReading(
            fear_greed=score,
            drawdown_pct=dd,
            capital_heat=heat,
            recent_losses=recent_losses,
            recent_wins=recent_wins,
            consecutive_losses=consec,
            label=label,
        )
