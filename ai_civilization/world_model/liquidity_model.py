"""
LiquidityModel — derives a single liquidity_health score from bot's
microstructure features (when wired into the intelligence snapshot).

Inputs (any subset; missing fields fall through gracefully):
  kyle_lambda          — higher = less liquid
  amihud_illiquidity   — higher = less liquid
  lee_ready_ofi        — order flow imbalance magnitude
  spread_bp            — basis-point spread (higher = less liquid)
  vol_percentile_30    — recent volume vs 30-bar percentile

Outputs liquidity_health in [0, 1]: 1 = excellent, 0 = thin / fragmented.
"""
from dataclasses import dataclass

import numpy as np

from core.logger import get_logger
from ai_civilization.data_bus.bot_reader import get_bot_reader

log = get_logger("civ.world.liquidity")


@dataclass
class LiquidityReading:
    health:            float = 0.5
    kyle_lambda:       float = 0.0
    amihud:            float = 0.0
    ofi_magnitude:     float = 0.0
    spread_bp:         float = 0.0
    vol_percentile_30: float = 0.0
    flags:             list  = None


class LiquidityModel:

    def read(self) -> LiquidityReading:
        snap = {}
        try:
            snap = get_bot_reader().get_intelligence_snapshot() or {}
        except Exception:
            pass

        kyle = self._f(snap, "kyle_lambda")
        amih = self._f(snap, "amihud_illiquidity", "amihud")
        ofi  = abs(self._f(snap, "lee_ready_ofi", "ofi"))
        spread = self._f(snap, "spread_bp", "bid_ask_spread_bp")
        vol_pct = self._f(snap, "vol_percentile_30", "volume_percentile_30",
                          default=50.0)

        # Component scores in [0, 1] where 1 = healthy
        comp_kyle    = float(np.clip(1.0 - min(kyle * 5.0, 1.0), 0.0, 1.0))
        comp_amih    = float(np.clip(1.0 - min(amih * 1.0, 1.0), 0.0, 1.0))
        comp_ofi     = float(np.clip(1.0 - min(ofi  * 2.0, 1.0), 0.0, 1.0))
        comp_spread  = float(np.clip(1.0 - min(max(spread, 0.0) / 50.0, 1.0), 0.0, 1.0))
        comp_vol     = float(np.clip(vol_pct / 100.0, 0.0, 1.0))

        # Weighted blend (defaults add up to 1)
        health = (0.25 * comp_kyle + 0.25 * comp_amih + 0.15 * comp_ofi
                  + 0.20 * comp_spread + 0.15 * comp_vol)

        flags: list[str] = []
        if comp_kyle   < 0.30: flags.append("HIGH_KYLE_LAMBDA")
        if comp_amih   < 0.30: flags.append("HIGH_AMIHUD")
        if comp_spread < 0.30: flags.append("WIDE_SPREAD")
        if comp_vol    < 0.20: flags.append("THIN_VOLUME")

        return LiquidityReading(
            health=float(np.clip(health, 0.0, 1.0)),
            kyle_lambda=kyle,
            amihud=amih,
            ofi_magnitude=ofi,
            spread_bp=spread,
            vol_percentile_30=vol_pct,
            flags=flags,
        )

    @staticmethod
    def _f(snap: dict, *keys, default: float = 0.0) -> float:
        for k in keys:
            v = snap.get(k)
            if v is None:
                continue
            try:
                return float(v)
            except Exception:
                continue
        return float(default)
