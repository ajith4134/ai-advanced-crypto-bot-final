"""
Entry Timing Calibrator  (lightweight Engine 4)

Replaces the fixed 0.15% pullback / 10-bar wait with learned values
per symbol+strategy+regime, derived from the MFE/MAE profile data that
the bot already collects during every closed trade.

Core insight from MFE profile data:
  - "Fast" signals reach their MFE at bar 2–4 after entry.
    → Enter tight and quickly (small pullback, few bars to wait).
      Waiting too long means missing the move entirely.
  - "Slow" signals reach their MFE at bar 8–15 after entry.
    → Aim for a deeper pullback to get a better price.
      Price often dips first then runs, so waiting pays off.

Parameters returned:
  pullback_pct  float  — how far below (LONG) / above (SHORT) signal price
                         to place the limit order.  Default 0.15%.
  max_wait_bars int    — abandon pending and enter at market after this many
                         bars.  Default 10.

The calibration uses three data sources (most-specific first):
  1. Direction-split bar_of_mfe from DirBias learner (per symbol+strategy)
  2. Overall avg_mfe / avg_mae from the MFE profile library (per symbol+strategy)
  3. ATR-relative scaling (wider ATR → wider pullback tolerance)

Falls back to (0.15%, 10 bars) when no profile data is available.

Cold-start: below 5 data points per symbol+strategy → always use defaults.
"""

import json
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from core.logger import get_logger

log = get_logger("entry_timing")

_MFE_PROFILES_DIR = Path("storage/mfe_mae_profiles")

# Default parameters (current fixed values)
_DEFAULT_PULLBACK   = 0.0015   # 0.15%
_DEFAULT_MAX_WAIT   = 10       # bars

# Calibration bounds
_MIN_PULLBACK  = 0.0005   # 0.05% — never tighter than this
_MAX_PULLBACK  = 0.0040   # 0.40% — never wider than this
_MIN_WAIT      = 4        # bars
_MAX_WAIT      = 20       # bars

# Min data points before calibration overrides default
_MIN_SAMPLES   = 5


def get_entry_params(symbol: str, strategy: str, direction: int,
                     atr_pct: float = 0.0) -> Dict:
    """
    Return calibrated entry timing parameters for this signal.

    Args:
      symbol    — e.g. "BTCUSDT"
      strategy  — e.g. "linreg_trend"
      direction — 1=LONG, -1=SHORT
      atr_pct   — ATR as % of price (e.g. 0.012 = 1.2%).  Used to scale pullback.

    Returns dict with:
      pullback_pct  float  (e.g. 0.0012 = 0.12%)
      max_wait_bars int    (e.g. 8)
      source        str    ("profile"|"direction_bias"|"default")
      reasoning     str
    """
    # ── Source 1: direction-split bar_of_mfe from DirBias learner ─────────────
    try:
        from ml.direction_bias_learner import get_direction_bias
        avg_bar = get_direction_bias().get_entry_timing(symbol, strategy)
        if avg_bar > 0:
            pullback, wait = _calibrate_from_bar(avg_bar, atr_pct)
            return {
                "pullback_pct":   pullback,
                "max_wait_bars":  wait,
                "source":         "direction_bias",
                "reasoning": (f"{symbol}/{strategy} avg_bar_of_mfe={avg_bar} "
                              f"→ pullback={pullback*100:.2f}% wait={wait}bars"),
            }
    except Exception:
        pass

    # ── Source 2: on-disk MFE profile (avg_mfe, avg_mae, count) ───────────────
    key  = f"{symbol}_{strategy}"
    path = _MFE_PROFILES_DIR / f"{key}.json"
    if path.exists():
        try:
            with open(path) as fp:
                prof = json.load(fp)

            # Use direction-specific samples if available
            if direction == 1:
                mfes = prof.get("long_mfe_samples", [])
                maes = prof.get("long_mae_samples", [])
                bars = prof.get("long_bar_of_mfe", [])
            else:
                mfes = prof.get("short_mfe_samples", [])
                maes = prof.get("short_mae_samples", [])
                bars = prof.get("short_bar_of_mfe", [])

            # Fall back to pooled data if direction-specific is sparse
            if len(mfes) < _MIN_SAMPLES:
                mfes = prof.get("mfe_samples", [])
                maes = prof.get("mae_samples", [])
                bars = []

            if len(mfes) >= _MIN_SAMPLES:
                avg_bar = float(np.mean(bars)) if bars else 0.0
                avg_mfe = float(np.mean(mfes))
                avg_mae = float(np.mean(maes)) if maes else 0.0

                if avg_bar > 0:
                    pullback, wait = _calibrate_from_bar(avg_bar, atr_pct)
                else:
                    # Fallback: calibrate from MFE/MAE ratio (quality of move)
                    pullback, wait = _calibrate_from_mfe_ratio(avg_mfe, avg_mae, atr_pct)

                return {
                    "pullback_pct":   pullback,
                    "max_wait_bars":  wait,
                    "source":         "profile",
                    "reasoning": (f"{symbol}/{strategy} n={len(mfes)} "
                                  f"avg_bar={avg_bar:.1f} avg_mfe={avg_mfe:.3f} "
                                  f"→ pullback={pullback*100:.2f}% wait={wait}bars"),
                }
        except Exception:
            pass

    # ── Fallback: ATR-scaled default ───────────────────────────────────────────
    pullback = _DEFAULT_PULLBACK
    if atr_pct > 0:
        # Scale pullback proportionally to ATR but stay within bounds
        pullback = float(np.clip(atr_pct * 0.12, _MIN_PULLBACK, _MAX_PULLBACK))

    return {
        "pullback_pct":   pullback,
        "max_wait_bars":  _DEFAULT_MAX_WAIT,
        "source":         "default",
        "reasoning":      f"no profile data → default ({pullback*100:.2f}%, {_DEFAULT_MAX_WAIT}bars)",
    }


# ── Internal helpers ───────────────────────────────────────────────────────────

def _calibrate_from_bar(avg_bar: float, atr_pct: float) -> Tuple[float, int]:
    """
    Map average bar-of-peak-mfe to (pullback_pct, max_wait_bars).

    Fast signal (bar ≤ 4): don't wait — tight pullback, few bars.
    Medium signal (bar 5-9): standard parameters.
    Slow signal (bar ≥ 10): wait for deeper dip.
    """
    if avg_bar <= 4:
        # Fast move: enter tight and quickly
        base_pullback = 0.0007   # 0.07%
        wait          = max(_MIN_WAIT, int(avg_bar) + 2)
    elif avg_bar <= 9:
        # Medium: linear interpolation between tight and wide
        t = (avg_bar - 4) / 5.0
        base_pullback = 0.0007 + t * (0.0018 - 0.0007)
        wait          = max(_MIN_WAIT, int(avg_bar) + 2)
    else:
        # Slow signal: wait for the dip
        base_pullback = 0.0020   # 0.20%
        wait          = min(_MAX_WAIT, int(avg_bar) + 3)

    # ATR scaling: high-volatility symbols have bigger swings → wider tolerance
    if atr_pct > 0:
        atr_factor    = float(np.clip(atr_pct / 0.015, 0.5, 2.5))
        base_pullback = base_pullback * atr_factor

    pullback = float(np.clip(base_pullback, _MIN_PULLBACK, _MAX_PULLBACK))
    wait     = int(np.clip(wait, _MIN_WAIT, _MAX_WAIT))
    return pullback, wait


def _calibrate_from_mfe_ratio(avg_mfe: float, avg_mae: float,
                               atr_pct: float) -> Tuple[float, int]:
    """
    Calibrate from MFE/MAE quality when bar data isn't available.

    High MFE / low MAE → strong clean move → tight entry (don't miss it).
    High MAE before MFE → choppy → wait for dip.
    """
    ratio = avg_mfe / (avg_mae + 0.001)
    if ratio >= 2.0:
        # Clean winner: MFE dominates — tight and fast
        pullback = 0.0008
        wait     = 6
    elif ratio >= 1.0:
        # Moderate: standard
        pullback = _DEFAULT_PULLBACK
        wait     = 10
    else:
        # MAE dominates: choppy — wait longer for dip
        pullback = 0.0022
        wait     = 14

    if atr_pct > 0:
        atr_factor = float(np.clip(atr_pct / 0.015, 0.5, 2.5))
        pullback   = pullback * atr_factor

    pullback = float(np.clip(pullback, _MIN_PULLBACK, _MAX_PULLBACK))
    wait     = int(np.clip(wait, _MIN_WAIT, _MAX_WAIT))
    return pullback, wait
