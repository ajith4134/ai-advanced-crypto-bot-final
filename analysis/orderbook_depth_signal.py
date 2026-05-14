"""
Real-Time Order Book Depth Signal
===================================
Processes Binance @depth5 WebSocket data into a directional signal updated
every 100ms. Three components:

1. BID/ASK IMBALANCE — weighted by price level proximity
   Levels closer to mid-price are weighted higher (they represent more
   immediate buying/selling pressure). Ratio > 0.6 = bullish, < 0.4 = bearish.

2. SWEEP DETECTION — large market orders clearing multiple price levels
   When the ask side suddenly loses volume across multiple levels, a large
   buy sweep happened (bullish). Opposite for bid-side clearing.

3. LARGE ORDER DETECTION — iceberg / institutional orders
   A single level holding > 3× the average level size signals a standing
   institutional order at that price. Bid wall = support = bullish.
   Ask wall = resistance = bearish.

Output (get_signal):
  direction  int   — 1 LONG, -1 SHORT, 0 neutral
  strength   float — 0.0 to 1.0
  imbalance  float — raw bid/(bid+ask) ratio 0–1
  sweep      str   — "buy_sweep" | "sell_sweep" | "none"
  wall       str   — "bid_wall" | "ask_wall" | "none"
  staleness  float — seconds since last book update (>5 = data missing)
"""
import time
import threading
from typing import Dict, Optional, Tuple

import numpy as np

from core.logger import get_logger

log = get_logger("orderbook_depth")

_WALL_MULTIPLE  = 3.0   # level size > 3× average = institutional wall
_IMBALANCE_BULL = 0.62  # above = bullish pressure
_IMBALANCE_BEAR = 0.38  # below = bearish pressure
_STALE_SECS     = 5.0   # book older than this is ignored

# Per-symbol previous ask/bid volumes for sweep detection
_prev_ask_total: Dict[str, float] = {}
_prev_bid_total: Dict[str, float] = {}
_lock = threading.Lock()


def _weighted_total(levels: list) -> float:
    """Sum qty weighted by proximity (top level = weight 1.0, bottom = 0.2)."""
    n = max(len(levels), 1)
    weights = np.linspace(1.0, 0.2, n)
    total = 0.0
    for i, (price, qty) in enumerate(levels[:n]):
        total += qty * weights[i]
    return float(total)


def _detect_sweep(symbol: str, bid_total: float, ask_total: float) -> str:
    """Compare current total depth to previous frame to detect aggressive sweeps."""
    with _lock:
        prev_ask = _prev_ask_total.get(symbol, ask_total)
        prev_bid = _prev_bid_total.get(symbol, bid_total)
        _prev_ask_total[symbol] = ask_total
        _prev_bid_total[symbol] = bid_total

    ask_drop = (prev_ask - ask_total) / (prev_ask + 1e-8)
    bid_drop = (prev_bid - bid_total) / (prev_bid + 1e-8)

    if ask_drop > 0.40:    # ask side lost 40%+ of volume → buy sweep
        return "buy_sweep"
    if bid_drop > 0.40:    # bid side lost 40%+ → sell sweep
        return "sell_sweep"
    return "none"


def _detect_wall(levels: list) -> bool:
    """Return True if any single level holds > WALL_MULTIPLE × average size."""
    if not levels:
        return False
    sizes = [q for _, q in levels]
    avg   = np.mean(sizes) if sizes else 0
    return any(q > avg * _WALL_MULTIPLE for _, q in levels)


def get_signal(symbol: str) -> Dict:
    """
    Compute directional signal from the latest order book snapshot.
    Returns neutral dict if data is missing or stale.
    """
    from data.websocket_manager import get_order_book, start_depth_stream

    book = get_order_book(symbol)
    if book is None:
        # First time — kick off depth stream for this symbol
        start_depth_stream(symbol)
        return {"direction": 0, "strength": 0.0, "imbalance": 0.5,
                "sweep": "none", "wall": "none", "staleness": 9999.0}

    staleness = time.time() - book.get("ts", 0)
    if staleness > _STALE_SECS:
        return {"direction": 0, "strength": 0.0, "imbalance": 0.5,
                "sweep": "none", "wall": "none", "staleness": staleness}

    bids = book.get("bids", [])
    asks = book.get("asks", [])

    bid_w = _weighted_total(bids)
    ask_w = _weighted_total(asks)
    total = bid_w + ask_w + 1e-8
    imbalance = bid_w / total   # 0–1; > 0.5 means more bids

    sweep = _detect_sweep(symbol, bid_w, ask_w)
    has_bid_wall = _detect_wall(bids)
    has_ask_wall = _detect_wall(asks)

    # ── Direction decision ────────────────────────────────────────────────────
    direction = 0
    strength  = 0.0

    # Base signal from imbalance
    if imbalance >= _IMBALANCE_BULL:
        direction = 1
        strength  = (imbalance - 0.5) * 2.0   # 0.62 → 0.24; 0.8 → 0.60
    elif imbalance <= _IMBALANCE_BEAR:
        direction = -1
        strength  = (0.5 - imbalance) * 2.0

    # Boost for sweep agreement
    if sweep == "buy_sweep" and direction >= 0:
        direction = 1
        strength  = min(1.0, strength + 0.30)
    elif sweep == "sell_sweep" and direction <= 0:
        direction = -1
        strength  = min(1.0, strength + 0.30)

    # Wall: institutional standing order confirms/contradicts
    if has_bid_wall and not has_ask_wall:
        if direction >= 0:
            strength = min(1.0, strength + 0.15)
        direction = max(direction, 0)   # at least neutral if contradicts
    elif has_ask_wall and not has_bid_wall:
        if direction <= 0:
            strength = min(1.0, strength + 0.15)
        direction = min(direction, 0)

    wall_str = "bid_wall" if (has_bid_wall and not has_ask_wall) else \
               "ask_wall" if (has_ask_wall and not has_bid_wall) else "none"

    return {
        "direction": int(direction),
        "strength":  round(float(np.clip(strength, 0.0, 1.0)), 3),
        "imbalance": round(float(imbalance), 4),
        "sweep":     sweep,
        "wall":      wall_str,
        "staleness": round(staleness, 2),
    }
