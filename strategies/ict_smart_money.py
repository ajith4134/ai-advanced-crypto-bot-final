"""
ICT Smart Money Concepts (SMC) Strategy
=========================================
Based on Inner Circle Trader (ICT) methodology — how institutional
"smart money" moves crypto markets and how to follow their footprints.

Core insight: Retail traders place stops at obvious levels (swing highs/lows).
Smart money KNOWS where retail stops are and hunts them for liquidity
before reversing. Recognizing this pattern gives you an institutional edge.

Five key concepts implemented:

1. ORDER BLOCKS (OB)
   The last candle before a strong impulsive move. This is where institutions
   placed their large orders. Price returns to these zones to "retest" before
   continuing — your entry zone.
   Bullish OB: last bearish candle before a strong bull move
   Bearish OB: last bullish candle before a strong bear move

2. FAIR VALUE GAPS (FVG)
   A 3-candle pattern where candle 1's high doesn't overlap candle 3's low
   (bullish) or candle 1's low doesn't overlap candle 3's high (bearish).
   Creates a "gap" in price that acts as a magnet — price tends to fill it.
   FVGs are imbalances in buying/selling pressure that the market corrects.

3. BREAK OF STRUCTURE (BOS) / CHANGE OF CHARACTER (ChoCH)
   BOS: price breaks a previous swing high/low in the SAME direction → trend confirmation
   ChoCH: price breaks a previous swing high/low in the OPPOSITE direction → trend reversal
   These define the market structure and bias (bullish or bearish).

4. LIQUIDITY POOLS (LP)
   Clusters of retail stop-loss orders sitting above equal highs or below equal lows.
   Smart money "sweeps" these levels (briefly breaks through) to collect liquidity
   before reversing. Detecting the sweep + reversal = high-probability entry.

5. PREMIUM / DISCOUNT ZONES
   In a bull move, price retracing into 50-79% of the range = "discount" → buy zone
   In a bear move, price retracing into 50-79% of the range = "premium" → sell zone
   Combined with OB or FVG → extremely high probability entry
"""
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timezone

from core.logger import get_logger
from strategies.base_strategy import BaseStrategy, TradeSignal

log = get_logger("ict_smc")


# ── Data classes ──────────────────────────────────────────────────────────────

@dataclass
class OrderBlock:
    bar_idx:    int
    high:       float
    low:        float
    open:       float
    close:      float
    direction:  int          # 1=bullish OB (buy zone), -1=bearish OB (sell zone)
    strength:   float        # 0-1, based on the move that followed
    mitigated:  bool = False # True if price has returned and potentially consumed it
    timestamp:  str  = ""

    @property
    def midpoint(self) -> float:
        return (self.high + self.low) / 2

    def contains(self, price: float) -> bool:
        return self.low <= price <= self.high


@dataclass
class FairValueGap:
    bar_idx:   int
    top:       float     # upper boundary of gap
    bottom:    float     # lower boundary of gap
    direction: int       # 1=bullish gap (price was above), -1=bearish
    filled:    bool = False
    fill_pct:  float = 0.0   # how much of the gap is filled
    timestamp: str = ""

    @property
    def midpoint(self) -> float:
        return (self.top + self.bottom) / 2

    @property
    def size_pct(self) -> float:
        return (self.top - self.bottom) / (self.bottom + 1e-8) * 100

    def is_price_inside(self, price: float) -> bool:
        return self.bottom <= price <= self.top


@dataclass
class StructureLevel:
    bar_idx:   int
    price:     float
    direction: int   # 1=swing high, -1=swing low
    broken:    bool  = False
    bos_type:  str   = ""   # "BOS" or "ChoCH"
    timestamp: str   = ""


@dataclass
class LiquidityPool:
    price:       float
    direction:   int    # 1=above (equal highs, buy stops), -1=below (equal lows, sell stops)
    strength:    float  # 0-1, based on how many times price tested this level
    swept:       bool   = False
    sweep_bar:   int    = -1


# ── Swing Detection ───────────────────────────────────────────────────────────

def find_swing_highs_lows(df: pd.DataFrame,
                           lookback: int = 3) -> Tuple[List[int], List[int]]:
    """
    Find swing highs and lows using fractal method.
    Swing high: bar whose high is higher than `lookback` bars on each side.
    Swing low:  bar whose low is lower than `lookback` bars on each side.
    """
    highs = df["high"].values
    lows  = df["low"].values
    n     = len(df)

    swing_highs, swing_lows = [], []
    for i in range(lookback, n - lookback):
        # Swing high: highest in window
        window_h = highs[i - lookback:i + lookback + 1]
        if highs[i] == np.max(window_h):
            swing_highs.append(i)

        # Swing low: lowest in window
        window_l = lows[i - lookback:i + lookback + 1]
        if lows[i] == np.min(window_l):
            swing_lows.append(i)

    return swing_highs, swing_lows


# ── Order Block Detector ──────────────────────────────────────────────────────

class OrderBlockDetector:
    """
    Detects institutional order blocks — the last candle before a strong move.
    Institutions accumulate positions in these zones and defend them on retests.
    """

    def __init__(self, lookback: int = 50, min_move_pct: float = 0.5):
        self.lookback     = lookback
        self.min_move_pct = min_move_pct / 100   # minimum move to qualify

    def detect(self, df: pd.DataFrame) -> List[OrderBlock]:
        """Detect all valid order blocks in the DataFrame."""
        if len(df) < self.lookback:
            return []

        opens  = df["open"].values
        highs  = df["high"].values
        lows   = df["low"].values
        closes = df["close"].values
        n      = len(df)

        blocks = []
        swing_highs, swing_lows = find_swing_highs_lows(df, lookback=3)

        # Bullish Order Block: last bearish candle before impulse UP
        for sh_idx in swing_highs:
            if sh_idx < 3:
                continue
            # Find the last bearish candle before this swing high
            for i in range(sh_idx - 1, max(sh_idx - 20, 0), -1):
                if closes[i] < opens[i]:   # bearish candle
                    # Verify there was a strong impulsive move after
                    move_pct = (highs[sh_idx] - lows[i]) / (lows[i] + 1e-8)
                    if move_pct >= self.min_move_pct:
                        strength = min(1.0, move_pct / (self.min_move_pct * 5))
                        # Check if OB has been mitigated (price returned into it)
                        future_lows = lows[i+1:min(i+30, n)]
                        mitigated   = len(future_lows) > 0 and np.min(future_lows) <= highs[i]
                        blocks.append(OrderBlock(
                            bar_idx   = i,
                            high      = highs[i],
                            low       = lows[i],
                            open      = opens[i],
                            close     = closes[i],
                            direction = 1,    # bullish OB
                            strength  = strength,
                            mitigated = mitigated,
                        ))
                    break   # only the last bearish candle

        # Bearish Order Block: last bullish candle before impulse DOWN
        for sl_idx in swing_lows:
            if sl_idx < 3:
                continue
            for i in range(sl_idx - 1, max(sl_idx - 20, 0), -1):
                if closes[i] > opens[i]:   # bullish candle
                    move_pct = (highs[i] - lows[sl_idx]) / (highs[i] + 1e-8)
                    if move_pct >= self.min_move_pct:
                        strength    = min(1.0, move_pct / (self.min_move_pct * 5))
                        future_highs = highs[i+1:min(i+30, n)]
                        mitigated    = len(future_highs) > 0 and np.max(future_highs) >= lows[i]
                        blocks.append(OrderBlock(
                            bar_idx   = i,
                            high      = highs[i],
                            low       = lows[i],
                            open      = opens[i],
                            close     = closes[i],
                            direction = -1,   # bearish OB
                            strength  = strength,
                            mitigated = mitigated,
                        ))
                    break

        # Sort by recency, return unmitigated first
        blocks.sort(key=lambda b: (b.mitigated, -b.bar_idx))
        return blocks

    def price_in_order_block(self, price: float,
                              blocks: List[OrderBlock],
                              direction: int = None) -> Optional[OrderBlock]:
        """Check if current price is inside any order block."""
        for block in blocks:
            if block.mitigated:
                continue
            if direction and block.direction != direction:
                continue
            if block.contains(price):
                return block
        return None


# ── Fair Value Gap Detector ───────────────────────────────────────────────────

class FairValueGapDetector:
    """
    Detects Fair Value Gaps — 3-candle imbalances that attract price.
    """

    def detect(self, df: pd.DataFrame,
                min_gap_pct: float = 0.1) -> List[FairValueGap]:
        """Detect all FVGs in the DataFrame."""
        if len(df) < 3:
            return []

        highs  = df["high"].values
        lows   = df["low"].values
        closes = df["close"].values
        n      = len(df)

        gaps = []
        min_gap = min_gap_pct / 100

        for i in range(1, n - 1):
            # Bullish FVG: candle i-1's high < candle i+1's low
            # Gap exists between these two candles
            if highs[i-1] < lows[i+1]:
                gap_size = (lows[i+1] - highs[i-1]) / (highs[i-1] + 1e-8)
                if gap_size >= min_gap:
                    # Check fill status
                    future_lows  = lows[i+1:]
                    fill_pct     = 0.0
                    filled       = False
                    if len(future_lows) > 0:
                        min_future = np.min(future_lows)
                        gap_height = lows[i+1] - highs[i-1]
                        if gap_height > 0:
                            fill_pct = min(1.0, (lows[i+1] - min_future) / gap_height)
                            filled   = fill_pct >= 0.95

                    gaps.append(FairValueGap(
                        bar_idx   = i,
                        top       = lows[i+1],    # top of gap = candle+1 low
                        bottom    = highs[i-1],   # bottom of gap = candle-1 high
                        direction = 1,
                        filled    = filled,
                        fill_pct  = fill_pct,
                    ))

            # Bearish FVG: candle i-1's low > candle i+1's high
            elif lows[i-1] > highs[i+1]:
                gap_size = (lows[i-1] - highs[i+1]) / (lows[i-1] + 1e-8)
                if gap_size >= min_gap:
                    future_highs = highs[i+1:]
                    fill_pct     = 0.0
                    filled       = False
                    if len(future_highs) > 0:
                        max_future = np.max(future_highs)
                        gap_height = lows[i-1] - highs[i+1]
                        if gap_height > 0:
                            fill_pct = min(1.0, (max_future - highs[i+1]) / gap_height)
                            filled   = fill_pct >= 0.95

                    gaps.append(FairValueGap(
                        bar_idx   = i,
                        top       = lows[i-1],    # top = candle-1 low
                        bottom    = highs[i+1],   # bottom = candle+1 high
                        direction = -1,
                        filled    = filled,
                        fill_pct  = fill_pct,
                    ))

        return [g for g in gaps if not g.filled]

    def nearest_unfilled_gap(self, price: float,
                              gaps: List[FairValueGap],
                              direction: int = None) -> Optional[FairValueGap]:
        """Find the nearest unfilled FVG to current price."""
        valid = [g for g in gaps if not g.filled
                 and (direction is None or g.direction == direction)]
        if not valid:
            return None
        return min(valid, key=lambda g: abs(price - g.midpoint))


# ── Structure Break Detector ──────────────────────────────────────────────────

class StructureBreakDetector:
    """
    Detects Break of Structure (BOS) and Change of Character (ChoCH).
    These define market bias and trend direction.
    """

    def __init__(self, lookback: int = 3):
        self.lookback = lookback

    def detect(self, df: pd.DataFrame) -> Tuple[List[StructureLevel], str]:
        """
        Detect structure levels and identify current market bias.
        Returns (levels, market_bias) where bias is 'bullish', 'bearish', 'neutral'.
        """
        if len(df) < self.lookback * 4:
            return [], "neutral"

        highs  = df["high"].values
        lows   = df["low"].values
        closes = df["close"].values
        n      = len(df)

        swing_highs, swing_lows = find_swing_highs_lows(df, self.lookback)

        levels = []
        for idx in swing_highs:
            levels.append(StructureLevel(bar_idx=idx, price=highs[idx],
                                          direction=1))
        for idx in swing_lows:
            levels.append(StructureLevel(bar_idx=idx, price=lows[idx],
                                          direction=-1))

        levels.sort(key=lambda l: l.bar_idx)

        # Detect BOS / ChoCH
        last_sh = last_sl = None
        bias    = "neutral"

        for level in levels:
            if level.direction == 1:
                last_sh = level
            else:
                last_sl = level

        if last_sh and last_sl:
            current_close = closes[-1]
            # Breaking above last swing high = bullish BOS
            if current_close > last_sh.price:
                bias = "bullish"
                last_sh.broken   = True
                last_sh.bos_type = "BOS"
            # Breaking below last swing low = bearish BOS
            elif current_close < last_sl.price:
                bias = "bearish"
                last_sl.broken   = True
                last_sl.bos_type = "BOS"

        return levels, bias


# ── Liquidity Pool Detector ───────────────────────────────────────────────────

class LiquidityPoolDetector:
    """
    Detects clusters of retail stop orders (liquidity pools).
    Equal highs = buy stops sitting above (smart money will sweep them)
    Equal lows  = sell stops sitting below
    """

    def detect(self, df: pd.DataFrame,
                tolerance_pct: float = 0.1,
                min_touches: int = 2) -> List[LiquidityPool]:
        """
        Find liquidity pools by clustering swing highs/lows.
        tolerance_pct: how close prices need to be to be considered "equal"
        min_touches:   minimum number of touches to qualify as LP
        """
        if len(df) < 20:
            return []

        highs = df["high"].values
        lows  = df["low"].values
        n     = len(df)

        tol    = tolerance_pct / 100
        pools  = []

        # Cluster swing highs → equal highs = buy stop liquidity
        sh_indices, sl_indices = find_swing_highs_lows(df, lookback=3)

        # Group equal highs
        sh_prices = [highs[i] for i in sh_indices]
        clusters  = self._cluster_prices(sh_prices, tol)
        for cluster_price, count in clusters:
            if count >= min_touches:
                # Check if swept (price went above all equal highs)
                swept     = any(highs[i] > cluster_price * (1 + tol)
                                for i in range(len(highs))
                                if i > min(sh_indices[-1], n-1) - 10
                                if i < n)
                pools.append(LiquidityPool(
                    price     = cluster_price,
                    direction = 1,    # above price = buy stops
                    strength  = min(1.0, count / 5),
                    swept     = swept,
                ))

        # Group equal lows
        sl_prices = [lows[i] for i in sl_indices]
        clusters  = self._cluster_prices(sl_prices, tol)
        for cluster_price, count in clusters:
            if count >= min_touches:
                swept = any(lows[i] < cluster_price * (1 - tol)
                            for i in range(len(lows))
                            if i > min(sl_indices[-1] if sl_indices else 0, n-1) - 10
                            if i < n)
                pools.append(LiquidityPool(
                    price     = cluster_price,
                    direction = -1,   # below price = sell stops
                    strength  = min(1.0, count / 5),
                    swept     = swept,
                ))

        return pools

    def _cluster_prices(self, prices: List[float],
                         tol: float) -> List[Tuple[float, int]]:
        """Group prices within tolerance into clusters."""
        if not prices:
            return []
        clusters = []
        sorted_p = sorted(prices)
        cluster  = [sorted_p[0]]
        for p in sorted_p[1:]:
            if abs(p - cluster[0]) / (cluster[0] + 1e-8) <= tol:
                cluster.append(p)
            else:
                if len(cluster) > 0:
                    clusters.append((float(np.mean(cluster)), len(cluster)))
                cluster = [p]
        if cluster:
            clusters.append((float(np.mean(cluster)), len(cluster)))
        return clusters

    def recent_sweep_signal(self, df: pd.DataFrame,
                             pools: List[LiquidityPool]) -> Dict:
        """
        Check if there's a recent liquidity sweep (hunt and reverse).
        High-probability reversal signal.
        """
        if len(df) < 5 or not pools:
            return {"is_sweep": False}

        current_high  = float(df["high"].iloc[-1])
        current_low   = float(df["low"].iloc[-1])
        current_close = float(df["close"].iloc[-1])
        prev_close    = float(df["close"].iloc[-2])

        for pool in pools:
            if pool.swept:
                continue
            # Sweep above equal highs then close back below = bearish reversal
            if pool.direction == 1:
                if (current_high > pool.price and
                        current_close < pool.price and
                        current_close < prev_close):
                    pool.swept   = True
                    return {"is_sweep": True, "direction": -1,
                            "pool_price": pool.price, "type": "buystop_sweep"}
            # Sweep below equal lows then close back above = bullish reversal
            elif pool.direction == -1:
                if (current_low < pool.price and
                        current_close > pool.price and
                        current_close > prev_close):
                    pool.swept   = True
                    return {"is_sweep": True, "direction": 1,
                            "pool_price": pool.price, "type": "sellstop_sweep"}

        return {"is_sweep": False}


# ── Premium / Discount Zones ──────────────────────────────────────────────────

def get_premium_discount_zone(swing_high: float, swing_low: float,
                                current_price: float) -> Dict:
    """
    Classify current price as Premium, Discount, or Equilibrium.
    Discount (below 50%): good for buying in uptrend
    Premium (above 50%): good for selling in downtrend
    0.618-0.786 (OTE - Optimal Trade Entry): highest probability zone
    """
    if swing_high <= swing_low:
        return {"zone": "undefined", "pct": 0.5}

    total_range = swing_high - swing_low
    pct         = (current_price - swing_low) / total_range

    zone = (
        "deep_discount"  if pct < 0.236 else
        "discount"       if pct < 0.5   else
        "equilibrium"    if pct < 0.618 else
        "ote"            if pct < 0.786 else   # Optimal Trade Entry
        "premium"        if pct < 1.0   else
        "deep_premium"
    )

    return {
        "zone":       zone,
        "pct":        float(pct),
        "is_buy_zone":  pct < 0.5,
        "is_sell_zone": pct > 0.5,
        "is_ote":       0.618 <= pct <= 0.786,
        "swing_high":  swing_high,
        "swing_low":   swing_low,
    }


# ── ICT SMC Strategy ──────────────────────────────────────────────────────────

class ICTSmartMoneyStrategy(BaseStrategy):
    """
    Complete ICT Smart Money Concepts strategy.
    Combines all 5 concepts into a unified signal.

    Signal logic (confluence required — multiple concepts must align):
    LONG signal requires:
      - Bullish market structure (BOS to upside) OR recent liquidity sweep
      - Price in discount zone (below 50% of recent range)
      - Price at or near bullish Order Block
      - Bullish FVG nearby acting as target
      Confidence = number of aligned concepts / total concepts

    SHORT signal:
      - Bearish structure
      - Price in premium zone
      - Price at bearish Order Block
      - Bearish FVG target
    """

    name = "ict_smart_money"

    def __init__(self):
        self._ob_detector  = OrderBlockDetector(lookback=50, min_move_pct=0.5)
        self._fvg_detector = FairValueGapDetector()
        self._struct_det   = StructureBreakDetector(lookback=3)
        self._lp_detector  = LiquidityPoolDetector()

    def generate_signal(self, df: pd.DataFrame, symbol: str,
                         regime: str = "") -> Optional[TradeSignal]:
        return self.generate(symbol, df, None)

    def generate(self, symbol: str, df: pd.DataFrame,
                  extras: Dict = None) -> Optional[TradeSignal]:
        if len(df) < 50:
            return None

        closes = df["close"].values
        highs  = df["high"].values
        lows   = df["low"].values
        current_price = float(closes[-1])

        # ── 1. Market structure ────────────────────────────────────────────
        levels, bias = self._struct_det.detect(df)

        # ── 2. Order blocks ────────────────────────────────────────────────
        order_blocks = self._ob_detector.detect(df)

        # ── 3. Fair value gaps ─────────────────────────────────────────────
        fvgs = self._fvg_detector.detect(df, min_gap_pct=0.05)

        # ── 4. Liquidity pools ─────────────────────────────────────────────
        lp_pools  = self._lp_detector.detect(df)
        sweep_sig = self._lp_detector.recent_sweep_signal(df, lp_pools)

        # ── 5. Premium / Discount zone ─────────────────────────────────────
        # Use last significant swing
        sh_indices, sl_indices = find_swing_highs_lows(df, 5)
        if sh_indices and sl_indices:
            recent_sh = float(highs[sh_indices[-1]])
            recent_sl = float(lows[sl_indices[-1]])
            pd_zone   = get_premium_discount_zone(recent_sh, recent_sl, current_price)
        else:
            pd_zone   = {"zone": "undefined", "pct": 0.5,
                          "is_buy_zone": False, "is_sell_zone": False, "is_ote": False}

        # ── Confluence scoring ─────────────────────────────────────────────
        long_score  = 0.0
        short_score = 0.0

        # Structure alignment
        if bias == "bullish":
            long_score  += 0.25
        elif bias == "bearish":
            short_score += 0.25

        # Liquidity sweep reversal (highest weight — pure smart money signal)
        if sweep_sig.get("is_sweep"):
            if sweep_sig.get("direction") == 1:
                long_score  += 0.35
            elif sweep_sig.get("direction") == -1:
                short_score += 0.35

        # Order block alignment
        bull_ob = self._ob_detector.price_in_order_block(current_price, order_blocks, 1)
        bear_ob = self._ob_detector.price_in_order_block(current_price, order_blocks, -1)
        if bull_ob:
            long_score  += 0.20 * bull_ob.strength
        if bear_ob:
            short_score += 0.20 * bear_ob.strength

        # Premium / Discount zone
        if pd_zone.get("is_buy_zone"):
            long_score  += 0.15 + (0.05 if pd_zone.get("is_ote") else 0)
        if pd_zone.get("is_sell_zone"):
            short_score += 0.15 + (0.05 if pd_zone.get("is_ote") else 0)

        # FVG as confirmation
        near_bull_fvg = self._fvg_detector.nearest_unfilled_gap(current_price, fvgs, 1)
        near_bear_fvg = self._fvg_detector.nearest_unfilled_gap(current_price, fvgs, -1)
        if near_bull_fvg and near_bull_fvg.is_price_inside(current_price):
            long_score  += 0.15
        if near_bear_fvg and near_bear_fvg.is_price_inside(current_price):
            short_score += 0.15

        # Determine signal
        min_confluence = 0.45   # need at least 45% confluence
        if long_score >= min_confluence and long_score > short_score:
            direction = 1
            strength  = long_score
        elif short_score >= min_confluence and short_score > long_score:
            direction = -1
            strength  = short_score
        else:
            return None

        # SL/TP using ICT logic
        atr_val = float(df.get("atr_14", df["high"] - df["low"]).iloc[-1]
                        if "atr_14" in df.columns
                        else (highs[-1] - lows[-1]))

        if direction == 1:
            # Long: SL below the order block or recent swing low
            if bull_ob:
                sl = bull_ob.low - atr_val * 0.3
            else:
                sl = current_price - atr_val * 2
            tp = current_price + atr_val * 4   # 2:1 minimum R:R
        else:
            if bear_ob:
                sl = bear_ob.high + atr_val * 0.3
            else:
                sl = current_price + atr_val * 2
            tp = current_price - atr_val * 4

        return TradeSignal(
            direction  = direction,
            strength   = float(strength),
            entry_price = current_price,
            stop_loss   = sl,
            take_profit = tp,
            metadata    = {
                "bias":           bias,
                "pd_zone":        pd_zone.get("zone", ""),
                "has_ob":         bull_ob is not None or bear_ob is not None,
                "has_fvg":        near_bull_fvg is not None or near_bear_fvg is not None,
                "sweep_detected": sweep_sig.get("is_sweep", False),
                "long_score":     long_score,
                "short_score":    short_score,
                "strategy":       self.name,
            }
        )

    def get_analysis(self, df: pd.DataFrame) -> Dict:
        """Return full SMC analysis for dashboard display."""
        if len(df) < 30:
            return {}
        obs    = self._ob_detector.detect(df)
        fvgs   = self._fvg_detector.detect(df)
        levels, bias = self._struct_det.detect(df)
        pools  = self._lp_detector.detect(df)

        return {
            "bias":         bias,
            "order_blocks": len([b for b in obs if not b.mitigated]),
            "fvg_count":    len(fvgs),
            "lp_count":     len(pools),
            "structure_levels": len(levels),
            "nearest_bull_ob": (
                {"high": obs[0].high, "low": obs[0].low, "strength": obs[0].strength}
                if obs and obs[0].direction == 1 else None),
            "nearest_fvg": (
                {"top": fvgs[0].top, "bottom": fvgs[0].bottom, "dir": fvgs[0].direction}
                if fvgs else None),
        }
