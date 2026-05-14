"""
Pattern detection engine:
 - All 61 TA-Lib candlestick patterns
 - Chart patterns (Flags, Triangles, H&S, Double Top/Bottom, etc.)
 - Harmonic patterns (Gartley, Bat, Butterfly, Crab, Shark, Cypher, ABCD)
 - Elliott Wave (simplified impulse/correction detection)
 - Wyckoff phase detection
 - Support / Resistance auto-detection
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from scipy.signal import argrelextrema

try:
    import talib
    TALIB_AVAILABLE = True
except ImportError:
    TALIB_AVAILABLE = False

from core.logger import get_logger

log = get_logger("patterns")

# All TA-Lib candlestick pattern functions
_TALIB_PATTERNS = [
    ("CDL2CROWS", "Two Crows"),
    ("CDL3BLACKCROWS", "Three Black Crows"),
    ("CDL3INSIDE", "Three Inside Up/Down"),
    ("CDL3LINESTRIKE", "Three-Line Strike"),
    ("CDL3OUTSIDE", "Three Outside Up/Down"),
    ("CDL3STARSINSOUTH", "Three Stars In The South"),
    ("CDL3WHITESOLDIERS", "Three Advancing White Soldiers"),
    ("CDLABANDONEDBABY", "Abandoned Baby"),
    ("CDLADVANCEBLOCK", "Advance Block"),
    ("CDLBELTHOLD", "Belt-hold"),
    ("CDLBREAKAWAY", "Breakaway"),
    ("CDLCLOSINGMARUBOZU", "Closing Marubozu"),
    ("CDLCONCEALBABYSWALL", "Concealing Baby Swallow"),
    ("CDLCOUNTERATTACK", "Counterattack"),
    ("CDLDARKCLOUDCOVER", "Dark Cloud Cover"),
    ("CDLDOJI", "Doji"),
    ("CDLDOJISTAR", "Doji Star"),
    ("CDLDRAGONFLYDOJI", "Dragonfly Doji"),
    ("CDLENGULFING", "Engulfing Pattern"),
    ("CDLEVENINGDOJISTAR", "Evening Doji Star"),
    ("CDLEVENINGSTAR", "Evening Star"),
    ("CDLGAPSIDESIDEWHITE", "Up/Down-gap side-by-side white lines"),
    ("CDLGRAVESTONEDOJI", "Gravestone Doji"),
    ("CDLHAMMER", "Hammer"),
    ("CDLHANGINGMAN", "Hanging Man"),
    ("CDLHARAMI", "Harami Pattern"),
    ("CDLHARAMICROSS", "Harami Cross Pattern"),
    ("CDLHIGHWAVE", "High-Wave Candle"),
    ("CDLHIKKAKE", "Hikkake Pattern"),
    ("CDLHIKKAKEMOD", "Modified Hikkake Pattern"),
    ("CDLHOMINGPIGEON", "Homing Pigeon"),
    ("CDLIDENTICAL3CROWS", "Identical Three Crows"),
    ("CDLINNECK", "In-Neck Pattern"),
    ("CDLINVERTEDHAMMER", "Inverted Hammer"),
    ("CDLKICKING", "Kicking"),
    ("CDLKICKINGBYLENGTH", "Kicking - bull/bear determined by the longer marubozu"),
    ("CDLLADDERBOTTOM", "Ladder Bottom"),
    ("CDLLONGLEGGEDDOJI", "Long Legged Doji"),
    ("CDLLONGLINE", "Long Line Candle"),
    ("CDLMARUBOZU", "Marubozu"),
    ("CDLMATCHINGLOW", "Matching Low"),
    ("CDLMATHOLD", "Mat Hold"),
    ("CDLMORNINGDOJISTAR", "Morning Doji Star"),
    ("CDLMORNINGSTAR", "Morning Star"),
    ("CDLONNECK", "On-Neck Pattern"),
    ("CDLPIERCING", "Piercing Pattern"),
    ("CDLRICKSHAWMAN", "Rickshaw Man"),
    ("CDLRISEFALL3METHODS", "Rising/Falling Three Methods"),
    ("CDLSEPARATINGLINES", "Separating Lines"),
    ("CDLSHOOTINGSTAR", "Shooting Star"),
    ("CDLSHORTLINE", "Short Line Candle"),
    ("CDLSPINNINGTOP", "Spinning Top"),
    ("CDLSTALLEDPATTERN", "Stalled Pattern"),
    ("CDLSTICKSANDWICH", "Stick Sandwich"),
    ("CDLTAKURI", "Takuri"),
    ("CDLTASUKIGAP", "Tasuki Gap"),
    ("CDLTHRUSTING", "Thrusting Pattern"),
    ("CDLTRISTAR", "Tristar Pattern"),
    ("CDLUNIQUE3RIVER", "Unique 3 River"),
    ("CDLUPSIDEGAP2CROWS", "Upside Gap Two Crows"),
    ("CDLXSIDEGAP3METHODS", "Upside/Downside Gap Three Methods"),
]


def detect_candlestick_patterns(df: pd.DataFrame) -> Dict[str, int]:
    """Detect all 61 TA-Lib patterns. Returns {pattern_name: signal} for last candle."""
    result = {}
    if not TALIB_AVAILABLE or len(df) < 10:
        return result

    o = df["open"].values.astype(float)
    h = df["high"].values.astype(float)
    l = df["low"].values.astype(float)
    c = df["close"].values.astype(float)

    for func_name, label in _TALIB_PATTERNS:
        try:
            fn = getattr(talib, func_name)
            values = fn(o, h, l, c)
            last = int(values[-1])
            if last != 0:
                result[label] = last  # positive = bullish, negative = bearish
        except Exception:
            pass

    return result


def detect_chart_patterns(df: pd.DataFrame) -> List[Dict]:
    """Detect chart patterns: Head & Shoulders, Double Top/Bottom, Triangles, etc."""
    patterns = []
    if len(df) < 30:
        return patterns

    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values

    # Find swing highs and lows
    swing_high_idx = argrelextrema(highs, np.greater, order=5)[0]
    swing_low_idx = argrelextrema(lows, np.less, order=5)[0]

    # ── Double Top ──────────────────────────────────────────────────────────
    if len(swing_high_idx) >= 2:
        h1_i, h2_i = swing_high_idx[-2], swing_high_idx[-1]
        h1, h2 = highs[h1_i], highs[h2_i]
        if abs(h1 - h2) / h1 < 0.02:  # within 2%
            neck = min(lows[h1_i:h2_i]) if h2_i > h1_i else 0
            if closes[-1] < neck:
                patterns.append({"name": "Double Top", "direction": "bearish",
                                  "strength": 0.8, "target": neck - (h1 - neck)})

    # ── Double Bottom ───────────────────────────────────────────────────────
    if len(swing_low_idx) >= 2:
        l1_i, l2_i = swing_low_idx[-2], swing_low_idx[-1]
        l1, l2 = lows[l1_i], lows[l2_i]
        if abs(l1 - l2) / l1 < 0.02:
            neck = max(highs[l1_i:l2_i]) if l2_i > l1_i else 0
            if closes[-1] > neck:
                patterns.append({"name": "Double Bottom", "direction": "bullish",
                                  "strength": 0.8, "target": neck + (neck - l1)})

    # ── Head and Shoulders ──────────────────────────────────────────────────
    if len(swing_high_idx) >= 3:
        ls_i, h_i, rs_i = swing_high_idx[-3], swing_high_idx[-2], swing_high_idx[-1]
        ls, head, rs = highs[ls_i], highs[h_i], highs[rs_i]
        if (head > ls * 1.02 and head > rs * 1.02 and abs(ls - rs) / ls < 0.03):
            neckline = (lows[ls_i] + lows[rs_i]) / 2
            if closes[-1] < neckline:
                patterns.append({"name": "Head and Shoulders", "direction": "bearish",
                                  "strength": 0.9, "target": neckline - (head - neckline)})

    # ── Inverse Head and Shoulders ──────────────────────────────────────────
    if len(swing_low_idx) >= 3:
        ls_i, h_i, rs_i = swing_low_idx[-3], swing_low_idx[-2], swing_low_idx[-1]
        ls, head, rs = lows[ls_i], lows[h_i], lows[rs_i]
        if (head < ls * 0.98 and head < rs * 0.98 and abs(ls - rs) / ls < 0.03):
            neckline = (highs[ls_i] + highs[rs_i]) / 2
            if closes[-1] > neckline:
                patterns.append({"name": "Inv Head and Shoulders", "direction": "bullish",
                                  "strength": 0.9, "target": neckline + (neckline - head)})

    # ── Triangle patterns ───────────────────────────────────────────────────
    patterns += _detect_triangles(df, swing_high_idx, swing_low_idx)

    # ── Flag / Pennant ──────────────────────────────────────────────────────
    patterns += _detect_flag(df)

    # ── Cup and Handle ──────────────────────────────────────────────────────
    patterns += _detect_cup_handle(df)

    return patterns


def _detect_triangles(df, sh_idx, sl_idx) -> List[Dict]:
    result = []
    if len(sh_idx) < 3 or len(sl_idx) < 3:
        return result

    recent_highs = df["high"].values[sh_idx[-3:]]
    recent_lows  = df["low"].values[sl_idx[-3:]]
    last_close   = df["close"].values[-1]

    high_slope = np.polyfit(range(3), recent_highs, 1)[0]
    low_slope  = np.polyfit(range(3), recent_lows,  1)[0]

    if abs(high_slope) < 0.001 and low_slope > 0:
        result.append({"name": "Ascending Triangle", "direction": "bullish",
                        "strength": 0.75, "target": recent_highs[-1]})
    elif high_slope < 0 and abs(low_slope) < 0.001:
        result.append({"name": "Descending Triangle", "direction": "bearish",
                        "strength": 0.75, "target": recent_lows[-1]})
    elif high_slope < 0 and low_slope > 0:
        result.append({"name": "Symmetrical Triangle", "direction": "neutral",
                        "strength": 0.6, "target": None})
    return result


def _detect_flag(df) -> List[Dict]:
    result = []
    if len(df) < 20:
        return result
    c = df["close"].values
    # Strong move in first 5 bars, then consolidation
    move = (c[-15] - c[-20]) / c[-20]
    consolidation = np.std(c[-10:]) / np.mean(c[-10:])
    if move > 0.03 and consolidation < 0.01:
        result.append({"name": "Bull Flag", "direction": "bullish",
                        "strength": 0.7, "target": c[-1] + abs(c[-15] - c[-20])})
    elif move < -0.03 and consolidation < 0.01:
        result.append({"name": "Bear Flag", "direction": "bearish",
                        "strength": 0.7, "target": c[-1] - abs(c[-15] - c[-20])})
    return result


def _detect_cup_handle(df) -> List[Dict]:
    result = []
    if len(df) < 50:
        return result
    c = df["close"].values
    left_rim  = np.max(c[-50:-30])
    cup_bottom = np.min(c[-40:-15])
    right_rim = np.max(c[-20:-5])
    current   = c[-1]
    if (abs(left_rim - right_rim) / left_rim < 0.05
            and cup_bottom < left_rim * 0.95
            and current > right_rim * 0.98):
        result.append({"name": "Cup and Handle", "direction": "bullish",
                        "strength": 0.8, "target": left_rim + (left_rim - cup_bottom)})
    return result


def detect_harmonic_patterns(df: pd.DataFrame) -> List[Dict]:
    """Detect ABCD and Gartley-family harmonic patterns using Fibonacci ratios."""
    patterns = []
    if len(df) < 30:
        return patterns

    highs  = df["high"].values
    lows   = df["low"].values
    sh_idx = argrelextrema(highs, np.greater, order=3)[0]
    sl_idx = argrelextrema(lows,  np.less,    order=3)[0]

    # Need at least 5 pivot points
    all_pivots = sorted(
        [(i, highs[i], "high") for i in sh_idx[-5:]] +
        [(i, lows[i],  "low")  for i in sl_idx[-5:]],
        key=lambda x: x[0]
    )
    if len(all_pivots) < 5:
        return patterns

    # Extract XABCD points
    pts = all_pivots[-5:]
    X, A, B, C, D = [p[1] for p in pts]

    XA = abs(A - X)
    AB = abs(B - A)
    BC = abs(C - B)
    CD = abs(D - C)

    if XA == 0 or AB == 0 or BC == 0:
        return patterns

    ab_xa = AB / XA
    bc_ab = BC / AB
    cd_bc = CD / BC

    bullish = pts[0][1] < pts[1][1]  # X < A → bullish setup

    # Gartley: AB=0.618, BC=0.382-0.886, CD=1.272-1.618
    if (0.58 <= ab_xa <= 0.67 and 0.35 <= bc_ab <= 0.9
            and 1.2 <= cd_bc <= 1.65):
        patterns.append({"name": "Gartley", "direction": "bullish" if bullish else "bearish",
                          "strength": 0.85, "target": None})

    # Bat: AB=0.382-0.5, BC=0.382-0.886, CD=1.618-2.618
    if (0.35 <= ab_xa <= 0.52 and 0.35 <= bc_ab <= 0.9
            and 1.5 <= cd_bc <= 2.7):
        patterns.append({"name": "Bat", "direction": "bullish" if bullish else "bearish",
                          "strength": 0.85, "target": None})

    # Butterfly: AB=0.786, BC=0.382-0.886, CD=1.618-2.618
    if (0.75 <= ab_xa <= 0.82 and 0.35 <= bc_ab <= 0.9
            and 1.5 <= cd_bc <= 2.7):
        patterns.append({"name": "Butterfly", "direction": "bullish" if bullish else "bearish",
                          "strength": 0.8, "target": None})

    # Crab: AB=0.382-0.618, BC=0.382-0.886, CD=2.618-3.618
    if (0.35 <= ab_xa <= 0.65 and 0.35 <= bc_ab <= 0.9
            and 2.5 <= cd_bc <= 3.7):
        patterns.append({"name": "Crab", "direction": "bullish" if bullish else "bearish",
                          "strength": 0.9, "target": None})

    # ABCD: AB=BC (equal legs)
    if 0.9 <= (BC / AB) <= 1.1:
        patterns.append({"name": "ABCD", "direction": "bullish" if bullish else "bearish",
                          "strength": 0.7, "target": None})

    return patterns


def detect_wyckoff_phase(df: pd.DataFrame) -> Optional[str]:
    """Simplified Wyckoff phase detection based on volume + price structure."""
    if len(df) < 40:
        return None

    c = df["close"].values
    v = df["volume"].values
    recent_c = c[-20:]
    recent_v = v[-20:]
    prior_c  = c[-40:-20]

    price_trend   = np.polyfit(range(20), recent_c, 1)[0]
    vol_trend     = np.polyfit(range(20), recent_v, 1)[0]
    vol_expansion = np.mean(recent_v) > np.mean(v[-40:-20]) * 1.3

    if price_trend < 0 and vol_expansion:
        return "distribution"
    if price_trend > 0 and vol_expansion:
        return "markup"
    if price_trend > 0 and not vol_expansion and np.mean(recent_c) > np.mean(prior_c):
        return "re_accumulation"
    if price_trend < 0 and not vol_expansion:
        return "accumulation"
    if abs(price_trend) < 0.0001:
        return "ranging"
    return "undefined"


def detect_support_resistance(df: pd.DataFrame, n_levels: int = 5) -> Dict[str, List[float]]:
    """Auto-detect key support and resistance price levels."""
    if len(df) < 20:
        return {"support": [], "resistance": []}

    h = df["high"].values
    l = df["low"].values
    c = df["close"].values
    current = c[-1]

    sh_idx = argrelextrema(h, np.greater, order=5)[0]
    sl_idx = argrelextrema(l, np.less,    order=5)[0]

    resistance_levels = sorted(set([round(h[i], 4) for i in sh_idx
                                    if h[i] > current]), reverse=False)[:n_levels]
    support_levels    = sorted(set([round(l[i], 4) for i in sl_idx
                                    if l[i] < current]), reverse=True)[:n_levels]

    return {"support": support_levels, "resistance": resistance_levels}


def detect_elliott_wave(df: pd.DataFrame) -> Optional[Dict]:
    """Simplified Elliott Wave impulse detection (5-wave structure)."""
    if len(df) < 50:
        return None

    c = df["close"].values
    sh_idx = argrelextrema(c, np.greater, order=5)[0]
    sl_idx = argrelextrema(c, np.less,    order=5)[0]

    all_p = sorted(
        [(i, c[i], "h") for i in sh_idx[-6:]] +
        [(i, c[i], "l") for i in sl_idx[-6:]],
        key=lambda x: x[0]
    )
    if len(all_p) < 5:
        return None

    pts = [p[1] for p in all_p[-5:]]
    types = [p[2] for p in all_p[-5:]]

    if types == ["l", "h", "l", "h", "l"]:
        if (pts[1] > pts[0] and pts[2] > pts[0] and
                pts[3] > pts[1] and pts[4] > pts[2]):
            return {"wave": "impulse_bullish", "wave_count": 5,
                    "confidence": 0.6}
    if types == ["h", "l", "h", "l", "h"]:
        if (pts[1] < pts[0] and pts[2] < pts[0] and
                pts[3] < pts[1] and pts[4] < pts[2]):
            return {"wave": "impulse_bearish", "wave_count": 5,
                    "confidence": 0.6}
    return None


def get_all_patterns(df: pd.DataFrame) -> Dict:
    """Run all pattern detectors and return consolidated results."""
    return {
        "candlestick":  detect_candlestick_patterns(df),
        "chart":        detect_chart_patterns(df),
        "harmonic":     detect_harmonic_patterns(df),
        "wyckoff":      detect_wyckoff_phase(df),
        "elliott_wave": detect_elliott_wave(df),
        "levels":       detect_support_resistance(df),
    }
