"""
Grammar-Guided Genetic Programming — Expression Tree

An expression tree represents a logical entry condition:
    (INDICATOR OP VALUE) AND/OR (INDICATOR OP VALUE) ...

Supported at two levels:
  - LEAF  : a single condition (indicator op value)
  - AND   : both sub-trees must be True
  - OR    : either sub-tree must be True

Leaf format:
    {"type": "LEAF", "indicator": "rsi_14", "operator": "<", "value": 30.0}
    {"type": "LEAF", "indicator": "zscore_20", "operator": "between",
                     "value": -2.0, "value2": -0.5}

Node format:
    {"type": "AND", "left": <tree>, "right": <tree>}
    {"type": "OR",  "left": <tree>, "right": <tree>}

The tree is stored in genome.genes.entry["expression_tree"] (JSON-serialisable).
If absent the genome falls back to its scalar signal_threshold.

Indicators available for GP (all computable from raw OHLCV DataFrame):
"""
import random
from copy import deepcopy
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

# ── Valid indicators for GP leaves ────────────────────────────────────────────
# Each entry: (name, typical_lo, typical_hi)
_INDICATORS = [
    ("rsi_14",     20.0,  80.0),
    ("zscore_20",  -3.0,   3.0),
    ("roc_5",      -5.0,   5.0),
    ("roc_10",    -10.0,  10.0),
    ("rel_volume",  0.5,   3.0),
    ("bb_pct",      0.0,   1.0),
    ("adx_14",      10.0,  50.0),
    ("macd_hist",   -2.0,   2.0),
    ("vwap_dev",   -3.0,   3.0),
    ("atr_pct",     0.2,   5.0),
]
_INDICATOR_NAMES = [n for n, _, _ in _INDICATORS]
_INDICATOR_RANGE = {n: (lo, hi) for n, lo, hi in _INDICATORS}

_OPERATORS   = ["<", ">", "between"]
_COMPARATORS = ["<", ">"]   # used when not "between"

# ── Tree construction ─────────────────────────────────────────────────────────

def random_leaf() -> Dict:
    """Create a random LEAF node."""
    name = random.choice(_INDICATOR_NAMES)
    lo, hi = _INDICATOR_RANGE[name]
    op = random.choice(_OPERATORS)
    v1 = round(random.uniform(lo, hi), 4)
    if op == "between":
        v2 = round(random.uniform(lo, hi), 4)
        if v2 < v1:
            v1, v2 = v2, v1
        return {"type": "LEAF", "indicator": name, "operator": op,
                "value": v1, "value2": v2}
    return {"type": "LEAF", "indicator": name, "operator": op, "value": v1}


def random_tree(depth: int = 0, max_depth: int = 2) -> Dict:
    """Create a random tree. Depth-limited to avoid bloat."""
    if depth >= max_depth or random.random() < 0.5:
        return random_leaf()
    node_type = random.choice(["AND", "OR"])
    return {
        "type":  node_type,
        "left":  random_tree(depth + 1, max_depth),
        "right": random_tree(depth + 1, max_depth),
    }

# ── Tree mutation ──────────────────────────────────────────────────────────────

def mutate_tree(tree: Dict, intensity: float = 0.20) -> Dict:
    """
    Apply one of 5 mutation operators to the tree.
    Returns a (deep-copied, mutated) tree.
    """
    tree = deepcopy(tree)
    op = random.choices(
        ["mutate_value", "swap_indicator", "swap_operator",
         "add_condition", "remove_condition"],
        weights=[0.35, 0.20, 0.20, 0.15, 0.10],
        k=1,
    )[0]

    if op == "mutate_value":
        _mutate_value_in_tree(tree, intensity)
    elif op == "swap_indicator":
        _swap_indicator_in_tree(tree)
    elif op == "swap_operator":
        _swap_operator_in_tree(tree)
    elif op == "add_condition":
        tree = _add_condition(tree)
    elif op == "remove_condition":
        tree = _remove_condition(tree) or tree

    return tree


def _mutate_value_in_tree(tree: Dict, intensity: float) -> None:
    """Perturb a random leaf's threshold value in-place."""
    if tree["type"] == "LEAF":
        name = tree["indicator"]
        lo, hi = _INDICATOR_RANGE.get(name, (-10.0, 10.0))
        v = float(tree["value"])
        delta = (random.random() - 0.5) * 2.0 * intensity * (hi - lo)
        tree["value"] = round(float(np.clip(v + delta, lo, hi)), 4)
        if tree.get("operator") == "between" and "value2" in tree:
            v2 = float(tree["value2"])
            delta2 = (random.random() - 0.5) * 2.0 * intensity * (hi - lo)
            tree["value2"] = round(float(np.clip(v2 + delta2, lo, hi)), 4)
            if tree["value2"] < tree["value"]:
                tree["value"], tree["value2"] = tree["value2"], tree["value"]
    else:
        target = random.choice(["left", "right"])
        _mutate_value_in_tree(tree[target], intensity)


def _swap_indicator_in_tree(tree: Dict) -> None:
    """Replace a random leaf's indicator."""
    if tree["type"] == "LEAF":
        new_name = random.choice(_INDICATOR_NAMES)
        lo, hi = _INDICATOR_RANGE[new_name]
        tree["indicator"] = new_name
        tree["value"] = round(random.uniform(lo, hi), 4)
        if tree.get("operator") == "between":
            tree["value2"] = round(random.uniform(lo, hi), 4)
            if tree["value2"] < tree["value"]:
                tree["value"], tree["value2"] = tree["value2"], tree["value"]
    else:
        target = random.choice(["left", "right"])
        _swap_indicator_in_tree(tree[target])


def _swap_operator_in_tree(tree: Dict) -> None:
    """Flip AND↔OR at a node or < ↔ > at a leaf."""
    if tree["type"] == "LEAF":
        if tree["operator"] in ("<", ">"):
            tree["operator"] = ">" if tree["operator"] == "<" else "<"
    elif tree["type"] in ("AND", "OR"):
        if random.random() < 0.5:
            tree["type"] = "OR" if tree["type"] == "AND" else "AND"
        else:
            target = random.choice(["left", "right"])
            _swap_operator_in_tree(tree[target])


def _add_condition(tree: Dict) -> Dict:
    """Wrap the tree in a new AND/OR with a fresh leaf."""
    return {
        "type":  random.choice(["AND", "OR"]),
        "left":  tree,
        "right": random_leaf(),
    }


def _remove_condition(tree: Dict) -> Optional[Dict]:
    """Remove a leaf by returning one of the two children of an AND/OR node."""
    if tree["type"] == "LEAF":
        return None   # caller keeps original if this is already a leaf
    # Return one branch and discard the other
    return deepcopy(random.choice([tree["left"], tree["right"]]))


# ── Indicator computation from OHLCV DataFrame ───────────────────────────────

def compute_indicator(name: str, df: pd.DataFrame) -> Optional[float]:
    """Compute a single indicator value from the last row of df."""
    try:
        close  = df["close"].values
        volume = df["volume"].values if "volume" in df.columns else np.ones(len(close))
        n      = len(close)
        if n < 2:
            return None

        if name == "rsi_14":
            period = min(14, n - 1)
            deltas = np.diff(close[-period - 1:])
            gains  = np.where(deltas > 0, deltas, 0.0)
            losses = np.where(deltas < 0, -deltas, 0.0)
            avg_g  = gains.mean()
            avg_l  = losses.mean()
            if avg_l == 0:
                return 100.0
            return float(100.0 - 100.0 / (1.0 + avg_g / avg_l))

        if name == "zscore_20":
            period = min(20, n)
            win    = close[-period:]
            mu, sigma = win.mean(), win.std()
            return float((close[-1] - mu) / max(sigma, 1e-9))

        if name.startswith("roc_"):
            period = int(name.split("_")[1])
            if n > period:
                return float((close[-1] - close[-period - 1]) / max(abs(close[-period - 1]), 1e-9) * 100)
            return 0.0

        if name == "rel_volume":
            period = min(20, n)
            avg_vol = volume[-period:].mean()
            return float(volume[-1] / max(avg_vol, 1e-9))

        if name == "bb_pct":
            period = min(20, n)
            win    = close[-period:]
            mu, sigma = win.mean(), win.std()
            lo_band, hi_band = mu - 2 * sigma, mu + 2 * sigma
            band_range = hi_band - lo_band
            return float((close[-1] - lo_band) / max(band_range, 1e-9))

        if name == "adx_14":
            period = min(14, n - 1)
            if "high" in df.columns and "low" in df.columns:
                hi = df["high"].values
                lo = df["low"].values
                tr = np.maximum(
                    hi[-period:] - lo[-period:],
                    np.maximum(abs(hi[-period:] - close[-period - 1:-1]),
                               abs(lo[-period:] - close[-period - 1:-1]))
                )
                return float(tr.mean() / max(close[-1], 1e-9) * 100)
            return 25.0  # neutral fallback

        if name == "macd_hist":
            if n >= 26:
                ema12 = _ema(close, 12)
                ema26 = _ema(close, 26)
                macd  = ema12 - ema26
                signal_line = _ema(np.array([macd]), 9)
                return float(macd - signal_line)
            return 0.0

        if name == "vwap_dev":
            period = min(20, n)
            typical = (close[-period:] +
                       (df["high"].values[-period:] if "high" in df.columns else close[-period:]) +
                       (df["low"].values[-period:] if "low" in df.columns else close[-period:])) / 3
            vwap = float(np.average(typical, weights=volume[-period:]))
            return float((close[-1] - vwap) / max(vwap, 1e-9) * 100)

        if name == "atr_pct":
            period = min(14, n - 1)
            if "high" in df.columns and "low" in df.columns:
                tr = np.maximum(
                    df["high"].values[-period:] - df["low"].values[-period:],
                    np.abs(df["high"].values[-period:] - close[-period - 1:-1])
                )
                return float(tr.mean() / max(close[-1], 1e-9) * 100)
            return float(np.std(close[-period:]) / max(close[-1], 1e-9) * 100)

    except Exception:
        pass
    return None


def _ema(values: np.ndarray, period: int) -> float:
    k = 2.0 / (period + 1)
    result = float(values[0])
    for v in values[1:]:
        result = float(v) * k + result * (1.0 - k)
    return result


# ── Tree evaluation ────────────────────────────────────────────────────────────

def evaluate_tree(tree: Dict, df: pd.DataFrame,
                  indicator_cache: Optional[Dict] = None) -> bool:
    """
    Evaluate the expression tree against the last row of df.
    Returns True if the conditions are met (entry signal fires).
    indicator_cache: optional dict to avoid recomputing indicators.
    """
    if indicator_cache is None:
        indicator_cache = {}

    t = tree["type"]
    if t == "AND":
        return (evaluate_tree(tree["left"],  df, indicator_cache) and
                evaluate_tree(tree["right"], df, indicator_cache))
    if t == "OR":
        return (evaluate_tree(tree["left"],  df, indicator_cache) or
                evaluate_tree(tree["right"], df, indicator_cache))
    if t == "LEAF":
        name = tree["indicator"]
        if name not in indicator_cache:
            indicator_cache[name] = compute_indicator(name, df)
        val = indicator_cache.get(name)
        if val is None:
            return False   # can't compute — neutral (don't block)
        op = tree["operator"]
        v1 = float(tree["value"])
        if op == "<":
            return val < v1
        if op == ">":
            return val > v1
        if op == "between":
            v2 = float(tree.get("value2", v1))
            return v1 <= val <= v2
    return False


def tree_depth(tree: Dict) -> int:
    """Return the depth of the tree."""
    if tree["type"] == "LEAF":
        return 1
    return 1 + max(tree_depth(tree["left"]), tree_depth(tree["right"]))


def tree_leaf_count(tree: Dict) -> int:
    """Count the number of leaf nodes."""
    if tree["type"] == "LEAF":
        return 1
    return tree_leaf_count(tree["left"]) + tree_leaf_count(tree["right"])
