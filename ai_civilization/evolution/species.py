"""
Species classifier — keyword-based mapping from strategy_name to species.

Used during seeding (Step 6) and after mutation (Step 7 may reclassify when
a mutation drifts a genome across species boundaries).
"""
from ai_civilization.evolution.genome import (
    SPECIES_MOMENTUM, SPECIES_TREND, SPECIES_MEAN_REVERSION,
    SPECIES_BREAKOUT, SPECIES_PATTERN, SPECIES_VOLUME,
    SPECIES_STATISTICAL_ARB, SPECIES_ORDERFLOW, SPECIES_SENTIMENT,
    SPECIES_UNKNOWN,
)


# Order matters — first match wins. More specific keywords listed before broader ones.
_SPECIES_RULES: list[tuple[str, list[str]]] = [
    (SPECIES_STATISTICAL_ARB, ["stat_arb", "cross_exchange", "pairs_trade", "spread_arb"]),
    (SPECIES_ORDERFLOW,       ["orderflow", "order_flow", "depth", "lob_imbalance",
                               "tape_aggression"]),
    (SPECIES_BREAKOUT,        ["breakout", "donchian", "range_break", "atr_breakout",
                               "channel_breakout"]),
    (SPECIES_MOMENTUM,        ["momentum", "roc", "wyckoff", "thrust", "impulse"]),
    (SPECIES_TREND,           ["trend", "ema_cross", "macd", "adx", "sar",
                               "linreg", "supertrend"]),
    (SPECIES_MEAN_REVERSION,  ["rsi", "willr", "stoch", "bollinger", "zscore",
                               "reversion", "mfi_divergence"]),
    (SPECIES_VOLUME,          ["volume", "obv", "cvd", "vwap", "vsa"]),
    (SPECIES_PATTERN,         ["pattern", "candlestick", "chart_pattern",
                               "harmonic", "fractal"]),
    (SPECIES_SENTIMENT,       ["sentiment", "social", "news", "fear_greed"]),
]


def classify_species(strategy_name: str) -> str:
    name = (strategy_name or "").lower()
    for species, keywords in _SPECIES_RULES:
        for kw in keywords:
            if kw in name:
                return species
    return SPECIES_UNKNOWN


def all_species() -> list[str]:
    return [
        SPECIES_MOMENTUM, SPECIES_TREND, SPECIES_MEAN_REVERSION,
        SPECIES_BREAKOUT, SPECIES_PATTERN, SPECIES_VOLUME,
        SPECIES_STATISTICAL_ARB, SPECIES_ORDERFLOW, SPECIES_SENTIMENT,
        SPECIES_UNKNOWN,
    ]
