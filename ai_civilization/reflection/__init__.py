"""
Reflection — recursive self-improvement loops.

Per-trade  -> post_mortem.run(trade)            (immediate factor analysis)
Per-session-> session_review()                  (every N trades)
Per-day    -> daily_review()                    (rolls semantic rules)
Per-week   -> weekly_review()                   (long-horizon drift signals)

All pure local code. No LLM. Lessons land in semantic + episodic memory.
Subscribes to core.event_bus TRADE_CLOSED for automatic per-trade reflection
once Step 12 hooks the civilization into bot startup.
"""
from ai_civilization.reflection.post_mortem        import PostMortem, run_post_mortem
from ai_civilization.reflection.drift_detection    import DriftReport, detect_drift
from ai_civilization.reflection.reflect_and_evolve import (
    Reflector,
    get_reflector,
)

__all__ = [
    "PostMortem", "run_post_mortem",
    "DriftReport", "detect_drift",
    "Reflector", "get_reflector",
]
