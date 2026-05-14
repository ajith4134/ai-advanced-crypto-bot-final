"""
Per-trade post-mortem — runs after every closed trade.

Analyzes the trade against all available memory tiers and produces:
  - factors_present: which contributing factors were detected
  - lessons:         candidate semantic rules to upsert
  - importance:      score for episodic-memory inclusion
  - text_summary:    template NLG for dashboard

Pure rule-based. Each factor is a small, falsifiable check; new factors are
trivial to add. The post-mortem never blocks the bot — exceptions inside
factor checks are isolated and logged.
"""
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

from core.logger import get_logger
from ai_civilization.memory.procedural import get_procedural

log = get_logger("civ.reflection.post_mortem")


@dataclass
class Factor:
    name:     str
    severity: float           # 0-1 (1 = strong contribution to outcome)
    evidence: str
    polarity: str = "neutral" # "win_factor" | "loss_factor" | "neutral"


@dataclass
class Lesson:
    rule_text:  str
    conditions: dict
    confidence: float


@dataclass
class PostMortem:
    trade_id:          str            = ""
    strategy:          str            = ""
    regime:            str            = ""
    won:               bool           = False
    pnl_pct:           float          = 0.0
    factors_present:   list           = field(default_factory=list)   # list[Factor]
    lessons:           list           = field(default_factory=list)   # list[Lesson]
    importance:        float          = 0.0
    text_summary:      str            = ""


# ── Helpers ──────────────────────────────────────────────────────────────────

def _hour_of(t: dict) -> int:
    ts = t.get("opened_at") or t.get("entry_time") or t.get("closed_at")
    if isinstance(ts, datetime):
        return ts.hour
    try:
        return datetime.fromisoformat(str(ts).replace("Z", "+00:00")).hour
    except Exception:
        return 0


def _f(t: dict, *keys, default=0.0) -> float:
    for k in keys:
        v = t.get(k)
        if v is None:
            continue
        try:
            return float(v)
        except Exception:
            continue
    return float(default)


def _s(t: dict, *keys, default="unknown") -> str:
    for k in keys:
        v = t.get(k)
        if v is None or v == "":
            continue
        return str(v)
    return default


# ── Factor checks ────────────────────────────────────────────────────────────

def _factor_strategy_regime_fit(trade: dict) -> Optional[Factor]:
    """Was this strategy/regime/hour known to underperform from procedural memory?"""
    strat  = _s(trade, "strategy", "strategy_name")
    regime = _s(trade, "regime", "market_regime").lower()
    hour   = _hour_of(trade)
    profile = get_procedural().get_profile(strat, regime, hour)
    if not profile or int(profile["n_trades"]) < 10:
        return None
    wr = float(profile["win_rate"])
    pnl_pct = _f(trade, "pnl_pct")
    if wr <= 0.40 and pnl_pct < 0:
        return Factor(
            name="LOW_WR_CELL_LOSS",
            severity=min(1.0, (0.50 - wr) * 2.0 + 0.3),
            evidence=f"cell WR={wr:.2f} over {profile['n_trades']} trades",
            polarity="loss_factor",
        )
    if wr >= 0.60 and pnl_pct > 0:
        return Factor(
            name="HIGH_WR_CELL_WIN",
            severity=min(1.0, (wr - 0.50) * 2.0 + 0.2),
            evidence=f"cell WR={wr:.2f} over {profile['n_trades']} trades",
            polarity="win_factor",
        )
    return None


def _factor_loser_fingerprint(trade: dict) -> Optional[Factor]:
    """High MAE early relative to MFE — classic 'loser fingerprint'."""
    mfe = _f(trade, "mfe_pct")
    mae = _f(trade, "mae_pct")
    pnl_pct = _f(trade, "pnl_pct")
    if mae <= 0 or mfe < 0:
        return None
    if pnl_pct < 0 and mae > 0.8 and mfe < 0.3:
        return Factor(
            name="LOSER_FINGERPRINT",
            severity=min(1.0, mae / 2.0),
            evidence=f"MFE={mfe:.2f}% but MAE={mae:.2f}% before stop-out",
            polarity="loss_factor",
        )
    if pnl_pct > 0 and mfe > 1.5 and mae < mfe * 0.5:
        return Factor(
            name="WINNER_FINGERPRINT",
            severity=min(1.0, mfe / 3.0),
            evidence=f"strong MFE={mfe:.2f}%, controlled MAE={mae:.2f}%",
            polarity="win_factor",
        )
    return None


def _factor_capital_heat(trade: dict) -> Optional[Factor]:
    heat = _f(trade, "capital_heat", "portfolio_heat", default=-1.0)
    if heat < 0:
        return None
    if heat >= 0.75 and _f(trade, "pnl_pct") < 0:
        return Factor(
            name="CROWDED_PORTFOLIO_LOSS",
            severity=min(1.0, heat),
            evidence=f"capital_heat={heat:.2f} at entry",
            polarity="loss_factor",
        )
    return None


def _factor_confidence_miscalibration(trade: dict) -> Optional[Factor]:
    conf = _f(trade, "confidence", "signal_confidence", default=-1.0)
    if conf < 0:
        return None
    pnl_pct = _f(trade, "pnl_pct")
    if conf >= 75 and pnl_pct < 0:
        return Factor(
            name="HIGH_CONF_LOSS",
            severity=min(1.0, conf / 100.0),
            evidence=f"entered at conf={conf:.0f}% but lost",
            polarity="loss_factor",
        )
    if conf < 55 and pnl_pct > 0:
        return Factor(
            name="LOW_CONF_WIN",
            severity=0.5,
            evidence=f"entered at conf={conf:.0f}% and won",
            polarity="win_factor",
        )
    return None


_FACTOR_CHECKS = [
    _factor_strategy_regime_fit,
    _factor_loser_fingerprint,
    _factor_capital_heat,
    _factor_confidence_miscalibration,
]


# ── Lesson synthesis ─────────────────────────────────────────────────────────

def _synthesize_lessons(
    trade: dict, factors: list[Factor]
) -> list[Lesson]:
    lessons: list[Lesson] = []
    strat  = _s(trade, "strategy", "strategy_name")
    regime = _s(trade, "regime", "market_regime").lower()
    hour   = _hour_of(trade)
    bucket = (hour // 6) * 6

    for f in factors:
        if f.polarity != "loss_factor" or f.severity < 0.4:
            continue
        if f.name == "LOW_WR_CELL_LOSS":
            lessons.append(Lesson(
                rule_text=f"avoid {strat} during {regime} regime hour bucket {bucket}",
                conditions={"strategy": strat, "regime": regime,
                            "hour_bucket": bucket, "factor": f.name},
                confidence=min(0.9, 0.5 + f.severity * 0.4),
            ))
        elif f.name == "LOSER_FINGERPRINT":
            lessons.append(Lesson(
                rule_text=f"early MAE > 0.8% with weak MFE predicts loss in {strat}",
                conditions={"strategy": strat, "factor": f.name},
                confidence=min(0.85, 0.5 + f.severity * 0.35),
            ))
        elif f.name == "CROWDED_PORTFOLIO_LOSS":
            lessons.append(Lesson(
                rule_text=f"entries at capital heat >= 0.75 risk losses",
                conditions={"factor": f.name, "heat_threshold": 0.75},
                confidence=min(0.80, 0.5 + f.severity * 0.30),
            ))
        elif f.name == "HIGH_CONF_LOSS":
            lessons.append(Lesson(
                rule_text=f"high-confidence signals in {strat} can still fail; "
                          f"calibration check needed",
                conditions={"strategy": strat, "factor": f.name},
                confidence=0.55,
            ))

    for f in factors:
        if f.polarity == "win_factor" and f.severity >= 0.5:
            if f.name == "HIGH_WR_CELL_WIN":
                lessons.append(Lesson(
                    rule_text=f"{strat} in {regime} hour bucket {bucket} is a reliable cell",
                    conditions={"strategy": strat, "regime": regime,
                                "hour_bucket": bucket, "factor": f.name},
                    confidence=min(0.9, 0.5 + f.severity * 0.4),
                ))
            elif f.name == "WINNER_FINGERPRINT":
                lessons.append(Lesson(
                    rule_text=f"{strat} winners show MFE >= 1.5% with controlled MAE",
                    conditions={"strategy": strat, "factor": f.name},
                    confidence=0.65,
                ))
    return lessons


# ── Importance scoring (episodic gate) ───────────────────────────────────────

def _importance_score(trade: dict, factors: list[Factor]) -> float:
    pnl_pct = abs(_f(trade, "pnl_pct"))
    factor_weight = sum(f.severity for f in factors) / max(len(factors), 1)
    return float(min(5.0, pnl_pct * 0.05 + factor_weight * 1.5))


# ── NLG ──────────────────────────────────────────────────────────────────────

def _render(post: PostMortem) -> str:
    head = (
        f"[Post-Mortem] {post.strategy}@{post.regime} "
        f"trade={post.trade_id} pnl_pct={post.pnl_pct:+.2f}% "
        f"won={post.won} importance={post.importance:.2f}"
    )
    if not post.factors_present and not post.lessons:
        return head + "\n  no notable factors"
    lines = [head]
    if post.factors_present:
        lines.append("  factors:")
        for f in sorted(post.factors_present, key=lambda x: -x.severity):
            lines.append(f"    - {f.name} ({f.severity:.2f}, {f.polarity}): {f.evidence}")
    if post.lessons:
        lines.append("  lessons:")
        for l in post.lessons:
            lines.append(f"    + (conf {l.confidence:.2f}) {l.rule_text}")
    return "\n".join(lines)


# ── Public entry point ──────────────────────────────────────────────────────

def run_post_mortem(trade: dict) -> PostMortem:
    """Analyze a single closed trade. Returns a PostMortem report."""
    factors: list[Factor] = []
    for check in _FACTOR_CHECKS:
        try:
            f = check(trade)
            if f is not None:
                factors.append(f)
        except Exception as e:
            log.debug(f"factor check {check.__name__} failed: {e}")

    lessons = _synthesize_lessons(trade, factors)
    importance = _importance_score(trade, factors)

    pm = PostMortem(
        trade_id        = str(trade.get("id") or trade.get("trade_id") or ""),
        strategy        = _s(trade, "strategy", "strategy_name"),
        regime          = _s(trade, "regime", "market_regime").lower(),
        won             = _f(trade, "pnl_pct") > 0,
        pnl_pct         = _f(trade, "pnl_pct"),
        factors_present = factors,
        lessons         = lessons,
        importance      = importance,
    )
    pm.text_summary = _render(pm)
    return pm
