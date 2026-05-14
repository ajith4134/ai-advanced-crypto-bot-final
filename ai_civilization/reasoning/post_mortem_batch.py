"""
Batch post-mortem — clusters failure factors across many closed trades.

Step 4 produces a per-trade PostMortem. This module aggregates many of those
into actionable patterns:
  - top_factors:           most frequent factor codes across the window
  - factor_cooccurrence:   which factors co-fire together
  - recurring_patterns:    factor combos that fire repeatedly with high pnl impact
  - chronic_pairs:         (strategy, regime, factor) triples appearing repeatedly
"""
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from core.logger import get_logger
from ai_civilization.data_bus.bot_reader import get_bot_reader
from ai_civilization.reflection.post_mortem import run_post_mortem

log = get_logger("civ.reasoning.batch_post_mortem")


@dataclass
class BatchPostMortem:
    n_trades:         int  = 0
    n_with_factors:   int  = 0
    top_factors:      list = field(default_factory=list)   # [(factor_code, count), ...]
    factor_cooccurrence: list = field(default_factory=list)  # [(("A","B"), count), ...]
    chronic_pairs:    list = field(default_factory=list)   # [((strat, regime, factor), count), ...]
    avg_loss_per_factor: dict = field(default_factory=dict)
    summary_text:     str  = ""


def run_batch_post_mortem(window_size: int = 200) -> BatchPostMortem:
    closed = get_bot_reader().get_closed_trades(limit=window_size)
    if not closed:
        return BatchPostMortem(summary_text="no closed trades available")

    factor_counter      : Counter = Counter()
    factor_loss_avg     : dict[str, list[float]] = defaultdict(list)
    cooccur             : Counter = Counter()
    chronic             : Counter = Counter()
    n_with_factors = 0

    for t in closed:
        try:
            pm = run_post_mortem(t)
        except Exception:
            continue
        if not pm.factors_present:
            continue
        n_with_factors += 1
        factor_codes = sorted({f.name for f in pm.factors_present})
        for code in factor_codes:
            factor_counter[code] += 1
            factor_loss_avg[code].append(float(pm.pnl_pct))
            chronic[(pm.strategy, pm.regime, code)] += 1
        # Pair-wise co-occurrence
        for i, a in enumerate(factor_codes):
            for b in factor_codes[i+1:]:
                cooccur[(a, b)] += 1

    top_factors = factor_counter.most_common(10)
    cooccur_top = sorted(cooccur.items(), key=lambda x: -x[1])[:8]
    chronic_top = sorted(chronic.items(), key=lambda x: -x[1])[:8]
    avg_loss = {
        code: float(np.mean(vals))
        for code, vals in factor_loss_avg.items()
        if len(vals) >= 3
    }

    bpm = BatchPostMortem(
        n_trades=len(closed),
        n_with_factors=n_with_factors,
        top_factors=top_factors,
        factor_cooccurrence=cooccur_top,
        chronic_pairs=chronic_top,
        avg_loss_per_factor=avg_loss,
    )
    bpm.summary_text = _render(bpm)
    return bpm


def _render(b: BatchPostMortem) -> str:
    if b.n_trades == 0:
        return "[BatchPostMortem] no data"
    lines = [
        f"[BatchPostMortem] trades_analyzed={b.n_trades}  "
        f"with_factors={b.n_with_factors}  "
        f"factor_rate={b.n_with_factors/max(b.n_trades,1):.1%}",
    ]
    if b.top_factors:
        lines.append("  top factors:")
        for code, n in b.top_factors:
            avg = b.avg_loss_per_factor.get(code)
            avg_s = f"  avg_pnl={avg:+.2f}%" if avg is not None else ""
            lines.append(f"    - {code}: {n}{avg_s}")
    if b.factor_cooccurrence:
        lines.append("  co-occurring factor pairs:")
        for (a, c), n in b.factor_cooccurrence[:5]:
            lines.append(f"    - {a} + {c}: {n}")
    if b.chronic_pairs:
        lines.append("  chronic (strategy, regime, factor) triples:")
        for (s, r, code), n in b.chronic_pairs[:5]:
            lines.append(f"    - {s} @ {r} -> {code}: {n}")
    return "\n".join(lines)
