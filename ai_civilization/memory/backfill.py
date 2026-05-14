"""
Backfill — seed the 6 memory tiers from the bot's existing closed-trade history.

Idempotent and fast. Reads through ai_civilization.data_bus.bot_reader (which
calls database.db_manager.get_closed_trades). Populates:
  procedural   — running stats per (strategy x regime x hour_bucket)
  episodic     — top wins / top losses by absolute pnl
  short_term   — last N closed trades
  semantic     — coarse rules from the procedural table
  strategic    — composition snapshot per regime (best-effort)
  psychological- skipped at backfill (populated live by Step 9)

Safe to run repeatedly; procedural upserts and semantic upserts are idempotent.
Episodic / strategic / short_term inserts include a backfill tag so they can
be cleaned and re-run.
"""
import json
from datetime import datetime, timezone
from typing import Any

import numpy as np

from core.logger import get_logger
from ai_civilization.data_bus.bot_reader import get_bot_reader
from ai_civilization.memory.short_term    import get_short_term
from ai_civilization.memory.episodic      import get_episodic
from ai_civilization.memory.semantic      import get_semantic
from ai_civilization.memory.procedural    import get_procedural
from ai_civilization.memory.strategic     import get_strategic

log = get_logger("civ.memory.backfill")


_BACKFILL_TAG = "backfill_v1"
_TOP_EVENTS   = 30          # top wins + top losses preserved as episodic
_RECENT_KEEP  = 200         # last N trades into short-term


def _hour_of(ts: Any) -> int:
    if ts is None:
        return 0
    if isinstance(ts, datetime):
        return ts.hour
    try:
        return datetime.fromisoformat(str(ts).replace("Z", "+00:00")).hour
    except Exception:
        return 0


def _pnl_pct(t: dict) -> float:
    for k in ("pnl_pct", "pnl_percent", "pnl_pct_realized"):
        v = t.get(k)
        if v is not None:
            try:
                return float(v)
            except Exception:
                pass
    return 0.0


def _won(t: dict) -> bool:
    return _pnl_pct(t) > 0


def _strategy(t: dict) -> str:
    return str(t.get("strategy") or t.get("strategy_name") or "unknown")


def _regime(t: dict) -> str:
    return str(t.get("regime") or t.get("market_regime") or "unknown").lower()


def run_backfill(max_trades: int = 5000) -> dict:
    """Returns counts for each tier touched."""
    closed = get_bot_reader().get_closed_trades(limit=max_trades)
    if not closed:
        log.info("Backfill: no closed trades available; tiers left empty.")
        return {"closed_trades": 0}

    # ── 1. Procedural — recompute the entire (strategy x regime x bucket) table
    by_cell: dict[tuple, list[dict]] = {}
    for t in closed:
        cell = (_strategy(t), _regime(t), (_hour_of(t.get("opened_at") or t.get("closed_at")) // 6) * 6)
        by_cell.setdefault(cell, []).append(t)

    procedural = get_procedural()
    for (strat, regime, bucket), trades in by_cell.items():
        n = len(trades)
        wr  = sum(1 for tr in trades if _won(tr)) / n
        pnl = float(np.mean([_pnl_pct(tr) for tr in trades]))
        mfe = float(np.mean([float(tr.get("mfe_pct") or 0) for tr in trades]))
        mae = float(np.mean([float(tr.get("mae_pct") or 0) for tr in trades]))
        procedural._store.upsert_procedural(
            strategy=strat, regime=regime, hour_bucket=bucket,
            n_trades=n, win_rate=wr, avg_mfe=mfe, avg_mae=mae, avg_pnl=pnl,
        )

    # ── 2. Episodic — top wins and top losses
    episodic = get_episodic()
    sorted_pos = sorted(closed, key=_pnl_pct, reverse=True)[:_TOP_EVENTS]
    sorted_neg = sorted(closed, key=_pnl_pct)[:_TOP_EVENTS]
    pnls = [_pnl_pct(t) for t in closed]
    pnl_std = float(np.std(pnls)) if pnls else 1.0
    pnl_std = pnl_std if pnl_std > 1e-9 else 1.0

    for t in sorted_pos + sorted_neg:
        importance = abs(_pnl_pct(t)) / pnl_std
        episodic.force_record(
            event_kind = "trade_win" if _won(t) else "trade_loss",
            content    = {
                "strategy": _strategy(t),
                "regime":   _regime(t),
                "pnl_pct":  _pnl_pct(t),
                "mfe_pct":  t.get("mfe_pct"),
                "mae_pct":  t.get("mae_pct"),
                "opened_at": str(t.get("opened_at") or ""),
                "closed_at": str(t.get("closed_at") or ""),
            },
            importance = importance,
            tags       = _BACKFILL_TAG,
        )

    # ── 3. Short-term — recent N
    st = get_short_term()
    for t in closed[-_RECENT_KEEP:]:
        st.add(
            kind    = "closed_trade",
            content = {
                "strategy": _strategy(t),
                "regime":   _regime(t),
                "pnl_pct":  _pnl_pct(t),
            },
            tags    = _BACKFILL_TAG,
        )

    # ── 4. Semantic — coarse rules from procedural cells
    sem = get_semantic()
    rules = 0
    for (strat, regime, bucket), trades in by_cell.items():
        if len(trades) < 20:
            continue
        wr = sum(1 for tr in trades if _won(tr)) / len(trades)
        if wr <= 0.40:
            sem.add_rule(
                rule_text  = f"strategy {strat} fails in {regime} regime, hour bucket {bucket}",
                conditions = {"strategy": strat, "regime": regime, "hour_bucket": bucket,
                              "win_rate_observed": round(wr, 3),
                              "n_trades": len(trades)},
                confidence = max(0.4, 1.0 - wr),
                tags       = _BACKFILL_TAG,
            )
            rules += 1
        elif wr >= 0.60:
            sem.add_rule(
                rule_text  = f"strategy {strat} thrives in {regime} regime, hour bucket {bucket}",
                conditions = {"strategy": strat, "regime": regime, "hour_bucket": bucket,
                              "win_rate_observed": round(wr, 3),
                              "n_trades": len(trades)},
                confidence = wr,
                tags       = _BACKFILL_TAG,
            )
            rules += 1

    # ── 5. Strategic — best per-regime composition snapshot
    strategic = get_strategic()
    by_regime: dict[str, list[dict]] = {}
    for t in closed:
        by_regime.setdefault(_regime(t), []).append(t)
    for regime, trades in by_regime.items():
        comp_counts: dict[str, int] = {}
        for tr in trades:
            comp_counts[_strategy(tr)] = comp_counts.get(_strategy(tr), 0) + 1
        total = sum(comp_counts.values())
        if total == 0:
            continue
        composition = {k: round(v / total, 3) for k, v in comp_counts.items()}
        pnls_r = [_pnl_pct(tr) for tr in trades]
        sharpe = float(np.mean(pnls_r) / (np.std(pnls_r) + 1e-9)) if pnls_r else None
        max_dd = float(min(pnls_r)) if pnls_r else None
        strategic.record_composition(
            regime=regime, composition=composition,
            sharpe=sharpe, max_dd=max_dd, n_trades=total,
            tags=_BACKFILL_TAG,
        )

    summary = {
        "closed_trades": len(closed),
        "procedural_cells": procedural.count(),
        "episodic_events":  episodic.count(),
        "short_term":       st.count(),
        "semantic_rules":   sem.count(),
        "strategic_rows":   strategic.count(),
        "rules_added":      rules,
    }
    log.info(f"Backfill complete: {summary}")
    return summary
