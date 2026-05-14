"""
Reflector — orchestrates the four reflection cadences:

  per-trade  -> on_trade_close(trade)        (synchronous, fast; called from event_bus)
  session    -> run_session_review()         (every N trades)
  daily      -> run_daily_review()           (when day rolls over)
  weekly     -> run_weekly_review()          (when week rolls over)

Each cadence:
  - reads from data_bus + memory tiers
  - runs analytics (post_mortem for trades; drift_detection for sessions/days)
  - writes new lessons into semantic memory and major events into episodic
  - updates procedural memory cell
  - tracks what's been reviewed so each pass is idempotent

All pure local. Subscribes to core.event_bus on get_reflector() so per-trade
reflection runs automatically once Step 12 boots the civilization.
"""
import json
import threading
from datetime import datetime, timezone, timedelta
from typing import Any, Optional

from core.logger import get_logger
from core import event_bus

from ai_civilization.config                       import STORAGE_ROOT
from ai_civilization.data_bus.bot_reader          import get_bot_reader
from ai_civilization.memory.short_term            import get_short_term
from ai_civilization.memory.episodic              import get_episodic
from ai_civilization.memory.semantic              import get_semantic
from ai_civilization.memory.procedural            import get_procedural
from ai_civilization.memory.psychological         import get_psychological
from ai_civilization.reflection.post_mortem       import (
    PostMortem, run_post_mortem, _hour_of, _f, _s,
)
from ai_civilization.reflection.drift_detection   import detect_drift, DriftReport

log = get_logger("civ.reflection.reflector")


_REFLECTOR_STATE = STORAGE_ROOT / "reflector_state.json"


class Reflector:

    def __init__(self):
        self._lock = threading.Lock()
        self._st   = get_short_term()
        self._ep   = get_episodic()
        self._sem  = get_semantic()
        self._pr   = get_procedural()
        self._psy  = get_psychological()

        self._post_mortems_run     = 0
        self._lessons_added        = 0
        self._episodic_recorded    = 0
        self._last_session_review  : Optional[str] = None
        self._last_daily_review    : Optional[str] = None
        self._last_weekly_review   : Optional[str] = None
        self._last_drift_aggregate : float = 0.0

        self._subscribed = False
        self._load()

    # ── Per-trade ────────────────────────────────────────────────────────────

    def on_trade_close(self, trade: Any) -> Optional[PostMortem]:
        """
        Event handler. `trade` may be a dict (preferred) or an object with
        attribute access (dataclass / SQLA row). We normalize.
        """
        try:
            t = self._normalize(trade)
            if not t:
                return None

            pm = run_post_mortem(t)

            # Update procedural memory cell
            try:
                self._pr.update_from_trade(
                    strategy = pm.strategy,
                    regime   = pm.regime,
                    hour     = _hour_of(t),
                    won      = pm.won,
                    pnl_pct  = pm.pnl_pct,
                    mfe_pct  = _f(t, "mfe_pct"),
                    mae_pct  = _f(t, "mae_pct"),
                )
            except Exception as e:
                log.debug(f"procedural update failed: {e}")

            # Persist lessons to semantic memory
            for lesson in pm.lessons:
                try:
                    self._sem.add_rule(
                        rule_text  = lesson.rule_text,
                        conditions = lesson.conditions,
                        confidence = lesson.confidence,
                        tags       = "reflection",
                    )
                    with self._lock:
                        self._lessons_added += 1
                except Exception as e:
                    log.debug(f"semantic upsert failed: {e}")

            # Major-event entry to episodic if importance threshold met
            try:
                self._ep.record(
                    event_kind = "trade_outcome",
                    content    = {
                        "trade_id": pm.trade_id,
                        "strategy": pm.strategy,
                        "regime":   pm.regime,
                        "won":      pm.won,
                        "pnl_pct":  pm.pnl_pct,
                        "factors":  [f.name for f in pm.factors_present],
                    },
                    importance = pm.importance,
                    tags       = "reflection",
                )
                if pm.importance >= 1.5:
                    with self._lock:
                        self._episodic_recorded += 1
            except Exception as e:
                log.debug(f"episodic record failed: {e}")

            # Append to short-term
            try:
                self._st.add(kind="post_mortem", content={
                    "trade_id":   pm.trade_id,
                    "strategy":   pm.strategy,
                    "won":        pm.won,
                    "pnl_pct":    pm.pnl_pct,
                    "factors":    [f.name for f in pm.factors_present],
                    "importance": pm.importance,
                }, tags="reflection")
            except Exception:
                pass

            with self._lock:
                self._post_mortems_run += 1
                if self._post_mortems_run % 25 == 0:
                    self._save_locked()
            return pm
        except Exception as e:
            log.error(f"on_trade_close failed: {e}")
            return None

    # ── Session review (every N trades) ──────────────────────────────────────

    def run_session_review(self) -> dict:
        recent = self._st.recent(kind="post_mortem", limit=100)
        if not recent:
            return {"trades": 0}

        wins   = sum(1 for r in recent if r["content"].get("won"))
        losses = len(recent) - wins
        wr     = wins / len(recent)
        pnl    = sum(float(r["content"].get("pnl_pct", 0)) for r in recent)

        # Aggregate factor frequency across the session
        from collections import Counter
        fac = Counter()
        for r in recent:
            for f in r["content"].get("factors", []) or []:
                fac[f] += 1

        top_factors = fac.most_common(5)
        if losses >= 5 and wr <= 0.40:
            self._sem.add_rule(
                rule_text  = "session WR <= 0.40 — reduce exposure / pause exploratory entries",
                conditions = {"session_wr_threshold": 0.40,
                              "lookback": len(recent)},
                confidence = 0.65,
                tags       = "session_review",
            )

        with self._lock:
            self._last_session_review = datetime.now(timezone.utc).isoformat()
            self._save_locked()

        result = {
            "trades":      len(recent),
            "wins":        wins,
            "losses":      losses,
            "win_rate":    round(wr, 3),
            "total_pnl":   round(pnl, 2),
            "top_factors": top_factors,
            "llm_summary": "",
        }

        # ── LLM session synthesis (Groq free tier, if enabled) ───────────────
        # Generates a 3-bullet human-readable insight from the session data.
        # Falls back to template_nlg silently when LLM_MODE == "off".
        try:
            from ai_civilization.reasoning.llm_interface import get_llm_interface
            _llm = get_llm_interface()
            if _llm.is_enabled():
                # Gather top lessons from semantic memory
                _top_lessons = [f[0] for f in top_factors[:3]]
                _session_data = {
                    "n_trades":        len(recent),
                    "win_rate":        wr,
                    "avg_pnl_pct":     pnl / max(len(recent), 1),
                    "top_lessons":     _top_lessons,
                }
                _summary = _llm.generate_session_review(_session_data)
                result["llm_summary"] = _summary
                # Store in episodic memory for dashboard recall
                self._ep.record(
                    event_kind = "llm_session_review",
                    content    = {"summary": _summary, "session": result},
                    importance = 1.5,
                    tags       = "llm_review",
                )
                log.info(f"[LLM] session review stored in episodic memory")
        except Exception as _le:
            log.debug(f"[LLM] session review skipped: {_le}")

        return result

    # ── Daily review ─────────────────────────────────────────────────────────

    def run_daily_review(self) -> dict:
        drift: DriftReport = detect_drift(max_trades=1500)
        with self._lock:
            self._last_drift_aggregate = drift.aggregate

        # Any strategy with strong drift -> semantic rule + episodic entry
        for s in drift.signals:
            if s.severity < 0.50:
                continue
            if s.direction == "degrading":
                self._sem.add_rule(
                    rule_text  = f"{s.strategy} concept drift degrading "
                                 f"(WR {s.long_wr:.2f} -> {s.recent_wr:.2f})",
                    conditions = {"strategy": s.strategy,
                                  "drift_severity": s.severity,
                                  "direction": s.direction},
                    confidence = 0.6 + 0.3 * s.severity,
                    tags       = "drift",
                )
            self._ep.force_record(
                event_kind = "concept_drift",
                content    = {
                    "strategy":   s.strategy,
                    "direction":  s.direction,
                    "severity":   s.severity,
                    "recent_wr":  s.recent_wr,
                    "long_wr":    s.long_wr,
                },
                importance = 1.0 + s.severity,
                tags       = "drift",
            )

        with self._lock:
            self._last_daily_review = datetime.now(timezone.utc).isoformat()
            self._save_locked()

        return {
            "drift_aggregate":    drift.aggregate,
            "affected_strategies": [s.strategy for s in drift.signals],
            "summary":            drift.summary_text,
        }

    # ── Weekly review ────────────────────────────────────────────────────────

    def run_weekly_review(self) -> dict:
        # Long-horizon: top semantic rules, top episodic events, top procedural cells.
        top_rules    = self._sem.top_rules(15)
        top_events   = self._ep.find_similar(limit=15)
        # Procedural cells with lowest WR (chronic problem cells)
        problem_cells = self._pr._store.query(
            """SELECT * FROM procedural
               WHERE n_trades >= 30 AND win_rate < 0.40
               ORDER BY win_rate ASC LIMIT 10"""
        )
        for cell in problem_cells:
            self._sem.add_rule(
                rule_text  = f"chronic problem cell: {cell['strategy']} in "
                             f"{cell['regime']} hour bucket {cell['hour_bucket']} "
                             f"(WR {cell['win_rate']:.2f} over {cell['n_trades']} trades)",
                conditions = {"strategy": cell["strategy"],
                              "regime":   cell["regime"],
                              "hour_bucket": cell["hour_bucket"],
                              "win_rate": float(cell["win_rate"]),
                              "n_trades": int(cell["n_trades"])},
                confidence = min(0.9, 1.0 - float(cell["win_rate"])),
                tags       = "weekly_review",
            )

        with self._lock:
            self._last_weekly_review = datetime.now(timezone.utc).isoformat()
            self._save_locked()

        return {
            "top_rules_count":     len(top_rules),
            "top_events_count":    len(top_events),
            "problem_cells_count": len(problem_cells),
        }

    # ── Event subscription ───────────────────────────────────────────────────

    def subscribe_to_event_bus(self) -> None:
        """Idempotent. Hooks core.event_bus.TRADE_CLOSED so reflection runs live."""
        if self._subscribed:
            return
        try:
            event_bus.subscribe(event_bus.Events.TRADE_CLOSED, self.on_trade_close)
            self._subscribed = True
            log.info("Reflector subscribed to TRADE_CLOSED")
        except Exception as e:
            log.error(f"Reflector event_bus subscribe failed: {e}")

    # ── Status ───────────────────────────────────────────────────────────────

    def status(self) -> dict:
        with self._lock:
            return {
                "post_mortems_run":      self._post_mortems_run,
                "lessons_added":         self._lessons_added,
                "episodic_recorded":     self._episodic_recorded,
                "last_session_review":   self._last_session_review,
                "last_daily_review":     self._last_daily_review,
                "last_weekly_review":    self._last_weekly_review,
                "last_drift_aggregate":  round(self._last_drift_aggregate, 3),
                "subscribed":            self._subscribed,
            }

    # ── Helpers ──────────────────────────────────────────────────────────────

    def _normalize(self, trade: Any) -> dict:
        if isinstance(trade, dict):
            return trade
        if hasattr(trade, "_asdict"):
            return dict(trade._asdict())
        if hasattr(trade, "__dict__"):
            return {k: v for k, v in vars(trade).items() if not k.startswith("_")}
        return {}

    # ── Persistence ──────────────────────────────────────────────────────────

    def _save_locked(self) -> None:
        try:
            payload = {
                "post_mortems_run":     self._post_mortems_run,
                "lessons_added":        self._lessons_added,
                "episodic_recorded":    self._episodic_recorded,
                "last_session_review":  self._last_session_review,
                "last_daily_review":    self._last_daily_review,
                "last_weekly_review":   self._last_weekly_review,
                "last_drift_aggregate": self._last_drift_aggregate,
            }
            _REFLECTOR_STATE.write_text(json.dumps(payload, indent=2))
        except Exception as e:
            log.error(f"Reflector save failed: {e}")

    def _load(self) -> None:
        if not _REFLECTOR_STATE.exists():
            return
        try:
            d = json.loads(_REFLECTOR_STATE.read_text())
            self._post_mortems_run     = int(d.get("post_mortems_run", 0))
            self._lessons_added        = int(d.get("lessons_added", 0))
            self._episodic_recorded    = int(d.get("episodic_recorded", 0))
            self._last_session_review  = d.get("last_session_review")
            self._last_daily_review    = d.get("last_daily_review")
            self._last_weekly_review   = d.get("last_weekly_review")
            self._last_drift_aggregate = float(d.get("last_drift_aggregate", 0.0))
        except Exception as e:
            log.error(f"Reflector load failed: {e}")


_singleton: Optional[Reflector] = None
_lock = threading.Lock()


def get_reflector() -> Reflector:
    global _singleton
    with _lock:
        if _singleton is None:
            _singleton = Reflector()
    return _singleton
