"""
Civilization hooks — the integration surface between the existing bot and
the AI Civilization layer.

Two kinds of hooks:

  Event-driven (automatic, no bot edits required):
    - Reflector subscribes to TRADE_CLOSED        (Step 4)
    - AgentRegistry subscribes to TRADE_CLOSED    (Step 5)
    - ShadowTrader subscribes to TRADE_OPENED+CLOSED (Step 7)
    - Civilization observes KILL_SWITCH events    (here)
    - Civilization observes REGIME_CHANGED events (here)

  Call-driven (optional bot-side hooks the bot may call):
    - evaluate_trade_signal(...)    — run civ deliberation, return enriched verdict
    - adjust_sizing(base, ctx)      — civ sizing suggestion (blended by control authority)
    - adjust_sl_tp(sl, tp, ctx)     — civ SL/TP suggestion
    - should_exit(trade)            — civ exit recommendation
    - pre_trade_risk_check(ctx)     — civ Catastrophe veto check
    - on_trade_open(trade)          — explicit signal hook (in addition to event_bus)
    - on_trade_close(trade)         — explicit signal hook (in addition to event_bus)

All call-driven hooks are exception-safe: if the civilization fails internally,
the original bot value is returned and the bot continues unaffected.
"""
import threading
from typing import Any, Optional

from core.logger import get_logger
from core import event_bus

log = get_logger("civ.hooks")

_BOOT_LOCK    = threading.Lock()
_BOOTED       = False
_OBS_HANDLERS: list[tuple[str, Any]] = []


# ── Boot / Shutdown ───────────────────────────────────────────────────────────

def civilization_boot(bot_components: dict, bot_mode: str = "paper") -> dict:
    """
    Idempotent. Called once from main.py after bot_components is assembled.
    Wires the civilization's data bus, subscribes its event handlers, seeds
    genomes + society from procedural memory, and runs an initial meta audit.

    Returns a status dict for the caller to log.
    """
    global _BOOTED
    with _BOOT_LOCK:
        if _BOOTED:
            return {"booted": True, "skipped": True, "reason": "already_booted"}

        status: dict = {"booted": False, "subscribed": [], "errors": []}
        try:
            # 1. Wire bot reader components (read-only access to trades + intelligence)
            from ai_civilization.data_bus.bot_reader import set_bot_components
            set_bot_components(bot_components)
            status["bot_components"] = sorted(bot_components.keys())

            # 2. Initialize control mode for the bot mode
            from ai_civilization.control_mode import get_control
            get_control().initialize_for_bot_mode(bot_mode)
            status["control_mode"] = get_control().status()["mode"]

            # 3. Subscribe reflector to TRADE_CLOSED
            from ai_civilization.reflection import get_reflector
            get_reflector().subscribe_to_event_bus()
            status["subscribed"].append("reflector")

            # 4. Subscribe agent registry to TRADE_CLOSED
            from ai_civilization.society.registry import get_registry
            get_registry().subscribe_to_event_bus()
            status["subscribed"].append("agent_registry")

            # 5. Subscribe shadow trader to TRADE_OPENED + TRADE_CLOSED
            from ai_civilization.evolution import get_shadow_trader
            get_shadow_trader().subscribe_to_event_bus()
            status["subscribed"].append("shadow_trader")

            # 6. Subscribe civilization-level observers (kill switch, regime change)
            event_bus.subscribe(event_bus.Events.KILL_SWITCH, _on_bot_kill_switch)
            _OBS_HANDLERS.append((event_bus.Events.KILL_SWITCH, _on_bot_kill_switch))
            event_bus.subscribe(event_bus.Events.REGIME_CHANGED, _on_regime_changed)
            _OBS_HANDLERS.append((event_bus.Events.REGIME_CHANGED, _on_regime_changed))
            status["subscribed"].extend(["bot_kill_switch_observer", "regime_observer"])

            # 7. Seed evolution + society + memory (idempotent)
            try:
                from ai_civilization.evolution import seed_genomes
                seed_genomes()
                status["seed_genomes"] = "ok"
            except Exception as e:
                status["errors"].append(f"seed_genomes: {e}")
            try:
                from ai_civilization.society import seed_society
                seed_society()
                status["seed_society"] = "ok"
            except Exception as e:
                status["errors"].append(f"seed_society: {e}")
            try:
                from ai_civilization.memory.backfill import run_backfill
                run_backfill(max_trades=2000)
                status["backfill"] = "ok"
            except Exception as e:
                status["errors"].append(f"backfill: {e}")

            # 8. Initial meta-board audit (cheap, useful for dashboard at startup)
            try:
                from ai_civilization.councils.meta import get_meta_council_board
                get_meta_council_board().audit_all()
                status["initial_meta_audit"] = "ok"
            except Exception as e:
                status["errors"].append(f"meta_audit: {e}")

            # 9. Start the evolution scheduler (mutation + crossbreed + promotion)
            try:
                from ai_civilization.evolution.evolution_scheduler import get_evolution_scheduler
                _evo_sched = get_evolution_scheduler()
                # Wire selector reference so promotions refresh live genome voters
                _selector = bot_components.get("selector") or bot_components.get("strategy_selector")
                if _selector is not None:
                    _evo_sched.set_selector(_selector)
                _evo_sched.start()
                status["evolution_scheduler"] = "started"
            except Exception as e:
                status["errors"].append(f"evolution_scheduler: {e}")

            _BOOTED = True
            status["booted"] = True
            log.info(f"Civilization boot complete: {status}")
        except Exception as e:
            log.error(f"Civilization boot failed: {e}", exc_info=True)
            status["errors"].append(f"boot: {e}")

        return status


def civilization_shutdown() -> dict:
    """
    Called from main.py signal handler. Best-effort save of all persistent
    state and clean unsubscribe of event handlers.
    """
    global _BOOTED
    status: dict = {"saved": [], "unsubscribed": [], "errors": []}
    with _BOOT_LOCK:
        if not _BOOTED:
            return status

        # Force-save persistent state where supported
        try:
            from ai_civilization.councils import get_civilization_council
            cc = get_civilization_council()
            with cc._lock:                                    # type: ignore[attr-defined]
                cc._save_locked()                             # type: ignore[attr-defined]
            status["saved"].append("civilization_council")
        except Exception as e:
            status["errors"].append(f"civ_council_save: {e}")

        try:
            from ai_civilization.councils.meta import get_meta_council_board
            board = get_meta_council_board()
            with board._lock:                                 # type: ignore[attr-defined]
                board._save_locked()                          # type: ignore[attr-defined]
            status["saved"].append("meta_council_board")
        except Exception as e:
            status["errors"].append(f"meta_save: {e}")

        try:
            from ai_civilization.governance import get_auto_revoke
            with get_auto_revoke()._lock:                     # type: ignore[attr-defined]
                get_auto_revoke()._save_locked()              # type: ignore[attr-defined]
            status["saved"].append("auto_revoke")
        except Exception as e:
            status["errors"].append(f"auto_revoke_save: {e}")

        # Stop evolution scheduler
        try:
            from ai_civilization.evolution.evolution_scheduler import get_evolution_scheduler
            get_evolution_scheduler().stop()
            status["saved"].append("evolution_scheduler_stopped")
        except Exception as e:
            status["errors"].append(f"evolution_scheduler_stop: {e}")

        # Unsubscribe civilization-level observers
        for ev, handler in list(_OBS_HANDLERS):
            try:
                event_bus.unsubscribe(ev, handler)
                status["unsubscribed"].append(ev)
            except Exception as e:
                status["errors"].append(f"unsubscribe {ev}: {e}")
        _OBS_HANDLERS.clear()

        _BOOTED = False
        log.info(f"Civilization shutdown: {status}")
        return status


# ── Event observers ──────────────────────────────────────────────────────────

def _on_bot_kill_switch(data: Any) -> None:
    """When the BOT's kill switch fires, also engage civilization's kill switch."""
    try:
        from ai_civilization.governance.kill_switch import get_kill_switch
        reason = "bot_kill_switch_propagated"
        if isinstance(data, dict):
            reason = f"bot_kill_switch: {data.get('reason') or data}"
        if not get_kill_switch().is_engaged():
            get_kill_switch().engage(reason)
    except Exception as e:
        log.error(f"_on_bot_kill_switch failed: {e}")


def _on_regime_changed(data: Any) -> None:
    """Force a world-model refresh when regime classifier reports a transition."""
    try:
        from ai_civilization.world_model import get_world_model
        get_world_model().refresh()
    except Exception as e:
        log.debug(f"_on_regime_changed refresh failed: {e}")


# ── Call-driven hooks (optional, exception-safe) ─────────────────────────────

def evaluate_trade_signal(
    *,
    signal_confidence:  float,
    dna_score:          float = 50.0,
    strategy:           str   = "unknown",
    regime:             str   = "unknown",
    mfe_ratio:          float = 0.0,
    mae_ratio:          float = 0.0,
    capital_heat:       float = 0.0,
    n_open_trades:      int   = 0,
    fees_pct:           float = 0.08,
    hour:               Optional[int] = None,
    trade_id:           str = "",
) -> Optional[dict]:
    """
    Run the civilization council deliberation on a candidate signal.
    Returns an EnrichedVerdict-as-dict, or None on failure (bot uses original logic).
    """
    try:
        from ai_civilization.councils import get_civilization_council
        from dataclasses import asdict
        verdict = get_civilization_council().deliberate(
            signal_confidence=signal_confidence,
            dna_score=dna_score,
            strategy=strategy,
            regime=regime,
            mfe_ratio=mfe_ratio,
            mae_ratio=mae_ratio,
            capital_heat=capital_heat,
            n_open_trades=n_open_trades,
            fees_pct=fees_pct,
            hour=hour,
            trade_id=trade_id,
        )
        return _verdict_to_dict(verdict)
    except Exception as e:
        log.debug(f"evaluate_trade_signal failed: {e}")
        return None


def adjust_sizing(base_size: float, context: Optional[dict] = None) -> float:
    """
    Apply civilization sizing adjustment based on control mode authority.
    Returns adjusted size, or base_size unchanged if civilization disabled / errored.
    """
    try:
        from ai_civilization.control_mode import get_control
        from ai_civilization.governance.kill_switch import get_kill_switch
        if get_kill_switch().is_engaged():
            return float(base_size)
        authority = float(get_control().get_authority("sizing"))
        if authority <= 0.0:
            return float(base_size)
        # Consult world model — if abstain, shrink to a fraction
        from ai_civilization.world_model import get_world_model
        snap = get_world_model().snapshot()
        rec = snap.awareness.recommendation
        if rec == "abstain":
            multiplier = 0.0
        elif rec == "trade_reduced":
            multiplier = 0.5
        else:
            multiplier = 1.0
        # Blend bot's base with civ's preferred size by authority weight
        civ_size = float(base_size) * multiplier
        return float((1.0 - authority) * float(base_size) + authority * civ_size)
    except Exception as e:
        log.debug(f"adjust_sizing failed: {e}")
        return float(base_size)


def adjust_sl_tp(
    base_sl: float,
    base_tp: float,
    context: Optional[dict] = None,
) -> tuple[float, float]:
    """Civilization SL/TP suggestion. Returns (sl, tp)."""
    try:
        from ai_civilization.control_mode import get_control
        from ai_civilization.governance.kill_switch import get_kill_switch
        if get_kill_switch().is_engaged():
            return float(base_sl), float(base_tp)
        sl_authority = float(get_control().get_authority("sl"))
        tp_authority = float(get_control().get_authority("tp"))
        if sl_authority <= 0 and tp_authority <= 0:
            return float(base_sl), float(base_tp)
        from ai_civilization.world_model import get_world_model
        snap = get_world_model().snapshot()
        # Tighten SL when uncertainty is high
        if snap.awareness.uncertainty_score >= 0.50:
            new_sl = float(base_sl) * 0.8   # tighter
        else:
            new_sl = float(base_sl)
        new_tp = float(base_tp)             # TP unchanged in v1
        sl_blended = (1.0 - sl_authority) * float(base_sl) + sl_authority * new_sl
        tp_blended = (1.0 - tp_authority) * float(base_tp) + tp_authority * new_tp
        return float(sl_blended), float(tp_blended)
    except Exception as e:
        log.debug(f"adjust_sl_tp failed: {e}")
        return float(base_sl), float(base_tp)


def should_exit(trade: Any, context: Optional[dict] = None) -> Optional[bool]:
    """
    Returns:
      True   -> civilization recommends exiting now
      False  -> civilization recommends holding
      None   -> civilization defers to bot logic (no opinion / disabled / errored)
    """
    try:
        from ai_civilization.control_mode import get_control
        from ai_civilization.governance.kill_switch import get_kill_switch
        if get_kill_switch().is_engaged():
            return None
        if not get_control().can_decide("exit"):
            return None
        from ai_civilization.world_model import get_world_model
        snap = get_world_model().snapshot()
        # If awareness flips to abstain mid-trade, recommend exit
        if snap.awareness.recommendation == "abstain":
            return True
        return False
    except Exception as e:
        log.debug(f"should_exit failed: {e}")
        return None


def pre_trade_risk_check(context: Optional[dict] = None) -> tuple[bool, str]:
    """
    Catastrophe-Intelligence-style veto check before opening a trade.
    Returns (allowed, reason). The bot can choose to enforce or just log.
    """
    try:
        from ai_civilization.control_mode import get_control
        from ai_civilization.governance.kill_switch import get_kill_switch
        if get_kill_switch().is_engaged():
            return True, "kill_switch_engaged_civ_passes"   # bot makes its own decision
        if not get_control().can_decide("veto"):
            return True, "no_veto_authority"
        from ai_civilization.world_model import get_world_model
        snap = get_world_model().snapshot()
        if snap.awareness.recommendation == "abstain":
            return False, f"world_model_abstain: {snap.awareness.reasons}"
        return True, "ok"
    except Exception as e:
        log.debug(f"pre_trade_risk_check failed: {e}")
        return True, f"error:{e}"


# ── Explicit lifecycle hooks (in addition to event_bus subscriptions) ────────

def on_trade_open(trade: Any) -> None:
    """The bot may call this in addition to publish(TRADE_OPENED). Idempotent."""
    try:
        event_bus.publish(event_bus.Events.TRADE_OPENED, trade)
    except Exception as e:
        log.debug(f"on_trade_open failed: {e}")


def on_trade_close(trade: Any) -> None:
    """The bot may call this in addition to publish(TRADE_CLOSED). Idempotent."""
    try:
        event_bus.publish(event_bus.Events.TRADE_CLOSED, trade)
    except Exception as e:
        log.debug(f"on_trade_close failed: {e}")


# ── Helpers ──────────────────────────────────────────────────────────────────

def _verdict_to_dict(v) -> dict:
    """Render an EnrichedVerdict to a plain dict for the bot to consume."""
    return {
        "decision":            v.decision,
        "size_multiplier":     v.size_multiplier,
        "sl_tighten_pct":      v.sl_tighten_pct,
        "defer_pct":           v.defer_pct,
        "civ_decision":        v.civ_decision,
        "civ_size_multiplier": v.civ_size_multiplier,
        "civ_sl_tighten_pct":  v.civ_sl_tighten_pct,
        "civ_reasoning":       v.civ_reasoning,
        "alpha_thesis_score":  v.alpha_thesis.thesis_score if v.alpha_thesis else None,
        "catastrophe_aggregate_risk": (
            v.catastrophe_report.aggregate_risk if v.catastrophe_report else None
        ),
    }


def is_booted() -> bool:
    """Whether civilization_boot() has run successfully."""
    return _BOOTED
