"""
Control callbacks — Start/Stop bot, set capital, switch modes, trigger retrain,
force scanner scan. Also updates KPI cards, header badges, AI panel, sentiment panel,
risk panel, and system log.
"""

from dash import Input, Output, State, callback, html, no_update, ctx
from dash.exceptions import PreventUpdate
import dash_bootstrap_components as dbc
from datetime import datetime, timezone
from typing import Optional

from core.logger import get_logger

log = get_logger("dashboard.control_callbacks")


def register_control_callbacks(app, state: dict) -> None:

    # ── AI Civilization sovereignty toggle for LIVE mode ─────────────────────
    # OFF (default): live trading uses bot-only logic (all live-stage authority
    #                weights pinned to 0 in control_mode.json).
    # ON:            full live sovereignty — sizing/SL/TP/veto/exit all blend
    #                civ world-model recommendation at weight 1.0.
    @app.callback(
        Output("btn-civ-live-toggle", "children"),
        Output("btn-civ-live-toggle", "color"),
        Output("btn-civ-live-toggle", "outline"),
        Input("btn-civ-live-toggle", "n_clicks"),
        Input("interval-medium",    "n_intervals"),
        prevent_initial_call=False,
    )
    def toggle_or_render_civ_control(n_clicks, _tick):
        """Render current state on every tick; flip when button clicked."""
        from dash import ctx as _ctx
        try:
            from ai_civilization.control_mode import get_control, ControlMode
            ctrl = get_control()
            triggered_id = _ctx.triggered_id if _ctx.triggered_id else None
            if triggered_id == "btn-civ-live-toggle" and n_clicks:
                # Flip live sovereignty — toggle between LIVE_SOVEREIGN and LIVE_ADVISORY
                cur_mode = ctrl.mode
                if cur_mode == ControlMode.LIVE_SOVEREIGN:
                    ctrl.set_mode(ControlMode.LIVE_ADVISORY,
                                   reason="user_dashboard_toggle_off")
                    for organ in ("signal", "sizing", "sl", "tp", "exit", "veto"):
                        ctrl.override_organ_authority(organ, 0.0)
                else:
                    ctrl.set_mode(ControlMode.LIVE_SOVEREIGN,
                                   reason="user_dashboard_toggle_on")
                    for organ in ("signal", "sizing", "sl", "tp", "exit", "veto"):
                        ctrl.override_organ_authority(organ, 1.0)

            # Render based on current state
            cur_mode = ctrl.mode
            is_live_sovereign = (cur_mode == ControlMode.LIVE_SOVEREIGN
                                  or (cur_mode in (ControlMode.LIVE_STAGE_1,
                                                    ControlMode.LIVE_STAGE_2,
                                                    ControlMode.LIVE_STAGE_3)
                                      and ctrl.get_authority("sizing") >= 0.5))
            if is_live_sovereign:
                return "🏛 Civ Control: ON", "success", False
            return "🏛 Civ Control: OFF", "dark", True
        except Exception as e:
            log.debug(f"civ-live-toggle error: {e}")
            return "🏛 Civ Control: ?", "warning", True

    # ── Header badges ──────────────────────────────────────────────────────────

    @app.callback(
        Output("badge-mode",    "children"),
        Output("badge-mode",    "color"),
        Output("badge-capital", "children"),
        Output("badge-pnl",     "children"),
        Output("badge-pnl",     "color"),
        Output("badge-status",  "children"),
        Output("badge-status",  "color"),
        Input("interval-fast",  "n_intervals"),
    )
    def update_header_badges(_):
        mode    = state.get("mode", "paper")
        trader  = state.get("trader")

        # Bot is running if: state flag OR trader's internal _running flag is True
        running = state.get("running", False)
        if not running and trader:
            try:
                running = bool(getattr(trader, "_running", False))
            except Exception:
                pass
        # Sync state["running"] so control buttons stay consistent
        if running and not state.get("running", False):
            state["running"] = True

        mode_label = "PAPER" if mode == "paper" else "LIVE"
        mode_color = "info" if mode == "paper" else "danger"

        # Capital: read directly from trader object (authoritative)
        capital = 0.0
        if trader:
            try:
                capital = float(trader._capital or 0)
            except Exception:
                pass
        if capital <= 0:
            capital = float(state.get("capital", 0.0) or 0.0)
        cap_label = f"${capital:,.2f} USDT"

        # Unrealized PnL — use fast snapshot (no ExitEngine lock, ~0.5ms)
        pnl = 0.0
        if trader:
            try:
                snap = trader.get_pnl_snapshot()
                pnl  = float(snap.get("total_upnl", 0) or 0)
            except Exception:
                pass

        pnl_label = f"PnL: ${pnl:+.2f}"
        pnl_color = "success" if pnl >= 0 else "danger"

        status_label = "● RUNNING" if running else "○ STOPPED"
        status_color = "success" if running else "secondary"

        return (mode_label, mode_color, cap_label,
                pnl_label, pnl_color, status_label, status_color)

    # ── KPI cards ──────────────────────────────────────────────────────────────

    @app.callback(
        Output("kpi-capital",      "children"),
        Output("kpi-daily-pnl",    "children"),
        Output("kpi-daily-pnl",    "style"),
        Output("kpi-winrate",      "children"),
        Output("kpi-total-trades", "children"),
        Output("kpi-heat",         "children"),
        Output("kpi-heat",         "style"),
        Input("interval-medium",   "n_intervals"),
        Input("main-tabs",         "active_tab"),
        prevent_initial_call=True,
    )
    def update_kpis(_, active_tab):
        if active_tab != "tab-perf":
            raise PreventUpdate
        try:
            from database.db_manager import get_trade_stats_cached
            mode = state.get("mode", "paper")
            stats = get_trade_stats_cached(mode=mode)
        except Exception:
            stats = {}

        risk_status = {}
        try:
            risk = state.get("risk_manager")
            if risk:
                risk_status = risk.get_status()
        except Exception:
            pass

        # Read live capital from trader (updates as trades open/close)
        # Falls back to static state if trader not available
        try:
            trader = state.get("trader")
            if trader and hasattr(trader, "_capital"):
                capital = trader._capital
            else:
                capital = state.get("capital", 0.0)
        except Exception:
            capital = state.get("capital", 0.0)
        heat_pct    = risk_status.get("heat_pct", 0.0)
        win_rate    = stats.get("win_rate", 0.0) * 100
        total       = stats.get("total", 0)

        # Cumulative total P&L from DB (persists across restarts)
        total_pnl = stats.get("total_pnl", 0.0)
        # Fallback: compute from initial capital stored in checkpoint
        if total_pnl == 0.0:
            try:
                from core.checkpoint import load as _load_cp
                _cp = _load_cp()
                _initial = _cp.get("capital", {}).get("paper_initial") or state.get("start_capital", capital)
                total_pnl = capital - _initial
            except Exception:
                pass

        pnl_color  = "#00ff88" if total_pnl >= 0 else "#ff4444"
        heat_color = "#ff4444" if heat_pct > 60 else ("#ffd700" if heat_pct > 30 else "#00ff88")

        return (
            f"${capital:,.2f}",
            f"${total_pnl:+.2f}",
            {"color": pnl_color},
            f"{win_rate:.1f}%",
            str(total),
            f"{heat_pct:.1f}%",
            {"color": heat_color},
        )

    # ── Start / Stop / Limits ─────────────────────────────────────────────────

    @app.callback(
        Output("status-toast", "children"),
        Output("store-bot-state", "data"),
        Input("btn-start",               "n_clicks"),
        Input("btn-stop",                "n_clicks"),
        Input("btn-emergency",           "n_clicks"),
        Input("btn-set-capital",         "n_clicks"),
        Input("btn-retrain",             "n_clicks"),
        Input("btn-scan",                "n_clicks"),
        Input("btn-apply-limits",   "n_clicks"),
        State("select-mode",        "value"),
        State("input-capital",      "value"),
        State("input-max-trades",   "value"),
        State("input-min-trades",   "value"),
        prevent_initial_call=True,
    )
    def handle_controls(start_clicks, stop_clicks, emergency_clicks,
                        cap_clicks, retrain_clicks, scan_clicks, limits_clicks,
                        mode, capital_input, max_trades_input, min_trades_input):

        triggered = ctx.triggered_id

        if triggered == "btn-start":
            return _handle_start(state, mode, capital_input,
                                 max_trades_input, min_trades_input)

        elif triggered == "btn-stop":
            return _handle_stop(state)

        elif triggered == "btn-emergency":
            return _handle_emergency(state)

        elif triggered == "btn-set-capital":
            return _handle_set_capital(state, capital_input)

        elif triggered == "btn-retrain":
            return _handle_retrain(state)

        elif triggered == "btn-scan":
            return _handle_scan(state)

        elif triggered == "btn-apply-limits":
            return _handle_apply_limits(state, max_trades_input, min_trades_input)

        return no_update, no_update

    # ── Mode selector sync ────────────────────────────────────────────────────

    @app.callback(
        Output("select-mode", "value"),
        Input("store-bot-state", "data"),
    )
    def sync_mode_selector(store_data):
        if store_data and "mode" in store_data:
            return store_data["mode"]
        return state.get("mode", "paper")

    # ── Mode dropdown change handler ──────────────────────────────────────────

    @app.callback(
        Output("status-toast", "children", allow_duplicate=True),
        Input("select-mode", "value"),
        prevent_initial_call=True,
    )
    def handle_mode_change(new_mode):
        if not new_mode:
            return no_update
        current_mode = state.get("mode", "paper")
        if new_mode == current_mode:
            return no_update

        running = state.get("running", False)

        if running:
            # Bot is running — switch traders live via event bus
            try:
                from core.event_bus import publish, Events
                publish(Events.MODE_CHANGED, {"mode": new_mode})
                # Update internal state references
                state["mode"] = new_mode
                if new_mode == "paper":
                    trader = state.get("paper_trader")
                else:
                    trader = state.get("live_trader")
                if trader:
                    state["trader"] = trader
                msg = f"Mode switched to {new_mode.upper()} (bot restarted in new mode)"
                color = "info" if new_mode == "paper" else "warning"
                return _toast(msg, color)
            except Exception as e:
                return _toast(f"Mode switch error: {e}", "danger")
        else:
            # Bot is stopped — just update the state for next Start
            state["mode"] = new_mode
            return _toast(f"Mode set to {new_mode.upper()} — click Start to begin", "info")

    # ── AI Intelligence Hub panel ─────────────────────────────────────────────

    @app.callback(
        Output("progress-lstm",        "value"),
        Output("progress-lstm",        "label"),
        Output("progress-cnn",         "value"),
        Output("progress-cnn",         "label"),
        Output("progress-tree",        "value"),
        Output("progress-tree",        "label"),
        Output("progress-rl",          "value"),
        Output("progress-rl",          "label"),
        Output("ai-last-retrain",      "children"),
        Output("ai-leverage",          "children"),
        Output("ai-regime",            "children"),
        Output("ai-meta-badges",       "children"),
        Output("ai-pipeline-badges",   "children"),
        Output("ai-trade-records",     "children"),
        Output("ai-model-votes",       "children"),
        Input("interval-slow",         "n_intervals"),
        Input("main-tabs",             "active_tab"),
        prevent_initial_call=True,
    )
    def update_ai_panel(_, active_tab):
        if active_tab != "tab-intel":
            raise PreventUpdate
        import dash_bootstrap_components as _dbc
        ensemble = state.get("ensemble")

        # ── Model accuracy ─────────────────────────────────────────────────────
        lstm_v, lstm_l = 0, "not trained"
        cnn_v,  cnn_l  = 0, "not trained"
        tree_v, tree_l = 0, "not trained"
        rl_v,   rl_l   = 0, "not trained"

        if ensemble is not None:
            try:
                status = ensemble.get_status()
                models = status.get("models", {})

                def _acc(key):
                    m = models.get(key, {})
                    raw = float(m.get("accuracy", 0))
                    # accuracy stored as 0-1 fraction; some models store it 0-100
                    acc = raw * 100 if raw <= 1.0 else raw
                    pct = round(min(acc, 100), 1)
                    is_trained = m.get("trained", False) or pct > 0
                    lbl = f"{pct:.1f}%" if is_trained else "not trained"
                    return pct, lbl

                lstm_v, lstm_l = _acc("lstm_bilstm")
                cnn_v,  cnn_l  = _acc("cnn_bilstm")
                tree_v, tree_l = _acc("tree_ensemble")
                rl_v,   rl_l   = _acc("rl_ensemble")

                # Fallback: if model is_trained but no accuracy recorded yet, show 50%
                if ensemble.lstm_bi.is_trained and lstm_v == 0:
                    lstm_v, lstm_l = 50, "trained (no eval)"
                if ensemble.cnn_bilstm.is_trained and cnn_v == 0:
                    cnn_v,  cnn_l  = 50, "trained (no eval)"
                if ensemble.tree_ens.is_trained and tree_v == 0:
                    tree_v, tree_l = 50, "trained (no eval)"
            except Exception as e:
                log.debug(f"AI panel model status error: {e}")

        # ── Retrain timestamp ──────────────────────────────────────────────────
        last_retrain = "Never"
        try:
            if ensemble is not None:
                status = ensemble.get_status()
                lr = status.get("last_retrain")
                if lr:
                    from datetime import datetime
                    dt = datetime.fromisoformat(str(lr).replace("Z", "+00:00"))
                    last_retrain = dt.strftime("%m-%d %H:%M")
        except Exception:
            pass

        # ── Leverage + regime ──────────────────────────────────────────────────
        leverage_str = "20x 🔒"
        try:
            from core.checkpoint import load as load_cp
            cp = load_cp()
            lev = cp.get("leverage", {}).get("current_max", 20)
            unlocked = cp.get("leverage", {}).get("unlocked", False)
            leverage_str = f"{lev}x {'🔓' if unlocked else '🔒'}"
        except Exception:
            pass

        regime_str = "Unknown"
        try:
            scanner = state.get("scanner")
            if scanner:
                top = scanner.get_top_symbols(1)
                if top:
                    regime_str = top[0].regime.capitalize()
        except Exception:
            pass

        # ── Meta-AI Systems grid ───────────────────────────────────────────────
        meta_badges = []
        try:
            from meta_ai.controller import get_meta_ai
            meta = get_meta_ai()
            _comp_map = {
                "ATC":  meta._atc,
                "CB":   meta._cb,
                "HM":   meta._hm,
                "BayesOpt": meta._bayes,
                "MAML": meta._maml,
                "PrtRL": meta._port_rl,
                "GeneticEvo": meta._genetic,
                "LLM":  meta._llm,
            }
            for name, obj in _comp_map.items():
                active = obj is not None
                trained = active and getattr(obj, "is_trained", True)
                if active and hasattr(obj, "_train_steps") and obj._train_steps == 0:
                    color = "warning"  # running but untrained
                elif active:
                    color = "success"
                else:
                    color = "secondary"
                meta_badges.append(
                    _dbc.Badge(name, color=color, className="me-1 mb-1",
                               style={"fontSize": "9px", "cursor": "default"},
                               title=f"{'Active' if active else 'Inactive'}")
                )
        except Exception as e:
            log.debug(f"Meta-AI badges error: {e}")
            meta_badges = [_dbc.Badge("Meta-AI loading...", color="secondary",
                                      style={"fontSize": "9px"})]

        # ── Intelligence Pipeline grid ─────────────────────────────────────────
        pipeline_badges = []
        try:
            _pipeline = {}

            # Concept drift
            try:
                from ml.concept_drift import get_drift_monitor
                dm = get_drift_monitor()
                _pipeline["Drift"] = dm is not None
            except Exception:
                _pipeline["Drift"] = False

            # Sentiment pipeline
            _pipeline["News"] = state.get("news_analyzer") is not None
            _pipeline["Social"] = state.get("social_analyzer") is not None
            _pipeline["OnChain"] = state.get("onchain_analyzer") is not None

            # Advanced analysis
            try:
                from analysis.options_signals import get_options_monitor
                _pipeline["Options"] = True
            except Exception:
                _pipeline["Options"] = False

            try:
                from analysis.liquidation_cascade import get_cascade_detector
                _pipeline["Cascade"] = True
            except Exception:
                _pipeline["Cascade"] = False

            try:
                from strategies.pairs_trading import get_pairs_monitor
                _pipeline["Pairs"] = True
            except Exception:
                _pipeline["Pairs"] = False

            try:
                from strategies.funding_arbitrage import get_funding_monitor
                _pipeline["FundArb"] = True
            except Exception:
                _pipeline["FundArb"] = False

            # Shadow A/B mode
            try:
                from trading.shadow_mode import get_shadow_tracker
                st = get_shadow_tracker()
                _pipeline["Shadow"] = st.is_running() if hasattr(st, "is_running") else True
            except Exception:
                _pipeline["Shadow"] = False

            # Symbolic regression
            try:
                from ml.symbolic_regression import get_formula_evolver
                ev = get_formula_evolver()
                _pipeline["SymReg"] = True
            except Exception:
                _pipeline["SymReg"] = False

            # Causal inference
            try:
                from ml.causal_inference import get_counterfactual_analyzer
                _pipeline["Causal"] = True
            except Exception:
                _pipeline["Causal"] = False

            for name, active in _pipeline.items():
                color = "success" if active else "secondary"
                pipeline_badges.append(
                    _dbc.Badge(name, color=color, className="me-1 mb-1",
                               style={"fontSize": "9px"},
                               title=f"{'Active' if active else 'Inactive'}")
                )
        except Exception as e:
            log.debug(f"Pipeline badges error: {e}")

        # ── Training record health ─────────────────────────────────────────────
        records_str = "?"
        try:
            from database.db_manager import get_untrained_records_count, get_trade_stats_cached
            untrained_cnt = get_untrained_records_count()
            stats     = get_trade_stats_cached(mode="paper")
            total_cnt = stats.get("total", 0)
            threshold = 20
            if untrained_cnt >= threshold:
                records_str = f"⚡ {untrained_cnt} new → training soon"
            else:
                records_str = (f"{untrained_cnt}/{threshold} new "
                               f"({total_cnt} total closed)")
        except Exception as e:
            log.debug(f"Trade records count error: {e}")

        # ── Model vote breakdown ───────────────────────────────────────────────
        votes_html = []
        try:
            ensemble = state.get("ensemble")
            if ensemble and hasattr(ensemble, "_last_votes") and ensemble._last_votes:
                MODEL_LABELS = {
                    "lstm_bilstm":    "LSTM/BiLSTM",
                    "gru":            "GRU",
                    "cnn_bilstm":     "CNN-BiLSTM",
                    "tree_ens":       "Tree Ens",
                    "neural_ode":     "NeuralODE",
                }
                for k, v in ensemble._last_votes.items():
                    d = float(v.get("direction", 0.5))
                    label = MODEL_LABELS.get(k, k)
                    if d > 0.55:
                        color, arrow, txt = "#00cc66", "▲", "LONG"
                    elif d < 0.45:
                        color, arrow, txt = "#ff4444", "▼", "SHORT"
                    else:
                        color, arrow, txt = "#888888", "—", "NEUT"
                    votes_html.append(
                        html.Span(f"{arrow}{label}({d:.2f}) ",
                                  style={"color": color, "marginRight": "6px",
                                         "fontSize": "10px"})
                    )
        except Exception:
            pass
        if not votes_html:
            votes_html = [html.Span("No signal yet", style={"color": "#555", "fontSize": "10px"})]

        return (lstm_v, lstm_l, cnn_v, cnn_l, tree_v, tree_l, rl_v, rl_l,
                last_retrain, leverage_str, regime_str,
                meta_badges, pipeline_badges, records_str, votes_html)

    # ── Sentiment panel ────────────────────────────────────────────────────────

    @app.callback(
        Output("progress-fg",      "value"),
        Output("progress-fg",      "label"),
        Output("progress-fg",      "color"),
        Output("progress-news",    "value"),
        Output("progress-news",    "label"),
        Output("progress-social",  "value"),
        Output("progress-social",  "label"),
        Output("progress-macro",   "value"),
        Output("progress-macro",   "label"),
        Output("sent-btc-dom",     "children"),
        Output("sent-funding",     "children"),
        Output("sent-oi",          "children"),
        Output("sent-mom",         "children"),
        Input("interval-slow",     "n_intervals"),
        Input("main-tabs",         "active_tab"),
        prevent_initial_call=True,
    )
    def update_sentiment_panel(_, active_tab):
        if active_tab != "tab-intel":
            raise PreventUpdate
        # Defaults
        def_fg    = (50, "50 - Neutral", "warning", 50, "Neutral", 50, "Neutral", 50, "Neutral",
                     "?%", "?", "?", "?")

        try:
            onchain = state.get("onchain_analyzer")
            news    = state.get("news_analyzer")
            social  = state.get("social_analyzer")

            # Fear & Greed
            fg_val = 50
            fg_lbl = "Neutral"
            fg_color = "warning"
            if onchain:
                fg_data  = onchain.get_fear_greed()
                fg_val   = int(fg_data.get("value", 50))
                fg_lbl   = f"{fg_val} - {fg_data.get('classification', 'Neutral')}"
                if fg_val <= 25:
                    fg_color = "danger"
                elif fg_val >= 75:
                    fg_color = "success"

            # News sentiment: map -1..1 → 0..100
            news_score = 0.0
            if news:
                news_score = news.get_market_sentiment().get("score", 0.0)
            news_pct = int((news_score + 1) * 50)
            news_lbl = "Bullish" if news_score > 0.1 else ("Bearish" if news_score < -0.1 else "Neutral")

            # Social sentiment
            social_score = 0.0
            if social:
                social_score = social.get_market_sentiment().get("score", 0.0)
            social_pct = int((social_score + 1) * 50)
            social_lbl = "Bullish" if social_score > 0.1 else ("Bearish" if social_score < -0.1 else "Neutral")

            # Macro score
            macro = 0.0
            if onchain:
                macro = onchain.get_macro_score()
            macro_pct = int((macro + 1) * 50)
            macro_lbl = "Bullish" if macro > 0.1 else ("Bearish" if macro < -0.1 else "Neutral")

            # Detail values
            btc_dom   = "?"
            funding   = "?"
            oi_trend  = "?"
            momentum  = "?"
            if onchain:
                oc_status = onchain.get_full_status()
                btc_dom  = f"{oc_status.get('btc_dominance', 0):.1f}%"
                funding  = f"{oc_status.get('avg_funding_rate', 0):.4f}%"
                oi_trend = f"{oc_status.get('oi_trend', 0):+.4f}"
            if social:
                mom_val  = social.get_sentiment_momentum()
                momentum = f"{mom_val:+.5f}"

            return (fg_val, fg_lbl, fg_color,
                    news_pct, news_lbl,
                    social_pct, social_lbl,
                    macro_pct, macro_lbl,
                    btc_dom, funding, oi_trend, momentum)

        except Exception as e:
            log.debug(f"Sentiment panel error: {e}")
            return def_fg

    # ── Risk panel ────────────────────────────────────────────────────────────

    @app.callback(
        Output("progress-heat",       "value"),
        Output("progress-heat",       "label"),
        Output("progress-heat",       "color"),
        Output("progress-daily-loss", "value"),
        Output("progress-daily-loss", "label"),
        Output("badge-kill",          "children"),
        Output("badge-kill",          "color"),
        Output("risk-open-pos",       "children"),
        Output("risk-at-risk",        "children"),
        Output("risk-free-cap",       "children"),
        Output("risk-daily-pnl",      "children"),
        Input("interval-medium",      "n_intervals"),
        Input("main-tabs",            "active_tab"),
        prevent_initial_call=True,
    )
    def update_risk_panel(_, active_tab):
        if active_tab != "tab-system":
            raise PreventUpdate
        risk = state.get("risk_manager")
        if risk is None:
            return (0, "0%", "success", 0, "0%", "INACTIVE", "success",
                    "0", "$0", "$0", "$0")

        try:
            rs = risk.get_status()
            heat_pct    = round(rs.get("heat_pct", 0), 1)
            daily_pnl   = rs.get("daily_pnl", 0.0)
            capital     = rs.get("capital", 1.0)
            at_risk     = rs.get("total_at_risk", 0.0)
            free_cap    = rs.get("free_capital", capital)
            kill_active = rs.get("kill_switch", False)
            open_pos    = rs.get("open_positions", 0)

            # Daily loss %
            from core import config_manager as cfg
            max_loss = float(cfg.get("trading.max_daily_loss_pct", 5.0))
            loss_used_pct = 0.0
            if capital > 0 and daily_pnl < 0:
                loss_used_pct = min(100, abs(daily_pnl) / capital * 100 / max_loss * 100)

            heat_color = "danger" if heat_pct > 60 else ("warning" if heat_pct > 30 else "success")
            loss_color = "danger" if loss_used_pct > 75 else ("warning" if loss_used_pct > 50 else "info")

            kill_badge   = "🚨 ACTIVE" if kill_active else "INACTIVE"
            kill_color   = "danger" if kill_active else "success"

            return (
                heat_pct, f"{heat_pct}%", heat_color,
                round(loss_used_pct, 1), f"{loss_used_pct:.1f}%",
                kill_badge, kill_color,
                str(open_pos),
                f"${at_risk:.2f}",
                f"${free_cap:.2f}",
                f"${daily_pnl:+.2f}",
            )
        except Exception as e:
            log.debug(f"Risk panel error: {e}")
            return (0, "0%", "success", 0, "0%", "INACTIVE", "success",
                    "0", "$0", "$0", "$0")

    # ── Intelligence Overseer panel ───────────────────────────────────────────

    @app.callback(
        Output("table-overseer",         "children"),
        Output("badge-overseer-healthy", "children"),
        Output("badge-overseer-issues",  "children"),
        Output("overseer-last-audit",    "children"),
        Input("interval-slow",           "n_intervals"),
        Input("main-tabs",               "active_tab"),
        prevent_initial_call=True,
    )
    def update_overseer_panel(_, active_tab):
        if active_tab != "tab-intel":
            raise PreventUpdate
        _STATUS_COLOR = {
            "HEALTHY":      "#00ff88",
            "NEEDS_DATA":   "#ffd700",
            "NOT_APPLYING": "#ff8c00",
            "DEGRADED":     "#ff6644",
            "BROKEN":       "#ff2222",
            "UNKNOWN":      "#888888",
        }
        _STATUS_BADGE = {
            "HEALTHY":      "success",
            "NEEDS_DATA":   "warning",
            "NOT_APPLYING": "warning",
            "DEGRADED":     "danger",
            "BROKEN":       "danger",
            "UNKNOWN":      "secondary",
        }

        try:
            from meta_ai.intelligence_overseer import get_overseer
            ov = get_overseer()
            report = ov.get_report()
            summary = ov.get_summary()

            if not report:
                empty = html.P("Audit pending — first report in 60s after bot start",
                               style={"color": "#666", "fontSize": "11px",
                                      "textAlign": "center", "padding": "20px"})
                return empty, "—", "—", "Pending first audit"

            rows = []
            for r in report:
                status = r.get("status", "UNKNOWN")
                color  = _STATUS_COLOR.get(status, "#888")

                def _dot(ok: bool) -> html.Span:
                    return html.Span(
                        "✓" if ok else "✗",
                        style={"color": "#00ff88" if ok else "#ff4444",
                               "fontWeight": "bold"},
                    )

                rows.append(html.Tr([
                    html.Td(r["name"],
                            style={"color": "#fff", "fontWeight": "bold",
                                   "fontSize": "11px", "whiteSpace": "nowrap"}),
                    html.Td(r.get("category", ""),
                            style={"color": "#888", "fontSize": "10px"}),
                    html.Td(
                        dbc.Badge(status, color=_STATUS_BADGE.get(status, "secondary"),
                                  style={"fontSize": "9px"}),
                    ),
                    html.Td(_dot(r.get("trained", False))),
                    html.Td(
                        f"{r.get('data_count', 0)}/{r.get('data_min', 1)}",
                        style={"color": "#aaa", "fontSize": "10px"},
                    ),
                    html.Td(_dot(r.get("active",    False))),
                    html.Td(_dot(r.get("effective", False))),
                    html.Td(r.get("detail", ""),
                            style={"color": "#666", "fontSize": "9px",
                                   "maxWidth": "320px", "overflow": "hidden",
                                   "textOverflow": "ellipsis",
                                   "whiteSpace": "nowrap"},
                            title=r.get("detail", "")),
                ]))

            header = html.Tr([
                html.Th(h, style={"color": "#555", "fontSize": "10px"})
                for h in ["Intelligence", "Category", "Status",
                          "Trained", "Data", "Active", "Effective", "Detail"]
            ], style={"backgroundColor": "#0d1117"})

            table = html.Table(
                [html.Thead(header), html.Tbody(rows)],
                style={"width": "100%", "borderCollapse": "collapse"},
                className="table-dark table-hover",
            )

            healthy = summary.get("healthy", 0)
            total   = summary.get("total",   0)
            issues  = total - healthy
            ago     = summary.get("last_audit_min")
            ago_str = f"Last audit: {ago:.0f}m ago" if ago is not None else "Auditing..."

            return (
                table,
                f"{healthy}/{total} HEALTHY",
                f"{issues} need attention" if issues > 0 else "All good",
                ago_str,
            )
        except Exception as _e:
            log.debug(f"Overseer panel error: {_e}")
            err = html.P(f"Loading... ({_e})",
                         style={"color": "#666", "fontSize": "11px"})
            return err, "—", "—", "Error"

    # ── Funding Rate Intelligence panel ──────────────────────────────────────

    @app.callback(
        Output("div-funding-intelligence", "children"),
        Output("badge-funding-market",     "children"),
        Output("badge-funding-market",     "color"),
        Input("interval-medium",           "n_intervals"),
        Input("main-tabs",                 "active_tab"),
        prevent_initial_call=False,
    )
    def update_funding_panel(_, active_tab):
        if active_tab not in ("tab-intel", None):
            raise PreventUpdate
        try:
            from strategies.funding_arbitrage import get_funding_monitor, FUNDING_HIGH_THRESHOLD
            fm     = get_funding_monitor()
            status = fm.get_status()
            market = fm.get_monitor().compute_market_wide_funding()

            avg_rate   = float(market.get("avg", 0))
            pct_pos    = float(market.get("pct_positive", 0.5))
            interp     = market.get("interpretation", "")
            n_tracked  = int(status.get("symbols_tracked", 0))
            top_opps   = status.get("top_opportunities", [])

            # Badge: show market bias
            if abs(avg_rate) >= FUNDING_HIGH_THRESHOLD:
                badge_txt   = f"{'LONG-heavy' if avg_rate > 0 else 'SHORT-heavy'} {avg_rate*100:.3f}%/8h"
                badge_color = "warning" if avg_rate > 0 else "info"
            elif n_tracked == 0:
                badge_txt   = "Fetching…"
                badge_color = "secondary"
            else:
                badge_txt   = f"Normal {avg_rate*100:.3f}%/8h"
                badge_color = "success"

            rows = []

            # Market summary
            rows.append(dbc.Row([
                dbc.Col(html.Span("Market avg funding:",
                                  style={"color": "#aaa"}), width=5),
                dbc.Col(html.Span(f"{avg_rate*100:.4f}%/8h "
                                  f"= {avg_rate*3*365*100:.0f}%/yr",
                                  style={"color": "#ffd700", "fontFamily": "monospace"}),
                        width=7),
            ], className="mb-1"))
            rows.append(dbc.Row([
                dbc.Col(html.Span("Symbols tracked:",
                                  style={"color": "#aaa"}), width=5),
                dbc.Col(html.Span(f"{n_tracked} | {pct_pos*100:.0f}% positive funding",
                                  style={"color": "#ccc", "fontFamily": "monospace"}),
                        width=7),
            ], className="mb-1"))
            rows.append(dbc.Row([
                dbc.Col(html.Span("Signal:",
                                  style={"color": "#aaa"}), width=5),
                dbc.Col(html.Span(interp[:60] if interp else "—",
                                  style={"color": "#aaa", "fontSize": "10px"}),
                        width=7),
            ], className="mb-2"))
            rows.append(html.Hr(style={"borderColor": "#333", "margin": "4px 0"}))

            if top_opps:
                rows.append(html.Div("Top opportunities (threshold lowered to 0.03%/8h):",
                                     style={"color": "#888", "fontSize": "10px",
                                            "marginBottom": "4px"}))
                for opp in top_opps[:5]:
                    sym      = opp.get("symbol", "")
                    rate_pct = float(opp.get("rate_pct", 0))
                    ann      = float(opp.get("annualized", 0))
                    dirn     = opp.get("direction", "—")
                    dirn_col = "#ff6b6b" if dirn == "short" else "#6bffb8"
                    dirn_lbl = "SHORT" if dirn == "short" else "LONG"
                    rows.append(dbc.Row([
                        dbc.Col(html.Span(sym,
                                          style={"color": "#ccc",
                                                 "fontFamily": "monospace",
                                                 "fontWeight": "bold"}), width=4),
                        dbc.Col(html.Span(f"{rate_pct:.4f}%/8h ({ann:.0f}%/yr)",
                                          style={"color": "#ffd700",
                                                 "fontFamily": "monospace"}), width=5),
                        dbc.Col(dbc.Badge(dirn_lbl, color="danger" if dirn == "short"
                                          else "success", className="ms-1"), width=3),
                    ], className="mb-1 align-items-center"))
            else:
                rows.append(html.Span(
                    f"No opportunities above threshold ({FUNDING_HIGH_THRESHOLD*100:.3f}%/8h) yet. "
                    "Monitor fetches every 5 min.",
                    style={"color": "#666", "fontSize": "10px"}))

            return html.Div(rows), badge_txt, badge_color
        except Exception as e:
            return (html.P(f"Error: {e}", style={"color": "#888"}),
                    "err", "danger")

    # ── Profit Intelligence Dashboard panels ─────────────────────────────────

    @app.callback(
        Output("div-coroner-status",      "children"),
        Output("badge-coroner-suspended", "children"),
        Input("interval-slow",            "n_intervals"),
        Input("main-tabs",                "active_tab"),
        prevent_initial_call=True,
    )
    def update_coroner_panel(_, active_tab):
        if active_tab != "tab-intel":
            raise PreventUpdate
        try:
            from strategies.strategy_coroner import get_strategy_coroner
            c   = get_strategy_coroner()
            st  = c.get_status_report()
            suspended = st.get("suspended", [])
            watch     = st.get("watch_list", [])
            rows = []
            for s in suspended[:8]:
                rows.append(html.Div([
                    html.Span("⛔ ", style={"color": "#ff4444"}),
                    html.Span(s, style={"color": "#ff8888", "fontWeight": "bold"}),
                    html.Span(" SUSPENDED", style={"color": "#ff4444", "fontSize": "10px"}),
                ]))
            for s in watch[:5]:
                rows.append(html.Div([
                    html.Span("⚠ ", style={"color": "#ffd700"}),
                    html.Span(s, style={"color": "#ffd700"}),
                    html.Span(" ×0.5 size", style={"color": "#aaa", "fontSize": "10px"}),
                ]))
            if not suspended and not watch:
                rows.append(html.Div("All strategies active ✓",
                                     style={"color": "#00ff88"}))
            rows.append(html.Hr(className="my-1"))
            rows.append(html.Small(
                f"Tracking {st.get('total_tracked', 0)} strategies",
                style={"color": "#555"}))
            badge = f"{len(suspended)} suspended"
            return html.Div(rows), badge
        except Exception as _e:
            return html.P(f"Loading... ({_e})", style={"color": "#666",
                          "fontSize": "11px"}), "—"

    @app.callback(
        Output("div-debate-status",  "children"),
        Output("badge-debate-rate",  "children"),
        Input("interval-slow",       "n_intervals"),
        Input("main-tabs",           "active_tab"),
        prevent_initial_call=True,
    )
    def update_debate_panel(_, active_tab):
        if active_tab != "tab-intel":
            raise PreventUpdate
        try:
            from meta_ai.debate_council import get_debate_council
            st = get_debate_council().get_status()
            rows = [
                html.Div([
                    html.Span("Debates: ", style={"color": "#aaa"}),
                    html.Span(f"{st['total_debates']}", style={"color": "#fff",
                              "fontWeight": "bold"}),
                    html.Span(f"  Approve: {st['approval_rate']:.0f}%",
                              style={"color": "#00ff88"}),
                    html.Span(f"  Reject: {st['rejection_rate']:.0f}%",
                              style={"color": "#ff4444"}),
                ]),
                html.Div([
                    html.Span("Advocate rep: ", style={"color": "#aaa"}),
                    html.Span(f"{st['avg_advocate_rep']:.3f}",
                              style={"color": "#00ff88"}),
                    html.Span("  Bear rep: ", style={"color": "#aaa"}),
                    html.Span(f"{st['avg_bear_rep']:.3f}",
                              style={"color": "#ff8888"}),
                ]),
                html.Div([
                    html.Span("Advocate wins: ", style={"color": "#aaa"}),
                    html.Span(f"{st['advocate_wins']}",
                              style={"color": "#00ff88"}),
                    html.Span("  Bear wins: ", style={"color": "#aaa"}),
                    html.Span(f"{st['bear_wins']}",
                              style={"color": "#ff8888"}),
                ]),
                html.Small(f"Contexts tracked: {st['contexts_tracked']}",
                           style={"color": "#555"}),
            ]
            badge = f"{st['approval_rate']:.0f}% approve"
            return html.Div(rows), badge
        except Exception as _e:
            return html.P(f"Loading... ({_e})", style={"color": "#666",
                          "fontSize": "11px"}), "—"

    @app.callback(
        Output("div-dna-status", "children"),
        Output("badge-dna-rate", "children"),
        Input("interval-slow",   "n_intervals"),
        Input("main-tabs",       "active_tab"),
        prevent_initial_call=True,
    )
    def update_dna_panel(_, active_tab):
        if active_tab != "tab-intel":
            raise PreventUpdate
        try:
            from ml.models.trade_dna import get_trade_dna
            st = get_trade_dna().get_status()
            rows = [
                html.Div([
                    html.Span("Trained: ", style={"color": "#aaa"}),
                    html.Span("✓" if st["is_trained"] else "✗",
                              style={"color": "#00ff88" if st["is_trained"] else "#ff4444",
                                     "fontWeight": "bold"}),
                    html.Span(f"  on {st['trained_on']} trades",
                              style={"color": "#888", "fontSize": "10px"}),
                ]),
                html.Div([
                    html.Span("Scored: ", style={"color": "#aaa"}),
                    html.Span(f"{st['total_scored']}  ",
                              style={"color": "#fff", "fontWeight": "bold"}),
                    html.Span(f"✓{st['approvals']} ",
                              style={"color": "#00ff88"}),
                    html.Span(f"⬇{st['reductions']} ",
                              style={"color": "#ffd700"}),
                    html.Span(f"✗{st['rejections']}",
                              style={"color": "#ff4444"}),
                ]),
                html.Small(f"Approval rate: {st['approval_rate']:.0f}%",
                           style={"color": "#555"}),
            ]
            badge = f"{st['approval_rate']:.0f}% pass"
            return html.Div(rows), badge
        except Exception as _e:
            return html.P(f"Loading... ({_e})", style={"color": "#666",
                          "fontSize": "11px"}), "—"

    @app.callback(
        Output("div-bounce-status",      "children"),
        Output("badge-bounce-triggered", "children"),
        Input("interval-slow",           "n_intervals"),
        Input("main-tabs",               "active_tab"),
        prevent_initial_call=True,
    )
    def update_bounce_panel(_, active_tab):
        if active_tab != "tab-intel":
            raise PreventUpdate
        try:
            from ml.models.bounce_back import get_bounce_back
            st = get_bounce_back().get_status()
            color = "#00ff88" if st["win_rate"] >= 50 else "#ff8888"
            rows = [
                html.Div([
                    html.Span("Triggered: ", style={"color": "#aaa"}),
                    html.Span(f"{st['triggered']}  ",
                              style={"color": "#fff", "fontWeight": "bold"}),
                    html.Span(f"Success: {st['win_rate']:.0f}%",
                              style={"color": color, "fontWeight": "bold"}),
                ]),
                html.Div([
                    html.Span("Recovered PnL: ", style={"color": "#aaa"}),
                    html.Span(f"${st['total_recovered_pnl']:.2f}",
                              style={"color": "#00ff88" if st["total_recovered_pnl"] >= 0
                                     else "#ff4444", "fontWeight": "bold"}),
                ]),
                html.Div([
                    html.Span("Trigger threshold: ", style={"color": "#aaa"}),
                    html.Span(f"{st['current_threshold']*100:.0f}% recovery prob",
                              style={"color": "#ffd700"}),
                ]),
            ]
            recent = st.get("recent_recoveries", [])
            if recent:
                rows.append(html.Hr(className="my-1"))
                for r in recent[-3:]:
                    rows.append(html.Small(
                        f"  {r['symbol']} bottom=${r['bottom']:.2f} → "
                        f"{'✓' if r['success'] else '✗'} ${r['combined']:.2f}",
                        style={"color": "#00ff88" if r["success"] else "#ff4444",
                               "display": "block"}))
            badge = f"{st['triggered']} triggers"
            return html.Div(rows), badge
        except Exception as _e:
            return html.P(f"Loading... ({_e})", style={"color": "#666",
                          "fontSize": "11px"}), "—"

    @app.callback(
        Output("div-exit-timing-status", "children"),
        Input("interval-slow",           "n_intervals"),
        Input("main-tabs",               "active_tab"),
        prevent_initial_call=True,
    )
    def update_exit_timing_panel(_, active_tab):
        if active_tab != "tab-intel":
            raise PreventUpdate
        try:
            from database.db_manager import get_closed_trades_cached
            trades = get_closed_trades_cached(mode=None, limit=500, exclude_restarts=True)
            wins   = [t for t in trades if (t.get("pnl_usdt") or 0) > 0]
            losses = [t for t in trades if (t.get("pnl_usdt") or 0) <= 0]
            w_dur  = [int(t.get("duration_minutes") or 0) for t in wins  if t.get("duration_minutes")]
            l_dur  = [int(t.get("duration_minutes") or 0) for t in losses if t.get("duration_minutes")]
            avg_w  = sum(w_dur) / len(w_dur) if w_dur else 0
            avg_l  = sum(l_dur) / len(l_dur) if l_dur else 0
            # Loser fingerprint exits
            lfp_exits = [t for t in trades if t.get("exit_reason") == "loser_fingerprint_cut"]
            rows = [
                html.Div([
                    html.Span("Winner avg hold: ", style={"color": "#aaa"}),
                    html.Span(f"{avg_w:.0f}m", style={"color": "#00ff88",
                              "fontWeight": "bold"}),
                    html.Span("  Loser avg hold: ", style={"color": "#aaa"}),
                    html.Span(f"{avg_l:.0f}m",
                              style={"color": "#ff4444" if avg_l > avg_w else "#00ff88",
                                     "fontWeight": "bold"}),
                ]),
                html.Div([
                    html.Span("Loser fingerprint cuts: ", style={"color": "#aaa"}),
                    html.Span(f"{len(lfp_exits)}",
                              style={"color": "#ffd700", "fontWeight": "bold"}),
                    html.Span(" trades cut early by bar 8-12 MFE=0 check",
                              style={"color": "#555", "fontSize": "10px"}),
                ]),
                html.Div(
                    html.Span(
                        "✓ Winners now held longer than losers"
                        if avg_w >= avg_l
                        else f"⚠ Still holding losers {avg_l-avg_w:.0f}m longer than winners",
                        style={"color": "#00ff88" if avg_w >= avg_l else "#ffd700",
                               "fontSize": "11px"},
                    )
                ),
                html.Small("Exit Timing Reversal: loser fingerprint + winner momentum extension",
                           style={"color": "#555"}),
            ]
            return html.Div(rows)
        except Exception as _e:
            return html.P(f"Loading... ({_e})", style={"color": "#666",
                          "fontSize": "11px"})

    # ── Capital input sync ────────────────────────────────────────────────────

    @app.callback(
        Output("input-capital", "value"),
        Input("store-capital",  "data"),
    )
    def sync_capital_input(data):
        if data and "capital" in data:
            return data["capital"]
        return state.get("capital", 1000.0)

    # ── Cockpit P&L strip ─────────────────────────────────────────────────────
    # Shows Realized P&L (closed), Unrealized P&L (open), Total Net, Capital

    @app.callback(
        Output("pnl-realized",      "children"),
        Output("pnl-realized",      "style"),
        Output("pnl-realized-sub",  "children"),
        Output("pnl-unrealized",    "children"),
        Output("pnl-unrealized",    "style"),
        Output("pnl-unrealized-sub","children"),
        Output("pnl-total-net",     "children"),
        Output("pnl-total-net",     "style"),
        Output("pnl-total-sub",     "children"),
        Output("pnl-capital-strip", "children"),
        Output("pnl-capital-sub",   "children"),
        Input("interval-medium",    "n_intervals"),
        Input("main-tabs",          "active_tab"),
    )
    def update_pnl_strip(_, active_tab):
        # Allow None (initial render) and cockpit tab; skip other tabs
        if active_tab is not None and active_tab != "tab-cockpit":
            raise PreventUpdate
        def _color(v):
            if v > 0:
                return {"color": "#00ff88", "fontWeight": "bold", "fontSize": "22px"}
            if v < 0:
                return {"color": "#ff4444", "fontWeight": "bold", "fontSize": "22px"}
            return {"color": "#aaa", "fontWeight": "bold", "fontSize": "22px"}

        try:
            # ── Realized P&L — all closed trades net of fees ──────────────
            from database.db_manager import get_closed_trades_cached
            closed = get_closed_trades_cached(mode=None, limit=5000, exclude_restarts=True)
            realized = sum(float(t.get("pnl_usdt", 0) or 0) for t in closed)
            n_closed = len(closed)
            n_wins   = sum(1 for t in closed if float(t.get("pnl_usdt", 0) or 0) > 0)
            wr       = n_wins / n_closed * 100 if n_closed > 0 else 0

            # ── Unrealized P&L — sum of live open positions ───────────────
            trader    = state.get("trader")
            unrealized = 0.0
            n_open     = 0
            if trader:
                try:
                    open_trades = trader.get_open_trades_display()
                    n_open      = len(open_trades)
                    unrealized  = sum(
                        float(t.get("unrealized_pnl", t.get("pnl_usdt", 0)) or 0)
                        for t in open_trades
                    )
                except Exception:
                    pass

            # ── Total Net ─────────────────────────────────────────────────
            total = realized + unrealized

            # ── Capital ───────────────────────────────────────────────────
            # Try trader first (authoritative), fall back to state dict, then config
            cap_now   = 0.0
            if trader:
                try:
                    cap_now = trader.get_portfolio_summary().get("capital", 0.0)
                except Exception:
                    pass
                if cap_now <= 0:
                    try:
                        cap_now = float(getattr(trader, "_capital", 0) or 0)
                    except Exception:
                        pass
            if cap_now <= 0:
                cap_now = float(state.get("capital", 0.0) or 0.0)
            cap_start = float(state.get("start_capital", 0.0) or 0.0)
            if cap_start <= 0 and trader:
                try:
                    cap_start = float(getattr(trader, "_initial_capital", cap_now) or cap_now)
                except Exception:
                    cap_start = cap_now
            pct_change = ((cap_now - cap_start) / cap_start * 100) if cap_start else 0

            # Capital: color encoded in children (html.Span) — avoids adding style Output
            # which causes Dash key mismatch (H4 has no style prop in initial layout)
            _cap_color = _color(pct_change)["color"]
            cap_children = html.Span(f"${cap_now:,.2f}",
                                     style={"color": _cap_color,
                                            "fontWeight": "bold",
                                            "fontSize": "22px"})
            return (
                f"${realized:+.2f}", _color(realized),
                f"{n_closed} closed · {wr:.0f}% win rate",
                f"${unrealized:+.2f}", _color(unrealized),
                f"{n_open} open position{'s' if n_open != 1 else ''} · live",
                f"${total:+.2f}", _color(total),
                "Realized + Unrealized",
                cap_children,
                f"{pct_change:+.1f}% vs start · available",
            )
        except Exception as _e:
            log.debug(f"P&L strip error: {_e}")
            _neutral = {"color": "#aaa", "fontWeight": "bold", "fontSize": "22px"}
            return ("$0.00", _neutral, "—",
                    "$0.00", _neutral, "—",
                    "$0.00", _neutral, "Realized + Unrealized",
                    "$0.00", "—")

    # ── Open trade summary bar ────────────────────────────────────────────────
    # One-line summary above the positions table in Cockpit tab

    @app.callback(
        Output("trade-summary-bar", "children"),
        Input("interval-medium",    "n_intervals"),
        Input("main-tabs",          "active_tab"),
    )
    def update_trade_summary_bar(_, active_tab):
        if active_tab is not None and active_tab != "tab-cockpit":
            raise PreventUpdate
        trader = state.get("trader")
        if not trader:
            return "No active trader — click Start Trades to begin"
        try:
            trades = trader.get_open_trades_display()
        except Exception:
            trades = []

        if not trades:
            return "No open positions"

        n           = len(trades)
        total_upnl  = sum(float(t.get("unrealized_pnl",
                                      t.get("pnl_usdt", 0)) or 0) for t in trades)
        total_cap   = sum(float(t.get("capital_used",
                                      t.get("capital", 0)) or 0) for t in trades)

        best  = max(trades, key=lambda t: float(t.get("unrealized_pnl",
                                                       t.get("pnl_usdt", 0)) or 0))
        worst = min(trades, key=lambda t: float(t.get("unrealized_pnl",
                                                       t.get("pnl_usdt", 0)) or 0))

        best_pnl  = float(best.get("unrealized_pnl",  best.get("pnl_usdt",  0)) or 0)
        worst_pnl = float(worst.get("unrealized_pnl", worst.get("pnl_usdt", 0)) or 0)

        upnl_color  = "#00ff88" if total_upnl >= 0 else "#ff4444"
        best_color  = "#00ff88" if best_pnl  >= 0 else "#ff4444"
        worst_color = "#ff4444" if worst_pnl < 0  else "#00ff88"

        return html.Span([
            html.Span(f"{n} open", style={"color": "#fff", "fontWeight": "bold"}),
            html.Span("  |  ", style={"color": "#333"}),
            html.Span("Unrealized: ", style={"color": "#aaa"}),
            html.Span(f"${total_upnl:+.2f}", style={"color": upnl_color,
                                                      "fontWeight": "bold"}),
            html.Span("  |  ", style={"color": "#333"}),
            html.Span("Best: ", style={"color": "#aaa"}),
            html.Span(f"{best.get('symbol','?')} {best_pnl:+.2f}",
                      style={"color": best_color}),
            html.Span("  |  ", style={"color": "#333"}),
            html.Span("Worst: ", style={"color": "#aaa"}),
            html.Span(f"{worst.get('symbol','?')} {worst_pnl:+.2f}",
                      style={"color": worst_color}),
            html.Span("  |  ", style={"color": "#333"}),
            html.Span("Capital at risk: ", style={"color": "#aaa"}),
            html.Span(f"${total_cap:.0f}", style={"color": "#ffd700",
                                                    "fontWeight": "bold"}),
        ])

    # ── System tab info panel ─────────────────────────────────────────────────

    @app.callback(
        Output("info-mode",         "children"),
        Output("info-session-fees", "children"),
        Output("info-alltime-fees", "children"),
        Input("interval-slow",      "n_intervals"),
        Input("main-tabs",          "active_tab"),
        prevent_initial_call=True,
    )
    def update_info_panel(_, active_tab):
        if active_tab != "tab-system":
            raise PreventUpdate
        try:
            mode = state.get("mode", "paper").upper()
            from database.db_manager import get_closed_trades_cached
            all_t = get_closed_trades_cached(mode=None, limit=5000, exclude_restarts=True)
            all_fees = sum(float(t.get("total_fees_usdt", 0) or 0) for t in all_t)
            # Session fees: current session_id trades
            trader = state.get("trader")
            sess_fees = 0.0
            if trader and hasattr(trader, "_session_id"):
                sid = trader._session_id
                sess_t = [t for t in all_t if t.get("session_id") == sid]
                sess_fees = sum(float(t.get("total_fees_usdt", 0) or 0)
                                for t in sess_t)
            return (mode, f"-${sess_fees:.3f}", f"-${all_fees:.3f}")
        except Exception:
            return ("—", "—", "—")

    # ── Collapsible panel toggles ─────────────────────────────────────────────

    @app.callback(
        Output("collapse-overseer",   "is_open"),
        Output("btn-toggle-overseer", "children"),
        Input("btn-toggle-overseer",  "n_clicks"),
        State("collapse-overseer",    "is_open"),
        prevent_initial_call=True,
    )
    def toggle_overseer(_, is_open):
        new_open = not is_open
        label = "▲ Collapse" if new_open else "▼ Expand"
        return new_open, label

    @app.callback(
        Output("collapse-exploration",   "is_open"),
        Output("btn-toggle-exploration", "children"),
        Input("btn-toggle-exploration",  "n_clicks"),
        State("collapse-exploration",    "is_open"),
        prevent_initial_call=True,
    )
    def toggle_exploration(_, is_open):
        new_open = not is_open
        label = "▲ Collapse" if new_open else "▼ Expand"
        return new_open, label

    @app.callback(
        Output("collapse-shadow",   "is_open"),
        Output("btn-toggle-shadow", "children"),
        Input("btn-toggle-shadow",  "n_clicks"),
        State("collapse-shadow",    "is_open"),
        prevent_initial_call=True,
    )
    def toggle_shadow(_, is_open):
        new_open = not is_open
        label = "▲ Collapse" if new_open else "▼ Expand"
        return new_open, label

    @app.callback(
        Output("collapse-backtest",   "is_open"),
        Output("btn-toggle-backtest", "children"),
        Input("btn-toggle-backtest",  "n_clicks"),
        State("collapse-backtest",    "is_open"),
        prevent_initial_call=True,
    )
    def toggle_backtest(_, is_open):
        new_open = not is_open
        label = "▲ Collapse" if new_open else "▼ Expand"
        return new_open, label

    @app.callback(
        Output("collapse-tailgate",   "is_open"),
        Output("btn-toggle-tailgate", "children"),
        Input("btn-toggle-tailgate",  "n_clicks"),
        State("collapse-tailgate",    "is_open"),
        prevent_initial_call=True,
    )
    def toggle_tailgate(_, is_open):
        new_open = not is_open
        label = "▲ Collapse" if new_open else "▼ Expand"
        return new_open, label

    # ── Pre-warm Intelligence tab modules ──────────────────────────────────────
    # Import all heavy Intelligence modules in a background thread 30s after
    # startup so the first click on the Intelligence tab is instant (no cold
    # import delay). Runs exactly once per process; failures are silently ignored.
    import threading as _prewarm_t
    def _prewarm_intel():
        import time as _tt; _tt.sleep(30)
        for _mod in [
            "meta_ai.controller",
            "ml.concept_drift",
            "analysis.options_signals",
            "analysis.liquidation_cascade",
            "strategies.pairs_trading",
            "strategies.funding_arbitrage",
            "trading.shadow_mode",
            "ml.symbolic_regression",
            "ml.causal_inference",
            "ai_civilization.councils.alignment_guardian",
            "ai_civilization.evolution.genetic_evolution",
            "ai_civilization.control_mode",
            "strategies.strategy_coroner",
        ]:
            try:
                __import__(_mod)
            except Exception:
                pass
    _prewarm_t.Thread(target=_prewarm_intel, daemon=True,
                      name="intel-prewarm").start()


# ── Action handlers ────────────────────────────────────────────────────────────

def _toast(msg: str, color: str = "success", duration: int = 4000) -> dbc.Toast:
    return dbc.Toast(
        msg,
        is_open=True,
        dismissable=True,
        duration=duration,
        color=color,
        style={"position": "fixed", "top": 70, "right": 20, "zIndex": 9999, "width": 300},
    )


def _handle_apply_limits(state: dict, max_trades_input, min_trades_input) -> tuple:
    """Apply Max/Min trade capacity limits. AI controls capital per trade autonomously."""
    try:
        mt  = int(max_trades_input or 10)
        mnt = int(min_trades_input or 3)
        mt  = max(1, min(mt, 50))
        mnt = max(1, min(mnt, mt))

        from core import config_manager as cfg
        cfg.set_value("trading.max_concurrent_trades", mt)
        cfg.set_value("trading.min_concurrent_trades", mnt)
        try:
            cfg.save()   # persist to config.yaml so restart reads correct value
        except Exception as _se:
            log.debug(f"cfg.save error: {_se}")

        # Update live instances directly — config write alone is not enough
        # because risk_manager reads _max_concurrent once at __init__.
        for key in ("trader", "paper_trader", "live_trader"):
            t = state.get(key)
            if t is None:
                continue
            if hasattr(t, "_top_n_symbols"):
                t._top_n_symbols = mt
            # Update risk_manager on the running trader
            risk = getattr(t, "_risk", None)
            if risk is not None:
                risk._max_concurrent = mt
                risk._min_concurrent = mnt
                log.info(f"risk_manager._max_concurrent updated to {mt}")

        log.info(f"Trade capacity applied: max={mt}, min={mnt} "
                 f"(AI controls capital allocation per trade)")
        return (_toast(f"Capacity set: Max {mt} trades | Min {mnt} | "
                       f"AI allocates capital per trade automatically", "success"),
                no_update)
    except Exception as e:
        return _toast(f"Apply limits error: {e}", "danger"), no_update


def _handle_start(state: dict, mode: str, capital_input,
                  max_trades_input=None, min_trades_input=None) -> tuple:
    # Check actual trader _running state, not just state dict flag
    # (state["running"] can be stale from a previous session)
    _trader_check = state.get("paper_trader") if mode != "live" else state.get("live_trader")
    _already = bool(getattr(_trader_check, "_running", False)) if _trader_check else state.get("running", False)
    if _already:
        return _toast("Trades are already running", "warning"), no_update

    try:
        capital = float(capital_input or 1000.0)
        state["capital"] = capital
        state["mode"]    = mode or "paper"

        mt  = int(max_trades_input or 10)
        mnt = int(min_trades_input or 3)
        mt  = max(1, min(mt, 50))
        mnt = max(1, min(mnt, mt))

        from core import config_manager as cfg
        cfg.set_value("trading.max_concurrent_trades", mt)
        cfg.set_value("trading.min_concurrent_trades", mnt)

        # Pre-update risk_manager if already instantiated
        for _tkey in ("paper_trader", "live_trader", "trader"):
            _t = state.get(_tkey)
            if _t and hasattr(_t, "_risk") and _t._risk is not None:
                _t._risk._max_concurrent = mt
                _t._risk._min_concurrent = mnt

        if mode == "paper":
            trader = state.get("paper_trader")
        else:
            trader = state.get("live_trader")

        if trader is None:
            return _toast("Trader not initialized", "danger"), no_update

        risk = state.get("risk_manager")
        if risk:
            risk.set_capital(capital)

        if hasattr(trader, "_top_n_symbols"):
            trader._top_n_symbols = mt
        if hasattr(trader, "set_capital"):
            trader.set_capital(capital)

        scanner = state.get("scanner")
        if scanner and not getattr(scanner, "_running", False):
            scanner.start()

        trader.start()
        state["running"]       = True
        state["trader"]        = trader
        state["start_capital"] = capital

        log.info(f"Dashboard: Trades started ({mode}) | capital=${capital:.2f} "
                 f"| max={mt} | min={mnt} | AI allocates capital per trade")
        return (
            _toast(f"Trades started ({mode.upper()}) | ${capital:.0f} | "
                   f"Max {mt} trades | AI controls position sizing", "success"),
            {"running": True, "mode": mode, "capital": capital},
        )

    except Exception as e:
        log.error(f"Start error: {e}", exc_info=True)
        return _toast(f"Start failed: {e}", "danger"), no_update


def _handle_stop(state: dict) -> tuple:
    trader = state.get("trader")
    if trader is None or not state.get("running"):
        return _toast("Bot is not running", "warning"), no_update

    try:
        trader.stop()
        state["running"] = False
        log.info("Dashboard: Bot stopped")
        return _toast("Bot stopped", "warning"), {"running": False}
    except Exception as e:
        return _toast(f"Stop error: {e}", "danger"), no_update


def _handle_emergency(state: dict) -> tuple:
    # Find the running trader under any key it might be stored as
    trader = (state.get("trader") or
              state.get("paper_trader") or
              state.get("live_trader"))

    if trader is None:
        return _toast("No active trader found — cannot close positions", "warning"), no_update

    try:
        closed = 0
        # Call emergency_stop() (preferred) or emergency_close_all() as fallback
        if hasattr(trader, "emergency_stop"):
            closed = trader.emergency_stop()
        elif hasattr(trader, "emergency_close_all"):
            closed = trader.emergency_close_all()
            try:
                trader.stop()
            except Exception:
                pass
        else:
            return _toast("Trader has no emergency stop method!", "danger"), no_update

        state["running"] = False
        log.critical(f"Dashboard: Emergency stop — {closed} trades closed")
        return (_toast(
            f"EMERGENCY STOP — {closed} position(s) closed and saved to database",
            "danger", 8000),
            {"running": False})
    except Exception as e:
        log.error(f"Emergency stop error: {e}")
        return _toast(f"Emergency stop error: {e}", "danger"), no_update


def _handle_set_capital(state: dict, capital_input) -> tuple:
    try:
        capital = float(capital_input or 1000.0)
        state["capital"]       = capital
        state["start_capital"] = capital

        # Update risk manager
        risk = state.get("risk_manager")
        if risk:
            risk.set_capital(capital)

        # Update the live trader's internal capital (header reads trader._capital)
        for key in ("trader", "paper_trader", "live_trader"):
            t = state.get(key)
            if t is None:
                continue
            if hasattr(t, "set_capital"):
                t.set_capital(capital)
            elif hasattr(t, "_capital"):
                t._capital = capital
            # Also update the trader's own risk manager if it exists
            tr = getattr(t, "_risk", None)
            if tr and hasattr(tr, "set_capital"):
                tr.set_capital(capital)

        # Persist to checkpoint
        from core.checkpoint import load as load_cp, save as save_cp
        cp = load_cp()
        cp.setdefault("capital", {})
        cp["capital"]["current"]      = capital
        cp["capital"]["paper_initial"] = capital
        save_cp(cp)

        log.info(f"Capital updated to ${capital:,.2f} (dashboard Set button)")
        return _toast(f"Capital set to ${capital:,.2f}", "success"), {"capital": capital}
    except Exception as e:
        log.error(f"Set capital error: {e}")
        return _toast(f"Capital error: {e}", "danger"), no_update


def _handle_retrain(state: dict) -> tuple:
    try:
        import threading

        def _retrain():
            try:
                trainer = state.get("trainer")
                scanner = state.get("scanner")
                if trainer is None:
                    return
                symbols = []
                if scanner:
                    top = scanner.get_top_symbols(10)
                    symbols = [s.symbol for s in top]
                if not symbols:
                    symbols = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT"]
                trainer.run_full_training(symbols)
                log.info("Retraining complete (triggered from dashboard)")
            except Exception as e:
                log.error(f"Retrain error: {e}")

        t = threading.Thread(target=_retrain, daemon=True, name="dashboard_retrain")
        t.start()

        return _toast("Model retraining started in background...", "info", 6000), no_update
    except Exception as e:
        return _toast(f"Retrain error: {e}", "danger"), no_update


def _handle_scan(state: dict) -> tuple:
    try:
        scanner = state.get("scanner")
        if scanner is None:
            return _toast("Scanner not initialized", "warning"), no_update

        import threading
        t = threading.Thread(target=scanner.force_scan, daemon=True, name="dashboard_scan")
        t.start()

        return _toast("Scanner running...", "info", 3000), no_update
    except Exception as e:
        return _toast(f"Scan error: {e}", "danger"), no_update
