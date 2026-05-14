"""
Civilization Dash callbacks — live updates + button actions.

register_civilization_callbacks(app, state) is called once from
dashboard.app.create_app(). All callbacks use civ-* element IDs to avoid
clashing with the existing dashboard.

NOTE: dash_bootstrap_components import is deferred inside
register_civilization_callbacks() on purpose. Importing dbc at module top
initialises a Flask environment that keeps a non-daemon thread alive,
blocking scripts from exiting cleanly (e.g. integration_check.py).
Lazy import contains the side effect.

`from dash import html` IS imported at module top because module-level
helpers (_kv_row) use html.Div / html.Span. The lightweight `dash.html`
namespace does not start any background thread.
"""
from dash import html

from core.logger import get_logger

log = get_logger("civ.dashboard.callbacks")


def register_civilization_callbacks(app, state: dict):
    # Lazy import — see module docstring for why.
    from dash import Input, Output, State, no_update, callback_context
    import dash_bootstrap_components as dbc

    # ── Header strip + recommendation ────────────────────────────────────────
    @app.callback(
        Output("civ-mode-badge",      "children"),
        Output("civ-uncertainty",     "children"),
        Output("civ-recommendation",  "children"),
        Input("civ-interval", "n_intervals"),
    )
    def _civ_header(_n):
        try:
            from ai_civilization.control_mode import get_control
            from ai_civilization.world_model  import get_world_model
            mode = get_control().get_mode().value
            snap = get_world_model().snapshot()
            unc  = f"{snap.awareness.uncertainty_score:.2f}"
            rec  = snap.awareness.recommendation
            return mode, unc, rec
        except Exception as e:
            log.debug(f"civ_header: {e}")
            return "—", "—", "—"

    # ── World text ───────────────────────────────────────────────────────────
    @app.callback(
        Output("civ-world-text", "children"),
        Input("civ-interval", "n_intervals"),
    )
    def _civ_world(_n):
        try:
            from ai_civilization.reasoning import render_world_snapshot
            return render_world_snapshot()
        except Exception as e:
            return f"(world unavailable: {e})"

    # ── Trust Graduation Gate panel ──────────────────────────────────────────
    @app.callback(
        Output("civ-gate-panel", "children"),
        Input("civ-interval", "n_intervals"),
    )
    def _civ_gate(_n):
        try:
            from ai_civilization.governance import get_trust_gate
            ds = get_trust_gate().dashboard_state()
        except Exception as e:
            return html.Pre(f"(gate unavailable: {e})",
                            style={"fontSize": "11px"})

        rows = []
        # Per-stage row with promote button + criteria checklist
        button_id_map = {
            "live_stage_1": "civ-btn-promote-stage1",
            "live_stage_2": "civ-btn-promote-stage2",
            "live_stage_3": "civ-btn-promote-stage3",
            "live_sovereign": "civ-btn-promote-sov",
        }
        for s in ds["stages"]:
            badge_color = "success" if s["ready"] else "secondary"
            current_marker = "  (CURRENT)" if s["is_current"] else ""
            criteria_items = []
            for c in s["criteria"][:6]:
                mark = "✓" if c["passed"] else "✗"
                color = "#0f0" if c["passed"] else "#f55"
                cur = c["current"]
                req = c["required"]
                cur_s = f"{cur:.2f}" if isinstance(cur, float) else str(cur)
                req_s = f"{req:.2f}" if isinstance(req, float) else str(req)
                criteria_items.append(html.Div([
                    html.Span(mark, style={"color": color, "marginRight": "6px",
                                           "fontWeight": "bold"}),
                    html.Span(c["label"], style={"fontSize": "11px"}),
                    html.Span(f"  ({cur_s} / {req_s})",
                              style={"color": "#888", "fontSize": "10px",
                                     "marginLeft": "6px"}),
                ]))
                if c["blocking_message"]:
                    criteria_items.append(html.Div(
                        f"   {c['blocking_message']}",
                        style={"color": "#888", "fontSize": "10px",
                               "marginLeft": "20px"},
                    ))

            rows.append(dbc.Row([
                dbc.Col([
                    html.Span(f"{s['name']} (blend={int(s['blend']*100)}%)"
                              + current_marker,
                              style={"fontWeight": "bold", "color": "#0ff"}),
                ], width=3),
                dbc.Col(criteria_items, width=7),
                dbc.Col([
                    dbc.Button(
                        "Promote",
                        id=button_id_map.get(s["name"], f"civ-btn-promote-{s['name']}"),
                        size="sm",
                        color=badge_color,
                        disabled=not s["ready"] or s["is_current"],
                    ),
                ], width=2, className="text-end"),
            ], className="g-1 align-items-start mb-2"))

        # Auto-revoke + immutable rules summary
        ar = ds.get("auto_revoke_status", {}) or {}
        rules_n = len(ds.get("immutable_rules", {}).get("FORBIDDEN_PATHS", []) or [])
        rows.append(html.Hr(style={"borderColor": "#333", "margin": "8px 0"}))
        rows.append(html.Div([
            html.Span(f"auto-revoke threshold: {ar.get('degrade_threshold', '—')}  "
                      f"times_demoted: {ar.get('times_demoted', 0)}  "
                      f"last_action: {ar.get('last_action') or '—'}  ",
                      style={"fontSize": "10px", "color": "#888"}),
            html.Span(f"forbidden paths protected: {rules_n}",
                      style={"fontSize": "10px", "color": "#888",
                             "marginLeft": "12px"}),
        ]))
        return rows

    # ── Meta-Council Board panel ─────────────────────────────────────────────
    @app.callback(
        Output("civ-meta-panel", "children"),
        Input("civ-interval", "n_intervals"),
    )
    def _civ_meta(_n):
        try:
            from ai_civilization.councils.meta import get_meta_council_board
            audit = get_meta_council_board().audit_all()
        except Exception as e:
            return html.Pre(f"(meta unavailable: {e})",
                            style={"fontSize": "11px"})

        cards = []
        for cname, cdata in (audit.get("councils") or {}).items():
            health = cdata.get("overall_health", "unknown")
            color  = {"healthy": "#0f0", "degraded": "#fc0", "critical": "#f55"}.get(
                health, "#aaa")
            issues = cdata.get("issues", []) or []
            issue_lines = [
                html.Div([
                    html.Span(f"[{i['severity'].upper()}] ",
                              style={"color":
                                     {"info": "#0fc",
                                      "warning": "#fc0",
                                      "critical": "#f55"}.get(i["severity"], "#aaa"),
                                     "fontSize": "10px",
                                     "fontWeight": "bold"}),
                    html.Span(f"{i['code']}: {i['message']}",
                              style={"fontSize": "10px", "color": "#aaa"}),
                ])
                for i in issues[:5]
            ]
            cards.append(dbc.Col([
                dbc.Card([
                    dbc.CardHeader([
                        html.Span(cname,
                                  style={"fontWeight": "bold", "fontSize": "11px"}),
                        html.Span(f"  {health.upper()}",
                                  style={"color": color, "fontSize": "10px",
                                         "marginLeft": "8px"}),
                    ], style={"padding": "4px 8px"}),
                    dbc.CardBody(issue_lines or [
                        html.Span("(no issues)",
                                  style={"color": "#666", "fontSize": "10px"})
                    ], style={"padding": "6px 8px"}),
                ], style={"backgroundColor": "#0a0a14"}),
            ], width=6, className="mb-2"))
        return dbc.Row(cards, className="g-2")

    # ── Top Genomes panel ────────────────────────────────────────────────────
    @app.callback(
        Output("civ-genomes-panel", "children"),
        Input("civ-interval", "n_intervals"),
    )
    def _civ_genomes(_n):
        try:
            from ai_civilization.evolution.registry import get_genome_registry
            actives = get_genome_registry().all_active()
            actives.sort(key=lambda g: -g.trust_score)
            actives = actives[:8]
        except Exception as e:
            return html.Pre(f"(genomes unavailable: {e})",
                            style={"fontSize": "10px"})
        if not actives:
            return html.Span("no active genomes",
                             style={"color": "#666", "fontSize": "10px"})
        rows = [html.Div([
            html.Span("trust", style=_th_style(0.10)),
            html.Span("rob",   style=_th_style(0.08)),
            html.Span("anti",  style=_th_style(0.08)),
            html.Span("over",  style=_th_style(0.08)),
            html.Span("WR",    style=_th_style(0.08)),
            html.Span("n",     style=_th_style(0.06)),
            html.Span("species", style=_th_style(0.18)),
            html.Span("strategy", style=_th_style(0.34)),
        ], style={"fontSize": "9px", "color": "#888", "fontWeight": "bold"})]
        for g in actives:
            rows.append(html.Div([
                html.Span(f"{g.trust_score:.2f}",      style=_td_style(0.10)),
                html.Span(f"{g.robustness_score:.2f}", style=_td_style(0.08)),
                html.Span(f"{g.anti_fragility_score:.2f}", style=_td_style(0.08)),
                html.Span(f"{g.overfitting_risk_score:.2f}", style=_td_style(0.08)),
                html.Span(f"{g.win_rate:.2f}",         style=_td_style(0.08)),
                html.Span(f"{g.n_trades}",             style=_td_style(0.06)),
                html.Span(g.species,                   style=_td_style(0.18)),
                html.Span(g.strategy_name,             style=_td_style(0.34)),
            ], style={"fontSize": "10px", "color": "#0fc"}))
        return rows

    # ── Sandbox Genomes panel ─────────────────────────────────────────────────
    @app.callback(
        Output("civ-sandbox-panel", "children"),
        Input("civ-interval", "n_intervals"),
    )
    def _civ_sandbox(_n):
        try:
            from ai_civilization.evolution.registry import get_genome_registry
            from ai_civilization.evolution.genome   import STATUS_SANDBOX
            sandboxes = get_genome_registry().by_status(STATUS_SANDBOX)
            sandboxes.sort(key=lambda g: -(g.win_rate or 0))
        except Exception as e:
            return html.Pre(f"(sandbox unavailable: {e})",
                            style={"fontSize": "10px"})
        if not sandboxes:
            return html.Span("no sandbox genomes — all promoted or empty",
                             style={"color": "#666", "fontSize": "10px"})

        header = html.Div([
            html.Span("WR",       style=_th_style(0.10)),
            html.Span("trail%",   style=_th_style(0.10)),
            html.Span("max_pos",  style=_th_style(0.10)),
            html.Span("gen",      style=_th_style(0.06)),
            html.Span("n",        style=_th_style(0.06)),
            html.Span("origin",   style=_th_style(0.14)),
            html.Span("strategy", style=_th_style(0.44)),
        ], style={"fontSize": "9px", "color": "#888", "fontWeight": "bold"})

        rows = [header]
        for g in sandboxes[:10]:
            trail   = g.genes.exit.get("trail_pct", "—")
            max_pos = g.genes.risk.get("max_position_pct", "—")
            # Detect origin: mutation, crossbreed, or evolved
            hist = g.mutation_history or []
            origin = "seeded"
            if hist:
                op = hist[-1].get("op", "")
                if op == "mutate":        origin = "mutated"
                elif op == "crossbreed":  origin = "crossbred"
                elif "evolved" in (g.tags or []): origin = "GA-evolved"
            trail_s   = f"{trail:.3f}" if isinstance(trail, float) else str(trail)
            maxpos_s  = f"{max_pos:.3f}" if isinstance(max_pos, float) else str(max_pos)
            color = "#fc0" if (g.win_rate or 0) >= 0.42 else "#aaa"
            rows.append(html.Div([
                html.Span(f"{(g.win_rate or 0):.2f}", style=_td_style(0.10)),
                html.Span(trail_s,   style=_td_style(0.10)),
                html.Span(maxpos_s,  style=_td_style(0.10)),
                html.Span(str(g.generation), style=_td_style(0.06)),
                html.Span(str(g.n_trades),   style=_td_style(0.06)),
                html.Span(origin,    style=_td_style(0.14)),
                html.Span(g.strategy_name[:28], style=_td_style(0.44)),
            ], style={"fontSize": "10px", "color": color}))

        total = len(sandboxes)
        if total > 10:
            rows.append(html.Div(f"  … {total-10} more sandbox genomes",
                                 style={"fontSize": "10px", "color": "#555"}))
        return rows

    # ── Top Agents panel ─────────────────────────────────────────────────────
    @app.callback(
        Output("civ-agents-panel", "children"),
        Input("civ-interval", "n_intervals"),
    )
    def _civ_agents(_n):
        try:
            from ai_civilization.society.registry import get_registry
            actives = get_registry().all_active()
            actives.sort(key=lambda a: -a.trust_score)
            actives = actives[:8]
        except Exception as e:
            return html.Pre(f"(agents unavailable: {e})",
                            style={"fontSize": "10px"})
        if not actives:
            return html.Span("no active agents",
                             style={"color": "#666", "fontSize": "10px"})
        rows = [html.Div([
            html.Span("trust",  style=_th_style(0.12)),
            html.Span("WR",     style=_th_style(0.10)),
            html.Span("recent", style=_th_style(0.10)),
            html.Span("dec",    style=_th_style(0.10)),
            html.Span("kind",   style=_th_style(0.20)),
            html.Span("name",   style=_th_style(0.38)),
        ], style={"fontSize": "9px", "color": "#888", "fontWeight": "bold"})]
        for a in actives:
            rows.append(html.Div([
                html.Span(f"{a.trust_score:.2f}",                style=_td_style(0.12)),
                html.Span(f"{a.performance.win_rate():.2f}",     style=_td_style(0.10)),
                html.Span(f"{a.performance.recent_win_rate(25):.2f}",
                          style=_td_style(0.10)),
                html.Span(f"{a.performance.decisions_made}",     style=_td_style(0.10)),
                html.Span(a.kind.replace("_specialist", ""),     style=_td_style(0.20)),
                html.Span(a.name,                                style=_td_style(0.38)),
            ], style={"fontSize": "10px", "color": "#fc0"}))
        return rows

    # ── Hypotheses panel ─────────────────────────────────────────────────────
    @app.callback(
        Output("civ-hypotheses-panel", "children"),
        Input("civ-interval", "n_intervals"),
    )
    def _civ_hyp(_n):
        try:
            from ai_civilization.reasoning import get_hypothesis_synthesizer
            hyps = get_hypothesis_synthesizer().synthesize(top_n=8)
        except Exception as e:
            return html.Pre(f"(hypotheses unavailable: {e})",
                            style={"fontSize": "10px"})
        if not hyps:
            return html.Span("(no hypotheses generated)",
                             style={"color": "#666", "fontSize": "10px"})
        rows = []
        kind_colors = {
            "mutation":      "#0f0",
            "crossbreed":    "#0fc",
            "resurrect":     "#fc0",
            "retire":        "#f55",
            "focus_capital": "#0ff",
        }
        for h in hyps:
            color = kind_colors.get(h.kind, "#aaa")
            rows.append(html.Div([
                html.Span(f"[{h.kind}]", style={"color": color, "fontSize": "10px",
                                                "fontWeight": "bold",
                                                "marginRight": "6px",
                                                "minWidth": "85px",
                                                "display": "inline-block"}),
                html.Span(f"conf={h.confidence:.2f}",
                          style={"color": "#0ff", "fontSize": "10px",
                                 "marginRight": "8px"}),
                html.Span(h.rationale,
                          style={"color": "#aaa", "fontSize": "10px"}),
            ], style={"marginBottom": "3px"}))
        return rows

    # ── Stats strip: memory + reflection + council ──────────────────────────
    @app.callback(
        Output("civ-memory-panel",         "children"),
        Output("civ-reflection-panel",     "children"),
        Output("civ-council-stats-panel",  "children"),
        Input("civ-interval", "n_intervals"),
    )
    def _civ_stats(_n):
        # Memory tier counts
        try:
            from ai_civilization.memory import (
                get_short_term, get_episodic, get_semantic, get_procedural,
                get_psychological, get_strategic,
            )
            mem = [
                ("short_term",   get_short_term().count()),
                ("episodic",     get_episodic().count()),
                ("semantic",     get_semantic().count()),
                ("procedural",   get_procedural().count()),
                ("psychological", get_psychological().count()),
                ("strategic",    get_strategic().count()),
            ]
            mem_div = [_kv_row(name, str(v)) for name, v in mem]
        except Exception as e:
            mem_div = [html.Span(f"(memory unavailable: {e})",
                                 style={"color": "#666", "fontSize": "10px"})]

        # Reflection
        try:
            from ai_civilization.reflection import get_reflector
            s = get_reflector().status()
            ref_div = [
                _kv_row("post_mortems",     str(s.get("post_mortems_run", 0))),
                _kv_row("lessons_added",    str(s.get("lessons_added", 0))),
                _kv_row("episodic_recorded", str(s.get("episodic_recorded", 0))),
                _kv_row("last_drift_agg",   f"{s.get('last_drift_aggregate', 0):.2f}"),
                _kv_row("subscribed",       str(s.get("subscribed", False))),
            ]
        except Exception as e:
            ref_div = [html.Span(f"(reflection unavailable: {e})",
                                 style={"color": "#666", "fontSize": "10px"})]

        # Civ council
        try:
            from ai_civilization.councils import get_civilization_council
            cs = get_civilization_council().get_status()
            cc_div = [
                _kv_row("deliberations",    str(cs.get("civ_total_deliberations", 0))),
                _kv_row("override_rate%",   f"{cs.get('civ_override_rate_pct', 0):.1f}"),
                _kv_row("decision_acc%",    f"{cs.get('civ_decision_accuracy_pct', 0):.1f}"),
                _kv_row("base_approvals",   str(cs.get("base", {}).get("approvals", 0))),
                _kv_row("base_rejections",  str(cs.get("base", {}).get("rejections", 0))),
            ]
        except Exception as e:
            cc_div = [html.Span(f"(council unavailable: {e})",
                                style={"color": "#666", "fontSize": "10px"})]

        return mem_div, ref_div, cc_div

    # ── Action buttons ───────────────────────────────────────────────────────
    @app.callback(
        Output("civ-action-feedback", "children"),
        Input("civ-btn-kill",            "n_clicks"),
        Input("civ-btn-demote",          "n_clicks"),
        Input("civ-btn-promote-stage1",  "n_clicks"),
        Input("civ-btn-promote-stage2",  "n_clicks"),
        Input("civ-btn-promote-stage3",  "n_clicks"),
        Input("civ-btn-promote-sov",     "n_clicks"),
        Input("civ-btn-sandbox-promote", "n_clicks"),
        prevent_initial_call=True,
    )
    def _civ_actions(_kill, _demote, _s1, _s2, _s3, _sov, _sbx):
        ctx = callback_context
        if not ctx.triggered:
            return no_update
        trigger = ctx.triggered[0]["prop_id"].split(".")[0]
        try:
            from ai_civilization.governance import get_trust_gate
            from ai_civilization.control_mode import ControlMode
            gate = get_trust_gate()

            if trigger == "civ-btn-kill":
                r = gate.emergency_kill(user_reason="dashboard_button")
                engaged = r.get("engaged", False) if isinstance(r, dict) else bool(r)
                color = "#f55" if engaged else "#fa0"
                return html.Span(
                    "⛔ Kill switch ENGAGED — all civilization hooks disabled"
                    if engaged else f"Kill switch action: {r}",
                    style={"color": color, "fontWeight": "bold"})

            if trigger == "civ-btn-demote":
                r = gate.demote(user_reason="dashboard_button")
                new_mode = r.get("new_mode", "") if isinstance(r, dict) else ""
                return html.Span(
                    f"⬇ Demoted to {new_mode}" if new_mode else f"Demoted: {r}",
                    style={"color": "#fc0"})

            if trigger == "civ-btn-sandbox-promote":
                from ai_civilization.evolution.genome_trade_bridge import (
                    run_sandbox_promotion)
                result = run_sandbox_promotion(
                    min_win_rate=0.42, min_passed_gates=5,
                    min_sharpe=0.0, top_n=5)
                promoted = result.get("promoted", [])
                n = len(promoted)
                color = "#0f0" if n > 0 else "#fa0"
                lines = [html.Span(
                    f"{'✅' if n > 0 else '⚠'} Sandbox promotion: {n} genome(s) activated",
                    style={"color": color, "fontWeight": "bold"})]
                for p in promoted:
                    lines.append(html.Div(f"  → {p}",
                                          style={"color": "#0f0", "fontSize": "10px",
                                                 "marginLeft": "12px"}))
                if result.get("rejected"):
                    lines.append(html.Div(
                        f"  {len(result['rejected'])} did not qualify",
                        style={"color": "#888", "fontSize": "10px",
                               "marginLeft": "12px"}))
                return html.Div(lines)

            stage_map = {
                "civ-btn-promote-stage1": ControlMode.LIVE_STAGE_1,
                "civ-btn-promote-stage2": ControlMode.LIVE_STAGE_2,
                "civ-btn-promote-stage3": ControlMode.LIVE_STAGE_3,
                "civ-btn-promote-sov":    ControlMode.LIVE_SOVEREIGN,
            }
            target = stage_map.get(trigger)
            if target is not None:
                r = gate.promote_to(target, user_reason="dashboard_button")
                promoted = r.get("promoted", False) if isinstance(r, dict) else False
                reason   = r.get("reason", "") if isinstance(r, dict) else str(r)
                if promoted:
                    return html.Span(
                        f"✅ Promoted to {target.value}",
                        style={"color": "#0f0", "fontWeight": "bold"})
                else:
                    return html.Span(
                        f"✗ Promotion blocked: {reason}",
                        style={"color": "#f55"})
        except Exception as e:
            return html.Span(f"Action error: {e}",
                             style={"color": "#f55", "fontSize": "11px"})
        return no_update

    log.info("Civilization callbacks registered")


# ── Helpers ──────────────────────────────────────────────────────────────────

def _th_style(width_frac: float) -> dict:
    return {
        "display":    "inline-block",
        "width":      f"{width_frac*100:.1f}%",
        "fontSize":   "9px",
    }


def _td_style(width_frac: float) -> dict:
    return {
        "display":    "inline-block",
        "width":      f"{width_frac*100:.1f}%",
        "fontSize":   "10px",
    }


def _kv_row(k: str, v: str):
    return html.Div([
        html.Span(k + ": ", style={"color": "#888", "fontSize": "10px"}),
        html.Span(v,        style={"color": "#0fc", "fontSize": "10px",
                                   "fontWeight": "bold"}),
    ])
