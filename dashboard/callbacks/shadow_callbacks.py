"""
Dashboard callbacks for A/B Shadow Mode panel.
Handles start/stop/apply buttons and live results display.
"""
from dash import Input, Output, State, callback, no_update
from dash.exceptions import PreventUpdate


def register_shadow_callbacks(app):
    """Register all shadow mode callbacks with the Dash app."""

    @app.callback(
        Output("badge-shadow-status",    "children"),
        Output("badge-shadow-status",    "color"),
        Output("shadow-action-toast",    "children"),
        Input("btn-shadow-start",        "n_clicks"),
        Input("btn-shadow-stop",         "n_clicks"),
        Input("btn-shadow-apply",        "n_clicks"),
        State("select-shadow-type",      "value"),
        State("input-shadow-param",      "value"),
        State("switch-shadow-auto",      "value"),
        prevent_initial_call=True,
    )
    def handle_shadow_buttons(start_clicks, stop_clicks, apply_clicks,
                               exp_type, param_value, auto_apply):
        from dash import ctx
        if not ctx.triggered_id:
            raise PreventUpdate

        try:
            from trading.shadow_mode import get_shadow_tracker, ShadowExperiment

            tracker = get_shadow_tracker()
            btn = ctx.triggered_id

            if btn == "btn-shadow-start":
                param = float(param_value or 65.0)
                exp = _build_experiment(exp_type, param)
                tracker.set_experiment(exp)
                _set_auto_apply(auto_apply)
                return "ACTIVE", "success", _toast(
                    f"A/B test started: '{exp.name}' (B threshold={param})", "success")

            if btn == "btn-shadow-stop":
                tracker.disable()
                return "INACTIVE", "secondary", _toast("A/B test stopped", "secondary")

            if btn == "btn-shadow-apply":
                report = tracker.get_report()
                b_stats = report.get("variant_b", {})
                if b_stats.get("n", 0) < 5:
                    return no_update, no_update, _toast(
                        "Not enough B trades yet (need ≥5)", "warning")
                _apply_b_params(tracker)
                tracker.disable()
                return "APPLIED", "warning", _toast(
                    f"B params applied! WR: {b_stats.get('win_rate',0)*100:.1f}%", "success")

        except Exception as e:
            return "ERROR", "danger", _toast(str(e), "danger")

        raise PreventUpdate

    @app.callback(
        Output("shadow-results-display", "children"),
        Input("interval-medium",         "n_intervals"),
        prevent_initial_call=False,
    )
    def update_shadow_results(n):
        try:
            from trading.shadow_mode import get_shadow_tracker
            tracker = get_shadow_tracker()
            if not tracker.is_enabled():
                return "No active A/B experiment. Start one above."
            report = tracker.get_report()
            return _format_report(report)
        except Exception as e:
            return f"Shadow mode error: {e}"

    @app.callback(
        Output("badge-shadow-auto", "children"),
        Output("badge-shadow-auto", "color"),
        Input("switch-shadow-auto", "value"),
    )
    def update_auto_badge(enabled):
        if enabled:
            return "Auto-Apply ON", "success"
        return "Auto-Apply OFF", "secondary"


# ── Helpers ───────────────────────────────────────────────────────────────────

def _build_experiment(exp_type: str, param: float):
    from trading.shadow_mode import ShadowExperiment
    if exp_type == "confidence":
        return ShadowExperiment(
            name="higher_confidence",
            description=f"B requires {param}% confidence (A uses 60%)",
            min_confidence=param,
        )
    if exp_type == "entropy":
        return ShadowExperiment(
            name="entropy_gate",
            description=f"B only trades when PE entropy < {param/100:.2f}",
            min_entropy_gate=param / 100.0,
        )
    if exp_type == "regime":
        return ShadowExperiment(
            name="regime_filter",
            description="B only trades in trending regimes",
            regime_filter=["bull", "bear", "high_volatility"],
        )
    if exp_type == "combined":
        return ShadowExperiment(
            name="confidence_and_entropy",
            description=f"B: conf≥{param}% AND low entropy",
            min_confidence=param,
            min_entropy_gate=0.75,
        )
    return ShadowExperiment(name="custom", min_confidence=param)


def _set_auto_apply(enabled: bool) -> None:
    """Store auto-apply preference for the background auto-applier."""
    try:
        from trading.shadow_auto_applier import get_auto_applier
        get_auto_applier().set_enabled(enabled)
    except Exception:
        pass


def _apply_b_params(tracker) -> None:
    """Apply variant B's parameters to the live config."""
    try:
        from trading.shadow_auto_applier import get_auto_applier
        get_auto_applier().apply_now(tracker)
    except Exception as e:
        pass


def _toast(message: str, color: str):
    import dash_bootstrap_components as dbc
    return dbc.Alert(message, color=color, duration=4000,
                     className="py-1 px-2 mb-0", style={"fontSize": "11px"})


def _format_report(report: dict) -> list:
    """Format the A/B report as a Dash component row."""
    import dash_bootstrap_components as dbc
    from dash import html

    if "message" in report:
        return [html.Span(report["message"], style={"color": "#888"})]

    a = report.get("variant_a", {})
    b = report.get("variant_b", {})
    sig = report.get("significance", {})
    verdict = report.get("verdict", "")
    rec = report.get("recommendation", "")

    verdict_color = {
        "B_significantly_better":    "#00ff88",
        "B_better_not_significant_yet": "#ffdd57",
        "A_better_or_equal":         "#ff6b6b",
        "inconclusive":              "#aaa",
        "insufficient_data":         "#888",
    }.get(verdict, "#aaa")

    def _stat(label, val, color="#fff"):
        return html.Span([
            html.Span(label + ": ", style={"color": "#888"}),
            html.Span(val, style={"color": color, "fontWeight": "bold"}),
            html.Span("  "),
        ])

    return [
        dbc.Row([
            dbc.Col([
                html.Span("Variant A (live)  ", style={"color": "#adf", "fontWeight": "bold"}),
                _stat("WR", f"{a.get('win_rate',0)*100:.1f}%", "#57c8ff"),
                _stat("Avg PnL", f"{a.get('avg_pnl',0):+.2f}%"),
                _stat("Sharpe", f"{a.get('sharpe',0):.2f}"),
                _stat("Trades", str(a.get("n", 0))),
            ], width=4),
            dbc.Col([
                html.Span("Variant B (shadow)  ", style={"color": "#afd", "fontWeight": "bold"}),
                _stat("WR", f"{b.get('win_rate',0)*100:.1f}%", "#57ffb2"),
                _stat("Avg PnL", f"{b.get('avg_pnl',0):+.2f}%"),
                _stat("Sharpe", f"{b.get('sharpe',0):.2f}"),
                _stat("Trades", str(b.get("n", 0))),
            ], width=4),
            dbc.Col([
                html.Span("Verdict: ", style={"color": "#888"}),
                html.Span(verdict, style={"color": verdict_color, "fontWeight": "bold"}),
                html.Br(),
                html.Span(rec, style={"color": "#aaa", "fontSize": "11px"}),
                html.Br(),
                html.Span(
                    f"p={sig.get('p_value','?')} z={sig.get('z_score','?')}" if sig else "",
                    style={"color": "#666", "fontSize": "10px"},
                ),
            ], width=4),
        ]),
    ]
