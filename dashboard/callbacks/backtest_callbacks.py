"""Dashboard callbacks for the Parameter Sweep / Backtesting panel."""
from dash import Input, Output, State, callback, no_update, html
from dash.exceptions import PreventUpdate
import dash_bootstrap_components as dbc
import plotly.graph_objects as go


def register_backtest_callbacks(app):

    @app.callback(
        Output("badge-sweep-status",    "children"),
        Output("badge-sweep-status",    "color"),
        Output("backtest-action-toast", "children"),
        Input("btn-backtest-quick",     "n_clicks"),
        Input("btn-backtest-full",      "n_clicks"),
        prevent_initial_call=True,
    )
    def handle_sweep_buttons(quick_clicks, full_clicks):
        from dash import ctx
        if not ctx.triggered_id:
            raise PreventUpdate
        try:
            from backtesting.parameter_sweep import (
                run_sweep_background, is_sweep_running, DEFAULT_SYMBOLS)
            if is_sweep_running():
                return "RUNNING", "warning", _toast(
                    "Sweep already running — check log for progress", "warning")
            quick    = ctx.triggered_id == "btn-backtest-quick"
            launched = run_sweep_background(
                symbols    = DEFAULT_SYMBOLS,
                quick      = quick,
                auto_apply = True,
            )
            if launched:
                label = ("Quick (5 sym × 24 combos × 15d)"
                         if quick else
                         "Full (5 sym × 140 combos × 60d + walk-forward OOS)")
                return "RUNNING", "warning", _toast(
                    f"Sweep started: {label} — auto-applies best params when done",
                    "info")
            return no_update, no_update, _toast("Already running", "secondary")
        except Exception as e:
            return "ERROR", "danger", _toast(str(e)[:80], "danger")

    @app.callback(
        Output("backtest-results-display", "children"),
        Output("chart-backtest-equity",    "figure"),
        Output("badge-sweep-status",       "children", allow_duplicate=True),
        Output("badge-sweep-status",       "color",    allow_duplicate=True),
        Input("interval-slow",             "n_intervals"),
        prevent_initial_call=True,
    )
    def update_backtest_results(n):
        _empty_fig = _make_empty_figure("Run a sweep to see equity curves")
        try:
            from backtesting.parameter_sweep import get_latest_results, is_sweep_running
            running = is_sweep_running()
            status  = ("RUNNING", "warning") if running else ("IDLE", "secondary")

            results = get_latest_results()
            if not results:
                msg = "Running sweep…" if running else \
                      "No results yet. Click Quick or Full sweep."
                return msg, _empty_fig, *status

            bp  = results.get("best_params", {})
            sym = results.get("best_by_symbol", {})
            wf  = results.get("walk_forward", False)

            # ── Results table ─────────────────────────────────────────────
            thead_cells = [
                html.Th("Symbol"), html.Th("WR (IS)"), html.Th("Return (IS)"),
                html.Th("Sharpe (IS)"), html.Th("Max DD"), html.Th("Trades"),
            ]
            if wf:
                thead_cells += [html.Th("WR (OOS)"), html.Th("Sharpe (OOS)")]

            rows = []
            for symbol, stats in sym.items():
                cells = [
                    html.Td(symbol,
                            style={"color": "#57c8ff", "fontWeight": "bold"}),
                    html.Td(f"{stats['win_rate']:.1f}%",
                            style={"color": "#0f0"}),
                    html.Td(f"{stats['return_pct']:+.1f}%"),
                    html.Td(f"{stats['sharpe']:.2f}"),
                    html.Td(f"{stats['max_dd_pct']:.1f}%",
                            style={"color": "#f88"}),
                    html.Td(str(stats["n_trades"])),
                ]
                if wf:
                    oos_wr = stats.get("oos_win_rate")
                    oos_sh = stats.get("oos_sharpe")
                    oos_wr_col = "#0f0" if (oos_wr or 0) >= 50 else "#f88"
                    oos_sh_col = "#0f0" if (oos_sh or 0) >= 0 else "#f88"
                    cells += [
                        html.Td(f"{oos_wr:.1f}%" if oos_wr is not None else "—",
                                style={"color": oos_wr_col}),
                        html.Td(f"{oos_sh:.2f}" if oos_sh is not None else "—",
                                style={"color": oos_sh_col}),
                    ]
                rows.append(html.Tr(cells))

            table = dbc.Table(
                [html.Thead(html.Tr(thead_cells)), html.Tbody(rows)],
                size="sm", bordered=False, dark=True,
                style={"fontSize": "11px", "marginBottom": "4px"},
            )

            oos_note = " | Walk-forward OOS ✓" if wf else ""
            header = html.Div([
                html.Span("Best params: ", style={"color": "#888"}),
                html.Span(
                    f"conf={bp.get('min_confidence')}%  "
                    f"SL={bp.get('sl_atr_mult')}×ATR  "
                    f"TP={bp.get('tp_atr_mult')}×ATR",
                    style={"color": "#ffd700", "fontWeight": "bold"},
                ),
                html.Span(
                    f"  ({results.get('valid_backtests', 0)} valid / "
                    f"{results.get('total_backtests', 0)} total{oos_note})",
                    style={"color": "#666", "fontSize": "10px"},
                ),
            ], className="mb-1")

            # ── Equity curve chart ────────────────────────────────────────
            equity_curves = results.get("equity_curves", {})
            fig = _make_equity_figure(equity_curves, bp.get("capital", 1000))

            return [header, table], fig, *status

        except Exception as e:
            return (f"Backtest display error: {e}",
                    _empty_fig, "IDLE", "secondary")


def _make_equity_figure(curves: dict, start_capital: float) -> go.Figure:
    """Build Plotly equity curve figure from per-symbol curve arrays."""
    fig = go.Figure()
    colours = ["#57c8ff", "#ffd700", "#6bffb8", "#ff9999", "#cc99ff"]
    for i, (sym, curve) in enumerate(curves.items()):
        if not curve:
            continue
        x    = list(range(len(curve)))
        col  = colours[i % len(colours)]
        # Normalise to % return from start
        base = curve[0] if curve[0] > 0 else start_capital
        y    = [(v - base) / base * 100 for v in curve]
        fig.add_trace(go.Scatter(
            x=x, y=y, name=sym, mode="lines",
            line={"color": col, "width": 1.5},
            hovertemplate=f"{sym}<br>Bar %{{x}}<br>Return %{{y:.1f}}%<extra></extra>",
        ))
    fig.add_hline(y=0, line_dash="dash", line_color="#555", line_width=1)
    fig.update_layout(
        paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
        font={"color": "#aaa", "size": 10},
        margin={"l": 40, "r": 10, "t": 20, "b": 30},
        xaxis={"showgrid": False, "title": "Bar"},
        yaxis={"showgrid": True, "gridcolor": "#1e2a3a",
               "title": "Return %", "zeroline": False},
        legend={"bgcolor": "rgba(0,0,0,0)", "font": {"size": 9}},
        hovermode="x unified",
    )
    if not curves:
        fig.add_annotation(text="No equity data yet — run a sweep",
                           xref="paper", yref="paper", x=0.5, y=0.5,
                           showarrow=False, font={"color": "#444", "size": 12})
    return fig


def _make_empty_figure(msg: str = "") -> go.Figure:
    fig = go.Figure()
    fig.update_layout(
        paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
        font={"color": "#aaa"}, margin={"l": 40, "r": 10, "t": 20, "b": 30},
        xaxis={"showgrid": False}, yaxis={"showgrid": True, "gridcolor": "#1e2a3a"},
        annotations=[{"text": msg, "xref": "paper", "yref": "paper",
                       "x": 0.5, "y": 0.5, "showarrow": False,
                       "font": {"color": "#444", "size": 12}}],
    )
    return fig


def _toast(msg: str, color: str):
    return dbc.Alert(msg, color=color, duration=5000,
                     className="py-1 px-2 mb-0", style={"fontSize": "11px"})
