"""
Dashboard callbacks — open positions table, trade history, equity curve,
P&L distribution, strategy performance chart, scanner table.
"""

from dash import Input, Output, State, callback, html, dash_table, no_update
from dash.exceptions import PreventUpdate
import dash_bootstrap_components as dbc
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
from datetime import datetime, timezone
from typing import List, Dict, Any, Optional

from core.logger import get_logger

log = get_logger("dashboard.trade_callbacks")


def _to_local(ts) -> str:
    """Convert a UTC ISO timestamp string to local machine time (HH:MM format)."""
    if not ts:
        return ""
    try:
        s = str(ts).replace("Z", "+00:00")
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone().strftime("%m-%d %H:%M")
    except Exception:
        return str(ts)[:16]


def _fmt_tailgate(t: dict) -> str:
    """
    AI Profit Tailgating column — shows how much profit is locked in by the
    adaptive trailing stop, and the stage of MFE-based tightening.

    Logic:
    - 'No trail yet': profit hasn't activated trailing stop (< 1.5%)
    - '$X.XX locked': trailing stop has moved up, this much profit is protected
    - '🔒 $X.XX': trailing stop tightened (at 75%+ of expected MFE)
    """
    try:
        entry   = float(t.get("entry_price", t.get("entry", 0)) or 0)
        sl      = float(t.get("stop_loss", 0) or 0)
        capital = float(t.get("capital_used", t.get("capital", 0)) or 0)
        lev     = float(t.get("leverage", 1) or 1)
        direction = 1 if t.get("direction") == "LONG" else -1
        mfe_pct = float(t.get("mfe_pct", 0) or 0)
        current = float(t.get("current_price", t.get("current", entry)) or entry)

        if entry <= 0 or sl <= 0 or capital <= 0:
            return "—"

        # Profit locked = difference between trailing SL and entry price
        sl_to_entry_pct = (sl - entry) / entry * direction * 100
        locked_usdt = capital * (sl_to_entry_pct / 100) * lev

        if sl_to_entry_pct <= 0:
            # SL still below entry — no profit locked yet
            if mfe_pct < 1.5:
                return f"▷ {mfe_pct:.1f}% MFE"
            else:
                return f"↑ trailing..."
        elif mfe_pct > 0:
            # Check tightening stage (75% of MFE profile)
            current_ret = (current - entry) / entry * direction * 100 if entry > 0 else 0
            mfe_progress = mfe_pct / max(current_ret, 0.01) if current_ret > 0 else 0
            if mfe_progress >= 0.75:
                return f"🔒 ${locked_usdt:+.2f}"
            else:
                return f"🛡 ${locked_usdt:+.2f}"
        else:
            return f"${locked_usdt:+.2f}"
    except Exception:
        return "—"


def _tailgate_color(t: dict) -> str:
    """Color coding for tailgate column."""
    try:
        entry = float(t.get("entry_price", t.get("entry", 0)) or 0)
        sl = float(t.get("stop_loss", 0) or 0)
        direction = 1 if t.get("direction") == "LONG" else -1
        if entry <= 0 or sl <= 0:
            return "#555"
        sl_to_entry_pct = (sl - entry) / entry * direction * 100
        if sl_to_entry_pct > 0.5:
            return "#ffd700"   # Gold — profit locked
        elif sl_to_entry_pct > 0:
            return "#88aaff"   # Blue — breakeven+
        else:
            return "#888"      # Grey — no lock yet
    except Exception:
        return "#555"


def _fmt_price(val: float) -> str:
    """Auto-precision: shows enough significant digits for any crypto price."""
    if val == 0:
        return "0.0000"
    if val >= 1000:
        return f"{val:,.2f}"
    if val >= 1:
        return f"{val:.4f}"
    if val >= 0.001:
        return f"{val:.6f}"
    if val >= 0.0001:
        return f"{val:.7f}"
    return f"{val:.8f}"


def _fmt_pnl(val: float) -> str:
    return f"${val:+.2f}"


def _parse_intel_list(t: dict) -> list:
    """Decode the JSON contributing_intel field on a trade dict.
    Falls back to deriving from existing fields when missing (older trades).
    Returns a clean list of intelligence-system labels."""
    import json as _json
    raw = t.get("contributing_intel") or "[]"
    try:
        items = _json.loads(raw) if isinstance(raw, str) else list(raw)
        if not isinstance(items, list):
            items = []
    except Exception:
        items = []
    if items:
        return [str(x) for x in items]
    # Backfill for older trades that pre-date the column
    derived = []
    if t.get("strategy"):
        derived.append(f"strat:{t['strategy']}")
    if t.get("trade_type") == "exploration":
        derived.append("ExplorationTrade")
    elif t.get("trade_type") == "recovery":
        derived.append("BounceBack")
    if t.get("exit_reason"):
        derived.append(f"exit:{t['exit_reason']}")
    return derived


def _intel_col_render(t: dict):
    """Compact display: max 4 chips with the most informative items."""
    items = _parse_intel_list(t)
    if not items:
        return "—"
    # Prioritise: exit reason first, BounceBack/Exploration, ML/RL, strat, then gates
    priority = []
    rest = []
    for it in items:
        if it.startswith("exit:") or it in ("BounceBack","ExplorationTrade",
                                              "ML-Ensemble","RL-Ensemble","civ-veto-pass"):
            priority.append(it)
        else:
            rest.append(it)
    show = (priority + rest)[:4]
    extra = len(items) - len(show)
    txt = " · ".join(_short(x) for x in show)
    if extra > 0:
        txt += f" +{extra}"
    return txt


def _short(s: str) -> str:
    """Compress long tag names for the chip display."""
    if s.startswith("strat:"):
        return s[6:][:8]
    if s.startswith("exit:"):
        return "→" + s[5:][:6]
    aliases = {
        "ML-Ensemble":"ML",
        "RL-Ensemble":"RL",
        "SymbolicReg":"SymR",
        "StrategyCoroner":"Coroner",
        "DebateCouncil":"Debate",
        "TradeDNA":"DNA",
        "LiquidationCascade":"Cascade",
        "CircuitBreaker":"CB",
        "civ-veto-pass":"Civ",
    }
    return aliases.get(s, s[:8])


def _intel_col_tooltip(t: dict) -> str:
    items = _parse_intel_list(t)
    return ", ".join(items) if items else "no contributors recorded"


def _pnl_color(val: float) -> str:
    return "#00ff88" if val >= 0 else "#ff4444"


def register_trade_callbacks(app, state: dict) -> None:
    """
    Register all trade-related Dash callbacks.
    `state` is a shared mutable dict populated by the bot engine with live data.
    """

    # ── Open positions table — TWO-CALLBACK ARCHITECTURE ──────────────────────
    #
    # Callback A (interval-medium, 10s): full HTML structure rebuild.
    #   Fires when trades open/close (structure changes). Adds element IDs
    #   to the live-updating cells (price, PnL, MFE, Peak) so JavaScript
    #   can patch them without a full re-render.
    #
    # Callback B (interval-fast, 1.5s): tiny JSON store update only.
    #   ~5ms Python (dict serialization), no HTML generation.
    #
    # Clientside callback: reads the JSON store and patches DOM cells.
    #   Runs entirely in the browser — zero server round-trip for price updates.

    import json as _json

    @app.callback(
        Output("table-open-trades", "children"),
        Output("badge-pos-count",   "children"),
        Output("kpi-open",          "children"),
        Input("interval-medium",    "n_intervals"),   # 10s structure rebuild
    )
    def update_open_trades_structure(_):
        trader = state.get("trader")
        if trader is None:
            return _empty_table("No active trader"), "0", "0"
        try:
            trades = trader.get_open_trades_display()
        except Exception:
            trades = []
        if not trades:
            return _empty_table("No open positions"), "0", "0"

        rows = []
        for t in trades:
            pnl     = float(t.get("unrealized_pnl", t.get("pnl_usdt", 0)) or 0)
            pnl_color = _pnl_color(pnl)
            entry   = float(t.get("entry_price", t.get("entry", 0)) or 0)
            current = float(t.get("current_price", t.get("current", entry)) or entry)
            capital = float(t.get("capital_used", t.get("capital", 0)) or 0)
            sl      = float(t.get("stop_loss", 0) or 0)
            tp      = float(t.get("take_profit", 0) or 0)
            strategy = str(t.get("strategies", t.get("strategy", "")) or "")
            opened  = _to_local(t.get("opened_at", ""))
            conf    = float(t.get("confidence", 0) or 0)
            mfe_pct = float(t.get("mfe_pct", 0) or 0)
            mae_pct = float(t.get("mae_pct", 0) or 0)
            peak_profit = float(t.get("peak_profit_usdt", 0) or 0)
            peak_loss   = float(t.get("peak_loss_usdt",   0) or 0)
            sl_dist = abs((sl - current) / current * 100) if current > 0 and sl > 0 else 0
            tp_dist = abs((tp - current) / current * 100) if current > 0 and tp > 0 else 0

            # Unique safe ID for DOM patching (UUIDs contain hyphens)
            tid = str(t.get("trade_id", t.get("symbol", ""))).replace("-", "")

            if mfe_pct > 0 or mae_pct > 0:
                mfe_str = f"↑{mfe_pct:.1f}% / ↓{mae_pct:.1f}%"
                mfe_col = "#00ff88" if mfe_pct > mae_pct else "#ffd700"
            else:
                d = 1 if t.get("direction") == "LONG" else -1
                lr = (current - entry) / entry * d * 100 if entry > 0 else 0
                mfe_str = (f"↑{lr:.1f}% live" if lr >= 0 else f"↓{abs(lr):.1f}% live")
                mfe_col = "#00ff88" if lr >= 0 else "#ff8888"

            peak_str = (f"↑${peak_profit:.2f} / ↓${peak_loss:.2f}"
                        if peak_profit > 0 or peak_loss < 0 else "—")
            peak_col = ("#00ff88" if peak_profit >= abs(peak_loss) else "#ff8888"
                        if peak_profit > 0 or peak_loss < 0 else "#555")

            rows.append(html.Tr([
                html.Td(t.get("symbol", ""),
                        style={"color": "#fff", "fontWeight": "bold"}),
                html.Td(html.Span(
                    "▲ LONG" if t.get("direction") == "LONG" else "▼ SHORT",
                    style={"color": "#00ff88" if t.get("direction") == "LONG"
                                   else "#ff4444"})),
                html.Td(_fmt_price(entry), style={"color": "#aaa"}),
                # ↓ Live-patched by clientside callback every 1.5s
                html.Td(_fmt_price(current),
                        id=f"lc-cur-{tid}", style={"color": "#fff"}),
                html.Td(mfe_str,
                        id=f"lc-mfe-{tid}",
                        style={"color": mfe_col, "fontSize": "10px",
                               "fontWeight": "bold"},
                        title="Peak profit % / Max loss % seen (AI training signal)"),
                html.Td(peak_str,
                        id=f"lc-pk-{tid}",
                        style={"color": peak_col, "fontSize": "10px",
                               "fontWeight": "bold"},
                        title="Max profit reached / Worst loss touched this trade"),
                html.Td(f"{t.get('leverage', 1)}x", style={"color": "#ffd700"}),
                html.Td(f"${capital:.0f}"),
                html.Td(_fmt_pnl(pnl),
                        id=f"lc-pnl-{tid}",
                        style={"color": pnl_color, "fontWeight": "bold"}),
                html.Td(_fmt_tailgate(t),
                        id=f"lc-tg-{tid}",
                        style={"color": _tailgate_color(t), "fontWeight": "bold",
                               "fontSize": "11px"}),
                html.Td(f"{sl:.4f}" if sl > 0 else "—",
                        style={"color": "#ff6666", "fontSize": "11px"},
                        title=f"{sl_dist:.1f}% away"),
                html.Td(f"{tp:.4f}" if tp > 0 else "—",
                        style={"color": "#66ff99", "fontSize": "11px"},
                        title=f"{tp_dist:.1f}% away"),
                html.Td(strategy[:18], style={"color": "#aaa", "fontSize": "10px"}),
                html.Td(f"{conf:.0f}%",
                        style={"color": ("#00ff88" if conf >= 70
                                         else "#ffd700" if conf >= 60
                                         else "#ff8c00")}),
                html.Td(opened, style={"color": "#555", "fontSize": "10px"}),
            ]))

        header = html.Tr([
            html.Th(h, style={"fontSize": "11px"}) for h in [
                "Symbol", "Dir", "Entry", "Current", "MFE/MAE ↑↓", "Peak P&L $",
                "Lev", "Capital", "P&L $", "🛡 AI Tailgate",
                "SL", "TP", "Strategy", "Conf", "Time",
            ]
        ], style={"backgroundColor": "#0d1117", "color": "#8888aa"})
        table = html.Table(
            [html.Thead(header), html.Tbody(rows)],
            style={"width": "100%", "fontSize": "12px", "borderCollapse": "collapse"},
            className="table-dark table-hover",
        )
        return table, str(len(trades)), str(len(trades))

    # ── Callback B: tiny price-store update (1.5s, ~5ms Python) ───────────────
    @app.callback(
        Output("live-price-store", "data"),
        Input("interval-fast", "n_intervals"),
    )
    def update_live_price_store(_):
        """
        Runs every 3s (interval-fast was 1.5s — halved to reduce CPU contention).
        Uses trader.get_pnl_snapshot() — bypasses the slow get_trade_stats()
        ExitEngine call that caused the "frozen dashboard" symptom.
        Execution time: ~0.5ms regardless of CPU load (no DB, no lock contention).
        """
        trader = state.get("trader")
        if not trader:
            return {}
        try:
            snap   = trader.get_pnl_snapshot()
            rows   = snap.get("rows", {})
        except Exception:
            return {}

        out = {}
        for tid, r in rows.items():
            entry = float(r.get("entry", 0) or 0)
            cur   = float(r.get("cur",   0) or 0)
            pnl   = float(r.get("pnl",   0) or 0)
            pk_p  = float(r.get("peak_profit_usdt", 0) or 0)
            pk_l  = float(r.get("peak_loss_usdt",   0) or 0)
            lr    = float(r.get("pnl_pct", 0) or 0)   # already leveraged %

            mfe_str = f"↑{lr:.1f}% live" if lr >= 0 else f"↓{abs(lr):.1f}% live"
            mfe_col = "#00ff88" if lr >= 0 else "#ff8888"

            pk_str = (f"↑${pk_p:.2f} / ↓${pk_l:.2f}"
                      if pk_p > 0 or pk_l < 0 else "—")
            pk_col = ("#00ff88" if pk_p >= abs(pk_l) else "#ff8888"
                      if pk_p > 0 or pk_l < 0 else "#555")

            out[tid] = {
                "cur":     _fmt_price(cur),
                "pnl":     _fmt_pnl(pnl),
                "pnl_col": r.get("pnl_col", "#aaa"),
                "mfe":     mfe_str,
                "mfe_col": mfe_col,
                "pk":      pk_str,
                "pk_col":  pk_col,
                "tg":      "—",   # tailgate needs full stats, shown in 10s rebuild
                "tg_col":  "#555",
            }
        return out

    # ── Clientside callback: DOM patch (runs in browser, zero server cost) ─────
    app.clientside_callback(
        """
        function(store) {
            if (!store || Object.keys(store).length === 0) return window.dash_clientside.no_update;
            for (var tid in store) {
                var d = store[tid];
                var patch = function(id, text, color) {
                    var el = document.getElementById(id);
                    if (el) { el.textContent = text; if (color) el.style.color = color; }
                };
                patch('lc-cur-' + tid, d.cur,  null);
                patch('lc-pnl-' + tid, d.pnl,  d.pnl_col);
                patch('lc-mfe-' + tid, d.mfe,  d.mfe_col);
                patch('lc-pk-'  + tid, d.pk,   d.pk_col);
                patch('lc-tg-'  + tid, d.tg,   d.tg_col);
            }
            return window.dash_clientside.no_update;
        }
        """,
        Output("live-price-store", "data", allow_duplicate=True),
        Input("live-price-store",  "data"),
        prevent_initial_call=True,
    )

    # ── Equity curve ───────────────────────────────────────────────────────────

    @app.callback(
        Output("chart-equity", "figure"),
        Input("interval-slow",  "n_intervals"),
        State("select-history-mode", "value"),
        Input("main-tabs",           "active_tab"),
        prevent_initial_call=True,
    )
    def update_equity_chart(_, mode, active_tab):
        if active_tab != "tab-perf":
            raise PreventUpdate
        try:
            from database.db_manager import get_closed_trades_cached
            trades = get_closed_trades_cached(mode=mode or "paper", limit=200)
        except Exception:
            trades = []

        fig = go.Figure()
        fig.update_layout(**_dark_layout("Equity Curve"))

        if not trades:
            fig.add_annotation(text="No trade history yet",
                               xref="paper", yref="paper", x=0.5, y=0.5,
                               showarrow=False, font={"color": "#666"})
            return fig

        df = pd.DataFrame(trades)
        if "closed_at" not in df.columns or "pnl_usdt" not in df.columns:
            return fig

        df["closed_at"] = pd.to_datetime(df["closed_at"], utc=True).dt.tz_convert(None).apply(
            lambda x: x + pd.Timedelta(seconds=datetime.now().astimezone().utcoffset().total_seconds())
        )
        df = df.sort_values("closed_at")

        # Get starting capital from state
        start_cap = state.get("start_capital", 1000.0)
        df["cumulative_pnl"] = df["pnl_usdt"].cumsum()
        df["equity"] = start_cap + df["cumulative_pnl"]

        fig.add_trace(go.Scatter(
            x=df["closed_at"],
            y=df["equity"],
            mode="lines",
            name="Equity",
            line={"color": "#00ff88", "width": 2},
            fill="tozeroy",
            fillcolor="rgba(0,255,136,0.05)",
        ))

        # Drawdown shading
        rolling_max = df["equity"].cummax()
        drawdown    = df["equity"] - rolling_max
        dd_mask     = drawdown < -1

        fig.add_trace(go.Scatter(
            x=df.loc[dd_mask, "closed_at"],
            y=df.loc[dd_mask, "equity"],
            mode="markers",
            marker={"color": "rgba(255,68,68,0.3)", "size": 4},
            name="Drawdown",
            showlegend=False,
        ))

        # Starting capital line
        fig.add_hline(y=start_cap, line_dash="dash",
                      line_color="rgba(255,255,255,0.2)",
                      annotation_text=f"Start ${start_cap:.0f}")
        return fig

    # ── P&L distribution ───────────────────────────────────────────────────────

    @app.callback(
        Output("chart-pnl-dist", "figure"),
        Input("interval-slow",   "n_intervals"),
        State("select-history-mode", "value"),
        Input("main-tabs",           "active_tab"),
        prevent_initial_call=True,
    )
    def update_pnl_distribution(_, mode, active_tab):
        if active_tab != "tab-perf":
            raise PreventUpdate
        fig = go.Figure()
        fig.update_layout(**_dark_layout("P&L % Distribution"))

        try:
            from database.db_manager import get_closed_trades_cached
            trades = get_closed_trades_cached(mode=mode or "paper", limit=100)
        except Exception:
            return fig

        if not trades:
            return fig

        pnl_pcts = [float(t.get("pnl_pct", 0)) for t in trades]
        wins  = [p for p in pnl_pcts if p > 0]
        losses = [p for p in pnl_pcts if p <= 0]

        fig.add_trace(go.Histogram(
            x=wins, name="Wins",
            marker_color="#00ff88",
            opacity=0.75,
            nbinsx=20,
        ))
        fig.add_trace(go.Histogram(
            x=losses, name="Losses",
            marker_color="#ff4444",
            opacity=0.75,
            nbinsx=20,
        ))
        fig.add_vline(x=0, line_dash="dash", line_color="white", opacity=0.4)
        fig.update_layout(barmode="overlay")
        return fig

    # ── Strategy performance bar chart ────────────────────────────────────────

    @app.callback(
        Output("chart-strategy-perf", "figure"),
        Input("interval-slow",         "n_intervals"),
        Input("main-tabs",             "active_tab"),
        prevent_initial_call=True,
    )
    def update_strategy_performance(_, active_tab):
        if active_tab != "tab-perf":
            raise PreventUpdate
        fig = go.Figure()
        fig.update_layout(**_dark_layout("Strategy Win Rate"))

        try:
            from database.db_manager import get_strategy_performance
            rows = get_strategy_performance(limit=15)
        except Exception:
            return fig

        if not rows:
            return fig

        df = pd.DataFrame(rows)
        if "strategy_name" not in df.columns:
            return fig

        df = df.sort_values("win_rate", ascending=True).tail(15)
        colors = ["#00ff88" if r >= 0.5 else "#ff4444" for r in df["win_rate"]]

        fig.add_trace(go.Bar(
            y=df["strategy_name"],
            x=df["win_rate"] * 100,
            orientation="h",
            marker_color=colors,
            text=[f"{r*100:.1f}%" for r in df["win_rate"]],
            textposition="outside",
            textfont={"color": "#fff", "size": 10},
        ))
        fig.add_vline(x=50, line_dash="dash", line_color="rgba(255,255,255,0.3)")
        return fig

    # ── Scanner table ──────────────────────────────────────────────────────────

    @app.callback(
        Output("table-scanner", "children"),
        Input("interval-medium", "n_intervals"),
        Input("main-tabs",       "active_tab"),
        prevent_initial_call=True,
    )
    def update_scanner_table(_, active_tab):
        if active_tab != "tab-cockpit":
            raise PreventUpdate
        scanner = state.get("scanner")
        if scanner is None:
            return html.P("Scanner not running", style={"color": "#666", "fontSize": "12px"})

        try:
            top = scanner.get_top_symbols(15)
        except Exception:
            return html.P("Scanner error", style={"color": "#f00"})

        if not top:
            return html.P("Scanning...", style={"color": "#666"})

        rows = []
        for s in top:
            regime_color = {
                "bull":            "#00ff88",
                "bear":            "#ff4444",
                "ranging":         "#ffd700",
                "high_volatility": "#ff8800",
            }.get(s.regime, "#aaa")

            rows.append(html.Tr([
                html.Td(s.symbol[:10],  style={"color": "#fff", "fontWeight": "bold", "fontSize": "11px"}),
                html.Td(f"{s.total_score:.1f}",  style={"color": "#88aaff", "fontSize": "11px"}),
                html.Td(
                    html.Span("▲" if s.trend_dir == 1 else ("▼" if s.trend_dir == -1 else "—"),
                              style={"color": "#00ff88" if s.trend_dir == 1 else
                                     ("#ff4444" if s.trend_dir == -1 else "#aaa")}),
                ),
                html.Td(s.regime[:8],   style={"color": regime_color, "fontSize": "10px"}),
                html.Td(f"{s.adx:.0f}", style={"color": "#aaa",      "fontSize": "11px"}),
            ]))

        header = html.Tr([
            html.Th(h, style={"fontSize": "10px", "color": "#666"})
            for h in ["Symbol", "Score", "Dir", "Regime", "ADX"]
        ])

        return html.Table(
            [html.Thead(header), html.Tbody(rows)],
            style={"width": "100%", "borderCollapse": "collapse"},
        )

    # ── Trade history table ────────────────────────────────────────────────────

    @app.callback(
        Output("table-trade-history",  "children"),
        Input("interval-slow",         "n_intervals"),
        Input("select-history-mode",   "value"),
        Input("main-tabs",             "active_tab"),
        prevent_initial_call=True,
    )
    def update_trade_history(_, mode, active_tab):
        if active_tab != "tab-perf":
            raise PreventUpdate
        try:
            from database.db_manager import get_closed_trades_cached
            trades = get_closed_trades_cached(mode=mode or "paper", limit=50)
        except Exception:
            trades = []

        if not trades:
            return _empty_table("No closed trades yet")

        rows = []
        for t in trades:
            net_pnl   = float(t.get("pnl_usdt", 0))
            gross_pnl = float(t.get("gross_pnl_usdt", net_pnl))
            total_fees= float(t.get("total_fees_usdt", 0))
            color     = _pnl_color(net_pnl)
            conf      = float(t.get("confidence_score", 0) or 0)
            dur       = t.get("duration_minutes")
            hold      = "—"
            if dur is not None:
                mins = int(dur)
                hold = f"{mins//60}h{mins%60:02d}m" if mins >= 60 else f"{mins}m"
            conf_color = "#00ff88" if conf >= 70 else ("#ffd700" if conf >= 60 else "#ff8c00")

            # Fee tooltip: entry+exit+funding breakdown
            ef  = float(t.get("entry_fee_usdt",   0))
            xf  = float(t.get("exit_fee_usdt",    0))
            ff  = float(t.get("funding_fee_usdt", 0))
            fee_tip = (f"Entry: ${ef:.3f} | Exit: ${xf:.3f}"
                       + (f" | Funding: ${ff:.3f}" if ff > 0 else ""))

            cap  = float(t.get("capital_usdt", 0) or 0)
            lev  = int(t.get("leverage", 1) or 1)
            ttype = str(t.get("trade_type", "std") or "std")
            cap_color = "#ffd700" if cap >= 100 else "#ff8888"  # gold ≥$100, red below
            type_color = "#88aaff" if ttype == "exploration" else "#aaa"

            # Peak P&L columns for closed trades
            pk_profit = float(t.get("peak_profit_usdt", 0) or 0)
            pk_loss   = float(t.get("peak_loss_usdt",   0) or 0)
            if pk_profit > 0 or pk_loss < 0:
                pk_str   = f"↑${pk_profit:.2f} / ↓${pk_loss:.2f}"
                pk_color = "#00ff88" if pk_profit >= abs(pk_loss) else "#ff8888"
            else:
                pk_str   = "—"
                pk_color = "#555"

            rows.append(html.Tr([
                html.Td(_to_local(t.get("closed_at", "")),
                        style={"color": "#666", "fontSize": "10px"}),
                html.Td(t.get("symbol", ""),
                        style={"color": "#fff", "fontWeight": "bold"}),
                html.Td("L" if t.get("direction") == 1 else "S",
                        style={"color": "#00ff88" if t.get("direction") == 1 else "#ff4444"}),
                html.Td(f"{float(t.get('entry_price', 0)):.4f}",
                        style={"color": "#aaa"}),
                html.Td(f"{float(t.get('exit_price', 0)):.4f}",
                        style={"color": "#fff"}),
                # Capital Used — the column that was missing
                html.Td(f"${cap:.0f} / {lev}x",
                        style={"color": cap_color, "fontWeight": "bold",
                               "fontSize": "10px"},
                        title=f"${cap:.2f} margin at {lev}x leverage = "
                              f"${cap*lev:.0f} notional"),
                # Gross P&L (before fees)
                html.Td(_fmt_pnl(gross_pnl),
                        style={"color": _pnl_color(gross_pnl), "fontSize": "10px"},
                        title="Gross P&L before fees"),
                # Fees paid
                html.Td(f"-${total_fees:.3f}" if total_fees > 0 else "—",
                        style={"color": "#ff8888", "fontSize": "10px"},
                        title=fee_tip),
                # Net P&L (after all fees)
                html.Td(_fmt_pnl(net_pnl),
                        style={"color": color, "fontWeight": "bold"}),
                # Peak P&L — max profit reached / worst loss touched during this trade
                html.Td(pk_str,
                        style={"color": pk_color, "fontSize": "10px", "fontWeight": "bold"},
                        title="Max profit reached ($) / Worst loss touched ($) during this trade"),
                html.Td(f"{conf:.0f}% / {hold}",
                        style={"color": conf_color, "fontSize": "10px"}),
                html.Td(str(t.get("exit_reason", ""))[:12],
                        style={"color": "#888", "fontSize": "10px"}),
                html.Td(str(t.get("strategy", ""))[:14],
                        style={"color": "#aaa", "fontSize": "10px"}),
                html.Td(ttype[:5],
                        style={"color": type_color, "fontSize": "10px"},
                        title="std = standard | expl = exploration"),
                # Intelligence contribution column — every system that gated /
                # boosted / sized / exited this trade. Pulled from the
                # `contributing_intel` JSON field on each trade row.
                html.Td(_intel_col_render(t),
                        style={"color": "#9fd9ff", "fontSize": "9px",
                               "lineHeight": "1.1"},
                        title=_intel_col_tooltip(t)),
            ]))

        header = html.Tr([
            html.Th(h, style={"color": "#666", "fontSize": "10px"})
            for h in ["Closed", "Symbol", "D", "Entry", "Exit",
                      "Capital/Lev", "Gross", "Fees", "Net P&L",
                      "Peak P&L $", "Conf/Hold", "Reason", "Strategy", "Type",
                      "🧠 Intelligence"]
        ], style={"backgroundColor": "#0d1117"})

        return html.Table(
            [html.Thead(header), html.Tbody(rows)],
            style={"width": "100%", "fontSize": "11px", "borderCollapse": "collapse"},
            className="table-dark table-hover table-striped",
        )

    # ── Session history + fee summary ─────────────────────────────────────────

    @app.callback(
        Output("table-session-history", "children"),
        Output("badge-session-count",   "children"),
        Output("kpi-session-pnl",       "children"),
        Output("kpi-session-pnl",       "style"),
        Output("kpi-session-fees",      "children"),
        Output("kpi-alltime-pnl",       "children"),
        Output("kpi-alltime-pnl",       "style"),
        Output("kpi-alltime-fees",      "children"),
        Input("interval-slow",          "n_intervals"),
        State("select-history-mode",    "value"),
        Input("main-tabs",              "active_tab"),
        prevent_initial_call=True,
    )
    def update_session_panel(_, mode, active_tab):
        if active_tab != "tab-perf":
            raise PreventUpdate
        empty = (_empty_table("No sessions yet"), "0",
                 "$0.00", {"color": "#aaa"},
                 "$0.00", "$0.00", {"color": "#aaa"}, "$0.00")
        try:
            from database.db_manager import get_session_stats, get_closed_trades
            sessions = get_session_stats(mode=mode or "paper")
        except Exception:
            return empty

        if not sessions:
            return empty

        # All-time totals
        all_net   = sum(s.get("pnl_usdt", 0) for s in sessions)
        all_fees  = 0.0
        try:
            all_trades = get_closed_trades_cached(mode=mode or "paper", limit=5000)
            all_fees = sum(float(t.get("total_fees_usdt", 0)) for t in all_trades)
        except Exception:
            pass

        # Current session (last session in list)
        cur = sessions[-1] if sessions else {}
        cur_pnl   = float(cur.get("pnl_usdt", 0))
        cur_fees  = 0.0
        try:
            cur_sid    = cur.get("session_id", "")
            cur_trades = [t for t in (all_trades if 'all_trades' in dir() else [])
                          if t.get("session_id") == cur_sid]
            cur_fees   = sum(float(t.get("total_fees_usdt", 0)) for t in cur_trades)
        except Exception:
            pass

        # Session history table
        rows = []
        for i, s in enumerate(reversed(sessions)):
            n      = s.get("trades", 0)
            wr     = s.get("win_rate", 0)
            pnl    = float(s.get("pnl_usdt", 0))
            label  = s.get("label", f"Session {len(sessions)-i}")
            is_cur = (i == 0)
            row_style = {"backgroundColor": "#1a2a3a"} if is_cur else {}
            rows.append(html.Tr([
                html.Td(
                    html.Span(f"{'▶ ' if is_cur else ''}Session {len(sessions)-i}",
                              style={"color": "#ffd700" if is_cur else "#aaa",
                                     "fontWeight": "bold" if is_cur else "normal"}),
                ),
                html.Td(label[:16],           style={"color": "#666"}),
                html.Td(str(n),               style={"color": "#fff"}),
                html.Td(f"{wr*100:.1f}%",     style={"color": "#00ff88" if wr >= 0.5 else "#ff4444"}),
                html.Td(_fmt_pnl(pnl),        style={"color": _pnl_color(pnl), "fontWeight": "bold"}),
                html.Td(f"{s.get('mode','').upper()}", style={"color": "#88aaff", "fontSize": "10px"}),
            ], style=row_style))

        header = html.Tr([
            html.Th(h, style={"color": "#555", "fontSize": "10px"})
            for h in ["Session", "Started", "Trades", "Win Rate", "Net P&L", "Mode"]
        ], style={"backgroundColor": "#0d1117"})

        table = html.Table(
            [html.Thead(header), html.Tbody(rows)],
            style={"width": "100%", "fontSize": "12px", "borderCollapse": "collapse"},
            className="table-dark table-hover",
        )

        sess_pnl_style = {"color": "#00ff88" if cur_pnl >= 0 else "#ff4444",
                          "fontSize": "18px", "fontWeight": "bold"}
        alltime_style  = {"color": "#00ff88" if all_net >= 0 else "#ff4444",
                          "fontSize": "18px", "fontWeight": "bold"}

        return (
            table,
            f"{len(sessions)} session{'s' if len(sessions)!=1 else ''}",
            f"${cur_pnl:+.2f}",  sess_pnl_style,
            f"-${cur_fees:.2f}",
            f"${all_net:+.2f}",  alltime_style,
            f"-${all_fees:.2f}",
        )

    # ── Exploration Trades Tracker ─────────────────────────────────────────────

    @app.callback(
        Output("badge-expl-count",       "children"),
        Output("expl-wins",              "children"),
        Output("expl-winrate",           "children"),
        Output("expl-avg-pnl",           "children"),
        Output("expl-avg-pnl",           "style"),
        Output("expl-total-pnl",         "children"),
        Output("expl-total-pnl",         "style"),
        Output("expl-avg-dur",           "children"),
        Output("expl-vs-standard",       "children"),
        Output("expl-vs-standard",       "style"),
        Output("table-exploration-trades","children"),
        Input("interval-slow",           "n_intervals"),
        Input("main-tabs",               "active_tab"),
        prevent_initial_call=True,
    )
    def update_exploration_panel(_, active_tab):
        if active_tab != "tab-intel":
            raise PreventUpdate
        try:
            from database.db_manager import (
                get_exploration_stats, get_closed_trades, get_closed_trades_cached,
            )

            stats = get_exploration_stats(mode="paper")
            total = stats["total"]
            wins  = stats["wins"]
            wr    = stats["win_rate"]
            avg_p = stats["avg_pnl"]
            tot_p = stats["total_pnl"]
            avg_d = stats["avg_duration_min"]
            recent = stats["recent"]

            # Compare exploration vs standard win rate
            std_trades = [t for t in get_closed_trades_cached(mode="paper", limit=500)
                          if t.get("trade_type", "standard") == "standard"]
            std_wr = (sum(1 for t in std_trades if t["pnl_usdt"] > 0) /
                      len(std_trades)) if std_trades else None

            if std_wr is not None:
                diff = wr - std_wr
                vs_txt = f"{'▲' if diff >= 0 else '▼'} {abs(diff)*100:.1f}pp vs std ({std_wr*100:.1f}%)"
                vs_clr = {"color": "#00ff88" if diff >= 0 else "#ff4444", "fontWeight": "bold", "fontSize": "12px"}
            else:
                vs_txt = "Standard: no data"
                vs_clr = {"color": "#888", "fontSize": "12px"}

            dur_txt = f"{avg_d/60:.1f}h" if avg_d >= 60 else f"{avg_d:.0f}m"

            # ── Per-idea scorecard (shows which named idea is performing best) ──
            by_idea = stats.get("by_idea", {})

            # All 20 named ideas + gate challengers + general
            _idea_short = {
                # Batch 1 — original 12
                "CVD_DIVERGENCE_REVERSAL":     "CVD_DIV",
                "VOLATILITY_SQUEEZE_IGNITION": "SQUEEZE",
                "WYCKOFF_SPRING":              "WYCKOFF",
                "LIQUIDATION_CASCADE_RIDE":    "CASCADE",
                "SESSION_OPEN_BREAKOUT":       "SESSION",
                "OI_PRICE_DIVERGENCE":         "OI_DIV",
                "FUNDING_EXTREME_REVERSAL":    "FUNDING",
                "PANIC_BOTTOM_BOUNCE":         "PANIC",
                "CROSS_SECTIONAL_MOMENTUM":    "XS_MOM",
                "SMART_MONEY_ORDER_BLOCK":     "OB_ICT",
                "BTC_ETH_STAT_ARB":            "STATARB",
                "ALTCOIN_SEASON_ROTATION":     "ALTROT",
                # Batch 2 — typed-exploration ideas
                "CASCADE_AFTERMATH":           "AFTERMTH",
                "ANTI_SIGNAL":                 "ANTI",
                "UNCERTAINTY_EXPLORER":        "UNCERT",
                "REGIME_GAP_EXPLORER":         "REG_GAP",
                "CARRY_EXPERIMENT":            "CARRY",
                "RECOVERY_ARC":                "RECOV",
                "DREAMER_GUIDED":              "DREAMER",
                # Gate challengers
                "GATE_CHALLENGER_REGIME":      "GT_REGIME",
                "GATE_CHALLENGER_HAWKES":      "GT_HAWKES",
                "GATE_CHALLENGER_DNA":         "GT_DNA",
                # Batch 3 — micro scalping
                "MICRO_SPIKE_SCALP":           "SCALP",
                # Cascade ride (market event — generated by CascadeGate)
                "CASCADE_RIDE_SHORT":          "CAS_SH",
                # Original user exploration concept + fallback
                "USER_IDEA_ORIGINAL":          "USER_OG",
                "general":                     "general",
            }
            _idea_colour = {
                "CVD_DIV":  "#55eedd",   # teal
                "SQUEEZE":  "#ffcc66",   # amber
                "WYCKOFF":  "#ff88cc",   # pink
                "CASCADE":  "#66ff99",   # green
                "SESSION":  "#ffaa44",   # orange
                "OI_DIV":   "#cc88ff",   # purple
                "FUNDING":  "#88ccff",   # blue
                "PANIC":    "#ff6666",   # red
                "XS_MOM":   "#44ddff",   # cyan
                "OB_ICT":   "#ffee88",   # gold
                "STATARB":  "#aaffbb",   # mint
                "ALTROT":   "#ffaaff",   # lavender
                "AFTERMTH": "#77ff77",   # bright green
                "ANTI":     "#ff5555",   # bright red
                "UNCERT":   "#aaaaff",   # soft blue
                "REG_GAP":  "#ffdd88",   # light orange
                "CARRY":    "#88ff88",   # soft green
                "RECOV":    "#ff9966",   # salmon
                "DREAMER":  "#66aaff",   # sky blue
                "GT_REGIME":"#ffaa00",   # dark orange (gate)
                "GT_HAWKES":"#ff8800",   # burnt orange (gate)
                "GT_DNA":   "#ff6600",   # deep orange (gate)
                "SCALP":    "#ff44ff",   # magenta (micro scalp)
                "CAS_SH":   "#ff3300",   # bright red (cascade short — danger/opportunity)
                "USER_OG":  "#88ddaa",   # soft green (original user idea)
                "general":  "#666666",   # grey
            }

            idea_badges = []
            _ordered_ideas = [
                # Original user exploration idea (shows first as it has most data)
                "USER_IDEA_ORIGINAL",
                # Batch 1 high-priority
                "CASCADE_AFTERMATH", "CVD_DIVERGENCE_REVERSAL",
                "LIQUIDATION_CASCADE_RIDE", "WYCKOFF_SPRING",
                "RECOVERY_ARC", "ANTI_SIGNAL",
                "SESSION_OPEN_BREAKOUT", "VOLATILITY_SQUEEZE_IGNITION",
                "UNCERTAINTY_EXPLORER", "REGIME_GAP_EXPLORER",
                "OI_PRICE_DIVERGENCE", "SMART_MONEY_ORDER_BLOCK",
                # Batch 1 macro
                "CARRY_EXPERIMENT", "BTC_ETH_STAT_ARB",
                "ALTCOIN_SEASON_ROTATION", "FUNDING_EXTREME_REVERSAL",
                "PANIC_BOTTOM_BOUNCE", "DREAMER_GUIDED",
                "CROSS_SECTIONAL_MOMENTUM",
                # Batch 3 — micro scalping
                "MICRO_SPIKE_SCALP",
                # Cascade ride (market event)
                "CASCADE_RIDE_SHORT",
                # Gate challengers
                "GATE_CHALLENGER_REGIME", "GATE_CHALLENGER_HAWKES",
                "GATE_CHALLENGER_DNA",
                # Legacy fallback
                "general",
            ]
            for idea_name in _ordered_ideas:
                d = by_idea.get(idea_name)
                if not d or d["total"] == 0:
                    continue
                wr_idea   = d["win_rate"]
                pnl_idea  = d["total_pnl"]
                n_idea    = d["total"]
                short_lbl = _idea_short.get(idea_name, idea_name[:8])
                lbl_clr   = _idea_colour.get(short_lbl, "#aaa")
                wr_clr_i  = "#00ff88" if wr_idea >= 0.5 else "#ff6666"
                pnl_clr_i = "#00ff88" if pnl_idea >= 0 else "#ff4444"
                idea_badges.append(
                    html.Div([
                        html.Span(short_lbl,
                                  style={"color": lbl_clr, "fontWeight": "bold",
                                         "fontSize": "11px"}),
                        html.Span(f"  {n_idea}T  ",
                                  style={"color": "#888", "fontSize": "10px"}),
                        html.Span(f"WR {wr_idea*100:.0f}%",
                                  style={"color": wr_clr_i, "fontSize": "10px",
                                         "marginRight": "6px"}),
                        html.Span(_fmt_pnl(pnl_idea),
                                  style={"color": pnl_clr_i, "fontSize": "10px"}),
                    ], style={"display": "inline-block", "marginRight": "14px",
                              "padding": "2px 6px", "borderRadius": "4px",
                              "backgroundColor": "#1a2340", "marginBottom": "4px"})
                )
            idea_scorecard = html.Div(
                idea_badges,
                style={"marginBottom": "8px", "lineHeight": "2"}) if idea_badges else html.Div()

            # ── Trades table with Idea column ───────────────────────────────────
            rows = []
            for t in recent:
                pnl   = float(t.get("pnl_usdt", 0))
                cap   = float(t.get("capital_usdt", 0) or 0)
                lev   = int(t.get("leverage", 1) or 1)
                conf  = float(t.get("confidence_score", 0) or 0)
                idea  = t.get("experiment_idea") or "USER_IDEA_ORIGINAL"
                # Gate challenger ideas have dynamic names — match prefix
                if idea and idea.startswith("GATE_CHALLENGER_"):
                    short = _idea_short.get(idea, "GT_?")
                    if short == "GT_?":
                        gate_suffix = idea.replace("GATE_CHALLENGER_", "")[:6]
                        short = f"GT_{gate_suffix}"
                else:
                    short = _idea_short.get(idea, idea[:8])
                idea_clr = _idea_colour.get(short, "#aaa")
                rows.append(html.Tr([
                    html.Td(str(t.get("symbol", "")),
                            style={"color": "#fff", "fontWeight": "bold"}),
                    html.Td("L" if t.get("direction") == 1 else "S",
                            style={"color": "#00ff88" if t.get("direction") == 1 else "#ff4444"}),
                    # Idea name badge
                    html.Td(short,
                            style={"color": idea_clr, "fontWeight": "bold",
                                   "fontSize": "10px"}),
                    html.Td(_fmt_price(float(t.get("entry_price", 0) or 0)),
                            style={"color": "#aaa"}),
                    html.Td(f"${cap:.0f}",
                            style={"color": "#ffd700" if cap >= 100 else "#ff8888",
                                   "fontWeight": "bold"}),
                    html.Td(f"{lev}x",   style={"color": "#88aaff", "fontSize": "10px"}),
                    html.Td(_fmt_pnl(pnl),
                            style={"color": _pnl_color(pnl), "fontWeight": "bold"}),
                    html.Td(f"{conf:.0f}%", style={"color": "#aaa", "fontSize": "10px"}),
                    html.Td(f"{t.get('duration_minutes', 0) or 0:.0f}m",
                            style={"color": "#aaa"}),
                    html.Td(str(t.get("exit_reason", "")),
                            style={"color": "#888", "fontSize": "10px"}),
                    # Arc-incomplete flag: shows ⚠ when emergency_stop cut the arc short
                    html.Td("⚠" if t.get("arc_incomplete") else "",
                            style={"color": "#ff8800", "fontSize": "11px",
                                   "title": "Incomplete arc — excluded from AI training"}),
                ]))

            header = html.Tr([
                html.Th(h, style={"color": "#555", "fontSize": "10px"})
                for h in ["Symbol", "Dir", "Idea", "Entry", "Capital $", "Lev",
                          "P&L", "Conf", "Duration", "Exit", "Arc"]
            ], style={"backgroundColor": "#0d1117"})

            table_body = html.Div([
                idea_scorecard,
                html.Table(
                    [html.Thead(header), html.Tbody(rows)],
                    style={"width": "100%", "fontSize": "11px", "borderCollapse": "collapse"},
                    className="table-dark table-hover",
                ),
            ]) if rows else _empty_table("No closed exploration trades yet")

            wr_clr = "#00ff88" if wr >= 0.5 else "#ff6666"

            return (
                str(total),
                f"{wins} / {total}",
                html.Span(f"{wr*100:.1f}%", style={"color": wr_clr}),
                _fmt_pnl(avg_p), {"color": _pnl_color(avg_p), "fontWeight": "bold", "fontSize": "18px"},
                _fmt_pnl(tot_p), {"color": _pnl_color(tot_p), "fontWeight": "bold", "fontSize": "18px"},
                dur_txt,
                vs_txt, vs_clr,
                table_body,
            )
        except Exception as e:
            log.debug(f"Exploration panel error: {e}")
            empty_style = {"color": "#888", "fontSize": "18px", "fontWeight": "bold"}
            return ("0", "0 / 0", "0%", "$0.00", empty_style,
                    "$0.00", empty_style, "—", "—", {"color": "#888"}, _empty_table("Loading..."))

    # ── E4: Experimental Idea Intelligence Panel ──────────────────────────────

    @app.callback(
        Output("div-idea-intelligence",       "children"),
        Output("badge-idea-intel-top",        "children"),
        Output("badge-idea-intel-top",        "color"),
        Output("badge-idea-intel-suspended",  "children"),
        Output("badge-idea-intel-suspended",  "color"),
        Input("interval-slow",  "n_intervals"),
        Input("main-tabs",      "active_tab"),
        prevent_initial_call=True,
    )
    def update_idea_intelligence_panel(_, active_tab):
        if active_tab != "tab-intel":
            raise PreventUpdate
        try:
            from trading.idea_intelligence import get_idea_intelligence
            intel = get_idea_intelligence()
            stats = intel.get_all_stats()
            tops  = intel.get_top_performers(3)
            susps = intel.get_suspended_ideas()

            if not stats:
                return (
                    html.Div("No idea performance data yet — starts collecting after first exploration trades close.",
                             style={"color": "#666", "fontSize": "11px"}),
                    "", "secondary", "", "secondary",
                )

            # Sort by: top performers first (by avg pnl), then learning, then suspended
            def _sort_key(item):
                idea, d = item
                if d["status"] == "top":       return (0, -(d["avg_pnl_pct"] or 0))
                if d["status"] == "active":    return (1, -(d["avg_pnl_pct"] or 0))
                if d["status"] == "learning":  return (2, -(d["total"]))
                return (3, 0)

            sorted_stats = sorted(stats.items(), key=_sort_key)

            _idea_short_inv = {v: k for k, v in {
                "CVD_DIVERGENCE_REVERSAL":     "CVD_DIV",
                "VOLATILITY_SQUEEZE_IGNITION": "SQUEEZE",
                "WYCKOFF_SPRING":              "WYCKOFF",
                "LIQUIDATION_CASCADE_RIDE":    "CASCADE",
                "SESSION_OPEN_BREAKOUT":       "SESSION",
                "OI_PRICE_DIVERGENCE":         "OI_DIV",
                "FUNDING_EXTREME_REVERSAL":    "FUNDING",
                "PANIC_BOTTOM_BOUNCE":         "PANIC",
                "CROSS_SECTIONAL_MOMENTUM":    "XS_MOM",
                "SMART_MONEY_ORDER_BLOCK":     "OB_ICT",
                "BTC_ETH_STAT_ARB":            "STATARB",
                "ALTCOIN_SEASON_ROTATION":     "ALTROT",
                "CASCADE_AFTERMATH":           "AFTERMTH",
                "ANTI_SIGNAL":                 "ANTI",
                "UNCERTAINTY_EXPLORER":        "UNCERT",
                "REGIME_GAP_EXPLORER":         "REG_GAP",
                "CARRY_EXPERIMENT":            "CARRY",
                "RECOVERY_ARC":                "RECOV",
                "DREAMER_GUIDED":              "DREAMER",
                "MICRO_SPIKE_SCALP":           "SCALP",
                "CASCADE_RIDE_SHORT":          "CAS_SH",
                "USER_IDEA_ORIGINAL":          "USER_OG",
            }.items()}

            _status_colour = {
                "top":       "#ffd700",
                "active":    "#00ff88",
                "learning":  "#88aaff",
                "suspended": "#ff6666",
            }

            rows = []
            for idea, d in sorted_stats:
                t     = d["total"]
                w     = d["wins"]
                wr    = d["win_rate"]
                avg_p = d["avg_pnl_pct"]
                th_w  = d["thompson_weight"]
                st    = d["status"]

                short = idea[:10]
                for long_name, short_name in {
                    "USER_IDEA_ORIGINAL":          "USER_OG",
                    "CVD_DIVERGENCE_REVERSAL":     "CVD_DIV",
                    "VOLATILITY_SQUEEZE_IGNITION": "SQUEEZE",
                    "WYCKOFF_SPRING":              "WYCKOFF",
                    "LIQUIDATION_CASCADE_RIDE":    "CASCADE",
                    "SESSION_OPEN_BREAKOUT":       "SESSION",
                    "OI_PRICE_DIVERGENCE":         "OI_DIV",
                    "FUNDING_EXTREME_REVERSAL":    "FUNDING",
                    "PANIC_BOTTOM_BOUNCE":         "PANIC",
                    "CROSS_SECTIONAL_MOMENTUM":    "XS_MOM",
                    "SMART_MONEY_ORDER_BLOCK":     "OB_ICT",
                    "BTC_ETH_STAT_ARB":            "STATARB",
                    "ALTCOIN_SEASON_ROTATION":     "ALTROT",
                    "CASCADE_AFTERMATH":           "AFTERMTH",
                    "ANTI_SIGNAL":                 "ANTI",
                    "UNCERTAINTY_EXPLORER":        "UNCERT",
                    "REGIME_GAP_EXPLORER":         "REG_GAP",
                    "CARRY_EXPERIMENT":            "CARRY",
                    "RECOVERY_ARC":                "RECOV",
                    "DREAMER_GUIDED":              "DREAMER",
                    "MICRO_SPIKE_SCALP":           "SCALP",
                    "CASCADE_RIDE_SHORT":          "CAS_SH",
                }.items():
                    if idea == long_name:
                        short = short_name
                        break
                if idea.startswith("GATE_CHALLENGER_"):
                    short = "GT_" + idea[16:22]

                # Rank: use position in sorted_stats (1-based)
                rank_n   = sorted_stats.index((idea, d)) + 1
                rank_txt = f"#{rank_n}"
                rank_clr = "#ffd700" if rank_n <= 3 else "#888"

                # Capital multiplier
                cap_mult     = d.get("capital_multiplier", 1.0)
                cap_mult_txt = f"{cap_mult:.2f}×"
                cap_mult_clr = ("#00ff88" if cap_mult > 1.2
                                else "#ff6666" if cap_mult < 0.9
                                else "#aaa")

                st_clr  = _status_colour.get(st, "#aaa")
                wr_txt  = f"{wr*100:.0f}%" if wr is not None else "—"
                wr_clr  = "#00ff88" if (wr or 0) >= 0.5 else "#ff6666" if (wr or 0) < 0.3 else "#ffcc66"
                ap_txt  = f"{avg_p:+.2f}%" if avg_p is not None else "—"
                ap_clr  = "#00ff88" if (avg_p or 0) >= 0 else "#ff4444"
                th_txt  = f"{th_w:.2f}"
                th_clr  = "#ffd700" if th_w >= 0.65 else "#aaa"

                rows.append(html.Tr([
                    html.Td(rank_txt,      style={"color": rank_clr, "fontWeight": "bold"}),
                    html.Td(short,         style={"color": "#ddd", "fontWeight": "bold"}),
                    html.Td(str(t),        style={"color": "#888"}),
                    html.Td(wr_txt,        style={"color": wr_clr, "fontWeight": "bold"}),
                    html.Td(ap_txt,        style={"color": ap_clr}),
                    html.Td(cap_mult_txt,  style={"color": cap_mult_clr, "fontWeight": "bold"}),
                    html.Td(th_txt,        style={"color": th_clr}),
                    html.Td(st,            style={"color": st_clr, "fontSize": "10px"}),
                ]))

            header = html.Tr([
                html.Th(h, style={"color": "#555", "fontSize": "9px"})
                for h in ["#", "Idea", "Trades", "Win%", "AvgPnL", "Cap×", "Thompson", "Status"]
            ], style={"backgroundColor": "#0d1117"})

            table = html.Table(
                [html.Thead(header), html.Tbody(rows)],
                style={"width": "100%", "fontSize": "11px", "borderCollapse": "collapse"},
                className="table-dark table-hover",
            )

            top_badge  = (f"★ {tops[0][0][:12]}"  if tops  else "")
            top_color  = "warning" if tops  else "secondary"
            susp_badge = (f"⏸ {len(susps)} suspended" if susps else "")
            susp_color = "danger" if susps else "secondary"

            return table, top_badge, top_color, susp_badge, susp_color

        except Exception as e:
            log.debug(f"Idea intelligence panel error: {e}")
            return (html.Div("Loading…", style={"color": "#666"}),
                    "", "secondary", "", "secondary")

    # ── Log tail ───────────────────────────────────────────────────────────────

    # ── E1: Epistemic Health Monitor ──────────────────────────────────────────
    @app.callback(
        Output("div-epistemic-health", "children"),
        Output("badge-immune-flags", "children"),
        Output("badge-immune-flags", "color"),
        Input("interval-medium", "n_intervals"),
        Input("main-tabs",       "active_tab"),
        prevent_initial_call=True,
    )
    def update_epistemic_health(_, active_tab):
        if active_tab != "tab-intel":
            raise PreventUpdate
        try:
            from meta_ai.cognitive_immune_system import get_cognitive_immune
            immune = get_cognitive_immune()
            flags  = immune.get_active_flags()
            s_mults = {}
            with immune._lock:
                s_mults = dict(immune._state.get("strategy_size_mults", {}))
                c_adj   = dict(immune._state.get("confidence_adjustments", {}))
                last_ts = immune._state.get("last_audit", 0)

            import time as _t
            ago = int((_t.time() - last_ts) / 60) if last_ts else None

            rows = []
            if not flags:
                rows.append(html.P("✅ All clear — no cognitive issues detected",
                                   style={"color": "#4ade80", "fontSize": "11px"}))
            else:
                for f in flags:
                    rows.append(html.P(f"⚠ {f}", style={"color": "#f59e0b",
                                                          "fontSize": "11px", "margin": "2px 0"}))

            if s_mults:
                rows.append(html.Hr(style={"borderColor": "#333", "margin": "4px 0"}))
                rows.append(html.Small("Size multipliers active:", style={"color": "#888"}))
                for strat, mult in s_mults.items():
                    color = "#f59e0b" if mult < 1.0 else "#4ade80"
                    rows.append(html.P(f"  {strat}: ×{mult:.2f}",
                                       style={"color": color, "fontSize": "10px",
                                              "margin": "1px 0"}))
            if ago is not None:
                rows.append(html.Small(f"Last audit: {ago}min ago",
                                       style={"color": "#555", "fontSize": "10px"}))

            badge_text  = f"{len(flags)} flags" if flags else "Clear"
            badge_color = "danger" if len(flags) > 2 else ("warning" if flags else "success")
            return html.Div(rows), badge_text, badge_color
        except Exception as e:
            return html.P(f"Error: {e}", style={"color": "#888"}), "?", "secondary"

    # ── E2: Strategy Graveyard ─────────────────────────────────────────────────
    @app.callback(
        Output("div-strategy-graveyard", "children"),
        Output("badge-suspended-count", "children"),
        Input("interval-slow", "n_intervals"),
        Input("main-tabs",     "active_tab"),
        prevent_initial_call=True,
    )
    def update_strategy_graveyard(_, active_tab):
        if active_tab != "tab-intel":
            raise PreventUpdate
        try:
            from strategies.strategy_coroner import get_strategy_coroner
            coroner = get_strategy_coroner()
            suspended = coroner.get_suspended_strategies() if hasattr(coroner, "get_suspended_strategies") else {}
            # Fallback: read internal state
            if not suspended and hasattr(coroner, "_suspended"):
                suspended = coroner._suspended

            rows = []
            if not suspended:
                rows.append(html.P("No strategies currently suspended",
                                   style={"color": "#4ade80", "fontSize": "11px"}))
            else:
                for strat, info in (suspended.items() if isinstance(suspended, dict)
                                    else {s: {} for s in suspended}.items()):
                    reason = info.get("reason", "Poor performance") if isinstance(info, dict) else "Poor performance"
                    wr     = info.get("win_rate", 0) if isinstance(info, dict) else 0
                    rows.append(html.Div([
                        html.Span(f"⚰ {strat}", style={"color": "#ef4444",
                                                         "fontWeight": "bold"}),
                        html.Small(f" — {reason} (WR={wr:.0%})",
                                   style={"color": "#888"}),
                    ], style={"margin": "3px 0"}))

            return html.Div(rows), str(len(suspended) if suspended else 0)
        except Exception as e:
            return html.P(f"Error: {e}", style={"color": "#888"}), "?"

    # ── E3: Civilization Constitution ─────────────────────────────────────────
    @app.callback(
        Output("div-constitution-panel", "children"),
        Output("badge-doctrine-status", "children"),
        Output("badge-doctrine-status", "color"),
        Input("interval-slow", "n_intervals"),
        Input("main-tabs",     "active_tab"),
        prevent_initial_call=True,
    )
    def update_constitution_panel(_, active_tab):
        if active_tab != "tab-intel":
            raise PreventUpdate
        try:
            import json, os
            mb_path = "storage/ai_civilization/meta_board_state.json"
            cm_path = "storage/ai_civilization/control_mode.json"
            rows = []

            # Control mode
            if os.path.exists(cm_path):
                cm = json.loads(open(cm_path).read())
                mode    = cm.get("mode", "unknown")
                auth    = cm.get("authority", {})
                promoted = cm.get("promoted_at", "")[:10]
                rows.append(html.Div([
                    html.Span("Control Mode: ", style={"color": "#888"}),
                    html.Span(mode, style={"color": "#60a5fa", "fontWeight": "bold"}),
                    html.Small(f" (since {promoted})", style={"color": "#555"}),
                ], style={"marginBottom": "4px"}))
                auth_items = [f"{k}={v:.1f}" for k, v in auth.items() if v != 0]
                if auth_items:
                    rows.append(html.Small(f"Authority: {', '.join(auth_items)}",
                                           style={"color": "#f59e0b"}))
                else:
                    rows.append(html.Small("Authority: all 0.0 (observer only)",
                                           style={"color": "#555"}))

            # Active doctrine breaches
            if os.path.exists(mb_path):
                mb = json.loads(open(mb_path).read())
                verdicts = mb.get("last_verdicts", {})
                rows.append(html.Hr(style={"borderColor": "#333", "margin": "6px 0"}))
                rows.append(html.Small("Meta-Council Verdicts:", style={"color": "#888"}))
                breaches = 0
                for council, verdict in verdicts.items():
                    health  = verdict.get("overall_health", "unknown")
                    issues  = verdict.get("issues", [])
                    color   = "#ef4444" if health == "critical" else \
                              "#f59e0b" if health == "degraded" else "#4ade80"
                    rows.append(html.Div([
                        html.Span(f"  {council}: ", style={"color": "#aaa"}),
                        html.Span(health.upper(), style={"color": color,
                                                          "fontWeight": "bold"}),
                        html.Small(f" ({len(issues)} issues)", style={"color": "#666"}),
                    ], style={"margin": "2px 0"}))
                    if health == "critical":
                        breaches += 1
                        for issue in issues:
                            rows.append(html.Small(
                                f"    ⚠ {issue.get('code', '')}",
                                style={"color": "#ef4444", "fontSize": "10px",
                                       "display": "block", "paddingLeft": "12px"}))

                badge_text  = f"{breaches} CRITICAL" if breaches else "Healthy"
                badge_color = "danger" if breaches else "success"
                return html.Div(rows), badge_text, badge_color

            return html.Div(rows), "No data", "secondary"
        except Exception as e:
            return html.P(f"Error: {e}", style={"color": "#888"}), "?", "secondary"

    # ── Trade Quality Analytics ───────────────────────────────────────────────

    @app.callback(
        Output("div-tq-regime",      "children"),
        Output("div-tq-confidence",  "children"),
        Output("div-tq-hour",        "children"),
        Output("badge-tq-trades",    "children"),
        Input("interval-slow",       "n_intervals"),
        Input("main-tabs",           "active_tab"),
        prevent_initial_call=True,
    )
    def update_trade_quality(_, active_tab):
        if active_tab != "tab-perf":
            raise PreventUpdate
        try:
            from database.db_manager import (get_trades_by_regime,
                                              get_trades_by_hour,
                                              get_trades_by_confidence_band,
                                              get_trade_stats)

            mode   = state.get("mode", "paper")
            stats  = get_trade_stats(mode)
            total  = stats.get("total", 0)

            def _pnl_color(v):
                return "#6bffb8" if v >= 0 else "#ff6b6b"

            def _wr_color(wr):
                return "#6bffb8" if wr >= 50 else ("#ffd700" if wr >= 40 else "#ff6b6b")

            def _make_table(headers, rows):
                head = html.Tr([html.Th(h, style={"color": "#888", "fontWeight": "normal",
                                                   "paddingRight": "10px"})
                                for h in headers])
                body_rows = []
                for r in rows:
                    body_rows.append(html.Tr([
                        html.Td(c["val"],
                                style={"color": c.get("color", "#ccc"),
                                       "paddingRight": "8px",
                                       "fontFamily": "monospace"})
                        for c in r
                    ]))
                return html.Table([html.Thead(head), html.Tbody(body_rows)],
                                  style={"borderCollapse": "collapse", "width": "100%"})

            # ── Regime ────────────────────────────────────────────────────
            regime_data = get_trades_by_regime(mode)
            if regime_data:
                reg_rows = [
                    [
                        {"val": d["regime"]},
                        {"val": str(d["n_trades"]), "color": "#aaa"},
                        {"val": f"{d['win_rate']:.0f}%",
                         "color": _wr_color(d["win_rate"])},
                        {"val": f"{d['avg_pnl']:+.2f}%",
                         "color": _pnl_color(d["avg_pnl"])},
                    ]
                    for d in regime_data
                ]
                regime_div = _make_table(["Regime", "N", "WR", "Avg P&L"], reg_rows)
            else:
                regime_div = html.Span("No data yet", style={"color": "#555"})

            # ── Confidence bands ──────────────────────────────────────────
            conf_data = get_trades_by_confidence_band(mode)
            if conf_data:
                conf_rows = [
                    [
                        {"val": d["band"]},
                        {"val": str(d["n_trades"]), "color": "#aaa"},
                        {"val": f"{d['win_rate']:.0f}%",
                         "color": _wr_color(d["win_rate"])},
                        {"val": f"{d['avg_pnl']:+.2f}%",
                         "color": _pnl_color(d["avg_pnl"])},
                    ]
                    for d in conf_data
                ]
                conf_div = _make_table(["Band", "N", "WR", "Avg P&L"], conf_rows)
            else:
                conf_div = html.Span("No data yet", style={"color": "#555"})

            # ── Hour of day (top 8 by trade count) ───────────────────────
            hour_data = get_trades_by_hour(mode)
            hour_data_sorted = sorted(hour_data, key=lambda x: -x["n_trades"])[:8]
            hour_data_sorted = sorted(hour_data_sorted, key=lambda x: x["hour"])
            if hour_data_sorted:
                hour_rows = [
                    [
                        {"val": f"{d['hour']:02d}:00 UTC"},
                        {"val": str(d["n_trades"]), "color": "#aaa"},
                        {"val": f"{d['win_rate']:.0f}%",
                         "color": _wr_color(d["win_rate"])},
                        {"val": f"{d['avg_pnl']:+.2f}%",
                         "color": _pnl_color(d["avg_pnl"])},
                    ]
                    for d in hour_data_sorted
                ]
                hour_div = _make_table(["Hour", "N", "WR", "Avg P&L"], hour_rows)
            else:
                hour_div = html.Span("No data yet", style={"color": "#555"})

            return regime_div, conf_div, hour_div, f"{total} trades"

        except Exception as e:
            empty = html.Span(f"Error: {e}", style={"color": "#888"})
            return empty, empty, empty, "—"

    @app.callback(
        Output("div-gate-rejection-audit", "children"),
        Output("badge-reject-pass-rate",   "children"),
        Output("badge-reject-pass-rate",   "color"),
        Input("interval-medium", "n_intervals"),
        Input("main-tabs",       "active_tab"),
        prevent_initial_call=False,
    )
    def update_gate_rejection_audit(_, active_tab):
        if active_tab not in ("tab-system", None):
            raise PreventUpdate
        try:
            trader = state.get("trader")
            if trader is None or not hasattr(trader, "get_rejection_stats"):
                return (html.Span("Bot not running", className="text-muted"),
                        "—", "secondary")

            stats = trader.get_rejection_stats()
            if stats["total_evaluated"] == 0:
                return (html.Span("No signals evaluated yet", className="text-muted"),
                        "—", "secondary")

            by_gate    = stats["by_gate"]
            total_rej  = stats["total_rejected"]
            total_eval = stats["total_evaluated"]
            pass_rate  = stats["pass_rate_pct"]
            n_closed   = stats["n_closed"]
            cold_start = stats["cold_start"]

            badge_color = ("success" if pass_rate > 5
                           else ("warning" if pass_rate > 1 else "danger"))

            # Summary line
            cs_note = (f" | COLD-START MODE active ({n_closed}/200 trades)"
                       if cold_start else " | Full gate authority active")
            summary = html.Div([
                html.Span(
                    f"Evaluated: {total_eval}  |  Rejected: {total_rej}  |  "
                    f"Pass rate: {pass_rate}%{cs_note}",
                    style={"color": "#aaa", "fontFamily": "monospace",
                           "fontSize": "10px"}),
                html.Hr(style={"borderColor": "#333", "margin": "5px 0"}),
            ])

            # Per-gate breakdown rows
            rows = [summary]
            for gate, count in list(by_gate.items())[:14]:
                pct       = round(100.0 * count / max(1, total_eval), 1)
                bar_val   = min(100, int(pct * 4))
                bar_color = "danger" if pct > 15 else ("warning" if pct > 5 else "info")
                rows.append(dbc.Row([
                    dbc.Col(
                        html.Span(gate,
                                  style={"color": "#ccc",
                                         "fontFamily": "monospace"}),
                        width=5),
                    dbc.Col(
                        html.Span(f"{count} ({pct}%)",
                                  style={"color": "#ff9999"}),
                        width=3),
                    dbc.Col(
                        dbc.Progress(value=bar_val,
                                     style={"height": "5px"},
                                     color=bar_color),
                        width=4,
                        className="d-flex align-items-center"),
                ], className="mb-1 align-items-center"))

            return html.Div(rows), f"{pass_rate}% pass", badge_color
        except Exception as e:
            return (html.P(f"Error: {e}", style={"color": "#888"}),
                    "err", "danger")

    @app.callback(
        Output("div-rejection-tracker",   "children"),
        Output("badge-rejection-status",  "children"),
        Output("badge-rejection-status",  "color"),
        Input("interval-medium", "n_intervals"),
        Input("main-tabs",       "active_tab"),
        prevent_initial_call=False,
    )
    def update_rejection_tracker_panel(_, active_tab):
        if active_tab not in ("tab-cockpit", None):
            raise PreventUpdate
        try:
            from trading.rejection_tracker import get_rejection_tracker
            from database.db_manager import get_closed_trades_cached

            tracker  = get_rejection_tracker()
            summary  = tracker.get_summary()
            n_active = summary.get("active_simulations", 0)
            n_done   = summary.get("completed_simulations", 0)
            harmful  = summary.get("harmful_gates", [])
            gate_stats = summary.get("gate_stats", {})

            # Holistic comparison: rejected P&L vs accepted P&L
            comparison = {}
            try:
                recent = get_closed_trades_cached(limit=100)
                acc_pnls = [float(t.get("pnl_pct", 0) or 0) for t in recent
                            if t.get("pnl_pct") is not None]
                if acc_pnls:
                    comparison = tracker.get_holistic_comparison(acc_pnls)
            except Exception:
                pass

            inverted = comparison.get("inverted", False)

            # Badge
            if inverted:
                badge_text, badge_color = "INVERTED", "danger"
            elif harmful:
                badge_text, badge_color = f"{len(harmful)} harmful gate(s)", "warning"
            elif n_done == 0:
                badge_text, badge_color = "warming up", "secondary"
            else:
                badge_text, badge_color = "healthy", "success"

            # ── Header row ───────────────────────────────────────────────────
            header = dbc.Row([
                dbc.Col(html.Span(
                    f"Simulating: {n_active} active  |  {n_done} completed",
                    style={"color": "#aaa", "fontSize": "11px",
                           "fontFamily": "monospace"}),
                    width=6),
                dbc.Col(html.Span(
                    (f"Rejected avg: {comparison.get('rejected_avg_pnl', 0):+.3f}%  "
                     f"({comparison.get('rejected_win_rate', 0):.0f}% WR, "
                     f"n={comparison.get('rejected_n', 0)})  |  "
                     f"Accepted avg: {comparison.get('accepted_avg_pnl', 0):+.3f}%  "
                     f"({comparison.get('accepted_win_rate', 0):.0f}% WR, "
                     f"n={comparison.get('accepted_n', 0)})")
                    if comparison else "Not enough data yet",
                    style={"color": "#ff4444" if inverted else "#aaa",
                           "fontSize": "11px", "fontFamily": "monospace",
                           "fontWeight": "bold" if inverted else "normal"}),
                    width=6),
            ], className="mb-1")

            inversion_alert = html.Div()
            if inverted:
                margin = comparison.get("margin", 0)
                inversion_alert = dbc.Alert(
                    f"SELECTION INVERTED — Rejected trades outperform accepted by "
                    f"{margin:+.3f}%. Check harmful gates below.",
                    color="danger",
                    className="p-2 mb-2",
                    style={"fontSize": "11px"},
                )

            # ── Per-gate verdict table ────────────────────────────────────────
            VERDICT_COLOR = {"harmful": "#ff4444", "neutral": "#ffd700",
                             "effective": "#00ff88"}
            gate_rows = []
            if gate_stats:
                for gate, s in list(gate_stats.items())[:10]:
                    verdict = s.get("verdict", "—")
                    color   = VERDICT_COLOR.get(verdict, "#aaa")
                    gate_rows.append(dbc.Row([
                        dbc.Col(html.Span(gate,
                                style={"fontFamily": "monospace",
                                       "color": "#ccc", "fontSize": "11px"}),
                                width=4),
                        dbc.Col(html.Span(
                                f"n={s['n_completed']}  "
                                f"wrong={s['wrong_pct']:.0f}%  "
                                f"correct={s['correct_pct']:.0f}%  "
                                f"avg={s['avg_pnl_if_allowed']:+.2f}%",
                                style={"fontFamily": "monospace",
                                       "color": "#bbb", "fontSize": "10px"}),
                                width=6),
                        dbc.Col(dbc.Badge(verdict.upper(), color=(
                                    "danger" if verdict == "harmful"
                                    else "warning" if verdict == "neutral"
                                    else "success")),
                                width=2),
                    ], className="mb-1 align-items-center"))
            else:
                gate_rows.append(html.Span(
                    "Rejection simulations accumulating — data shows after 3 completed per gate.",
                    style={"color": "#666", "fontSize": "11px"}))

            return (
                html.Div([header,
                          html.Hr(style={"borderColor": "#333", "margin": "4px 0"}),
                          inversion_alert,
                          html.Div(gate_rows)]),
                badge_text,
                badge_color,
            )
        except Exception as e:
            return (html.P(f"Error: {e}", style={"color": "#888", "fontSize": "11px"}),
                    "err", "danger")

    @app.callback(
        Output("log-tail", "children"),
        Input("interval-slow", "n_intervals"),
        Input("main-tabs",     "active_tab"),
        prevent_initial_call=True,
    )
    def update_log_tail(_, active_tab):
        if active_tab != "tab-system":
            raise PreventUpdate
        try:
            import glob
            import os
            # Check multiple possible log locations
            candidates = [
                "storage/logs/daily/bot_*.log",
                "storage/logs/*.log",
                "logs/*.log",
                "*.log",
            ]
            files = []
            for pattern in candidates:
                found = glob.glob(pattern)
                if found:
                    files = sorted(found, key=os.path.getmtime, reverse=True)
                    break
            if not files:
                return "No log files found. (checked storage/logs/daily/, logs/)"
            with open(files[0], "r", encoding="utf-8", errors="replace") as f:
                lines = f.readlines()
            last50 = "".join(lines[-50:])
            return last50
        except Exception as e:
            return f"Log read error: {e}"


# ── Helpers ────────────────────────────────────────────────────────────────────

def _empty_table(msg: str) -> html.P:
    return html.P(msg, style={"color": "#555", "fontSize": "12px",
                               "textAlign": "center", "padding": "20px"})


@callback(
    Output("div-tailgate-segments",   "children"),
    Output("badge-tailgate-segments", "children"),
    Input("interval-slow", "n_intervals"),
    Input("interval-medium", "n_intervals"),
)
def update_tailgate_panel(_s, _m):
    """Render per-segment tailgate learning table on the Intelligence tab."""
    try:
        from ml.models.tailgate_calibrator import get_tailgate_calibrator
        stats = get_tailgate_calibrator().get_all_segment_stats()
    except Exception:
        return html.Div("Tailgate calibrator not available.", style={"color": "#888"}), "—"

    # Only show 3-part global keys (exclude symbol-specific 4-part keys for readability)
    stats = [s for s in stats if len(s["parts"]) == 3]
    if not stats:
        return html.Div("No data yet — accumulating trades.", style={"color": "#888"}), "0"

    rows = []
    for s in stats:
        n      = s["n"]
        w      = s["weight"]
        # Confidence colour
        if n < 5:
            badge_col = "secondary"
            conf_lbl  = "cold"
        elif n < 20:
            badge_col = "warning"
            conf_lbl  = f"{int(w*100)}%"
        else:
            badge_col = "success"
            conf_lbl  = "100%"

        cap_rate_txt = (f"{s['capture_rate']*100:.0f}%" if s["capture_rate"] is not None
                        else "—")
        parts = s["parts"]
        seg_label = f"{parts[0]} / {parts[1]}"
        if parts[2] not in ("none", "USER_IDEA_ORIGINAL", ""):
            seg_label += f" / {parts[2]}"

        rows.append(
            html.Tr([
                html.Td(seg_label, style={"color": "#ccc", "whiteSpace": "nowrap",
                                          "paddingRight": "12px"}),
                html.Td(dbc.Badge(f"n={n}", color=badge_col, className="me-1"),
                        style={"whiteSpace": "nowrap"}),
                html.Td(dbc.Badge(conf_lbl, color=badge_col),
                        style={"whiteSpace": "nowrap"}),
                html.Td(f"{s['act_pct']:.2f}%",
                        style={"color": "#7ec8e3", "textAlign": "right",
                               "paddingRight": "10px"}),
                html.Td(f"{s['act_cap_f']*100:.2f}% cap",
                        style={"color": "#7ec8e3", "textAlign": "right",
                               "paddingRight": "10px"}),
                html.Td(f"{s['trail_pct']:.2f}%",
                        style={"color": "#f5a623", "textAlign": "right",
                               "paddingRight": "10px"}),
                html.Td(cap_rate_txt,
                        style={"color": "#4caf50" if s["capture_rate"] and s["capture_rate"] > 0.6
                               else "#ef5350",
                               "textAlign": "right"}),
            ])
        )

    table = html.Table([
        html.Thead(html.Tr([
            html.Th("Segment",       style={"color": "#888", "paddingRight": "12px"}),
            html.Th("Trades",        style={"color": "#888"}),
            html.Th("Confidence",    style={"color": "#888"}),
            html.Th("Act %",         style={"color": "#888", "textAlign": "right",
                                             "paddingRight": "10px"}),
            html.Th("Act $ factor",  style={"color": "#888", "textAlign": "right",
                                             "paddingRight": "10px"}),
            html.Th("Trail %",       style={"color": "#888", "textAlign": "right",
                                             "paddingRight": "10px"}),
            html.Th("Capture",       style={"color": "#888", "textAlign": "right"}),
        ])),
        html.Tbody(rows),
    ], style={"width": "100%", "borderCollapse": "collapse",
              "fontSize": "11px"})

    badge_txt = f"{len(stats)} segments"
    return table, badge_txt


def _dark_layout(title: str) -> dict:
    return {
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor":  "rgba(0,0,0,0)",
        "font":          {"color": "#ccc", "size": 11},
        "title":         {"text": title, "font": {"size": 12, "color": "#888"}, "x": 0},
        "margin":        {"l": 40, "r": 10, "t": 30, "b": 30},
        "xaxis":         {"gridcolor": "#222", "showgrid": True},
        "yaxis":         {"gridcolor": "#222", "showgrid": True},
        "legend":        {"font": {"size": 10}, "bgcolor": "rgba(0,0,0,0)"},
        "showlegend":    True,
    }
