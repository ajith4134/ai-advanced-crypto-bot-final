"""
Main dashboard layout — 4-tab structure.

Tab 1 🎯 Cockpit  — live trading view: P&L strip, open positions, scanner
Tab 2 📊 Performance — history: KPIs, equity curve, P&L dist, trade log
Tab 3 🧠 Intelligence — AI health: overseer, AI hub, exploration, shadow mode
Tab 4 ⚙  System       — diagnostics: risk manager, backtest, system log

Control panel always visible above the tabs.
"""

import dash_bootstrap_components as dbc
from dash import dcc, html
from core import config_manager as _cfg


def build_layout() -> html.Div:
    return html.Div([
        # ── Interval timers ──────────────────────────────────────────────────
        # interval-fast drives the live-price columns of the open-trades
        # table and header KPIs. 1 s feels truly live; the underlying
        # WebSocket already updates _price_cache at >1 Hz so there's no
        # extra network cost — only one Dash callback per second per panel.
        dcc.Interval(id="interval-fast",   interval=2_000,   n_intervals=0),  # 2s: GCP 4-vCPU handles faster price-store refreshes
        dcc.Interval(id="interval-medium", interval=10_000,  n_intervals=0),  # 10s: structure rebuild + tab-aware panel updates
        dcc.Interval(id="interval-slow",   interval=30_000,  n_intervals=0),  # 30s: heavy analytics panels — halved from 60s on server HW
        # Price data store — receives tiny JSON every 1.5s, clientside JS patches DOM cells
        dcc.Store(id="live-price-store", storage_type="memory", data={}),

        # ── Sticky header ─────────────────────────────────────────────────────
        dbc.Navbar(
            dbc.Container([
                dbc.Row([
                    dbc.Col(html.H4("⚡ Ajith Crypto AI Trading Bot",
                                    className="text-white mb-0 fw-bold"), width="auto"),
                    dbc.Col([
                        dbc.Badge(id="badge-mode",    color="info",    className="me-2 fs-6"),
                        dbc.Badge(id="badge-capital", color="success", className="me-2 fs-6"),
                        dbc.Badge(id="badge-pnl",     color="warning", className="me-2 fs-6"),
                        dbc.Badge(id="badge-status",  color="secondary", className="fs-6"),
                    ], className="d-flex align-items-center"),
                ], align="center", className="w-100"),
            ], fluid=True),
            color="dark", dark=True, sticky="top", className="mb-2 py-2",
        ),

        dbc.Container([
            # ── Control bar — always visible regardless of tab ────────────────
            dbc.Row([
                dbc.Col(_control_panel(), width=12),
            ], className="mb-2"),

            # ── 4-Tab navigation ─────────────────────────────────────────────
            dbc.Tabs([

                # ════════════════════════════════════════════════════════════
                # TAB 1 — COCKPIT
                # ════════════════════════════════════════════════════════════
                # ════════════════════════════════════════════════════════════
                dbc.Tab(label="🎯 Cockpit", tab_id="tab-cockpit",
                        label_style={"fontWeight": "bold"},
                        children=[html.Div([

                    # ── P&L Strip ─────────────────────────────────────────
                    dbc.Row([
                        dbc.Col(_pnl_card("Realized P&L",   "pnl-realized",
                                          "pnl-realized-sub",
                                          "Closed trades · net after fees", "success"), width=3),
                        dbc.Col(_pnl_card("Unrealized P&L", "pnl-unrealized",
                                          "pnl-unrealized-sub",
                                          "Open positions · live", "info"), width=3),
                        dbc.Col(_pnl_card("Total Net P&L",  "pnl-total-net",
                                          "pnl-total-sub",
                                          "Realized + Unrealized", "warning"), width=3),
                        dbc.Col(_pnl_card("Capital",        "pnl-capital-strip",
                                          "pnl-capital-sub",
                                          "Available · % change from start", "primary"), width=3),
                    ], className="mb-2"),

                    # ── Open trade summary bar ────────────────────────────
                    html.Div(id="trade-summary-bar",
                             style={"backgroundColor": "#0d1117",
                                    "border": "1px solid #1e2a3a",
                                    "borderRadius": "4px",
                                    "padding": "7px 14px",
                                    "fontSize": "12px",
                                    "color": "#aaa",
                                    "marginBottom": "8px",
                                    "fontFamily": "monospace"}),

                    # ── Open positions + scanner ──────────────────────────
                    dbc.Row([
                        dbc.Col([
                            dbc.Card([
                                dbc.CardHeader([
                                    html.Span("Open Positions", className="fw-bold"),
                                    dbc.Badge("0", id="badge-pos-count",
                                              color="info", className="ms-2"),
                                ]),
                                dbc.CardBody([
                                    html.Div(id="table-open-trades",
                                             style={"overflowX": "auto",
                                                    "maxHeight": "420px",
                                                    "overflowY": "auto"}),
                                ], className="p-1"),
                            ], className="shadow-sm"),
                        ], width=8),

                        dbc.Col([
                            dbc.Card([
                                dbc.CardHeader("🔍 Top Scanned Symbols"),
                                dbc.CardBody([
                                    html.Div(id="table-scanner",
                                             style={"overflowY": "auto",
                                                    "maxHeight": "420px"}),
                                ], className="p-1"),
                            ], className="shadow-sm"),
                        ], width=4),
                    ], className="mb-3"),

                    # ── Rejection Performance Tracker ─────────────────────
                    dbc.Row([
                        dbc.Col([
                            dbc.Card([
                                dbc.CardHeader([
                                    html.Span("Gate Rejection Analysis", className="fw-bold me-2"),
                                    dbc.Badge("", id="badge-rejection-status",
                                              color="secondary", className="ms-1"),
                                ]),
                                dbc.CardBody([
                                    html.Div(id="div-rejection-tracker",
                                             style={"fontSize": "12px",
                                                    "minHeight": "60px"}),
                                ], className="p-2"),
                            ], className="shadow-sm"),
                        ], width=12),
                    ], className="mb-3"),

                ], className="pt-2")]),  # end Tab Cockpit

                # ════════════════════════════════════════════════════════════
                # TAB 2 — PERFORMANCE
                # ════════════════════════════════════════════════════════════
                dbc.Tab(label="📊 Performance", tab_id="tab-perf",
                        label_style={"fontWeight": "bold"},
                        children=[html.Div([

                    # ── KPI cards ─────────────────────────────────────────
                    dbc.Row([
                        dbc.Col(_kpi_card("Total Capital",  "kpi-capital",      "$0.00",  "primary"),   width=2),
                        dbc.Col(_kpi_card("Session P&L",    "kpi-daily-pnl",    "$0.00",  "success"),   width=2),
                        dbc.Col(_kpi_card("Open Positions", "kpi-open",         "0",      "info"),      width=2),
                        dbc.Col(_kpi_card("Win Rate",       "kpi-winrate",      "0%",     "warning"),   width=2),
                        dbc.Col(_kpi_card("Total Trades",   "kpi-total-trades", "0",      "secondary"), width=2),
                        dbc.Col(_kpi_card("Portfolio Heat", "kpi-heat",         "0%",     "danger"),    width=2),
                    ], className="mb-3"),

                    # ── Equity curve — full width, taller ─────────────────
                    dbc.Row([
                        dbc.Col([
                            dbc.Card([
                                dbc.CardHeader([
                                    html.Span("Portfolio Equity Curve", className="fw-bold"),
                                    dbc.Select(
                                        id="select-history-mode",
                                        options=[
                                            {"label": "Paper", "value": "paper"},
                                            {"label": "Live",  "value": "live"},
                                            {"label": "Both",  "value": "both"},
                                        ],
                                        value="paper",
                                        className="ms-3 d-inline-block w-auto",
                                        size="sm",
                                    ),
                                ]),
                                dbc.CardBody([
                                    dcc.Graph(id="chart-equity",
                                              style={"height": "380px"},
                                              config={"displayModeBar": False}),
                                ], className="p-1"),
                            ], className="shadow-sm"),
                        ], width=12),
                    ], className="mb-3"),

                    # ── P&L distribution + Strategy performance ───────────
                    dbc.Row([
                        dbc.Col([
                            dbc.Card([
                                dbc.CardHeader("P&L Distribution (Last 100 Trades)"),
                                dbc.CardBody([
                                    dcc.Graph(id="chart-pnl-dist",
                                              style={"height": "260px"},
                                              config={"displayModeBar": False}),
                                ], className="p-1"),
                            ], className="shadow-sm"),
                        ], width=6),
                        dbc.Col([
                            dbc.Card([
                                dbc.CardHeader("Strategy Win Rates"),
                                dbc.CardBody([
                                    dcc.Graph(id="chart-strategy-perf",
                                              style={"height": "260px"},
                                              config={"displayModeBar": False}),
                                ], className="p-1"),
                            ], className="shadow-sm"),
                        ], width=6),
                    ], className="mb-3"),

                    # ── Session history + fees ────────────────────────────
                    dbc.Row([
                        dbc.Col(_session_panel(), width=12),
                    ], className="mb-3"),

                    # ── Trade history table ───────────────────────────────
                    dbc.Row([
                        dbc.Col([
                            dbc.Card([
                                dbc.CardHeader([
                                    html.Span("Recent Trade History", className="fw-bold"),
                                    html.Small(" (mode filter above applies here too)",
                                               className="text-muted ms-2",
                                               style={"fontSize": "10px"}),
                                ]),
                                dbc.CardBody([
                                    html.Div(id="table-trade-history",
                                             style={"overflowX": "auto",
                                                    "maxHeight": "320px",
                                                    "overflowY": "auto"}),
                                ], className="p-1"),
                            ], className="shadow-sm"),
                        ], width=12),
                    ], className="mb-3"),

                    # ── Trade Quality Analytics ───────────────────────────
                    dbc.Row([
                        dbc.Col(
                            _collapsible(
                                _trade_quality_panel_body(),
                                header_children=[
                                    html.Span("🔬 Trade Quality Analytics",
                                              className="fw-bold"),
                                    dbc.Badge("", id="badge-tq-trades",
                                              color="info", className="ms-2"),
                                    html.Small(
                                        " — by regime · by hour · by confidence",
                                        className="text-muted ms-2",
                                        style={"fontSize": "10px"}),
                                ],
                                toggle_id="btn-toggle-trade-quality",
                                collapse_id="collapse-trade-quality",
                                is_open=False),
                            width=12),
                    ], className="mb-3"),

                ], className="pt-2")]),  # end Tab Performance

                # ════════════════════════════════════════════════════════════
                # TAB 3 — INTELLIGENCE
                # ════════════════════════════════════════════════════════════
                dbc.Tab(label="🧠 Intelligence", tab_id="tab-intel",
                        label_style={"fontWeight": "bold"},
                        children=[html.Div([

                    # ── AI Hub + Sentiment side by side ───────────────────
                    dbc.Row([
                        dbc.Col(_ai_panel(),        width=6),
                        dbc.Col(_sentiment_panel(), width=6),
                    ], className="mb-3"),

                    # ── Intelligence Overseer (collapsible) ───────────────
                    dbc.Row([
                        dbc.Col([
                            dbc.Card([
                                dbc.CardHeader([
                                    html.Span("🔭 Intelligence Overseer",
                                              className="fw-bold"),
                                    dbc.Badge("", id="badge-overseer-healthy",
                                              color="success", className="ms-2"),
                                    dbc.Badge("", id="badge-overseer-issues",
                                              color="warning", className="ms-2"),
                                    html.Small(id="overseer-last-audit",
                                               className="text-muted ms-3",
                                               style={"fontSize": "10px"}),
                                    dbc.Button("▲ Collapse", id="btn-toggle-overseer",
                                               size="sm", color="link",
                                               className="ms-auto",
                                               style={"color": "#888", "fontSize": "11px"}),
                                ], className="d-flex align-items-center"),
                                dbc.Collapse(
                                    dbc.CardBody([
                                        html.Div(id="table-overseer",
                                                 style={"overflowX": "auto",
                                                        "maxHeight": "320px",
                                                        "overflowY": "auto",
                                                        "fontSize": "11px"}),
                                    ], className="p-1"),
                                    id="collapse-overseer", is_open=True,
                                ),
                            ], className="shadow-sm", style={"backgroundColor": "#16213e"}),
                        ], width=12),
                    ], className="mb-3"),

                    # ── Exploration Trades (collapsible) ──────────────────
                    dbc.Row([
                        dbc.Col(
                            _collapsible(_exploration_panel_body(),
                                         header_children=[
                                             html.Span("🔭 Exploration Trades Tracker",
                                                       className="fw-bold"),
                                             dbc.Badge("", id="badge-expl-count",
                                                       color="info", className="ms-2"),
                                             html.Small(
                                                 " — 40% of signals | 50% cap | full arc",
                                                 className="text-muted ms-2",
                                                 style={"fontSize": "10px"}),
                                         ],
                                         toggle_id="btn-toggle-exploration",
                                         collapse_id="collapse-exploration",
                                         is_open=True),
                            width=12),
                    ], className="mb-3"),

                    # ── Tailgate Learning Panel (collapsible) ────────────
                    dbc.Row([
                        dbc.Col(
                            _collapsible(
                                html.Div(id="div-tailgate-segments",
                                         style={"overflowX": "auto",
                                                "maxHeight": "320px",
                                                "overflowY": "auto",
                                                "fontSize": "11px"}),
                                header_children=[
                                    html.Span("📈 AI Profit Tailgate Learning",
                                              className="fw-bold"),
                                    dbc.Badge("", id="badge-tailgate-segments",
                                              color="info", className="ms-2"),
                                    html.Small(
                                        " — learned activation & trail per strategy/idea",
                                        className="text-muted ms-2",
                                        style={"fontSize": "10px"}),
                                ],
                                toggle_id="btn-toggle-tailgate",
                                collapse_id="collapse-tailgate",
                                is_open=True),
                            width=12),
                    ], className="mb-3"),

                    # ── A/B Shadow Mode (collapsible) ─────────────────────
                    dbc.Row([
                        dbc.Col(
                            _collapsible(_shadow_panel_body(),
                                         header_children=[
                                             html.Span("🔬 A/B Shadow Mode",
                                                       className="fw-bold"),
                                             dbc.Badge("INACTIVE",
                                                       id="badge-shadow-status",
                                                       color="secondary",
                                                       className="ms-2"),
                                             dbc.Badge("Auto-Apply ON",
                                                       id="badge-shadow-auto",
                                                       color="success",
                                                       className="ms-2"),
                                         ],
                                         toggle_id="btn-toggle-shadow",
                                         collapse_id="collapse-shadow",
                                         is_open=False),
                            width=12),
                    ], className="mb-3"),

                    # ── Profit Intelligence Dashboard ─────────────────────
                    dbc.Row([
                        # Strategy Coroner
                        dbc.Col([
                            dbc.Card([
                                dbc.CardHeader([
                                    html.Span("⚰ Strategy Coroner", className="fw-bold"),
                                    dbc.Badge("", id="badge-coroner-suspended",
                                              color="danger", className="ms-2"),
                                ]),
                                dbc.CardBody([
                                    html.Div(id="div-coroner-status",
                                             style={"fontSize": "11px"}),
                                ], className="p-2"),
                            ], className="shadow-sm h-100",
                               style={"backgroundColor": "#16213e"}),
                        ], width=4),

                        # Debate Council
                        dbc.Col([
                            dbc.Card([
                                dbc.CardHeader([
                                    html.Span("⚖ Debate Council", className="fw-bold"),
                                    dbc.Badge("", id="badge-debate-rate",
                                              color="info", className="ms-2"),
                                ]),
                                dbc.CardBody([
                                    html.Div(id="div-debate-status",
                                             style={"fontSize": "11px"}),
                                ], className="p-2"),
                            ], className="shadow-sm h-100",
                               style={"backgroundColor": "#16213e"}),
                        ], width=4),

                        # Trade DNA
                        dbc.Col([
                            dbc.Card([
                                dbc.CardHeader([
                                    html.Span("🧬 Trade DNA", className="fw-bold"),
                                    dbc.Badge("", id="badge-dna-rate",
                                              color="success", className="ms-2"),
                                ]),
                                dbc.CardBody([
                                    html.Div(id="div-dna-status",
                                             style={"fontSize": "11px"}),
                                ], className="p-2"),
                            ], className="shadow-sm h-100",
                               style={"backgroundColor": "#16213e"}),
                        ], width=4),
                    ], className="mb-3"),

                    dbc.Row([
                        # Bounce-Back Intelligence
                        dbc.Col([
                            dbc.Card([
                                dbc.CardHeader([
                                    html.Span("🎯 Bounce-Back Intelligence",
                                              className="fw-bold"),
                                    dbc.Badge("", id="badge-bounce-triggered",
                                              color="warning", className="ms-2"),
                                ]),
                                dbc.CardBody([
                                    html.Div(id="div-bounce-status",
                                             style={"fontSize": "11px"}),
                                ], className="p-2"),
                            ], className="shadow-sm h-100",
                               style={"backgroundColor": "#16213e"}),
                        ], width=6),

                        # Exit Timing
                        dbc.Col([
                            dbc.Card([
                                dbc.CardHeader([
                                    html.Span("⏱ Exit Timing Reversal",
                                              className="fw-bold"),
                                    dbc.Badge("ACTIVE", id="badge-exit-timing",
                                              color="success", className="ms-2"),
                                ]),
                                dbc.CardBody([
                                    html.Div(id="div-exit-timing-status",
                                             style={"fontSize": "11px"}),
                                ], className="p-2"),
                            ], className="shadow-sm h-100",
                               style={"backgroundColor": "#16213e"}),
                        ], width=6),
                    ], className="mb-3"),

                    # ── Funding Rate Intelligence ─────────────────────────
                    dbc.Row([
                        dbc.Col([
                            dbc.Card([
                                dbc.CardHeader([
                                    html.Span("💰 Funding Rate Intelligence",
                                              className="fw-bold"),
                                    dbc.Badge("", id="badge-funding-market",
                                              color="info", className="ms-2"),
                                    html.Small(
                                        " — fade over-leveraged side | pre-payment urgency",
                                        className="text-muted ms-2",
                                        style={"fontSize": "10px"}),
                                ]),
                                dbc.CardBody([
                                    html.Div(id="div-funding-intelligence",
                                             style={"fontSize": "11px",
                                                    "maxHeight": "220px",
                                                    "overflowY": "auto"}),
                                ], className="p-2"),
                            ], className="shadow-sm",
                               style={"backgroundColor": "#16213e"}),
                        ], width=12),
                    ], className="mb-3"),

                    # ── E1: Epistemic Health Monitor ──────────────────────
                    dbc.Row([
                        dbc.Col([
                            dbc.Card([
                                dbc.CardHeader([
                                    html.Span("🧬 Epistemic Health Monitor",
                                              className="fw-bold"),
                                    dbc.Badge("", id="badge-immune-flags",
                                              color="danger", className="ms-2"),
                                ]),
                                dbc.CardBody([
                                    html.Div(id="div-epistemic-health",
                                             style={"fontSize": "11px",
                                                    "maxHeight": "200px",
                                                    "overflowY": "auto"}),
                                ], className="p-2"),
                            ], className="shadow-sm",
                               style={"backgroundColor": "#16213e"}),
                        ], width=6),

                        # ── E2: Strategy Graveyard ─────────────────────────
                        dbc.Col([
                            dbc.Card([
                                dbc.CardHeader([
                                    html.Span("⚰ Strategy Graveyard",
                                              className="fw-bold"),
                                    dbc.Badge("", id="badge-suspended-count",
                                              color="secondary", className="ms-2"),
                                ]),
                                dbc.CardBody([
                                    html.Div(id="div-strategy-graveyard",
                                             style={"fontSize": "11px",
                                                    "maxHeight": "200px",
                                                    "overflowY": "auto"}),
                                ], className="p-2"),
                            ], className="shadow-sm",
                               style={"backgroundColor": "#16213e"}),
                        ], width=6),
                    ], className="mb-3"),

                    # ── E3: Civilization Constitution ──────────────────────
                    dbc.Row([
                        dbc.Col([
                            dbc.Card([
                                dbc.CardHeader([
                                    html.Span("📜 Civilization Constitution",
                                              className="fw-bold"),
                                    dbc.Badge("", id="badge-doctrine-status",
                                              color="success", className="ms-2"),
                                ]),
                                dbc.CardBody([
                                    html.Div(id="div-constitution-panel",
                                             style={"fontSize": "11px",
                                                    "maxHeight": "200px",
                                                    "overflowY": "auto"}),
                                ], className="p-2"),
                            ], className="shadow-sm",
                               style={"backgroundColor": "#16213e"}),
                        ], width=12),
                    ], className="mb-3"),

                    # ── E4: Experimental Idea Intelligence ─────────────────
                    dbc.Row([
                        dbc.Col([
                            dbc.Card([
                                dbc.CardHeader([
                                    html.Span("🧪 Experimental Idea Intelligence",
                                              className="fw-bold"),
                                    dbc.Badge("", id="badge-idea-intel-top",
                                              color="success", className="ms-2"),
                                    dbc.Badge("", id="badge-idea-intel-suspended",
                                              color="warning", className="ms-2"),
                                    html.Small(" Thompson Sampling · adaptive budget",
                                               className="text-muted ms-2",
                                               style={"fontSize": "10px"}),
                                ]),
                                dbc.CardBody([
                                    html.Div(id="div-idea-intelligence",
                                             style={"fontSize": "11px",
                                                    "maxHeight": "320px",
                                                    "overflowY": "auto"}),
                                ], className="p-2"),
                            ], className="shadow-sm",
                               style={"backgroundColor": "#16213e"}),
                        ], width=12),
                    ], className="mb-3"),

                ], className="pt-2")]),  # end Tab Intelligence

                # ════════════════════════════════════════════════════════════
                # TAB 4 — SYSTEM
                # ════════════════════════════════════════════════════════════
                dbc.Tab(label="⚙ System", tab_id="tab-system",
                        label_style={"fontWeight": "bold"},
                        children=[html.Div([

                    # ── Risk Manager ──────────────────────────────────────
                    dbc.Row([
                        dbc.Col(_risk_panel(), width=6),
                        dbc.Col([
                            dbc.Card([
                                dbc.CardHeader("ℹ Bot Info"),
                                dbc.CardBody([
                                    html.Small([
                                        html.Span("Mode: ", className="text-muted"),
                                        html.Span(id="info-mode",
                                                  className="text-light me-3"),
                                        html.Br(),
                                        html.Span("Session fees paid: ",
                                                  className="text-muted"),
                                        html.Span(id="info-session-fees",
                                                  style={"color": "#ff8888"}),
                                        html.Br(),
                                        html.Span("All-time fees: ",
                                                  className="text-muted"),
                                        html.Span(id="info-alltime-fees",
                                                  style={"color": "#ff8888"}),
                                    ], style={"fontSize": "12px",
                                              "lineHeight": "2"}),
                                ], className="p-3"),
                            ], className="shadow-sm h-100",
                               style={"backgroundColor": "#16213e"}),
                        ], width=6),
                    ], className="mb-3"),

                    # ── Backtest / Parameter Sweep (collapsible) ──────────
                    dbc.Row([
                        dbc.Col(
                            _collapsible(_backtest_panel_body(),
                                         header_children=[
                                             html.Span(
                                                 "🔁 Parameter Sweep (Distributed Backtesting)",
                                                 className="fw-bold"),
                                             dbc.Badge("IDLE",
                                                       id="badge-sweep-status",
                                                       color="secondary",
                                                       className="ms-2"),
                                         ],
                                         toggle_id="btn-toggle-backtest",
                                         collapse_id="collapse-backtest",
                                         is_open=False),
                            width=12),
                    ], className="mb-3"),

                    # ── Gate Rejection Audit ──────────────────────────────
                    dbc.Row([
                        dbc.Col([
                            dbc.Card([
                                dbc.CardHeader([
                                    html.Span("🚦 Gate Rejection Audit",
                                              className="fw-bold"),
                                    dbc.Badge("", id="badge-reject-pass-rate",
                                              color="info", className="ms-2"),
                                    html.Small(
                                        " — cold-start mode active when trades < 200",
                                        className="text-muted ms-2",
                                        style={"fontSize": "10px"}),
                                ]),
                                dbc.CardBody([
                                    html.Div(id="div-gate-rejection-audit",
                                             style={"fontSize": "11px",
                                                    "maxHeight": "220px",
                                                    "overflowY": "auto"}),
                                ], className="p-2"),
                            ], className="shadow-sm",
                               style={"backgroundColor": "#16213e"}),
                        ], width=12),
                    ], className="mb-3"),

                    # ── System Log ────────────────────────────────────────
                    dbc.Row([
                        dbc.Col([
                            dbc.Card([
                                dbc.CardHeader("📋 System Log (last 50 lines)"),
                                dbc.CardBody([
                                    html.Pre(id="log-tail",
                                             style={
                                                 "fontSize": "11px",
                                                 "backgroundColor": "#111",
                                                 "color": "#0f0",
                                                 "padding": "8px",
                                                 "maxHeight": "300px",
                                                 "overflowY": "auto",
                                                 "borderRadius": "4px",
                                             }),
                                ], className="p-1"),
                            ], className="shadow-sm"),
                        ], width=12),
                    ], className="mb-3"),

                ], className="pt-2")]),  # end Tab System

                # ── Tab 5: AI Civilization (optional layer) ─────────────────
                _try_build_civilization_tab(),

            ], id="main-tabs", active_tab="tab-cockpit",
               className="mb-0",
               style={"borderBottom": "1px solid #1e2a3a"}),

        ], fluid=True),

        # ── Hidden stores ─────────────────────────────────────────────────
        dcc.Store(id="store-bot-state", storage_type="memory"),
        dcc.Store(id="store-capital",   storage_type="memory"),
    ], style={"backgroundColor": "#1a1a2e", "minHeight": "100vh",
              "fontFamily": "monospace"})


# ── Helper components ────────────────────────────────────────────────────────

def _kpi_card(label: str, element_id: str, default: str, color: str) -> dbc.Card:
    return dbc.Card([
        dbc.CardBody([
            html.P(label, className="text-muted mb-1", style={"fontSize": "11px"}),
            html.H5(default, id=element_id,
                    className=f"text-{color} mb-0 fw-bold"),
        ], className="p-2 text-center"),
    ], className="shadow-sm", style={"backgroundColor": "#16213e"})


def _pnl_card(label: str, value_id: str, sub_id: str,
              subtitle: str, color: str) -> dbc.Card:
    """Cockpit P&L strip card — shows a key P&L number with a sub-label."""
    return dbc.Card([
        dbc.CardBody([
            html.P(label, className="text-muted mb-1",
                   style={"fontSize": "11px", "textTransform": "uppercase",
                          "letterSpacing": "0.05em"}),
            html.H4("$0.00", id=value_id,
                    className=f"text-{color} mb-0 fw-bold"),
            html.Small(subtitle, id=sub_id,
                       className="text-muted",
                       style={"fontSize": "10px"}),
        ], className="p-2 text-center"),
    ], className="shadow-sm", style={"backgroundColor": "#16213e"})


def _collapsible(body_content, header_children: list,
                 toggle_id: str, collapse_id: str,
                 is_open: bool = True) -> dbc.Card:
    """Generic collapsible card — header + toggle button + collapsible body."""
    return dbc.Card([
        dbc.CardHeader(
            html.Div([
                *header_children,
                dbc.Button("▲ Collapse" if is_open else "▼ Expand",
                           id=toggle_id, size="sm", color="link",
                           className="ms-auto",
                           style={"color": "#888", "fontSize": "11px"}),
            ], className="d-flex align-items-center w-100"),
        ),
        dbc.Collapse(
            dbc.CardBody(body_content, className="py-2"),
            id=collapse_id, is_open=is_open,
        ),
    ], className="shadow-sm", style={"backgroundColor": "#16213e"})


def _control_panel() -> dbc.Card:
    return dbc.Card([
        dbc.CardBody([
            dbc.Row([
                dbc.Col([
                    dbc.InputGroup([
                        dbc.InputGroupText("Capital $", style={"fontSize": "11px"}),
                        dbc.Input(id="input-capital", type="number",
                                  placeholder="1000", value=1000, min=10,
                                  debounce=True),
                        dbc.Button("Set", id="btn-set-capital",
                                   color="secondary", size="sm"),
                    ], size="sm"),
                ], width=2),

                dbc.Col([
                    dbc.InputGroup([
                        dbc.InputGroupText("Max trades", style={"fontSize": "11px"}),
                        dbc.Input(id="input-max-trades", type="number",
                                  placeholder="10",
                                  value=_cfg.get("trading.max_concurrent_trades", 10),
                                  min=1, max=200,
                                  debounce=True, style={"width": "55px"}),
                        dbc.InputGroupText("Min", style={"fontSize": "11px"}),
                        dbc.Input(id="input-min-trades", type="number",
                                  placeholder="3",
                                  value=_cfg.get("trading.min_concurrent_trades", 3),
                                  min=1, max=50,
                                  debounce=True, style={"width": "45px"}),
                        dbc.Button("⚡ Apply", id="btn-apply-limits",
                                   color="info", size="sm",
                                   title="Apply capacity limits"),
                    ], size="sm"),
                ], width=3),

                dbc.Col([
                    dbc.InputGroup([
                        dbc.InputGroupText("Mode", style={"fontSize": "11px"}),
                        dbc.Select(
                            id="select-mode",
                            options=[
                                {"label": "Paper Trading", "value": "paper"},
                                {"label": "Live Trading",  "value": "live"},
                            ],
                            value="paper",
                        ),
                    ], size="sm"),
                ], width=2),

                dbc.Col([
                    dbc.ButtonGroup([
                        dbc.Button("▶ Start Trades", id="btn-start",
                                   color="success", size="sm"),
                        dbc.Button("⏹ Stop Trades",  id="btn-stop",
                                   color="warning", size="sm"),
                        dbc.Button("🚨 Emergency",   id="btn-emergency",
                                   color="danger",  size="sm"),
                    ]),
                ], width=2),

                dbc.Col([
                    dbc.Button("🧠 Retrain",    id="btn-retrain",
                               color="info",      size="sm", className="me-1"),
                    dbc.Button("📊 Scan",       id="btn-scan",
                               color="secondary", size="sm", className="me-1"),
                    dbc.Button("🔁 Quick",      id="btn-backtest-quick",
                               color="primary",   size="sm", className="me-1"),
                    dbc.Button("🔁 Full",       id="btn-backtest-full",
                               color="warning",   size="sm"),
                ], width=2),

                # ── Civilization control toggle ──────────────────────────────
                # When OFF: live trades use bot-only logic (civ veto/sizing
                # authority pinned to 0 for live modes).
                # When ON:  civilization gets full sovereignty over live with
                # real money — sizing, SL/TP, veto, exit decisions all blend
                # in civ's world-model recommendation. Persisted in
                # storage/ai_civilization/control_mode.json.
                dbc.Col([
                    dbc.Button(
                        "🏛 Civ Control: OFF",
                        id="btn-civ-live-toggle",
                        color="dark", size="sm", outline=True,
                        title=("Toggle full AI Civilization sovereignty over "
                               "LIVE trades (real money). Off = bot-only logic; "
                               "On = sizing/SL/TP/veto/exit blended with civ "
                               "world-model. Paper mode is always civ-controlled."),
                    ),
                ], width=1),

                dbc.Col([html.Div(id="status-toast")], width=1),
            ], align="center"),
        ], className="py-2"),
    ], className="shadow-sm", style={"backgroundColor": "#16213e"})


def _ai_panel() -> dbc.Card:
    return dbc.Card([
        dbc.CardHeader("🧠 AI Intelligence Hub"),
        dbc.CardBody([
            dbc.Row([
                dbc.Col([
                    html.P("LSTM/BiLSTM", className="mb-0 text-muted",
                           style={"fontSize": "10px"}),
                    dbc.Progress(id="progress-lstm", value=0, striped=True,
                                 color="info", label="",
                                 style={"height": "13px"}),
                ], width=12, className="mb-1"),
                dbc.Col([
                    html.P("CNN-BiLSTM", className="mb-0 text-muted",
                           style={"fontSize": "10px"}),
                    dbc.Progress(id="progress-cnn", value=0, striped=True,
                                 color="primary", label="",
                                 style={"height": "13px"}),
                ], width=12, className="mb-1"),
                dbc.Col([
                    html.P("Tree Ensemble", className="mb-0 text-muted",
                           style={"fontSize": "10px"}),
                    dbc.Progress(id="progress-tree", value=0, striped=True,
                                 color="success", label="",
                                 style={"height": "13px"}),
                ], width=12, className="mb-1"),
                dbc.Col([
                    html.P("RL Agents (PPO/DQN)", className="mb-0 text-muted",
                           style={"fontSize": "10px"}),
                    dbc.Progress(id="progress-rl", value=0, striped=True,
                                 color="warning", label="",
                                 style={"height": "13px"}),
                ], width=12, className="mb-1"),
            ]),
            html.Hr(className="my-1"),
            html.P("Meta-AI Systems", className="text-muted mb-1",
                   style={"fontSize": "10px", "fontWeight": "bold"}),
            html.Div(id="ai-meta-badges", className="mb-1",
                     style={"lineHeight": "1.8"}),
            html.Hr(className="my-1"),
            html.P("Intelligence Pipeline", className="text-muted mb-1",
                   style={"fontSize": "10px", "fontWeight": "bold"}),
            html.Div(id="ai-pipeline-badges", className="mb-1",
                     style={"lineHeight": "1.8"}),
            html.Hr(className="my-1"),
            html.P("Last Signal Vote Breakdown", className="text-muted mb-1",
                   style={"fontSize": "10px", "fontWeight": "bold"}),
            html.Div(id="ai-model-votes", className="mb-1",
                     style={"fontSize": "10px", "lineHeight": "1.6"}),
            html.Hr(className="my-1"),
            dbc.Row([
                dbc.Col([
                    html.Small("Retrain:", className="text-muted"),
                    html.Span(id="ai-last-retrain", className="ms-1 text-light",
                              style={"fontSize": "10px"}),
                ], width=12),
                dbc.Col([
                    html.Small("Records:", className="text-muted"),
                    html.Span(id="ai-trade-records", className="ms-1 text-info",
                              style={"fontSize": "10px"}),
                ], width=12),
                dbc.Col([
                    html.Small("Lev:", className="text-muted"),
                    html.Span(id="ai-leverage", className="ms-1 text-warning",
                              style={"fontSize": "10px"}),
                ], width=6),
                dbc.Col([
                    html.Small("Regime:", className="text-muted"),
                    html.Span(id="ai-regime", className="ms-1 text-info",
                              style={"fontSize": "10px"}),
                ], width=6),
            ]),
        ], className="p-2"),
    ], className="shadow-sm h-100", style={"backgroundColor": "#16213e"})


def _sentiment_panel() -> dbc.Card:
    return dbc.Card([
        dbc.CardHeader("📰 Sentiment"),
        dbc.CardBody([
            dbc.Row([
                dbc.Col([
                    html.P("Fear & Greed", className="mb-1 text-muted",
                           style={"fontSize": "11px"}),
                    dbc.Progress(id="progress-fg", value=50, striped=False,
                                 label="50 - Neutral",
                                 color="warning", style={"height": "20px"}),
                ], width=12, className="mb-2"),
                dbc.Col([
                    html.P("News Sentiment", className="mb-1 text-muted",
                           style={"fontSize": "11px"}),
                    dbc.Progress(id="progress-news", value=50, striped=True,
                                 label="Neutral", color="info",
                                 style={"height": "16px"}),
                ], width=12, className="mb-2"),
                dbc.Col([
                    html.P("Social Sentiment", className="mb-1 text-muted",
                           style={"fontSize": "11px"}),
                    dbc.Progress(id="progress-social", value=50, striped=True,
                                 label="Neutral", color="primary",
                                 style={"height": "16px"}),
                ], width=12, className="mb-2"),
                dbc.Col([
                    html.P("Macro Score", className="mb-1 text-muted",
                           style={"fontSize": "11px"}),
                    dbc.Progress(id="progress-macro", value=50, striped=True,
                                 label="Neutral", color="success",
                                 style={"height": "16px"}),
                ], width=12, className="mb-2"),
            ]),
            html.Hr(className="my-2"),
            dbc.Row([
                dbc.Col([
                    html.Small("BTC Dom:", className="text-muted"),
                    html.Span(id="sent-btc-dom", className="ms-2 text-light",
                              style={"fontSize": "11px"}),
                ], width=6),
                dbc.Col([
                    html.Small("Avg Funding:", className="text-muted"),
                    html.Span(id="sent-funding", className="ms-2 text-light",
                              style={"fontSize": "11px"}),
                ], width=6),
                dbc.Col([
                    html.Small("OI Trend:", className="text-muted"),
                    html.Span(id="sent-oi", className="ms-2 text-light",
                              style={"fontSize": "11px"}),
                ], width=6),
                dbc.Col([
                    html.Small("Social Mom:", className="text-muted"),
                    html.Span(id="sent-mom", className="ms-2 text-light",
                              style={"fontSize": "11px"}),
                ], width=6),
            ]),
        ], className="p-2"),
    ], className="shadow-sm h-100", style={"backgroundColor": "#16213e"})


def _risk_panel() -> dbc.Card:
    return dbc.Card([
        dbc.CardHeader("⚖️ Risk Manager"),
        dbc.CardBody([
            dbc.Row([
                dbc.Col([
                    html.P("Portfolio Heat", className="mb-1 text-muted",
                           style={"fontSize": "11px"}),
                    dbc.Progress(id="progress-heat", value=0, striped=True,
                                 label="0%", color="danger",
                                 style={"height": "20px"}),
                ], width=12, className="mb-2"),
                dbc.Col([
                    html.P("Daily Loss Used", className="mb-1 text-muted",
                           style={"fontSize": "11px"}),
                    dbc.Progress(id="progress-daily-loss", value=0, striped=True,
                                 label="0%", color="warning",
                                 style={"height": "16px"}),
                ], width=12, className="mb-2"),
            ]),
            html.Hr(className="my-2"),
            dbc.Row([
                dbc.Col([
                    html.Small("Kill Switch:", className="text-muted"),
                    dbc.Badge("INACTIVE", id="badge-kill",
                              color="success", className="ms-2"),
                ], width=12, className="mb-1"),
                dbc.Col([
                    html.Small("Open Pos:", className="text-muted"),
                    html.Span(id="risk-open-pos", className="ms-2 text-light",
                              style={"fontSize": "12px"}),
                ], width=6),
                dbc.Col([
                    html.Small("At Risk:", className="text-muted"),
                    html.Span(id="risk-at-risk", className="ms-2 text-warning",
                              style={"fontSize": "12px"}),
                ], width=6),
                dbc.Col([
                    html.Small("Free Cap:", className="text-muted"),
                    html.Span(id="risk-free-cap", className="ms-2 text-success",
                              style={"fontSize": "12px"}),
                ], width=6),
                dbc.Col([
                    html.Small("Daily PnL:", className="text-muted"),
                    html.Span(id="risk-daily-pnl", className="ms-2 text-info",
                              style={"fontSize": "12px"}),
                ], width=6),
            ]),
        ], className="p-2"),
    ], className="shadow-sm h-100", style={"backgroundColor": "#16213e"})


def _session_panel() -> dbc.Card:
    return dbc.Card([
        dbc.CardHeader([
            html.Span("📅 Session History & Fee Breakdown", className="fw-bold"),
            dbc.Badge("", id="badge-session-count", color="info", className="ms-2"),
        ]),
        dbc.CardBody([
            dbc.Row([
                dbc.Col([
                    dbc.Row([
                        dbc.Col([
                            html.P("This Session P&L", className="text-muted mb-1",
                                   style={"fontSize": "11px"}),
                            html.H5(id="kpi-session-pnl", children="$0.00",
                                    className="text-success fw-bold mb-0"),
                        ], width=3),
                        dbc.Col([
                            html.P("This Session Fees", className="text-muted mb-1",
                                   style={"fontSize": "11px"}),
                            html.H5(id="kpi-session-fees", children="$0.00",
                                    className="fw-bold mb-0",
                                    style={"color": "#ff8888"}),
                        ], width=3),
                        dbc.Col([
                            html.P("All-time Net P&L", className="text-muted mb-1",
                                   style={"fontSize": "11px"}),
                            html.H5(id="kpi-alltime-pnl", children="$0.00",
                                    className="fw-bold mb-0"),
                        ], width=3),
                        dbc.Col([
                            html.P("All-time Fees Paid", className="text-muted mb-1",
                                   style={"fontSize": "11px"}),
                            html.H5(id="kpi-alltime-fees", children="$0.00",
                                    className="fw-bold mb-0",
                                    style={"color": "#ff8888"}),
                        ], width=3),
                    ], className="mb-3"),
                ], width=12),
            ]),
            html.Div(id="table-session-history",
                     style={"overflowX": "auto", "maxHeight": "200px",
                            "overflowY": "auto", "fontSize": "11px"}),
        ], className="py-2"),
    ], className="shadow-sm", style={"backgroundColor": "#16213e"})


# ── Panel body helpers (content only, used by _collapsible) ──────────────────

def _exploration_panel_body():
    """Body content for Exploration Trades tracker (used inside _collapsible)."""
    return [
        dbc.Row([
            dbc.Col([
                html.P("Exploration Wins", className="text-muted mb-1",
                       style={"fontSize": "11px"}),
                html.H5(id="expl-wins", children="0 / 0",
                        className="text-success fw-bold mb-0"),
            ], width=2),
            dbc.Col([
                html.P("Win Rate", className="text-muted mb-1",
                       style={"fontSize": "11px"}),
                html.H5(id="expl-winrate", children="0%",
                        className="text-warning fw-bold mb-0"),
            ], width=2),
            dbc.Col([
                html.P("Avg P&L per Trade", className="text-muted mb-1",
                       style={"fontSize": "11px"}),
                html.H5(id="expl-avg-pnl", children="$0.00",
                        className="fw-bold mb-0"),
            ], width=2),
            dbc.Col([
                html.P("Total Exploration P&L", className="text-muted mb-1",
                       style={"fontSize": "11px"}),
                html.H5(id="expl-total-pnl", children="$0.00",
                        className="fw-bold mb-0"),
            ], width=2),
            dbc.Col([
                html.P("Avg Hold Duration", className="text-muted mb-1",
                       style={"fontSize": "11px"}),
                html.H5(id="expl-avg-dur", children="—",
                        className="text-info fw-bold mb-0"),
            ], width=2),
            dbc.Col([
                html.P("vs Standard Trades", className="text-muted mb-1",
                       style={"fontSize": "11px"}),
                html.H5(id="expl-vs-standard", children="—",
                        className="fw-bold mb-0"),
            ], width=2),
        ], className="mb-3"),
        html.Div(id="table-exploration-trades",
                 style={"overflowX": "auto", "maxHeight": "200px",
                        "overflowY": "auto", "fontSize": "11px"}),
    ]


def _shadow_panel_body():
    """Body content for A/B Shadow Mode panel."""
    return [
        dbc.Row([
            dbc.Col([
                html.Small("Experiment Type", className="text-muted"),
                dbc.Select(id="select-shadow-type", size="sm", value="confidence",
                           options=[
                               {"label": "Higher Confidence Threshold",
                                "value": "confidence"},
                               {"label": "Entropy Gate (ordered only)",
                                "value": "entropy"},
                               {"label": "Regime Filter (trend only)",
                                "value": "regime"},
                               {"label": "Confidence + Entropy combined",
                                "value": "combined"},
                           ]),
            ], width=3),
            dbc.Col([
                html.Small("B Threshold / Value", className="text-muted"),
                dbc.Input(id="input-shadow-param", type="number",
                          value=65.0, min=50, max=95, step=0.5, size="sm"),
            ], width=2),
            dbc.Col([
                html.Small(" "),
                html.Div([
                    dbc.Button("▶ Start A/B", id="btn-shadow-start",
                               color="info", size="sm", className="me-1"),
                    dbc.Button("⏹ Stop", id="btn-shadow-stop",
                               color="secondary", size="sm", className="me-1"),
                    dbc.Button("✅ Apply B", id="btn-shadow-apply",
                               color="success", size="sm"),
                ]),
            ], width=3),
            dbc.Col([
                html.Small("Auto-apply when B wins", className="text-muted"),
                dbc.Switch(id="switch-shadow-auto", value=True, label=""),
            ], width=2),
            dbc.Col([html.Div(id="shadow-action-toast")], width=2),
        ], className="mb-2", align="end"),
        dbc.Row([
            dbc.Col([
                html.Div(id="shadow-results-display",
                         style={"fontSize": "12px", "color": "#aaa"}),
            ], width=12),
        ]),
    ]


def _trade_quality_panel_body():
    """Body for Trade Quality Analytics — regime / hour / confidence breakdowns."""
    return [
        dbc.Row([
            # Regime breakdown
            dbc.Col([
                html.Small("By Regime", className="text-muted fw-bold"),
                html.Div(id="div-tq-regime",
                         style={"fontSize": "11px", "marginTop": "4px"}),
            ], width=4),
            # Confidence band breakdown
            dbc.Col([
                html.Small("By Confidence Band", className="text-muted fw-bold"),
                html.Div(id="div-tq-confidence",
                         style={"fontSize": "11px", "marginTop": "4px"}),
            ], width=4),
            # Time-of-day breakdown
            dbc.Col([
                html.Small("By UTC Hour (top 8)", className="text-muted fw-bold"),
                html.Div(id="div-tq-hour",
                         style={"fontSize": "11px", "marginTop": "4px"}),
            ], width=4),
        ]),
    ]


def _backtest_panel_body():
    """Body content for Parameter Sweep / Backtesting panel."""
    return [
        dbc.Row([
            dbc.Col([
                html.Div(id="backtest-results-display",
                         style={"fontSize": "12px", "color": "#aaa"},
                         children="Quick: 5 symbols × 24 params × 15 days  |  "
                                  "Full: 5 symbols × 140 params × 60 days + walk-forward OOS"),
            ], width=12),
        ], className="mb-2"),
        dbc.Row([
            dbc.Col([
                dcc.Graph(
                    id="chart-backtest-equity",
                    style={"height": "220px"},
                    config={"displayModeBar": False},
                    figure={"data": [], "layout": {
                        "paper_bgcolor": "#0d1117",
                        "plot_bgcolor":  "#0d1117",
                        "font":          {"color": "#aaa", "size": 10},
                        "margin":        {"l": 40, "r": 10, "t": 20, "b": 30},
                        "xaxis":         {"showgrid": False},
                        "yaxis":         {"showgrid": True,
                                          "gridcolor": "#1e2a3a"},
                        "annotations": [{"text": "Run a sweep to see equity curves",
                                         "xref": "paper", "yref": "paper",
                                         "x": 0.5, "y": 0.5,
                                         "showarrow": False,
                                         "font": {"color": "#444", "size": 12}}],
                    }},
                ),
            ], width=12),
        ], className="mb-2"),
        html.Div(id="backtest-action-toast"),
    ]


def _try_build_civilization_tab():
    """
    Best-effort import of the AI Civilization tab. If the civilization layer
    is not available (or errors during import), returns an empty placeholder
    so the rest of the dashboard renders unaffected.
    """
    try:
        from ai_civilization.dashboard import build_civilization_tab
        return build_civilization_tab()
    except Exception as _civ_err:
        return dbc.Tab(
            label="🏛 Civilization",
            tab_id="tab-civilization",
            children=[
                html.Div(f"AI Civilization tab unavailable: {_civ_err}",
                         style={"padding": "16px", "color": "#888",
                                "fontSize": "12px"})
            ],
        )
