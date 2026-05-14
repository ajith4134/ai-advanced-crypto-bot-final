"""
AI Civilization tab — single Dash layout function.

Sections:
  1. Header strip:       mode badge | uncertainty | demote | kill switch
  2. Trust Graduation Gate:  4 stage buttons + criteria checklist
  3. World Model:        regime / liquidity / fear-greed / awareness
  4. Meta-Council Board: 4 council cards
  5. Top Genomes + Top Agents
  6. Hypotheses
  7. Memory + Reflection + Council stats
"""
import dash_bootstrap_components as dbc
from dash import html, dcc


def build_civilization_tab():
    """Returns the dbc.Tab for AI Civilization."""
    return dbc.Tab(
        label="🏛 Civilization",
        tab_id="tab-civilization",
        children=[
            html.Div([
                # Local interval just for civilization refresh (every 4s)
                dcc.Interval(id="civ-interval", interval=3_000, n_intervals=0),

                # ── 1. Header strip ────────────────────────────────────────
                dbc.Row([
                    dbc.Col(html.Div([
                        html.Span("Civilization mode: ",
                                  style={"color": "#888", "fontSize": "12px"}),
                        html.Span(id="civ-mode-badge", children="—",
                                  style={"fontWeight": "bold",
                                         "color": "#0ff", "fontSize": "14px"}),
                    ]), width=3),
                    dbc.Col(html.Div([
                        html.Span("Uncertainty: ",
                                  style={"color": "#888", "fontSize": "12px"}),
                        html.Span(id="civ-uncertainty",
                                  children="—",
                                  style={"fontWeight": "bold",
                                         "color": "#fc0", "fontSize": "14px"}),
                    ]), width=3),
                    dbc.Col(html.Div([
                        html.Span("Recommendation: ",
                                  style={"color": "#888", "fontSize": "12px"}),
                        html.Span(id="civ-recommendation",
                                  children="—",
                                  style={"fontWeight": "bold",
                                         "color": "#0f0", "fontSize": "14px"}),
                    ]), width=3),
                    dbc.Col([
                        dbc.ButtonGroup([
                            dbc.Button("Demote 1 stage", id="civ-btn-demote",
                                       size="sm", color="warning", outline=True),
                            dbc.Button("KILL CIVILIZATION", id="civ-btn-kill",
                                       size="sm", color="danger"),
                        ], size="sm"),
                    ], width=3, className="text-end"),
                ], className="g-2 mb-2 mt-1"),

                html.Div(id="civ-action-feedback",
                         style={"minHeight": "16px", "color": "#fa0",
                                "fontSize": "11px"}),

                # ── 2. Trust Graduation Gate ──────────────────────────────
                dbc.Card([
                    dbc.CardHeader([
                        html.Span("Trust Graduation Gate ",
                                  style={"fontWeight": "bold"}),
                        html.Span("(staged promotion buttons)",
                                  style={"color": "#888", "fontSize": "11px"}),
                    ]),
                    dbc.CardBody(html.Div(id="civ-gate-panel"),
                                 className="p-2"),
                ], className="mb-3"),

                # ── 2b. Promotion progress bar ────────────────────────────
                dbc.Card([
                    dbc.CardHeader([
                        html.Span("Promotion Progress ",
                                  style={"fontWeight": "bold"}),
                        html.Span("(toward live_stage_1)",
                                  style={"color": "#888", "fontSize": "11px"}),
                    ]),
                    dbc.CardBody(html.Div(id="civ-promotion-progress"),
                                 className="p-2"),
                ], className="mb-3"),

                # ── 2c. Civilization contribution ─────────────────────────
                dbc.Card([
                    dbc.CardHeader([
                        html.Span("Civilization Contribution ",
                                  style={"fontWeight": "bold"}),
                        html.Span("(how often civ changes decisions vs defers)",
                                  style={"color": "#888", "fontSize": "11px"}),
                    ]),
                    dbc.CardBody(html.Div(id="civ-contribution-panel"),
                                 className="p-2"),
                ], className="mb-3"),

                # ── 3. World Model ─────────────────────────────────────────
                dbc.Card([
                    dbc.CardHeader("World Model"),
                    dbc.CardBody(html.Pre(id="civ-world-text",
                                          style={
                                              "fontSize": "11px",
                                              "color": "#0fc",
                                              "whiteSpace": "pre-wrap",
                                              "marginBottom": "0",
                                          }),
                                 className="p-2"),
                ], className="mb-3"),

                # ── 4. Meta-Council Board ─────────────────────────────────
                dbc.Card([
                    dbc.CardHeader("Meta-Council Board"),
                    dbc.CardBody(html.Div(id="civ-meta-panel"),
                                 className="p-2"),
                ], className="mb-3"),

                # ── 5. Top Genomes + Sandbox Promotion ───────────────────
                dbc.Row([
                    dbc.Col([
                        dbc.Card([
                            dbc.CardHeader("Active Genomes (voting on trades)"),
                            dbc.CardBody(html.Div(id="civ-genomes-panel"),
                                         className="p-2"),
                        ]),
                    ], width=6),
                    dbc.Col([
                        dbc.Card([
                            dbc.CardHeader([
                                html.Span("Sandbox Genomes ",
                                          style={"fontWeight": "bold"}),
                                html.Span("(mutated — pending promotion)",
                                          style={"color": "#888",
                                                 "fontSize": "11px"}),
                                dbc.Button(
                                    "▶ Promote Best",
                                    id="civ-btn-sandbox-promote",
                                    size="sm", color="success",
                                    outline=True,
                                    style={"float": "right",
                                           "marginTop": "-4px",
                                           "fontSize": "10px"},
                                ),
                            ]),
                            dbc.CardBody(html.Div(id="civ-sandbox-panel"),
                                         className="p-2"),
                        ]),
                    ], width=6),
                ], className="mb-3"),

                # ── 5b. Top Agents ────────────────────────────────────────
                dbc.Card([
                    dbc.CardHeader("Top Agents (by trust)"),
                    dbc.CardBody(html.Div(id="civ-agents-panel"),
                                 className="p-2"),
                ], className="mb-3"),

                # ── 6. Hypotheses ─────────────────────────────────────────
                dbc.Card([
                    dbc.CardHeader([
                        html.Span("Hypotheses ", style={"fontWeight": "bold"}),
                        html.Span("(non-LLM strategy ideas)",
                                  style={"color": "#888", "fontSize": "11px"}),
                    ]),
                    dbc.CardBody(html.Div(id="civ-hypotheses-panel"),
                                 className="p-2"),
                ], className="mb-3"),

                # ── 7. Stats strip (memory + reflection + council) ────────
                dbc.Row([
                    dbc.Col([
                        dbc.Card([
                            dbc.CardHeader("Memory tiers"),
                            dbc.CardBody(html.Div(id="civ-memory-panel"),
                                         className="p-2"),
                        ]),
                    ], width=4),
                    dbc.Col([
                        dbc.Card([
                            dbc.CardHeader("Reflection"),
                            dbc.CardBody(html.Div(id="civ-reflection-panel"),
                                         className="p-2"),
                        ]),
                    ], width=4),
                    dbc.Col([
                        dbc.Card([
                            dbc.CardHeader("Council statistics"),
                            dbc.CardBody(html.Div(id="civ-council-stats-panel"),
                                         className="p-2"),
                        ]),
                    ], width=4),
                ], className="mb-3"),

            ], className="pt-2")
        ],
    )
