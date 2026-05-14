"""
Small widgets that other dashboard tabs can inject to show civilization state.

Used by main_layout.py if it wants to inject a civ status badge into the
header strip, or wherever else makes sense. v1 keeps the surface minimal.
"""
from dash import html


def build_civ_status_badge():
    """Compact badge: mode | uncertainty | recommendation."""
    return html.Span(id="civ-inline-badge",
                     children="civ:—",
                     style={
                         "fontSize": "11px",
                         "color": "#0fc",
                         "marginLeft": "8px",
                         "fontFamily": "JetBrains Mono, monospace",
                     })


def build_civ_killswitch_button():
    """Always-visible kill switch button."""
    import dash_bootstrap_components as dbc
    return dbc.Button(
        "KILL CIV",
        id="civ-inline-kill",
        size="sm", color="danger", outline=True,
        style={"fontSize": "10px", "padding": "2px 6px"},
    )
