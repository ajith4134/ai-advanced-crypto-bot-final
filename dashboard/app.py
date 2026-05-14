"""
Dash dashboard — main app factory and server.

Usage (from main.py):
    from dashboard.app import create_app
    app, state = create_app(bot_components)
    app.run(host="0.0.0.0", port=8050, debug=False)

`bot_components` dict contains live references to:
    trader, paper_trader, live_trader, scanner, risk_manager,
    ensemble, trainer, news_analyzer, social_analyzer, onchain_analyzer
"""

import dash
import dash_bootstrap_components as dbc
from dash import html

from core.logger import get_logger
from dashboard.layouts.main_layout import build_layout
from dashboard.callbacks.trade_callbacks import register_trade_callbacks
from dashboard.callbacks.control_callbacks import register_control_callbacks
from dashboard.callbacks.shadow_callbacks import register_shadow_callbacks
from dashboard.callbacks.backtest_callbacks import register_backtest_callbacks

log = get_logger("dashboard")


def create_app(bot_components: dict = None) -> tuple:
    """
    Create and configure the Dash app.
    Returns (app, state_dict).
    """

    # Shared mutable state dict passed to all callbacks
    state = {
        "running":          False,
        "mode":             "paper",
        "capital":          1000.0,
        "start_capital":    1000.0,
        "trader":           None,
        "paper_trader":     None,
        "live_trader":      None,
        "scanner":          None,
        "risk_manager":     None,
        "ensemble":         None,
        "trainer":          None,
        "news_analyzer":    None,
        "social_analyzer":  None,
        "onchain_analyzer": None,
    }

    # Inject bot components into state
    if bot_components:
        for k, v in bot_components.items():
            if k in state:
                state[k] = v

    app = dash.Dash(
        __name__,
        external_stylesheets=[
            dbc.themes.DARKLY,
            "https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&display=swap",
        ],
        title="AI Crypto Trading Bot",
        update_title=None,
        suppress_callback_exceptions=True,
        meta_tags=[
            {"name": "viewport", "content": "width=device-width, initial-scale=1"},
        ],
    )

    app.layout = build_layout()

    # Register all callbacks (pass shared state dict)
    register_trade_callbacks(app, state)
    register_control_callbacks(app, state)
    register_shadow_callbacks(app)
    register_backtest_callbacks(app)

    # AI Civilization tab callbacks (optional — civilization layer)
    try:
        from ai_civilization.dashboard import register_civilization_callbacks
        register_civilization_callbacks(app, state)
    except Exception as _civ_err:
        log.warning(f"Civilization dashboard callbacks not registered: {_civ_err}")

    log.info("Dashboard app created")
    return app, state


def run_dashboard(bot_components: dict = None,
                  host: str = "0.0.0.0",
                  port: int = 8050,
                  debug: bool = False) -> None:
    """Run the dashboard server (blocking call)."""
    app, state = create_app(bot_components)
    log.info(f"Starting dashboard at http://{host}:{port}")
    print(f"\n  Dashboard: http://localhost:{port}\n")
    app.run(
        host=host,
        port=port,
        debug=debug,
        use_reloader=False,    # critical — prevents double-start with bot threads
        dev_tools_hot_reload=debug,
        threaded=True,         # serve callbacks concurrently — without this,
                                # one slow callback blocks every other update
                                # for the duration of its run, which is the
                                # root of the "values stuck for 2-3 minutes"
                                # symptom on this Windows / Python 3.14 setup.
    )
