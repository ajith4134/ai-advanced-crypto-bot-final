"""
Civilization dashboard — Dash tab + injected widgets + callbacks.

  civ_tab.py             — builds the "AI Civilization" tab layout
  inside_bot_widgets.py  — small widgets that get injected into the main dashboard
  civ_callbacks.py       — Dash callbacks (live updates + button actions)

dashboard/app.py imports register_civilization_callbacks here.
dashboard/layouts/main_layout.py imports build_civilization_tab here.

NOTE: Imports are LAZY. Importing dash / dash_bootstrap_components at module
top initialises Flask + werkzeug, which keeps a non-daemon thread alive that
blocks scripts from exiting cleanly (e.g. integration_check.py). All public
symbols below are wrapper functions that defer the heavy import to first call.
"""


def build_civilization_tab():
    """Lazy proxy for ai_civilization.dashboard.civ_tab.build_civilization_tab."""
    from ai_civilization.dashboard.civ_tab import build_civilization_tab as _impl
    return _impl()


def register_civilization_callbacks(app, state: dict):
    """Lazy proxy for ai_civilization.dashboard.civ_callbacks.register_civilization_callbacks."""
    from ai_civilization.dashboard.civ_callbacks import (
        register_civilization_callbacks as _impl,
    )
    return _impl(app, state)


def build_civ_status_badge():
    """Lazy proxy for inside_bot_widgets.build_civ_status_badge."""
    from ai_civilization.dashboard.inside_bot_widgets import (
        build_civ_status_badge as _impl,
    )
    return _impl()


def build_civ_killswitch_button():
    """Lazy proxy for inside_bot_widgets.build_civ_killswitch_button."""
    from ai_civilization.dashboard.inside_bot_widgets import (
        build_civ_killswitch_button as _impl,
    )
    return _impl()


__all__ = [
    "build_civilization_tab",
    "register_civilization_callbacks",
    "build_civ_status_badge",
    "build_civ_killswitch_button",
]
