"""Dash application shell: sidebar navigation + page routing.

Multi-page analytics app for the Smart Metering Data Platform (CONTRACT §6).
Pages: Live Overview, the four built use-case panels (Neutral Integrity,
Transformer Aggregation, EV/PV Detection, Grid Topology deep-dive), and the
Cost estimate. Run with ``python -m app`` or the ``smart-metering-app`` script.
"""

from __future__ import annotations

from collections.abc import Callable

from dash import Dash, Input, Output, dcc, html

from app import backend_singleton as bk
from app.pages import cost, ev_pv, neutral_integrity, overview, topology, transformer
from app.theme import COLORS

# Route table: path → (nav label, layout fn).
LayoutFn = Callable[[], html.Div]
ROUTES: list[tuple[str, str, LayoutFn]] = [
    ("/", "Live Overview", overview.layout),
    ("/neutral-integrity", "Neutral Integrity", neutral_integrity.layout),
    ("/transformer", "Transformer Load", transformer.layout),
    ("/ev-pv", "EV / PV Detection", ev_pv.layout),
    ("/topology", "Grid Topology", topology.layout),
    ("/cost", "Cost Estimate", cost.layout),
]

_PAGE_MODULES = [overview, neutral_integrity, transformer, ev_pv, topology, cost]


def _sidebar(active_path: str) -> html.Div:
    links = []
    for path, label, _ in ROUTES:
        is_active = path == active_path
        links.append(
            dcc.Link(
                label,
                href=path,
                style={
                    "display": "block",
                    "padding": "10px 16px",
                    "borderRadius": "8px",
                    "marginBottom": "4px",
                    "textDecoration": "none",
                    "color": COLORS["text"] if is_active else COLORS["muted"],
                    "background": COLORS["panel_alt"] if is_active else "transparent",
                    "fontWeight": "600" if is_active else "400",
                    "fontSize": "0.9rem",
                },
            )
        )
    return html.Div(
        [
            html.Div(
                [
                    html.Div(
                        "⚡ Smart Metering",
                        style={
                            "fontSize": "1.1rem",
                            "fontWeight": 700,
                            "color": COLORS["text"],
                        },
                    ),
                    html.Div(
                        "Data Platform — Analytics",
                        style={"fontSize": "0.75rem", "color": COLORS["muted"]},
                    ),
                ],
                style={"padding": "8px 16px 18px"},
            ),
            html.Div(links),
            html.Div(
                _backend_badge(),
                style={
                    "position": "absolute",
                    "bottom": "16px",
                    "left": "16px",
                    "right": "16px",
                },
            ),
        ],
        style={
            "width": "230px",
            "background": COLORS["panel"],
            "borderRight": f"1px solid {COLORS['border']}",
            "height": "100vh",
            "position": "fixed",
            "top": 0,
            "left": 0,
            "padding": "18px 12px",
            "boxSizing": "border-box",
        },
    )


def _backend_badge() -> html.Div:
    cfg = bk.get_config()
    is_mock = cfg.backend.value == "mock"
    return html.Div(
        [
            html.Div(
                f"backend: {cfg.backend.value}",
                style={
                    "fontSize": "0.72rem",
                    "color": COLORS["good"] if is_mock else COLORS["warn"],
                },
            ),
            html.Div(
                (f"{cfg.catalog}.{cfg.schema}" if not is_mock else "offline synthetic data"),
                style={
                    "fontSize": "0.68rem",
                    "color": COLORS["muted"],
                    "wordBreak": "break-all",
                },
            ),
        ],
        style={
            "padding": "10px 12px",
            "border": f"1px solid {COLORS['border']}",
            "borderRadius": "8px",
            "background": COLORS["panel_alt"],
        },
    )


def create_app() -> Dash:
    """Construct the Dash app, register page callbacks, and wire routing."""
    app = Dash(__name__, suppress_callback_exceptions=True, title="Smart Metering Analytics")

    app.layout = html.Div(
        [
            dcc.Location(id="url", refresh=False),
            html.Div(id="sidebar"),
            html.Div(
                id="page-content",
                style={
                    "marginLeft": "230px",
                    "padding": "26px 32px",
                    "minHeight": "100vh",
                    "boxSizing": "border-box",
                },
            ),
        ],
        style={
            "background": COLORS["bg"],
            "minHeight": "100vh",
            "color": COLORS["text"],
        },
    )

    _layouts = {path: fn for path, _, fn in ROUTES}

    @app.callback(
        Output("page-content", "children"),
        Output("sidebar", "children"),
        Input("url", "pathname"),
    )
    def _route(pathname: str | None) -> tuple[object, html.Div]:
        path = pathname if pathname in _layouts else "/"
        layout_fn = _layouts[path]
        title = next(label for p, label, _ in ROUTES if p == path)
        header = html.H2(title, style={"marginTop": 0, "marginBottom": "20px"})
        return html.Div([header, layout_fn()]), _sidebar(path)

    for module in _PAGE_MODULES:
        module.register(app)

    return app


# Module-level Dash app + its underlying Flask server. Building the app at
# import time (rather than only inside ``main()``) gives gunicorn a stable WSGI
# callable to target: ``gunicorn app.main:server`` (how Databricks Apps runs us;
# see ``app.yaml``). Construction is backend-free — pages only touch the data
# backend inside request-time callbacks — so importing this module never opens a
# Databricks connection and stays safe under the default mock backend.
app: Dash = create_app()
server = app.server  # WSGI entry-point for gunicorn (``app.main:server``).


def main() -> None:
    """Entry-point for ``smart-metering-app`` / ``python -m app`` (local dev).

    Runs the same module-level ``app`` on Dash's built-in server. Local runs
    default to the offline mock backend (CONTRACT §6), so no Databricks
    credentials are required; the hosted deployment instead goes through
    gunicorn against ``server`` above.
    """
    cfg = bk.get_config()
    app.run(host=cfg.server_host, port=cfg.server_port, debug=False)


if __name__ == "__main__":
    main()
