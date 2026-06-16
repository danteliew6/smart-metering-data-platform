"""Live overview page — fleet KPIs + streaming-style interval view.

Shows fleet-level KPIs, a 24h load curve, the device-type mix, and a sampling
of the most recent interval reads that refreshes on an interval timer (the
"streaming-style" view; CONTRACT §6).
"""

from __future__ import annotations

from typing import Any

import plotly.graph_objects as go
from dash import Dash, Input, Output, dcc, html

from app import backend_singleton as bk
from app.components import data_table, kpi_card, kpi_row, panel
from app.theme import COLORS, DEVICE_COLORS, base_layout
from app.transforms import overview as ov


def layout() -> html.Div:
    return html.Div(
        [
            html.Div(id="overview-kpis"),
            panel(
                "Fleet load curve (last 24h)",
                dcc.Graph(id="overview-load-curve", config={"displayModeBar": False}),
                subtitle="Aggregate active / apparent power and PV export across the fleet",
            ),
            html.Div(
                [
                    html.Div(
                        panel(
                            "Device-type mix",
                            dcc.Graph(
                                id="overview-device-mix",
                                config={"displayModeBar": False},
                            ),
                        ),
                        style={"flex": "1", "minWidth": "320px"},
                    ),
                    html.Div(
                        panel(
                            "Recent interval reads (streaming sample)",
                            html.Div(id="overview-recent-table"),
                            subtitle="Most recent silver_interval rows — refreshes every 5s",
                        ),
                        style={"flex": "1.4", "minWidth": "420px"},
                    ),
                ],
                style={"display": "flex", "gap": "18px", "flexWrap": "wrap"},
            ),
            dcc.Interval(id="overview-tick", interval=5000, n_intervals=0),
        ]
    )


def register(app: Dash) -> None:
    @app.callback(
        Output("overview-kpis", "children"),
        Output("overview-load-curve", "figure"),
        Output("overview-device-mix", "figure"),
        Output("overview-recent-table", "children"),
        Input("overview-tick", "n_intervals"),
    )
    def _refresh(_n: int) -> tuple[Any, go.Figure, go.Figure, Any]:
        b = bk.backend()
        fs = b.fleet_summary()

        kpis = kpi_row(
            [
                kpi_card(
                    "Total meters", f"{fs.total_meters:,}", sub="configured fleet"
                ),
                kpi_card(
                    "Active (latest interval)", f"{fs.active_meters:,}", tone="good"
                ),
                kpi_card(
                    "Net active load",
                    f"{fs.total_active_power_kw:,.0f} kW",
                    tone="accent",
                ),
                kpi_card("PV export", f"{fs.total_export_kw:,.0f} kW", tone="pv"),
                kpi_card("Avg voltage", f"{fs.avg_voltage_v:.1f} V", tone="accent"),
                kpi_card(
                    "Avg frequency", f"{fs.avg_frequency_hz:.3f} Hz", tone="accent"
                ),
            ]
        )
        kpis2 = kpi_row(
            [
                kpi_card(
                    "Transformers",
                    f"{fs.transformers:,}",
                    sub=f"{fs.feeders} feeders / {fs.substations} substations",
                ),
                kpi_card(
                    "Neutral-integrity suspects", f"{fs.suspect_meters:,}", tone="bad"
                ),
                kpi_card(
                    "Overloaded transformers",
                    f"{fs.overloaded_transformers:,}",
                    tone="warn",
                ),
                kpi_card("EV sites", f"{fs.ev_sites:,}", tone="ev"),
                kpi_card("PV sites", f"{fs.pv_sites:,}", tone="pv"),
            ]
        )
        kpi_block = html.Div([kpis, kpis2])

        return (
            kpi_block,
            _load_curve_fig(b),
            _device_mix_fig(b),
            _recent_table(b),
        )


def _load_curve_fig(b: Any) -> go.Figure:
    df = b.load_curve(hours=24)
    fig = go.Figure()
    if df.empty:
        fig.update_layout(**base_layout(title="No interval data"))
        return fig
    fig.add_trace(
        go.Scatter(
            x=df["event_ts"],
            y=df["active_power_kw"],
            name="Active (kW)",
            mode="lines",
            line={"color": COLORS["accent"], "width": 2},
            fill="tozeroy",
            fillcolor="rgba(88,166,255,0.12)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["event_ts"],
            y=df["apparent_power_kva"],
            name="Apparent (kVA)",
            mode="lines",
            line={"color": COLORS["muted"], "width": 1, "dash": "dot"},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["event_ts"],
            y=df["export_kw"],
            name="PV export (kW)",
            mode="lines",
            line={"color": COLORS["pv"], "width": 2},
        )
    )
    fig.update_layout(
        **base_layout(
            height=340,
            legend={"orientation": "h", "y": 1.12, "x": 0},
            yaxis={"title": "Power", "gridcolor": COLORS["border"]},
        )
    )
    return fig


def _device_mix_fig(b: Any) -> go.Figure:
    mix = ov.device_type_mix(b.meter_dim())
    fig = go.Figure(
        go.Bar(
            x=mix["count"],
            y=[m.replace("_", " ") for m in mix["device_type"]],
            orientation="h",
            marker_color=[
                DEVICE_COLORS.get(d, COLORS["accent"]) for d in mix["device_type"]
            ],
        )
    )
    fig.update_layout(
        **base_layout(height=300, margin={"l": 160, "r": 24, "t": 20, "b": 40})
    )
    return fig


def _recent_table(b: Any) -> Any:
    df = b.recent_reads(limit=12)
    numeric = df.select_dtypes("number").columns
    df[numeric] = df[numeric].round(2)
    return data_table(df, page_size=12, table_id="overview-recent")
