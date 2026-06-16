"""EV / PV Detection panel (use-case 3).

Per-meter classification from load-shape + export signatures, independent of
the declared ``device_type``. Shows detection counts, a confidence scatter, and
a confusion-style comparison of detected vs declared.
"""

from __future__ import annotations

from typing import Any

import plotly.graph_objects as go
from dash import Dash, Input, Output, dcc, html

from app import backend_singleton as bk
from app.components import data_table, kpi_card, kpi_row, panel
from app.theme import COLORS, base_layout


def layout() -> html.Div:
    return html.Div(
        [
            html.Div(id="evpv-kpis"),
            html.Div(
                [
                    html.Div(
                        panel(
                            "PV detection — export fraction vs confidence",
                            dcc.Graph(
                                id="evpv-pv-scatter", config={"displayModeBar": False}
                            ),
                            subtitle="is_pv when export_fraction ≥ 0.05",
                        ),
                        style={"flex": "1", "minWidth": "340px"},
                    ),
                    html.Div(
                        panel(
                            "EV detection — bursts vs confidence",
                            dcc.Graph(
                                id="evpv-ev-scatter", config={"displayModeBar": False}
                            ),
                            subtitle="is_ev when ≥ 2 high-current bursts",
                        ),
                        style={"flex": "1", "minWidth": "340px"},
                    ),
                ],
                style={"display": "flex", "gap": "18px", "flexWrap": "wrap"},
            ),
            panel(
                "Detected class vs declared device_type",
                dcc.Graph(id="evpv-compare", config={"displayModeBar": False}),
                subtitle="How detection aligns with the declared meter type",
            ),
            panel(
                "Detected EV / PV meters",
                html.Div(id="evpv-table"),
            ),
        ]
    )


def register(app: Dash) -> None:
    @app.callback(
        Output("evpv-kpis", "children"),
        Output("evpv-pv-scatter", "figure"),
        Output("evpv-ev-scatter", "figure"),
        Output("evpv-compare", "figure"),
        Output("evpv-table", "children"),
        Input("evpv-table", "id"),
    )
    def _load(_id: str) -> tuple[Any, go.Figure, go.Figure, go.Figure, Any]:
        df = bk.backend().ev_pv_detection()
        n = len(df)
        n_pv = int(df["is_pv"].fillna(False).sum())
        n_ev = int(df["is_ev"].fillna(False).sum())
        both = int((df["is_pv"].fillna(False) & df["is_ev"].fillna(False)).sum())

        kpis = kpi_row(
            [
                kpi_card("Meters classified", f"{n:,}"),
                kpi_card("PV detected", f"{n_pv:,}", tone="pv"),
                kpi_card("EV detected", f"{n_ev:,}", tone="ev"),
                kpi_card("Both EV + PV", f"{both:,}", tone="accent"),
            ]
        )

        detected = (
            df[df["is_pv"].fillna(False) | df["is_ev"].fillna(False)]
            .sort_values(["is_ev", "is_pv"], ascending=False)
            .round(3)
        )
        return (
            kpis,
            _conf_scatter(
                df, "export_fraction", "pv_confidence", "is_pv", COLORS["pv"], 0.05
            ),
            _conf_scatter(
                df, "burst_fraction", "ev_confidence", "is_ev", COLORS["ev"], None
            ),
            _compare(df),
            data_table(detected, table_id="evpv-detected"),
        )


def _conf_scatter(
    df: Any, xcol: str, ycol: str, flag: str, color: str, vline: float | None
) -> go.Figure:
    fig = go.Figure()
    for is_flag, c, name in [
        (False, COLORS["muted"], "not detected"),
        (True, color, "detected"),
    ]:
        sub = df[df[flag].fillna(False) == is_flag]
        fig.add_trace(
            go.Scatter(
                x=sub[xcol],
                y=sub[ycol],
                mode="markers",
                name=name,
                marker={"color": c, "size": 6, "opacity": 0.6},
            )
        )
    if vline is not None:
        fig.add_vline(x=vline, line={"color": COLORS["bad"], "dash": "dash"})
    fig.update_layout(
        **base_layout(
            height=320,
            xaxis={"title": xcol},
            yaxis={"title": ycol},
            legend={"orientation": "h", "y": 1.1},
        )
    )
    return fig


def _compare(df: Any) -> go.Figure:
    df = df.copy()

    def _label(row: Any) -> str:
        if row["is_ev"] and row["is_pv"]:
            return "EV+PV"
        if row["is_ev"]:
            return "EV"
        if row["is_pv"]:
            return "PV"
        return "neither"

    df["detected"] = df.apply(_label, axis=1)
    pivot = df.groupby(["device_type", "detected"]).size().reset_index(name="count")
    fig = go.Figure()
    for det in ["EV", "PV", "EV+PV", "neither"]:
        sub = pivot[pivot["detected"] == det]
        fig.add_trace(
            go.Bar(
                x=[d.replace("_", " ") for d in sub["device_type"]],
                y=sub["count"],
                name=det,
            )
        )
    fig.update_layout(
        **base_layout(
            height=340,
            barmode="stack",
            xaxis={"title": "declared device_type"},
            yaxis={"title": "meters"},
            legend={"orientation": "h", "y": 1.1},
        )
    )
    return fig
