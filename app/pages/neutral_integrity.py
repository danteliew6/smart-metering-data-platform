"""Neutral Integrity panel (use-case 1).

Per-meter V~I regression: anomalous slope / residual scatter ⇒ suspected
neutral fault. Renders a fault-score distribution, an R²-vs-residual scatter
separating healthy from suspect meters, and the suspect table.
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
            html.Div(id="ni-kpis"),
            html.Div(
                [
                    html.Div(
                        panel(
                            "Fault-score distribution",
                            dcc.Graph(id="ni-hist", config={"displayModeBar": False}),
                            subtitle="fault_score = 200·residual_cv + 0.5·(1−R²); suspect ≥ 1.0",
                        ),
                        style={"flex": "1", "minWidth": "340px"},
                    ),
                    html.Div(
                        panel(
                            "Fit quality vs residual scatter",
                            dcc.Graph(
                                id="ni-scatter", config={"displayModeBar": False}
                            ),
                            subtitle="Healthy meters cluster at high R² / low residual_cv",
                        ),
                        style={"flex": "1", "minWidth": "340px"},
                    ),
                ],
                style={"display": "flex", "gap": "18px", "flexWrap": "wrap"},
            ),
            panel(
                "Suspected neutral-integrity faults",
                html.Div(id="ni-table"),
                subtitle="gold_neutral_integrity rows where is_suspect = true",
            ),
        ]
    )


def register(app: Dash) -> None:
    @app.callback(
        Output("ni-kpis", "children"),
        Output("ni-hist", "figure"),
        Output("ni-scatter", "figure"),
        Output("ni-table", "children"),
        Input("ni-table", "id"),  # fires once on load
    )
    def _load(_id: str) -> tuple[Any, go.Figure, go.Figure, Any]:
        df = bk.backend().neutral_integrity()
        n = len(df)
        suspects = int(df["is_suspect"].fillna(False).sum())
        rate = (suspects / n * 100.0) if n else 0.0
        mean_r2 = float(df["r_squared"].mean()) if n else 0.0

        kpis = kpi_row(
            [
                kpi_card("Meters analysed", f"{n:,}"),
                kpi_card("Suspect meters", f"{suspects:,}", tone="bad"),
                kpi_card("Suspect rate", f"{rate:.1f}%", tone="warn"),
                kpi_card("Mean R²", f"{mean_r2:.3f}", tone="accent"),
            ]
        )

        suspect_df = (
            df[df["is_suspect"].fillna(False)]
            .sort_values("fault_score", ascending=False)
            .round(3)
        )
        return (
            kpis,
            _hist(df),
            _scatter(df),
            data_table(suspect_df, table_id="ni-suspects"),
        )


def _hist(df: Any) -> go.Figure:
    fig = go.Figure(
        go.Histogram(x=df["fault_score"], nbinsx=40, marker_color=COLORS["accent"])
    )
    fig.add_vline(
        x=1.0,
        line={"color": COLORS["bad"], "dash": "dash"},
        annotation_text="suspect threshold",
        annotation_font_color=COLORS["bad"],
    )
    fig.update_layout(
        **base_layout(
            height=320, xaxis={"title": "fault_score"}, yaxis={"title": "meters"}
        )
    )
    return fig


def _scatter(df: Any) -> go.Figure:
    fig = go.Figure()
    for flag, color, name in [
        (False, COLORS["good"], "healthy"),
        (True, COLORS["bad"], "suspect"),
    ]:
        sub = df[df["is_suspect"].fillna(False) == flag]
        fig.add_trace(
            go.Scatter(
                x=sub["r_squared"],
                y=sub["residual_cv"],
                mode="markers",
                name=name,
                marker={"color": color, "size": 6, "opacity": 0.6},
            )
        )
    fig.update_layout(
        **base_layout(
            height=320,
            xaxis={"title": "R² (fit quality)"},
            yaxis={"title": "residual_cv (scatter)"},
            legend={"orientation": "h", "y": 1.1},
        )
    )
    return fig
