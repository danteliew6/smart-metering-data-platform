"""Transformer Aggregation panel (use-case 2).

Load rolled up to transformer level with overload + imbalance flags. Shows the
fleet of transformers by peak load factor, and a per-transformer load profile
with the overload threshold marked.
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
            html.Div(id="tx-kpis"),
            panel(
                "Transformers by peak load factor",
                dcc.Graph(id="tx-bar", config={"displayModeBar": False}),
                subtitle="Apparent kVA / nameplate; overloaded ≥ 0.80. Click a bar to drill in.",
            ),
            html.Div(
                [
                    html.Div(
                        panel(
                            "Selected transformer — load profile",
                            dcc.Graph(
                                id="tx-profile", config={"displayModeBar": False}
                            ),
                        ),
                        style={"flex": "1.3", "minWidth": "420px"},
                    ),
                    html.Div(
                        panel(
                            "Flagged transformers",
                            html.Div(id="tx-table"),
                            subtitle="Overloaded or imbalanced (worst interval per transformer)",
                        ),
                        style={"flex": "1", "minWidth": "360px"},
                    ),
                ],
                style={"display": "flex", "gap": "18px", "flexWrap": "wrap"},
            ),
        ]
    )


def register(app: Dash) -> None:
    @app.callback(
        Output("tx-kpis", "children"),
        Output("tx-bar", "figure"),
        Output("tx-table", "children"),
        Input("tx-table", "id"),
    )
    def _load(_id: str) -> tuple[Any, go.Figure, Any]:
        df = bk.backend().transformer_load()
        per_tx = _per_transformer(df)

        n_tx = len(per_tx)
        overloaded = int(per_tx["is_overloaded"].sum())
        imbalanced = int(per_tx["is_imbalanced"].sum())

        kpis = kpi_row(
            [
                kpi_card("Transformers", f"{n_tx:,}"),
                kpi_card("Overloaded", f"{overloaded:,}", tone="bad"),
                kpi_card("Imbalanced", f"{imbalanced:,}", tone="warn"),
                kpi_card(
                    "Peak load factor",
                    f"{per_tx['peak_load_factor'].max():.2f}" if n_tx else "—",
                    tone="accent",
                ),
            ]
        )

        flagged = (
            per_tx[per_tx["is_overloaded"] | per_tx["is_imbalanced"]]
            .sort_values("peak_load_factor", ascending=False)
            .round(3)
        )
        return kpis, _bar(per_tx), data_table(flagged, table_id="tx-flagged")

    @app.callback(
        Output("tx-profile", "figure"),
        Input("tx-bar", "clickData"),
    )
    def _profile(click: dict[str, Any] | None) -> go.Figure:
        df = bk.backend().transformer_load()
        per_tx = _per_transformer(df)
        if per_tx.empty:
            return base_empty()
        tx_id = (
            click["points"][0]["y"]
            if click and click.get("points")
            else str(per_tx.iloc[0]["transformer_id"])
        )
        return _profile_fig(df, tx_id)


def _per_transformer(df: Any) -> Any:
    """Collapse (transformer × interval) rows to one row per transformer."""
    if df.empty:
        return df
    grp = df.groupby("transformer_id")
    out = grp.agg(
        feeder_id=("feeder_id", "first"),
        substation_id=("substation_id", "first"),
        region_id=("region_id", "first"),
        rating_kva=("rating_kva", "first"),
        peak_load_factor=("load_factor", "max"),
        max_imbalance_pct=("phase_imbalance_pct", "max"),
        is_overloaded=("is_overloaded", "max"),
        is_imbalanced=("is_imbalanced", "max"),
    ).reset_index()
    out["is_overloaded"] = out["is_overloaded"].astype(bool)
    out["is_imbalanced"] = out["is_imbalanced"].astype(bool)
    return out.sort_values("peak_load_factor", ascending=False).reset_index(drop=True)


def _bar(per_tx: Any) -> go.Figure:
    if per_tx.empty:
        return base_empty()
    top = per_tx.head(30)
    colors = [
        COLORS["bad"] if o else (COLORS["warn"] if im else COLORS["accent"])
        for o, im in zip(top["is_overloaded"], top["is_imbalanced"], strict=True)
    ]
    fig = go.Figure(
        go.Bar(
            x=top["peak_load_factor"],
            y=top["transformer_id"],
            orientation="h",
            marker_color=colors,
            customdata=top["rating_kva"],
            hovertemplate="%{y}<br>load factor %{x:.2f}<br>rating %{customdata:.0f} kVA<extra></extra>",
        )
    )
    fig.add_vline(x=0.80, line={"color": COLORS["bad"], "dash": "dash"})
    fig.update_layout(
        **base_layout(
            height=460,
            margin={"l": 90, "r": 24, "t": 20, "b": 40},
            xaxis={"title": "peak load factor"},
            yaxis={"autorange": "reversed"},
        )
    )
    return fig


def _profile_fig(df: Any, tx_id: str) -> go.Figure:
    sub = df[df["transformer_id"] == tx_id].sort_values("event_ts")
    if sub.empty:
        return base_empty()
    rating = float(sub["rating_kva"].iloc[0])
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=sub["event_ts"],
            y=sub["total_apparent_power_va"] / 1000.0,
            name="apparent kVA",
            mode="lines",
            line={"color": COLORS["accent"], "width": 2},
            fill="tozeroy",
            fillcolor="rgba(88,166,255,0.12)",
        )
    )
    fig.add_hline(
        y=rating * 0.80,
        line={"color": COLORS["bad"], "dash": "dash"},
        annotation_text="overload (0.80×rating)",
        annotation_font_color=COLORS["bad"],
    )
    fig.add_hline(
        y=rating,
        line={"color": COLORS["muted"], "dash": "dot"},
        annotation_text=f"nameplate {rating:.0f} kVA",
        annotation_font_color=COLORS["muted"],
    )
    fig.update_layout(
        **base_layout(
            height=360,
            title=f"{tx_id} — feeder {sub['feeder_id'].iloc[0]}",
            yaxis={"title": "kVA"},
        )
    )
    return fig


def base_empty() -> go.Figure:
    from app.theme import empty_figure

    return empty_figure("No transformer data")
