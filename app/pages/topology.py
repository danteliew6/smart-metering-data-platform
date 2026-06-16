"""Grid Topology Mapping panel (use-case 4) — the deep-dive explorer.

Voltage-correlation clustering infers which meters share a transformer. The
page is a 3-level drill-down: pick a feeder → see its inferred clusters → see
the meters in a chosen cluster and whether they agree with the declared
transformer.
"""

from __future__ import annotations

from typing import Any

import plotly.graph_objects as go
from dash import Dash, Input, Output, dcc, html

from app import backend_singleton as bk
from app.components import data_table, kpi_card, kpi_row, panel
from app.theme import COLORS, base_layout
from app.transforms import topology as tp


def layout() -> html.Div:
    return html.Div(
        [
            html.Div(id="topo-kpis"),
            html.Div(
                [
                    html.Div(
                        [
                            html.Label(
                                "Feeder",
                                style={"color": COLORS["muted"], "fontSize": "0.8rem"},
                            ),
                            dcc.Dropdown(id="topo-feeder", clearable=False),
                        ],
                        style={"flex": "1", "minWidth": "220px"},
                    ),
                    html.Div(
                        [
                            html.Label(
                                "Inferred cluster",
                                style={"color": COLORS["muted"], "fontSize": "0.8rem"},
                            ),
                            dcc.Dropdown(id="topo-cluster", clearable=False),
                        ],
                        style={"flex": "1", "minWidth": "220px"},
                    ),
                ],
                style={"display": "flex", "gap": "18px", "marginBottom": "18px"},
            ),
            panel(
                "Feeder overview — inferred clusters vs declared transformers",
                dcc.Graph(id="topo-feeder-fig", config={"displayModeBar": False}),
                subtitle="Bars = clusters, coloured by purity (agreement with the dominant declared TX)",
            ),
            html.Div(
                [
                    html.Div(
                        panel(
                            "Cluster summary (selected feeder)",
                            html.Div(id="topo-cluster-table"),
                        ),
                        style={"flex": "1", "minWidth": "360px"},
                    ),
                    html.Div(
                        panel(
                            "Cluster members (selected cluster)",
                            html.Div(id="topo-member-table"),
                            subtitle="agrees_with_declared = inferred matches the declared TX",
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
        Output("topo-kpis", "children"),
        Output("topo-feeder", "options"),
        Output("topo-feeder", "value"),
        Input("topo-feeder", "id"),
    )
    def _init(_id: str) -> tuple[Any, list[dict[str, str]], str]:
        topo = bk.backend().grid_topology()
        metrics = tp.topology_agreement(topo)
        kpis = kpi_row(
            [
                kpi_card("Meters clustered", f"{metrics['n_meters']:,}"),
                kpi_card(
                    "Inferred clusters", f"{metrics['n_clusters']:,}", tone="accent"
                ),
                kpi_card(
                    "Topology agreement",
                    f"{metrics['agreement_rate'] * 100:.0f}%",
                    tone="good",
                ),
                kpi_card(
                    "Mean cluster purity",
                    f"{metrics['mean_purity'] * 100:.0f}%",
                    tone="accent",
                ),
            ]
        )
        feeders = tp.feeder_summary(topo)["feeder_id"].tolist()
        options = [{"label": f, "value": f} for f in feeders]
        value = feeders[0] if feeders else ""
        return kpis, options, value

    @app.callback(
        Output("topo-feeder-fig", "figure"),
        Output("topo-cluster-table", "children"),
        Output("topo-cluster", "options"),
        Output("topo-cluster", "value"),
        Input("topo-feeder", "value"),
    )
    def _feeder(feeder_id: str) -> tuple[go.Figure, Any, list[dict[str, str]], str]:
        topo = bk.backend().grid_topology()
        clusters = tp.cluster_summary(topo, feeder_id=feeder_id)
        fig = _feeder_fig(clusters, feeder_id)
        table = data_table(clusters.round(3), table_id="topo-clusters")
        options = [{"label": c, "value": c} for c in clusters["inferred_cluster_id"]]
        value = (
            str(clusters.iloc[0]["inferred_cluster_id"]) if not clusters.empty else ""
        )
        return fig, table, options, value

    @app.callback(
        Output("topo-member-table", "children"),
        Input("topo-cluster", "value"),
    )
    def _members(cluster_id: str) -> Any:
        topo = bk.backend().grid_topology()
        members = tp.cluster_members(topo, cluster_id)
        cols = [
            "meter_id",
            "declared_transformer_id",
            "dominant_transformer_id",
            "agrees_with_declared",
        ]
        members = members[cols] if not members.empty else members
        return data_table(members, table_id="topo-members")


def _feeder_fig(clusters: Any, feeder_id: str) -> go.Figure:
    if clusters.empty:
        from app.theme import empty_figure

        return empty_figure("No clusters on this feeder")
    fig = go.Figure(
        go.Bar(
            x=clusters["inferred_cluster_id"],
            y=clusters["cluster_size"],
            marker={
                "color": clusters["cluster_purity"],
                "colorscale": "RdYlGn",
                "cmin": 0,
                "cmax": 1,
                "colorbar": {"title": "purity"},
            },
            customdata=clusters[["dominant_transformer_id", "cluster_purity"]],
            hovertemplate=(
                "%{x}<br>size %{y}<br>dominant TX %{customdata[0]}"
                "<br>purity %{customdata[1]:.2f}<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        **base_layout(
            height=340,
            title=f"Feeder {feeder_id}",
            xaxis={"title": "inferred cluster"},
            yaxis={"title": "cluster size (meters)"},
        )
    )
    return fig
