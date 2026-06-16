"""Cost page — run-rate estimate + 25k→1M extrapolation.

Imports the ``cost_model`` package (PR #2) via :mod:`app.transforms.cost` and
renders the per-layer baseline, the 9 use-case incremental cost lines, and the
GRAND TOTAL at both prototype (25k) and target (1M) scale (CONTRACT §6).
"""

from __future__ import annotations

from typing import Any

import plotly.graph_objects as go
from dash import Dash, Input, Output, dcc, html

from app import backend_singleton as bk
from app.components import data_table, kpi_card, kpi_row, panel
from app.theme import COLORS, base_layout, empty_figure
from app.transforms import cost as cm


def layout() -> html.Div:
    return html.Div(
        [
            html.Div(id="cost-kpis"),
            html.Div(
                [
                    html.Div(
                        panel(
                            "Baseline pipeline cost by layer",
                            dcc.Graph(id="cost-baseline-fig", config={"displayModeBar": False}),
                            subtitle="Bronze▸Silver▸Gold + SQL serving, USD/month",
                        ),
                        style={"flex": "1", "minWidth": "360px"},
                    ),
                    html.Div(
                        panel(
                            "Incremental cost per use-case",
                            dcc.Graph(id="cost-usecase-fig", config={"displayModeBar": False}),
                            subtitle="All 9 network-analytics use-cases, marginal USD/month",
                        ),
                        style={"flex": "1.2", "minWidth": "420px"},
                    ),
                ],
                style={"display": "flex", "gap": "18px", "flexWrap": "wrap"},
            ),
            panel(
                "9 use-case cost lines (25k → 1M extrapolation)",
                html.Div(id="cost-usecase-table"),
            ),
            html.Div(
                [
                    html.Div(
                        panel("Volume & scale context", html.Div(id="cost-volume-table")),
                        style={"flex": "1", "minWidth": "340px"},
                    ),
                    html.Div(
                        panel("Grand total", html.Div(id="cost-grand-total")),
                        style={"flex": "1", "minWidth": "340px"},
                    ),
                ],
                style={"display": "flex", "gap": "18px", "flexWrap": "wrap"},
            ),
            # ── MEASURED prior-day cost (gold_cost_attribution_daily snapshot) ──
            html.Div(id="cost-measured-kpis"),
            panel(
                "Measured vs modeled — incremental cost per use-case",
                dcc.Graph(id="cost-measured-vs-modeled-fig", config={"displayModeBar": False}),
                subtitle="Measured = prior-day snapshot (USD/day); modeled = "
                "estimate (USD/month at 25k). All modeled use-cases shown; the "
                "measured bar appears where a prior-day snapshot row exists.",
            ),
            html.Div(
                [
                    html.Div(
                        panel(
                            "Measured cost by use_case",
                            html.Div(id="cost-measured-by-uc"),
                        ),
                        style={"flex": "1", "minWidth": "340px"},
                    ),
                    html.Div(
                        panel(
                            "Measured cost by use_case × sku",
                            html.Div(id="cost-measured-by-uc-sku"),
                        ),
                        style={"flex": "1.2", "minWidth": "420px"},
                    ),
                ],
                style={"display": "flex", "gap": "18px", "flexWrap": "wrap"},
            ),
        ]
    )


def register(app: Dash) -> None:
    @app.callback(
        Output("cost-kpis", "children"),
        Output("cost-baseline-fig", "figure"),
        Output("cost-usecase-fig", "figure"),
        Output("cost-usecase-table", "children"),
        Output("cost-volume-table", "children"),
        Output("cost-grand-total", "children"),
        Input("cost-kpis", "id"),
    )
    def _load(_id: str) -> tuple[Any, go.Figure, go.Figure, Any, Any, Any]:
        est = cm.get_estimate()
        totals = cm.totals(est)
        baseline = cm.baseline_frame(est)
        use_cases = cm.use_case_frame(est)
        volume = cm.volume_frame(est)

        kpis = kpi_row(
            [
                kpi_card(
                    f"Baseline ({totals.prototype_meters:,})",
                    f"${totals.baseline_usd_proto:,.0f}/mo",
                    tone="accent",
                ),
                kpi_card(
                    f"All 9 use-cases ({totals.prototype_meters:,})",
                    f"${totals.use_cases_usd_proto:,.0f}/mo",
                    tone="warn",
                ),
                kpi_card(
                    f"GRAND TOTAL ({totals.prototype_meters:,})",
                    f"${totals.grand_total_usd_proto:,.0f}/mo",
                    tone="good",
                ),
                kpi_card(
                    f"GRAND TOTAL ({totals.target_meters:,})",
                    f"${totals.grand_total_usd_target:,.0f}/mo",
                    sub=f"{totals.extrapolation_factor}× extrapolation",
                    tone="bad",
                ),
            ]
        )

        uc_display = use_cases.rename(
            columns={
                "n": "#",
                "use_case": "use_case",
                "incremental_usd_25k": "usd_per_month_25k",
                "incremental_usd_1m": "usd_per_month_1m",
            }
        ).round(2)

        return (
            kpis,
            _baseline_fig(baseline),
            _usecase_fig(use_cases),
            data_table(uc_display, page_size=9, table_id="cost-uc-table"),
            data_table(volume, page_size=6, table_id="cost-vol-table"),
            _grand_total_block(totals),
        )

    @app.callback(
        Output("cost-measured-kpis", "children"),
        Output("cost-measured-vs-modeled-fig", "figure"),
        Output("cost-measured-by-uc", "children"),
        Output("cost-measured-by-uc-sku", "children"),
        Input("cost-measured-kpis", "id"),
    )
    def _load_measured(_id: str) -> tuple[Any, go.Figure, Any, Any]:
        snapshot = bk.backend().cost_attribution_daily()
        if snapshot.empty:
            note = html.Div(
                "No cost snapshot yet — enable the smart_metering_cost_snapshot "
                "job (it logs prior-day tagged spend into "
                "gold_cost_attribution_daily; system.billing is not real-time).",
                style={"color": COLORS["muted"], "fontSize": "0.85rem", "padding": "8px 0"},
            )
            empty = empty_figure("No cost snapshot yet — enable the cost-snapshot job")
            return note, empty, note, note

        est = cm.get_estimate()
        snapshot_date = snapshot["usage_date"].iloc[0]
        date_str = snapshot_date.strftime("%Y-%m-%d")
        total = cm.measured_total(snapshot)
        by_uc = cm.measured_by_use_case(snapshot)
        by_uc_sku = cm.measured_by_use_case_x_sku(snapshot)
        vs = cm.measured_vs_modeled(snapshot, est)

        kpis = kpi_row(
            [
                kpi_card(
                    "Measured total (prior day)",
                    f"${total:,.2f}",
                    sub=f"snapshot {date_str}",
                    tone="good",
                ),
                kpi_card("Use-cases measured", f"{by_uc['use_case'].nunique():,}", tone="accent"),
                kpi_card("Use-case × sku rows", f"{len(by_uc_sku):,}", tone="warn"),
                kpi_card(
                    "Top use_case",
                    by_uc["use_case"].iloc[0] if not by_uc.empty else "—",
                    sub=f"${by_uc['cost_usd'].iloc[0]:,.2f}" if not by_uc.empty else None,
                    tone="bad",
                ),
            ]
        )

        return (
            kpis,
            _measured_vs_modeled_fig(vs),
            data_table(by_uc.round(2), page_size=10, table_id="cost-measured-uc-table"),
            data_table(by_uc_sku.round(2), page_size=12, table_id="cost-measured-uc-sku-table"),
        )


def _baseline_fig(baseline: Any) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=baseline["component"],
            y=baseline["usd_per_month_25k"],
            name="25k meters",
            marker_color=COLORS["accent"],
        )
    )
    fig.add_trace(
        go.Bar(
            x=baseline["component"],
            y=baseline["usd_per_month_1m"],
            name="1M meters",
            marker_color=COLORS["bad"],
        )
    )
    fig.update_layout(
        **base_layout(
            height=340,
            barmode="group",
            yaxis={"title": "USD / month", "type": "log"},
            legend={"orientation": "h", "y": 1.12},
        )
    )
    return fig


def _usecase_fig(use_cases: Any) -> go.Figure:
    labels = [f"{n}. {lbl}" for n, lbl in zip(use_cases["n"], use_cases["use_case"], strict=True)]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=labels,
            x=use_cases["incremental_usd_25k"],
            orientation="h",
            name="25k meters",
            marker_color=COLORS["accent"],
        )
    )
    fig.add_trace(
        go.Bar(
            y=labels,
            x=use_cases["incremental_usd_1m"],
            orientation="h",
            name="1M meters",
            marker_color=COLORS["bad"],
        )
    )
    fig.update_layout(
        **base_layout(
            height=420,
            barmode="group",
            margin={"l": 260, "r": 24, "t": 20, "b": 40},
            xaxis={"title": "incremental USD / month", "type": "log"},
            yaxis={"autorange": "reversed"},
            legend={"orientation": "h", "y": 1.12},
        )
    )
    return fig


def _measured_vs_modeled_fig(vs: Any) -> go.Figure:
    """Grouped bars: measured prior-day vs modeled monthly per use_case.

    Only use_cases that have a modeled line are shown side-by-side (the platform
    overhead tags — _silver_etl, realtime_ingestion … — have no per-use-case
    model line, so they're measured-only and omitted from this comparison).
    Measured is prior-day USD; modeled is USD/month at 25k — different windows,
    so the chart compares *shape* across use-cases, not absolute magnitudes.
    """
    paired = vs[vs["modeled_usd_per_month"].notna()].copy()
    if paired.empty:
        return empty_figure("No use_case keys line up between snapshot and model")
    labels = [str(lbl) for lbl in paired["label"]]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=labels,
            x=paired["measured_usd"].fillna(0.0),
            orientation="h",
            name="measured (USD/day)",
            marker_color=COLORS["good"],
        )
    )
    fig.add_trace(
        go.Bar(
            y=labels,
            x=paired["modeled_usd_per_month"],
            orientation="h",
            name="modeled (USD/month, 25k)",
            marker_color=COLORS["accent"],
        )
    )
    fig.update_layout(
        **base_layout(
            height=320,
            barmode="group",
            margin={"l": 220, "r": 24, "t": 20, "b": 40},
            xaxis={"title": "USD", "type": "log"},
            yaxis={"autorange": "reversed"},
            legend={"orientation": "h", "y": 1.15},
        )
    )
    return fig


def _grand_total_block(totals: cm.CostTotals) -> html.Div:
    def _row(label: str, proto: float, target: float) -> html.Tr:
        return html.Tr(
            [
                html.Td(label, style={"padding": "6px 12px", "color": COLORS["muted"]}),
                html.Td(
                    f"${proto:,.0f}",
                    style={"padding": "6px 12px", "textAlign": "right"},
                ),
                html.Td(
                    f"${target:,.0f}",
                    style={"padding": "6px 12px", "textAlign": "right"},
                ),
            ]
        )

    header = html.Tr(
        [
            html.Th("", style={"padding": "6px 12px"}),
            html.Th(
                f"{totals.prototype_meters:,}",
                style={"padding": "6px 12px", "textAlign": "right"},
            ),
            html.Th(
                f"{totals.target_meters:,}",
                style={"padding": "6px 12px", "textAlign": "right"},
            ),
        ]
    )
    body = [
        _row("Baseline pipeline", totals.baseline_usd_proto, totals.baseline_usd_target),
        _row("All 9 use-cases", totals.use_cases_usd_proto, totals.use_cases_usd_target),
        html.Tr(
            [
                html.Td(
                    "GRAND TOTAL / month",
                    style={
                        "padding": "8px 12px",
                        "fontWeight": 700,
                        "color": COLORS["good"],
                    },
                ),
                html.Td(
                    f"${totals.grand_total_usd_proto:,.0f}",
                    style={
                        "padding": "8px 12px",
                        "textAlign": "right",
                        "fontWeight": 700,
                        "color": COLORS["good"],
                    },
                ),
                html.Td(
                    f"${totals.grand_total_usd_target:,.0f}",
                    style={
                        "padding": "8px 12px",
                        "textAlign": "right",
                        "fontWeight": 700,
                        "color": COLORS["good"],
                    },
                ),
            ]
        ),
    ]
    return html.Div(
        [
            html.Table(
                [html.Thead(header), html.Tbody(body)],
                style={
                    "width": "100%",
                    "borderCollapse": "collapse",
                    "color": COLORS["text"],
                },
            ),
            html.Div(
                f"Extrapolation factor: {totals.extrapolation_factor}× "
                f"({totals.target_meters:,} / {totals.prototype_meters:,} meters). "
                "All assumptions live in cost_model/pricing.yaml.",
                style={
                    "color": COLORS["muted"],
                    "fontSize": "0.78rem",
                    "marginTop": "12px",
                },
            ),
        ]
    )
