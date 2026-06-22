"""Cost page — measured cost of one e2e run, extrapolated to a month.

The cost feature relies SOLELY on real measured spend: the prior-day tagged
Databricks cost the ``cost_snapshot`` job logs into
``gold_cost_attribution_daily`` (read through the app's data backend). There is
no synthetic / heuristic model.

Flow:
  1. The latest snapshot day == the MEASURED cost of one end-to-end pipeline run
     (sum of ``cost_usd`` / ``dbu_quantity`` over that day).
  2. Monthly = per-run cost × runs-per-month, where runs-per-month is derived
     from the ``e2e_pipeline`` job's schedule (its Quartz cron) and is editable
     in the UI.
  3. The monthly figure is broken down per use_case and, within each, per SKU.
  4. system.billing lags hours, so right after a run the breakdown rows may be
     sparse — the page says so plainly and never fabricates numbers.
"""

from __future__ import annotations

from typing import Any

import plotly.graph_objects as go
from dash import Dash, Input, Output, dcc, html

from app import backend_singleton as bk
from app.components import data_table, kpi_card, kpi_row, panel
from app.theme import COLORS, base_layout, empty_figure
from app.transforms import cost as cm

_DEFAULT_RPM, _RPM_BASIS = cm.default_runs_per_month()

_BILLING_LAG_NOTE = (
    "Figures are real measured spend from system.billing (logged daily into "
    "gold_cost_attribution_daily by the cost_snapshot job). system.billing lags "
    "several hours, so immediately after a run the per-use-case / per-SKU rows "
    "may be sparse — the breakdown is correct and the dollar figures fill in as "
    "billing lands. No numbers are estimated or fabricated."
)


def _runs_per_month_control() -> html.Div:
    return html.Div(
        [
            html.Label(
                "Runs per month",
                htmlFor="cost-runs-per-month",
                style={"color": COLORS["muted"], "fontSize": "0.85rem", "marginRight": "8px"},
            ),
            dcc.Input(
                id="cost-runs-per-month",
                type="number",
                value=_DEFAULT_RPM,
                min=0,
                step=0.1,
                debounce=True,
                style={
                    "width": "90px",
                    "background": COLORS.get("panel", "#1a1a1a"),
                    "color": COLORS["text"],
                    "border": f"1px solid {COLORS['muted']}",
                    "borderRadius": "6px",
                    "padding": "4px 8px",
                },
            ),
            html.Span(
                f"basis: {_RPM_BASIS}",
                style={"color": COLORS["muted"], "fontSize": "0.78rem", "marginLeft": "10px"},
            ),
        ],
        style={"display": "flex", "alignItems": "center", "padding": "6px 0"},
    )


def layout() -> html.Div:
    return html.Div(
        [
            html.Div(
                _BILLING_LAG_NOTE,
                style={
                    "color": COLORS["muted"],
                    "fontSize": "0.85rem",
                    "padding": "4px 0 8px",
                },
            ),
            _runs_per_month_control(),
            html.Div(id="cost-kpis"),
            html.Div(id="cost-basis-line"),
            panel(
                "Monthly cost per use-case (measured run × runs/month)",
                dcc.Graph(id="cost-usecase-fig", config={"displayModeBar": False}),
                subtitle="Extrapolated USD/month, one bar per measured use_case",
            ),
            html.Div(
                [
                    html.Div(
                        panel(
                            "Per use-case",
                            html.Div(id="cost-by-uc"),
                            subtitle="DBU/run, $/run, $/month",
                        ),
                        style={"flex": "1", "minWidth": "340px"},
                    ),
                    html.Div(
                        panel(
                            "Per use-case × SKU",
                            html.Div(id="cost-by-uc-sku"),
                            subtitle="The SKUs involved in each use case",
                        ),
                        style={"flex": "1.3", "minWidth": "440px"},
                    ),
                ],
                style={"display": "flex", "gap": "18px", "flexWrap": "wrap"},
            ),
        ]
    )


def register(app: Dash) -> None:
    @app.callback(
        Output("cost-kpis", "children"),
        Output("cost-basis-line", "children"),
        Output("cost-usecase-fig", "figure"),
        Output("cost-by-uc", "children"),
        Output("cost-by-uc-sku", "children"),
        Input("cost-runs-per-month", "value"),
    )
    def _load(runs_per_month: float | None) -> tuple[Any, Any, go.Figure, Any, Any]:
        rpm = float(runs_per_month) if runs_per_month and runs_per_month > 0 else _DEFAULT_RPM
        snapshot = bk.backend().cost_attribution_daily()

        if snapshot.empty:
            note = html.Div(
                "No cost snapshot yet — run the e2e_pipeline job and let the "
                "cost_snapshot job log the prior day's tagged spend into "
                "gold_cost_attribution_daily (system.billing is not real-time, so "
                "this lands a few hours after the run). The breakdown below fills "
                "in once the snapshot exists.",
                style={"color": COLORS["muted"], "fontSize": "0.9rem", "padding": "8px 0"},
            )
            empty_kpis = kpi_row(
                [
                    kpi_card("Measured 1 run", "$0.00", sub="no snapshot yet", tone="accent"),
                    kpi_card("Runs / month", f"{rpm:g}", tone="warn"),
                    kpi_card("Extrapolated / month", "$0.00", sub="awaiting billing", tone="good"),
                ]
            )
            return empty_kpis, note, empty_figure("No cost snapshot yet"), note, note

        snapshot_date = snapshot["usage_date"].iloc[0]
        date_str = snapshot_date.strftime("%Y-%m-%d")
        per_run = cm.measured_total(snapshot)
        per_run_dbu = cm.measured_total_dbu(snapshot)
        monthly = cm.extrapolate_monthly(per_run, rpm)

        by_uc = cm.monthly_by_use_case(snapshot, rpm)
        by_uc_sku = cm.monthly_by_use_case_x_sku(snapshot, rpm)

        kpis = kpi_row(
            [
                kpi_card(
                    "Measured 1 run",
                    f"${per_run:,.2f}",
                    sub=f"snapshot {date_str} · {per_run_dbu:,.1f} DBU",
                    tone="accent",
                ),
                kpi_card("Runs / month", f"{rpm:g}", sub=_RPM_BASIS, tone="warn"),
                kpi_card(
                    "Extrapolated / month",
                    f"${monthly:,.2f}",
                    sub=f"{by_uc['use_case'].nunique()} use-cases",
                    tone="good",
                ),
                kpi_card(
                    "Top use_case / month",
                    by_uc["use_case"].iloc[0] if not by_uc.empty else "—",
                    sub=(
                        f"${by_uc['cost_usd_per_month'].iloc[0]:,.2f}"
                        if not by_uc.empty
                        else None
                    ),
                    tone="bad",
                ),
            ]
        )

        basis = html.Div(
            [
                html.Span("Basis: ", style={"color": COLORS["muted"]}),
                html.Span(
                    f"measured 1 run = ${per_run:,.2f}  ×  {rpm:g} runs/month  "
                    f"=  ${monthly:,.2f}/month",
                    style={"fontWeight": 600, "color": COLORS["text"]},
                ),
            ],
            style={"fontSize": "0.95rem", "padding": "6px 0 2px"},
        )

        return (
            kpis,
            basis,
            _usecase_fig(by_uc),
            data_table(by_uc.round(2), page_size=12, table_id="cost-uc-table"),
            data_table(by_uc_sku.round(2), page_size=14, table_id="cost-uc-sku-table"),
        )


def _usecase_fig(by_uc: Any) -> go.Figure:
    if by_uc.empty:
        return empty_figure("No measured use_case rows yet")
    ordered = by_uc.sort_values("cost_usd_per_month", ascending=True)
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=[str(u) for u in ordered["use_case"]],
            x=ordered["cost_usd_per_month"],
            orientation="h",
            marker_color=COLORS["good"],
            name="USD / month",
        )
    )
    fig.update_layout(
        **base_layout(
            height=380,
            margin={"l": 220, "r": 24, "t": 20, "b": 40},
            xaxis={"title": "extrapolated USD / month"},
            yaxis={"autorange": "reversed"},
            showlegend=False,
        )
    )
    return fig
