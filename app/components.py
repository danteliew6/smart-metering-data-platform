"""Reusable Dash UI components (KPI cards, panels, data tables).

Pure layout helpers — no callbacks, no data access — so pages compose them and
the look stays consistent.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from dash import dash_table, html

from app.theme import COLORS


def kpi_card(
    label: str, value: str, *, sub: str | None = None, tone: str = "accent"
) -> html.Div:
    """A single KPI tile: big value, label, optional sub-text."""
    accent = COLORS.get(tone, COLORS["accent"])
    children: list[Any] = [
        html.Div(label, style={"color": COLORS["muted"], "fontSize": "0.8rem"}),
        html.Div(
            value,
            style={
                "color": accent,
                "fontSize": "1.7rem",
                "fontWeight": 700,
                "lineHeight": 1.1,
                "marginTop": "4px",
            },
        ),
    ]
    if sub:
        children.append(
            html.Div(
                sub,
                style={
                    "color": COLORS["muted"],
                    "fontSize": "0.72rem",
                    "marginTop": "2px",
                },
            )
        )
    return html.Div(
        children,
        style={
            "background": COLORS["panel_alt"],
            "border": f"1px solid {COLORS['border']}",
            "borderRadius": "10px",
            "padding": "14px 16px",
            "flex": "1",
            "minWidth": "150px",
        },
    )


def kpi_row(cards: list[html.Div]) -> html.Div:
    """Lay out KPI cards in a responsive flex row."""
    return html.Div(
        cards,
        style={
            "display": "flex",
            "gap": "12px",
            "flexWrap": "wrap",
            "marginBottom": "18px",
        },
    )


def panel(title: str, children: Any, *, subtitle: str | None = None) -> html.Div:
    """A titled content panel."""
    header: list[Any] = [
        html.H3(
            title, style={"margin": 0, "fontSize": "1.05rem", "color": COLORS["text"]}
        )
    ]
    if subtitle:
        header.append(
            html.Div(
                subtitle,
                style={
                    "color": COLORS["muted"],
                    "fontSize": "0.8rem",
                    "marginTop": "2px",
                },
            )
        )
    return html.Div(
        [html.Div(header, style={"marginBottom": "12px"}), children],
        style={
            "background": COLORS["panel"],
            "border": f"1px solid {COLORS['border']}",
            "borderRadius": "12px",
            "padding": "18px 20px",
            "marginBottom": "18px",
        },
    )


def data_table(
    df: pd.DataFrame, *, page_size: int = 12, table_id: str | None = None
) -> Any:
    """A themed, sortable/filterable DataTable from a DataFrame."""
    return dash_table.DataTable(  # type: ignore[attr-defined]
        id=table_id or "data-table",
        data=df.to_dict("records"),
        columns=[{"name": _pretty(c), "id": c} for c in df.columns],
        page_size=page_size,
        sort_action="native",
        filter_action="native",
        style_table={"overflowX": "auto"},
        style_header={
            "backgroundColor": COLORS["panel_alt"],
            "color": COLORS["text"],
            "fontWeight": "600",
            "border": f"1px solid {COLORS['border']}",
        },
        style_cell={
            "backgroundColor": COLORS["panel"],
            "color": COLORS["text"],
            "border": f"1px solid {COLORS['border']}",
            "padding": "8px 10px",
            "fontSize": "0.82rem",
            "fontFamily": "ui-monospace, monospace",
            "textAlign": "left",
            "maxWidth": "220px",
            "overflow": "hidden",
            "textOverflow": "ellipsis",
        },
        style_data_conditional=[
            {"if": {"row_index": "odd"}, "backgroundColor": COLORS["panel_alt"]}
        ],
    )


def _pretty(col: str) -> str:
    return col.replace("_", " ").title()
