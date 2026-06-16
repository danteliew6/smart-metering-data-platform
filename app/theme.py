"""Shared visual theme: colours, Plotly template, and figure helpers.

Centralised so every page renders consistently and the view modules stay free
of hard-coded styling.
"""

from __future__ import annotations

from typing import Any

import plotly.graph_objects as go

# Palette — a calm "grid operations" dark theme.
COLORS: dict[str, str] = {
    "bg": "#0e1117",
    "panel": "#161b22",
    "panel_alt": "#1c2330",
    "border": "#2a313c",
    "text": "#e6edf3",
    "muted": "#8b949e",
    "accent": "#58a6ff",
    "good": "#3fb950",
    "warn": "#d29922",
    "bad": "#f85149",
    "pv": "#f2cc60",
    "ev": "#bc8cff",
}

# Categorical sequence for charts.
SEQUENCE: list[str] = [
    "#58a6ff",
    "#3fb950",
    "#bc8cff",
    "#f2cc60",
    "#f85149",
    "#39c5cf",
    "#db61a2",
]

DEVICE_COLORS: dict[str, str] = {
    "residential_single_phase": "#58a6ff",
    "residential_three_phase": "#39c5cf",
    "commercial_three_phase": "#3fb950",
    "pv_prosumer": "#f2cc60",
    "ev_charger_site": "#bc8cff",
}


def base_layout(**overrides: Any) -> dict[str, Any]:
    """A Plotly layout dict matching the app theme."""
    layout: dict[str, Any] = {
        "paper_bgcolor": COLORS["panel"],
        "plot_bgcolor": COLORS["panel"],
        "font": {"color": COLORS["text"], "family": "Inter, system-ui, sans-serif"},
        "margin": {"l": 56, "r": 24, "t": 48, "b": 48},
        "xaxis": {"gridcolor": COLORS["border"], "zerolinecolor": COLORS["border"]},
        "yaxis": {"gridcolor": COLORS["border"], "zerolinecolor": COLORS["border"]},
        "legend": {"bgcolor": "rgba(0,0,0,0)"},
        "colorway": SEQUENCE,
    }
    layout.update(overrides)
    return layout


def empty_figure(message: str = "No data") -> go.Figure:
    """A placeholder figure (used before callbacks populate real data)."""
    fig = go.Figure()
    fig.update_layout(**base_layout())
    fig.add_annotation(
        text=message,
        showarrow=False,
        font={"color": COLORS["muted"], "size": 16},
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
    )
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return fig
