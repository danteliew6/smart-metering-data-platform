"""EV / PV Detection panel (use-case 3).

Two complementary views of the same question — which meters are EVs / PV
prosumers, independent of the declared ``device_type``:

* **Rule-based** (``gold_ev_pv_detection``): export-fraction + current-burst
  heuristics with hand-tuned confidences. Always available.
* **Model** (``gold_ev_pv_predictions``): the supervised classifier's batch
  inference, with calibrated ``ev_proba``/``pv_proba``. Present only once the
  ``score_ev_pv`` job has written predictions; the page falls back to a clear
  "no predictions yet" message otherwise rather than erroring.

A radio toggle switches the confidence scatters + comparison between the two
sources, and a dedicated panel shows where the model and the rules disagree.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go
from dash import Dash, Input, Output, dcc, html

from app import backend_singleton as bk
from app.components import data_table, kpi_card, kpi_row, panel
from app.theme import COLORS, base_layout, empty_figure


def layout() -> html.Div:
    return html.Div(
        [
            html.Div(id="evpv-kpis"),
            panel(
                "Classifier source",
                dcc.RadioItems(
                    id="evpv-source",
                    options=[
                        {"label": "  Rule-based (gold_ev_pv_detection)", "value": "rule"},
                        {"label": "  Model (gold_ev_pv_predictions)", "value": "model"},
                    ],
                    value="rule",
                    inline=True,
                    labelStyle={"marginRight": "22px", "color": COLORS["text"]},
                    inputStyle={"marginRight": "6px"},
                ),
                subtitle="Switch the confidence scatters and comparison below "
                "between the heuristic rules and the supervised model.",
            ),
            html.Div(
                [
                    html.Div(
                        panel(
                            "PV detection — export/probability vs confidence",
                            dcc.Graph(id="evpv-pv-scatter", config={"displayModeBar": False}),
                            subtitle="is_pv when export_fraction ≥ 0.05 (rule) / proba ≥ 0.5 (model)",
                        ),
                        style={"flex": "1", "minWidth": "340px"},
                    ),
                    html.Div(
                        panel(
                            "EV detection — bursts/probability vs confidence",
                            dcc.Graph(id="evpv-ev-scatter", config={"displayModeBar": False}),
                            subtitle="is_ev when ≥ 2 bursts (rule) / proba ≥ 0.5 (model)",
                        ),
                        style={"flex": "1", "minWidth": "340px"},
                    ),
                ],
                style={"display": "flex", "gap": "18px", "flexWrap": "wrap"},
            ),
            panel(
                "Detected class vs declared device_type",
                dcc.Graph(id="evpv-compare", config={"displayModeBar": False}),
                subtitle="How the selected classifier aligns with the declared meter type",
            ),
            panel(
                "Model vs rule — where they disagree",
                html.Div(id="evpv-agreement"),
                subtitle="Per-meter agreement between gold_ev_pv_predictions and "
                "gold_ev_pv_detection (model-only view of the data)",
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
        Output("evpv-agreement", "children"),
        Output("evpv-table", "children"),
        Input("evpv-source", "value"),
    )
    def _load(source: str) -> tuple[Any, go.Figure, go.Figure, go.Figure, Any, Any]:
        rule = bk.backend().ev_pv_detection()
        preds = bk.backend().ev_pv_predictions()
        has_model = not preds.empty
        use_model = source == "model" and has_model

        kpis = _kpis(rule, preds, has_model)

        if use_model:
            pv_fig = _conf_scatter(preds, "pv_proba", "pv_proba", "pred_is_pv", COLORS["pv"], 0.5)
            ev_fig = _conf_scatter(preds, "ev_proba", "ev_proba", "pred_is_ev", COLORS["ev"], 0.5)
            compare = _compare(preds, "pred_is_ev", "pred_is_pv")
            detected = (
                preds[preds["pred_is_pv"].fillna(False) | preds["pred_is_ev"].fillna(False)]
                .sort_values(["pred_is_ev", "pred_is_pv"], ascending=False)
                .round(3)
            )
        else:
            pv_fig = _conf_scatter(
                rule, "export_fraction", "pv_confidence", "is_pv", COLORS["pv"], 0.05
            )
            ev_fig = _conf_scatter(
                rule, "burst_fraction", "ev_confidence", "is_ev", COLORS["ev"], None
            )
            compare = _compare(rule, "is_ev", "is_pv")
            detected = (
                rule[rule["is_pv"].fillna(False) | rule["is_ev"].fillna(False)]
                .sort_values(["is_ev", "is_pv"], ascending=False)
                .round(3)
            )
            if source == "model" and not has_model:
                msg = empty_figure("No model predictions yet — run the score_ev_pv job")
                pv_fig, ev_fig, compare = msg, msg, msg

        return (
            kpis,
            pv_fig,
            ev_fig,
            compare,
            _agreement_block(rule, preds, has_model),
            data_table(detected, table_id="evpv-detected"),
        )


def _kpis(rule: Any, preds: Any, has_model: bool) -> Any:
    n = len(rule)
    n_pv = int(rule["is_pv"].fillna(False).sum())
    n_ev = int(rule["is_ev"].fillna(False).sum())
    if has_model:
        model_pv = int(preds["pred_is_pv"].fillna(False).sum())
        model_ev = int(preds["pred_is_ev"].fillna(False).sum())
        model_card = kpi_card(
            "Model PV / EV",
            f"{model_pv:,} / {model_ev:,}",
            sub=f"v{preds['model_version'].iloc[0]}",
            tone="accent",
        )
    else:
        model_card = kpi_card("Model PV / EV", "—", sub="no predictions yet", tone="muted")
    return kpi_row(
        [
            kpi_card("Meters classified", f"{n:,}"),
            kpi_card("Rule PV detected", f"{n_pv:,}", tone="pv"),
            kpi_card("Rule EV detected", f"{n_ev:,}", tone="ev"),
            model_card,
        ]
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


def _compare(df: Any, ev_col: str, pv_col: str) -> go.Figure:
    df = df.copy()

    def _label(row: Any) -> str:
        is_ev = bool(row[ev_col])
        is_pv = bool(row[pv_col])
        if is_ev and is_pv:
            return "EV+PV"
        if is_ev:
            return "EV"
        if is_pv:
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


def agreement_stats(rule: Any, preds: Any) -> tuple[pd.DataFrame, int, int]:
    """Per-class rule-vs-model agreement counts + (n_total, n_unscored).

    Joins LEFT from the rule/detection frame (the complete meter set) so meters
    the model has not scored — e.g. after a partial scoring run — are surfaced
    and counted as ``unscored`` rather than silently dropped (an inner join would
    hide them and overstate agreement). Agreement % is computed over the SCORED
    subset only, so it isn't diluted by meters the model never saw. Pure pandas
    so the audit maths is unit-testable.
    """
    merged = rule[["meter_id", "is_ev", "is_pv"]].merge(
        preds[["meter_id", "pred_is_ev", "pred_is_pv"]], on="meter_id", how="left"
    )
    # A meter is "scored" when the model produced a prediction for it; after the
    # left join, unscored meters carry NaN in both pred columns.
    scored_mask = merged["pred_is_ev"].notna() & merged["pred_is_pv"].notna()
    n_total = len(merged)
    n_unscored = int((~scored_mask).sum())
    scored = merged[scored_mask]
    n_scored = len(scored)

    rows = []
    for label, rcol, pcol in [("EV", "is_ev", "pred_is_ev"), ("PV", "is_pv", "pred_is_pv")]:
        r = scored[rcol].fillna(False).astype(bool)
        p = scored[pcol].fillna(False).astype(bool)
        agree = int((r == p).sum())
        rows.append(
            {
                "class": label,
                "agree": agree,
                "rule_only": int((r & ~p).sum()),
                "model_only": int((~r & p).sum()),
                "unscored": n_unscored,
                "agreement_pct": round(100.0 * agree / n_scored, 1) if n_scored else 0.0,
            }
        )
    return pd.DataFrame(rows), n_total, n_unscored


def _agreement_block(rule: Any, preds: Any, has_model: bool) -> Any:
    """Render the rule-vs-model agreement table (see :func:`agreement_stats`)."""
    if not has_model:
        return html.Div(
            "No model predictions yet — run the score_ev_pv job to populate "
            "gold_ev_pv_predictions, then the model view and this comparison "
            "will light up.",
            style={"color": COLORS["muted"], "fontSize": "0.85rem", "padding": "8px 0"},
        )

    stats, n_total, n_unscored = agreement_stats(rule, preds)
    table = data_table(stats, page_size=2, table_id="evpv-agreement-table")
    note = html.Div(
        f"{n_unscored:,} of {n_total:,} meters lack a model score "
        "(agreement % is over the scored subset).",
        style={"color": COLORS["muted"], "fontSize": "0.8rem", "marginTop": "8px"},
    )
    return html.Div([table, note])
