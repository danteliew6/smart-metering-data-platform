"""Fleet-overview transforms (KPIs, load curve) — pure pandas.

Kept backend-agnostic: these operate on a ``silver_interval``-shaped frame and
are reused by the mock backend (to compute KPIs) and the overview page.
"""

from __future__ import annotations

import pandas as pd


def count_true(df: pd.DataFrame, column: str) -> int:
    """Count truthy values in a (possibly nullable-boolean) column."""
    if df.empty or column not in df.columns:
        return 0
    return int(df[column].fillna(False).astype(bool).sum())


def fleet_load_curve(
    intervals: pd.DataFrame, *, hours: int = 24, scale: float = 1.0
) -> pd.DataFrame:
    """Aggregate interval rows into a fleet load curve.

    One row per ``event_ts`` with summed power, scaled up by ``scale`` to
    represent the full configured fleet (the mock backend simulates a smaller
    sample then linearly scales — consistent with CONTRACT §2's extrapolation
    model). Columns: ``event_ts``, ``active_power_kw``, ``apparent_power_kva``,
    ``export_kw``, ``meter_count``.
    """
    if intervals.empty:
        return pd.DataFrame(
            columns=[
                "event_ts",
                "active_power_kw",
                "apparent_power_kva",
                "export_kw",
                "meter_count",
            ]
        )

    max_ts = intervals["event_ts"].max()
    cutoff = max_ts - pd.Timedelta(hours=hours)
    window = intervals[intervals["event_ts"] > cutoff].copy()

    # Convert each row's interval energy (Wh) to average power (W) BEFORE summing,
    # using the per-row cadence factor 3600/interval_seconds (4 at 15-min, 12 at
    # 5-min). Doing it per row keeps the curve correct even across mixed cadences.
    window["_export_w"] = window["energy_export_wh"] * 3600.0 / window["interval_seconds"]

    grp = window.groupby("event_ts")
    out = grp.agg(
        active_power_w=("active_power_w", "sum"),
        apparent_power_va=("apparent_power_va", "sum"),
        export_w=("_export_w", "sum"),
        meter_count=("meter_id", "nunique"),
    ).reset_index()

    out["active_power_kw"] = out["active_power_w"] / 1000.0 * scale
    out["apparent_power_kva"] = out["apparent_power_va"] / 1000.0 * scale
    out["export_kw"] = out["export_w"] / 1000.0 * scale
    out["meter_count"] = (out["meter_count"] * scale).round().astype("int64")

    return (
        out[
            [
                "event_ts",
                "active_power_kw",
                "apparent_power_kva",
                "export_kw",
                "meter_count",
            ]
        ]
        .sort_values("event_ts")
        .reset_index(drop=True)
    )


def device_type_mix(meter_dim: pd.DataFrame) -> pd.DataFrame:
    """Count meters by ``device_type`` for the overview composition chart."""
    if meter_dim.empty:
        return pd.DataFrame(columns=["device_type", "count"])
    counts = meter_dim.groupby("device_type").size().reset_index(name="count")
    return counts.sort_values("count", ascending=False).reset_index(drop=True)
