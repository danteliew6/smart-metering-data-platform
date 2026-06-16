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
    window = intervals[intervals["event_ts"] > cutoff]

    grp = window.groupby("event_ts")
    out = grp.agg(
        active_power_w=("active_power_w", "sum"),
        apparent_power_va=("apparent_power_va", "sum"),
        export_wh=("energy_export_wh", "sum"),
        meter_count=("meter_id", "nunique"),
    ).reset_index()

    out["active_power_kw"] = out["active_power_w"] / 1000.0 * scale
    out["apparent_power_kva"] = out["apparent_power_va"] / 1000.0 * scale
    # energy_export_wh per 15-min interval → kW: ×4 (4 intervals/hour) /1000.
    out["export_kw"] = out["export_wh"] * 4 / 1000.0 * scale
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
