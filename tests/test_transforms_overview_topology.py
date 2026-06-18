"""Tests for app.transforms.overview and app.transforms.topology helpers."""

from __future__ import annotations

import pandas as pd

from app.transforms import overview, topology
from tests.conftest_app import make_backend


def test_count_true_handles_missing_and_nulls() -> None:
    df = pd.DataFrame({"flag": pd.array([True, False, None, True], dtype="boolean")})
    assert overview.count_true(df, "flag") == 2
    assert overview.count_true(df, "absent") == 0
    assert overview.count_true(pd.DataFrame(), "flag") == 0


def test_fleet_load_curve_scales_linearly() -> None:
    b = make_backend()
    intervals = b._intervals_df()
    base = overview.fleet_load_curve(intervals, hours=24, scale=1.0)
    scaled = overview.fleet_load_curve(intervals, hours=24, scale=10.0)
    assert len(base) == len(scaled)
    # Power scales linearly with the scale factor.
    ratio = scaled["active_power_kw"].sum() / base["active_power_kw"].sum()
    assert abs(ratio - 10.0) < 1e-6


def _curve_export_kw(interval_seconds: int, export_wh: float) -> float:
    """export_kw for a single interval row at the given cadence."""
    df = pd.DataFrame(
        {
            "meter_id": ["M1"],
            "event_ts": [pd.Timestamp("2026-06-18T00:00:00Z")],
            "interval_seconds": [interval_seconds],
            "active_power_w": [0.0],
            "apparent_power_va": [0.0],
            "energy_export_wh": [export_wh],
        }
    )
    out = overview.fleet_load_curve(df, hours=24, scale=1.0)
    return float(out["export_kw"].iloc[0])


def test_fleet_load_curve_export_kw_is_cadence_aware() -> None:
    """Wh->kW must use 3600/interval_seconds, not a hardcoded x4.

    1000 Wh exported in one interval is a different *average power* depending on
    how long that interval is: 4 kW over 15 min vs 12 kW over 5 min.
    """
    kw_900 = _curve_export_kw(900, 1000.0)  # 1000 Wh / 0.25 h = 4 kW (legacy x4)
    kw_300 = _curve_export_kw(300, 1000.0)  # 1000 Wh / (1/12) h = 12 kW
    assert abs(kw_900 - 4.0) < 1e-9
    assert abs(kw_300 - 12.0) < 1e-9
    # Same energy at the 3x-shorter (5-min) cadence is 3x the average power.
    assert abs(kw_300 / kw_900 - 3.0) < 1e-9


def test_fleet_load_curve_empty() -> None:
    out = overview.fleet_load_curve(pd.DataFrame(columns=["event_ts"]), hours=24)
    assert out.empty
    assert "active_power_kw" in out.columns


def test_device_type_mix_counts() -> None:
    b = make_backend()
    mix = overview.device_type_mix(b.meter_dim())
    assert set(mix.columns) == {"device_type", "count"}
    assert mix["count"].sum() == len(b.meter_dim())


def test_topology_feeder_and_cluster_summaries() -> None:
    b = make_backend()
    topo = b.grid_topology()
    feeders = topology.feeder_summary(topo)
    assert "feeder_id" in feeders.columns
    assert (feeders["agreement_rate"] <= 1.0).all()

    first_feeder = str(feeders.iloc[0]["feeder_id"])
    clusters = topology.cluster_summary(topo, feeder_id=first_feeder)
    assert not clusters.empty
    # All clusters in this view belong to the chosen feeder.
    assert clusters["inferred_cluster_id"].str.startswith(first_feeder).all()


def test_topology_cluster_members_and_agreement() -> None:
    b = make_backend()
    topo = b.grid_topology()
    cluster_id = str(topo.iloc[0]["inferred_cluster_id"])
    members = topology.cluster_members(topo, cluster_id)
    assert (members["inferred_cluster_id"] == cluster_id).all()

    metrics = topology.topology_agreement(topo)
    assert metrics["n_meters"] > 0
    assert 0.0 <= metrics["agreement_rate"] <= 1.0


def test_topology_agreement_empty() -> None:
    metrics = topology.topology_agreement(pd.DataFrame())
    assert metrics["n_meters"] == 0
    assert metrics["agreement_rate"] == 0.0
