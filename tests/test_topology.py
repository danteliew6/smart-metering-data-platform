"""Unit tests for analytics.core.topology (voltage-correlation clustering)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from analytics.core.topology import (
    GOLD_GRID_TOPOLOGY_COLUMNS,
    cluster_by_voltage_correlation,
    map_topology,
)
from tests.fixtures_analytics import shared_transformer_intervals, to_frame


def _two_transformer_frame() -> pd.DataFrame:
    rows = shared_transformer_intervals(
        "TX-0001", ["MTR-A1", "MTR-A2", "MTR-A3"], seed=1
    ) + shared_transformer_intervals("TX-0002", ["MTR-B1", "MTR-B2", "MTR-B3"], seed=99)
    return to_frame(rows)


def test_pairwise_correlation_diagonal_is_one() -> None:
    df = _two_transformer_frame()
    clustering = cluster_by_voltage_correlation(df)
    assert np.allclose(np.diag(clustering.corr), 1.0)


def test_meters_on_same_transformer_cluster_together() -> None:
    df = _two_transformer_frame()
    clustering = cluster_by_voltage_correlation(df, corr_threshold=0.7)
    label = dict(zip(clustering.meter_ids, clustering.labels, strict=True))
    # All three A-meters share a cluster; likewise the B-meters.
    assert label["MTR-A1"] == label["MTR-A2"] == label["MTR-A3"]
    assert label["MTR-B1"] == label["MTR-B2"] == label["MTR-B3"]
    # And the two transformers form distinct clusters (different common signal).
    assert label["MTR-A1"] != label["MTR-B1"]


def test_map_topology_confirms_declared_membership() -> None:
    df = _two_transformer_frame()
    out = map_topology(df, corr_threshold=0.7)
    assert list(out.columns) == list(GOLD_GRID_TOPOLOGY_COLUMNS)
    # With clean shared-mode signal, every meter agrees with its declared TX
    # and each inferred cluster is pure (purity == 1.0).
    assert out["agrees_with_declared"].all()
    assert (out["cluster_purity"] == 1.0).all()
    assert set(out["cluster_size"]) == {3}


def test_misassigned_meter_flagged_as_disagreement() -> None:
    # Build A-cluster of 3 strongly-correlated meters, but declare one of them
    # onto the wrong transformer -> it should disagree with the dominant.
    rows = shared_transformer_intervals("TX-0001", ["MTR-A1", "MTR-A2", "MTR-A3"], seed=1)
    df = to_frame(rows)
    df.loc[df["meter_id"] == "MTR-A3", "transformer_id"] = "TX-9999"
    out = map_topology(df, corr_threshold=0.7).set_index("meter_id")
    # The three correlate into one cluster; dominant declared TX is TX-0001
    # (2 of 3), so the mislabelled MTR-A3 disagrees.
    assert out.loc["MTR-A3", "dominant_transformer_id"] == "TX-0001"
    assert bool(out.loc["MTR-A3", "agrees_with_declared"]) is False
    assert bool(out.loc["MTR-A1", "agrees_with_declared"]) is True


def test_uncorrelated_meters_do_not_cluster() -> None:
    # Two independent single meters with private noise only -> different clusters.
    rows = shared_transformer_intervals(
        "TX-0001", ["MTR-A1"], seed=1, common_amplitude=0.0
    ) + shared_transformer_intervals("TX-0002", ["MTR-B1"], seed=50, common_amplitude=0.0)
    clustering = cluster_by_voltage_correlation(to_frame(rows), corr_threshold=0.7)
    label = dict(zip(clustering.meter_ids, clustering.labels, strict=True))
    assert label["MTR-A1"] != label["MTR-B1"]


def test_empty_frame() -> None:
    out = map_topology(
        pd.DataFrame(columns=["meter_id", "event_ts", "voltage_v_avg", "transformer_id"])
    )
    assert out.empty
    assert list(out.columns) == list(GOLD_GRID_TOPOLOGY_COLUMNS)
