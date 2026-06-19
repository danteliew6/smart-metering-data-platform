"""Unit tests for analytics.core.topology (voltage-correlation clustering)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from analytics.core.topology import (
    GOLD_GRID_TOPOLOGY_COLUMNS,
    chunk_meter_ids,
    cluster_by_voltage_correlation,
    map_topology,
    map_topology_bounded,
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


def test_chunk_meter_ids_bounds_and_covers() -> None:
    # 4500 meters, cap 2000 -> 3 deterministic chunks of <= 2000 covering all ids.
    ids = [f"MTR-{i:06d}" for i in range(4500)]
    chunks = chunk_meter_ids(ids, 2000)
    assert [len(c) for c in chunks] == [2000, 2000, 500]
    assert all(len(c) <= 2000 for c in chunks)
    assert sorted(m for c in chunks for m in c) == sorted(ids)
    # Chunks are disjoint and order-independent (sorted before slicing).
    assert chunk_meter_ids(list(reversed(ids)), 2000) == chunks


def test_chunk_meter_ids_single_chunk_when_under_cap() -> None:
    assert chunk_meter_ids(["b", "a", "c"], 2000) == [["a", "b", "c"]]
    assert chunk_meter_ids([], 2000) == []


def test_map_topology_bounded_subbatches_and_preserves_schema() -> None:
    # Two correlated pairs on one feeder; cap at 2 meters forces two sub-batches.
    rows = shared_transformer_intervals(
        "TX-0001", ["MTR-A1", "MTR-A2"], seed=1
    ) + shared_transformer_intervals("TX-0002", ["MTR-B1", "MTR-B2"], seed=44)
    out = map_topology_bounded(to_frame(rows), corr_threshold=0.7, max_group_meters=2)

    assert list(out.columns) == list(GOLD_GRID_TOPOLOGY_COLUMNS)
    assert set(out["meter_id"]) == {"MTR-A1", "MTR-A2", "MTR-B1", "MTR-B2"}
    indexed = out.set_index("meter_id")
    # Correlation still works WITHIN each bounded sub-batch.
    assert (
        indexed.loc["MTR-A1", "inferred_cluster_id"] == indexed.loc["MTR-A2", "inferred_cluster_id"]
    )
    assert (
        indexed.loc["MTR-B1", "inferred_cluster_id"] == indexed.loc["MTR-B2", "inferred_cluster_id"]
    )
    # Two distinct sub-batch namespaces (c0-*, c1-*).
    assert {cid.split("-", 1)[0] for cid in out["inferred_cluster_id"]} == {"c0", "c1"}


def test_map_topology_bounded_matches_map_topology_when_under_cap() -> None:
    # With a cap above the meter count there is a single sub-batch, so the rows
    # equal map_topology apart from the "c0-" cluster-id prefix.
    df = _two_transformer_frame()
    bounded = map_topology_bounded(df, corr_threshold=0.7, max_group_meters=2000)
    base = map_topology(df, corr_threshold=0.7)
    assert all(cid.startswith("c0-") for cid in bounded["inferred_cluster_id"])
    stripped = bounded.assign(
        inferred_cluster_id=bounded["inferred_cluster_id"].str.replace("c0-", "", n=1)
    )
    sort_keys = ["meter_id"]
    pd.testing.assert_frame_equal(
        stripped.sort_values(sort_keys).reset_index(drop=True),
        base.astype({"inferred_cluster_id": str}).sort_values(sort_keys).reset_index(drop=True),
    )
