"""Tests for the Spark-free helper paths in analytics.jobs.

These cover the bits of the job wrappers that carry logic beyond pure
delegation -- the local Silver build and the per-feeder topology fan-out -- so
they are exercised without a SparkSession.
"""

from __future__ import annotations

import json

from analytics.core.silver import SILVER_INTERVAL_COLUMNS
from analytics.jobs.gold_grid_topology import map_topology_by_feeder
from analytics.jobs.silver_interval import build_silver_pandas
from tests.fixtures_analytics import shared_transformer_intervals, to_frame
from tests.test_silver import VALID_MSG


def test_build_silver_pandas_parses_and_dedups() -> None:
    dup = json.dumps(VALID_MSG)
    df = build_silver_pandas([dup, dup])
    assert list(df.columns) == list(SILVER_INTERVAL_COLUMNS)
    # Same (meter_id, event_ts) twice -> one deduped row.
    assert len(df) == 1


def test_build_silver_pandas_skips_bad_lines() -> None:
    df = build_silver_pandas([json.dumps(VALID_MSG), "{garbage", json.dumps(VALID_MSG)])
    assert len(df) == 1  # one valid (deduped) + bad skipped


def test_map_topology_by_feeder_namespaces_clusters() -> None:
    # Two feeders, each with its own shared-transformer group.
    rows = shared_transformer_intervals(
        "TX-0001", ["MTR-A1", "MTR-A2"], seed=1
    ) + shared_transformer_intervals("TX-0100", ["MTR-B1", "MTR-B2"], seed=44)
    df = to_frame(rows)
    df.loc[df["meter_id"].isin(["MTR-A1", "MTR-A2"]), "feeder_id"] = "FDR-001"
    df.loc[df["meter_id"].isin(["MTR-B1", "MTR-B2"]), "feeder_id"] = "FDR-002"

    out = map_topology_by_feeder(df, corr_threshold=0.7)
    # Cluster ids are feeder-namespaced strings, so no collision across feeders.
    a_clusters = set(out.loc[out["feeder_id"] == "FDR-001", "inferred_cluster_id"])
    b_clusters = set(out.loc[out["feeder_id"] == "FDR-002", "inferred_cluster_id"])
    assert a_clusters.isdisjoint(b_clusters)
    assert all(c.startswith("FDR-001-") for c in a_clusters)
    assert all(c.startswith("FDR-002-") for c in b_clusters)


def test_map_topology_by_feeder_empty() -> None:
    import pandas as pd

    out = map_topology_by_feeder(pd.DataFrame(columns=["meter_id", "feeder_id"]))
    assert out.empty
