"""Tests for the Spark-free helper paths in analytics.jobs.

These cover the bits of the job wrappers that carry logic beyond pure
delegation -- the local Silver build and the per-feeder topology fan-out -- so
they are exercised without a SparkSession.
"""

from __future__ import annotations

import json

from analytics.core.silver import SILVER_INTERVAL_COLUMNS, parse_payloads
from analytics.core.topology import GOLD_GRID_TOPOLOGY_COLUMNS
from analytics.jobs.gold_grid_topology import map_topology_by_feeder
from analytics.jobs.silver_interval import build_silver_pandas, dedup_by_ingest_order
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


def test_dedup_by_ingest_order_keeps_latest_ingested() -> None:
    # Two messages, same (meter_id, event_ts), different corrected value. The
    # one that ARRIVED later (higher ingest_ts) must win -- matching the core's
    # keep="last". Feed them parsed in earliest-first order, but with ingest
    # timestamps that say the -111.0 re-emission arrived second.
    early = json.loads(json.dumps(VALID_MSG))
    early["measurements"]["active_power_w"] = -999.0
    late = json.loads(json.dumps(VALID_MSG))
    late["measurements"]["active_power_w"] = -111.0  # corrected re-emission
    parsed = parse_payloads([json.dumps(early), json.dumps(late)])
    assert len(parsed) == 2

    deduped = dedup_by_ingest_order(
        parsed,
        ingest_ts=["2026-06-16T00:16:00Z", "2026-06-16T00:17:30Z"],
        ingest_uuid=["uuid-early", "uuid-late"],
    )
    assert len(deduped) == 1
    assert deduped.iloc[0]["active_power_w"] == -111.0


def test_dedup_by_ingest_order_is_independent_of_row_position() -> None:
    # Same as above but the late-arriving row is positioned FIRST in the parsed
    # frame; the ingest_ts ordering (not row position) must still pick it.
    late = json.loads(json.dumps(VALID_MSG))
    late["measurements"]["active_power_w"] = -111.0
    early = json.loads(json.dumps(VALID_MSG))
    early["measurements"]["active_power_w"] = -999.0
    parsed = parse_payloads([json.dumps(late), json.dumps(early)])

    deduped = dedup_by_ingest_order(
        parsed,
        # late row is first in the frame but has the LATER ingest_ts
        ingest_ts=["2026-06-16T00:17:30Z", "2026-06-16T00:16:00Z"],
        ingest_uuid=["uuid-late", "uuid-early"],
    )
    assert len(deduped) == 1
    assert deduped.iloc[0]["active_power_w"] == -111.0


def test_map_topology_by_feeder_namespaces_clusters() -> None:
    # Two feeders, each with its own shared-transformer group.
    rows = shared_transformer_intervals(
        "TX-0001", ["MTR-A1", "MTR-A2"], seed=1
    ) + shared_transformer_intervals("TX-0100", ["MTR-B1", "MTR-B2"], seed=44)
    df = to_frame(rows)
    df.loc[df["meter_id"].isin(["MTR-A1", "MTR-A2"]), "feeder_id"] = "FDR-001"
    df.loc[df["meter_id"].isin(["MTR-B1", "MTR-B2"]), "feeder_id"] = "FDR-002"

    out = map_topology_by_feeder(df, corr_threshold=0.7)
    # The written DataFrame must match the documented Gold schema exactly
    # (feeder_id is the 8th column, carried through from the core).
    assert list(out.columns) == list(GOLD_GRID_TOPOLOGY_COLUMNS)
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


def test_per_feeder_partition_matches_whole_frame() -> None:
    # The Gold job distributes the topology mapping with
    # `groupBy("feeder_id").applyInPandas(_map_one_feeder)`, where each executor
    # task runs `map_topology_by_feeder` over ONE feeder's rows. That refactor is
    # only correct if applying the helper per feeder-partition and concatenating
    # is identical to applying it once over the whole fleet (the old driver-side
    # path). This asserts exactly that equivalence -- the Spark-free proof that
    # the distributed version preserves rows, values, and schema.
    import pandas as pd

    rows = shared_transformer_intervals(
        "TX-0001", ["MTR-A1", "MTR-A2"], seed=1
    ) + shared_transformer_intervals("TX-0100", ["MTR-B1", "MTR-B2"], seed=44)
    df = to_frame(rows)
    df.loc[df["meter_id"].isin(["MTR-A1", "MTR-A2"]), "feeder_id"] = "FDR-001"
    df.loc[df["meter_id"].isin(["MTR-B1", "MTR-B2"]), "feeder_id"] = "FDR-002"

    whole = map_topology_by_feeder(df, corr_threshold=0.7)

    # Simulate the applyInPandas fan-out: one call per feeder group, concatenated.
    per_feeder = pd.concat(
        [map_topology_by_feeder(grp, corr_threshold=0.7) for _, grp in df.groupby("feeder_id")],
        ignore_index=True,
    )

    assert list(per_feeder.columns) == list(GOLD_GRID_TOPOLOGY_COLUMNS)
    # Order-independent comparison: applyInPandas does not guarantee group order.
    sort_keys = ["feeder_id", "meter_id"]
    pd.testing.assert_frame_equal(
        per_feeder.sort_values(sort_keys).reset_index(drop=True),
        whole.sort_values(sort_keys).reset_index(drop=True),
    )
