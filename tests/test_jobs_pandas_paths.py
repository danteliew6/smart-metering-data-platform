"""Tests for the Spark-free helper paths in analytics.jobs.

These cover the bits of the job wrappers that carry logic beyond pure
delegation -- the local Silver build and the per-feeder topology fan-out -- so
they are exercised without a SparkSession.
"""

from __future__ import annotations

import json

from analytics.core.silver import (
    SILVER_INTERVAL_COLUMNS,
    SILVER_METER_DIM_COLUMNS,
    build_meter_dim,
    build_silver_interval,
    parse_payloads,
)
from analytics.core.topology import GOLD_GRID_TOPOLOGY_COLUMNS
from analytics.jobs.gold_grid_topology import map_topology_by_feeder
from analytics.jobs.silver_interval import (
    build_silver_pandas,
    dedup_by_ingest_order,
    meter_dim_by_distinct,
)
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


def test_meter_dim_by_distinct_matches_core_build_meter_dim() -> None:
    # The Silver job builds silver_meter_dim distributively with
    # `select(topology).dropDuplicates(["meter_id"])` (build_meter_dim_spark)
    # instead of collecting the whole silver_interval to the driver via toPandas
    # -- the 8B-row driver-result-size failure. That refactor is only correct if
    # picking ONE row per meter equals the core's stable-sort + keep="last"
    # dimension. Topology is stable per meter, so they must match exactly.
    # meter_dim_by_distinct is the Spark-free mirror of the distributed dedup.
    import pandas as pd

    m2 = json.loads(json.dumps(VALID_MSG))
    m2["meter_id"] = "MTR-000000999"
    m2["transformer_id"] = "TX-0010"
    # Duplicate rows for MTR-000000123 (the dedup must collapse them to one).
    silver = build_silver_interval(
        [json.dumps(VALID_MSG), json.dumps(VALID_MSG), json.dumps(m2)]
    )

    distinct = meter_dim_by_distinct(silver)
    core = build_meter_dim(silver)

    assert list(distinct.columns) == list(SILVER_METER_DIM_COLUMNS)
    # One row per meter, identical topology values to the contract reference.
    sort_key = ["meter_id"]
    pd.testing.assert_frame_equal(
        distinct.sort_values(sort_key).reset_index(drop=True),
        core.sort_values(sort_key).reset_index(drop=True),
    )


def test_meter_dim_by_distinct_empty() -> None:
    import pandas as pd

    out = meter_dim_by_distinct(pd.DataFrame(columns=list(SILVER_INTERVAL_COLUMNS)))
    assert list(out.columns) == list(SILVER_METER_DIM_COLUMNS)
    assert out.empty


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
    # Cluster ids are namespaced by the GLOBALLY-UNIQUE feeder key
    # (region|substation|feeder), so no collision across feeders. The fixture's
    # default region/substation are R01/SS-001.
    a_clusters = set(out.loc[out["feeder_id"] == "FDR-001", "inferred_cluster_id"])
    b_clusters = set(out.loc[out["feeder_id"] == "FDR-002", "inferred_cluster_id"])
    assert a_clusters.isdisjoint(b_clusters)
    assert all(c.startswith("R01|SS-001|FDR-001::") for c in a_clusters)
    assert all(c.startswith("R01|SS-001|FDR-002::") for c in b_clusters)


def test_map_topology_by_feeder_groups_by_globally_unique_key() -> None:
    # feeder_id is NOT globally unique: the same FDR-001 label is reused under a
    # different substation. Grouping must be by the (region, substation, feeder)
    # chain, so these are TWO feeder groups -- not one. (Grouping on the bare
    # feeder_id, the production bug, would collapse them into a single group.)
    rows = shared_transformer_intervals(
        "TX-0001", ["MTR-A1", "MTR-A2"], seed=1
    ) + shared_transformer_intervals("TX-0100", ["MTR-B1", "MTR-B2"], seed=44)
    df = to_frame(rows)
    df["feeder_id"] = "FDR-001"  # identical bare feeder id for every meter
    df.loc[df["meter_id"].isin(["MTR-A1", "MTR-A2"]), "substation_id"] = "SS-001"
    df.loc[df["meter_id"].isin(["MTR-B1", "MTR-B2"]), "substation_id"] = "SS-002"

    out = map_topology_by_feeder(df, corr_threshold=0.7)
    # Distinct feeder namespaces == distinct composite keys == 2.
    feeder_keys = {cid.split("::", 1)[0] for cid in out["inferred_cluster_id"]}
    assert feeder_keys == {"R01|SS-001|FDR-001", "R01|SS-002|FDR-001"}
    # The A-meters and B-meters never share a cluster despite the shared bare id.
    a_clusters = set(out.loc[out["meter_id"].isin(["MTR-A1", "MTR-A2"]), "inferred_cluster_id"])
    b_clusters = set(out.loc[out["meter_id"].isin(["MTR-B1", "MTR-B2"]), "inferred_cluster_id"])
    assert a_clusters.isdisjoint(b_clusters)


def test_map_topology_by_feeder_subbatches_large_feeder() -> None:
    # One feeder with two correlated pairs. Cap groups at 2 meters -> the feeder
    # is sub-batched into 2 chunks of <= 2, and each chunk's correlated pair
    # still clusters together (correlation per bounded group works). All meters
    # land under the same globally-unique feeder key.
    rows = shared_transformer_intervals(
        "TX-0001", ["MTR-A1", "MTR-A2"], seed=1
    ) + shared_transformer_intervals("TX-0002", ["MTR-B1", "MTR-B2"], seed=44)
    df = to_frame(rows)  # all share the default R01/SS-001/FDR-001 chain

    out = map_topology_by_feeder(df, corr_threshold=0.7, max_group_meters=2).set_index("meter_id")
    assert list(out.reset_index().columns) == list(GOLD_GRID_TOPOLOGY_COLUMNS)
    # Sorted ids [A1,A2,B1,B2] -> chunk0={A1,A2}, chunk1={B1,B2}.
    assert out.loc["MTR-A1", "inferred_cluster_id"] == out.loc["MTR-A2", "inferred_cluster_id"]
    assert out.loc["MTR-B1", "inferred_cluster_id"] == out.loc["MTR-B2", "inferred_cluster_id"]
    # Distinct sub-batch namespaces under the one feeder key.
    keys = {cid.split("::", 1)[0] for cid in out["inferred_cluster_id"]}
    assert keys == {"R01|SS-001|FDR-001"}
    chunk_tags = {cid.split("::", 1)[1].split("-", 1)[0] for cid in out["inferred_cluster_id"]}
    assert chunk_tags == {"c0", "c1"}


def test_map_topology_by_feeder_empty() -> None:
    import pandas as pd

    out = map_topology_by_feeder(
        pd.DataFrame(columns=["meter_id", "region_id", "substation_id", "feeder_id"])
    )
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

    # Simulate the applyInPandas fan-out: the Spark job groups by the composite
    # (region, substation, feeder) key, so one call per composite group here.
    per_feeder = pd.concat(
        [
            map_topology_by_feeder(grp, corr_threshold=0.7)
            for _, grp in df.groupby(["region_id", "substation_id", "feeder_id"])
        ],
        ignore_index=True,
    )

    assert list(per_feeder.columns) == list(GOLD_GRID_TOPOLOGY_COLUMNS)
    # Order-independent comparison: applyInPandas does not guarantee group order.
    sort_keys = ["feeder_id", "meter_id"]
    pd.testing.assert_frame_equal(
        per_feeder.sort_values(sort_keys).reset_index(drop=True),
        whole.sort_values(sort_keys).reset_index(drop=True),
    )


def test_gold_transformer_load_job_has_no_fleet_collect() -> None:
    import inspect

    import analytics.jobs.gold_transformer_load as job

    source = inspect.getsource(job.run)
    assert ".toPandas(" not in source
    assert ".collect(" not in source
    assert ".toLocalIterator(" not in source
    assert "collectAsArrow" not in source
    assert ".groupBy(\"transformer_id\", \"event_ts\")" in source
    assert "overwrite_table(gold" in source


def test_gold_transformer_load_groupby_preserves_core_contract() -> None:
    import pandas as pd

    from analytics.core.transformer import GOLD_TRANSFORMER_LOAD_COLUMNS, aggregate_transformers

    rows = shared_transformer_intervals("TX-0001", ["MTR-A1", "MTR-A2"], seed=1)
    rows += shared_transformer_intervals("TX-0002", ["MTR-B1", "MTR-B2"], seed=44)
    df = to_frame(rows)

    whole = aggregate_transformers(df)
    per_group = pd.concat(
        [
            aggregate_transformers(group)
            for _, group in df.groupby("transformer_id", sort=True)
        ],
        ignore_index=True,
    )

    assert list(per_group.columns) == list(GOLD_TRANSFORMER_LOAD_COLUMNS)
    sort_keys = ["transformer_id", "event_ts"]
    pd.testing.assert_frame_equal(
        per_group.sort_values(sort_keys).reset_index(drop=True),
        whole.sort_values(sort_keys).reset_index(drop=True),
    )


def test_gold_neutral_integrity_job_uses_per_meter_apply_in_pandas() -> None:
    import inspect

    import analytics.jobs.gold_neutral_integrity as job

    source = inspect.getsource(job.run)
    assert ".toPandas(" not in source
    assert ".collect(" not in source
    assert ".toLocalIterator(" not in source
    assert "collectAsArrow" not in source
    assert ".groupBy(\"meter_id\").applyInPandas" in source


def test_gold_neutral_integrity_per_meter_partition_matches_core() -> None:
    import pandas as pd
    from dataclasses import asdict

    from analytics.core.neutral_integrity import detect_neutral_integrity, score_meter
    from tests.fixtures_analytics import faulted_meter_intervals, healthy_meter_intervals

    df = to_frame(healthy_meter_intervals("MTR-A", seed=1) + faulted_meter_intervals("MTR-B", seed=2))
    whole = detect_neutral_integrity(df)
    per_meter = pd.DataFrame(
        [
            asdict(
                score_meter(
                    str(meter_id),
                    group["voltage_v_avg"],
                    group["current_a_avg"],
                )
            )
            for meter_id, group in df.groupby("meter_id", sort=True)
        ]
    )

    pd.testing.assert_frame_equal(
        per_meter.sort_values("meter_id").reset_index(drop=True),
        whole.sort_values("meter_id").reset_index(drop=True),
    )
