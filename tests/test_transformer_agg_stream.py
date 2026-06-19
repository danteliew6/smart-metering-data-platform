"""Tests for the continuous Transformer Aggregation stream.

The Spark/Delta MERGE in ``foreach_batch_upsert`` cannot run without a
SparkSession, so -- as elsewhere in this prototype (cf. ``silver_stream``) -- the
two pieces of streaming logic are pinned against their pure-Python counterparts:

* :func:`aggregate_microbatch` -- the exact per-(transformer, 5-min) roll-up that
  runs inside ``foreachBatch`` (floor event_ts -> reuse core aggregate_transformers).
* :func:`upsert_keep_last` -- mirrors the Delta MERGE keep-last upsert, so the
  cross-micro-batch keep-last + replay-idempotency contract is testable offline.
"""

from __future__ import annotations

import math

from analytics.core.transformer import GOLD_TRANSFORMER_LOAD_COLUMNS
from analytics.jobs.transformer_agg_stream import (
    MERGE_KEYS,
    aggregate_microbatch,
    floor_event_ts_5min,
    upsert_keep_last,
)
from tests.fixtures_analytics import silver_row, to_frame


def _row(meter_id: str, event_ts: str, active_power_w: float, transformer_id: str = "TX-0001"):
    return silver_row(
        meter_id=meter_id,
        event_ts=event_ts,
        voltage_phase=[230.0],
        current_phase=[active_power_w / 230.0],
        active_power_w=active_power_w,
        transformer_id=transformer_id,
    )


def _by_key(df):
    """Map (transformer_id, event_ts) -> row for compact assertions."""
    return {(r["transformer_id"], r["event_ts"]): r for _, r in df.iterrows()}


def test_merge_keys_are_the_transformer_natural_key() -> None:
    # The upsert keeps-last on the (transformer, 5-min interval) natural key.
    assert MERGE_KEYS == ("transformer_id", "event_ts")


def test_floor_event_ts_collapses_to_5min_bucket() -> None:
    df = to_frame([_row("MTR-A", "2026-06-16T00:01:00Z", 1000.0)])
    floored = floor_event_ts_5min(df)
    assert floored.iloc[0]["event_ts"] == "2026-06-16T00:00:00Z"
    # 00:07 -> 00:05 bucket.
    df2 = to_frame([_row("MTR-A", "2026-06-16T00:07:30Z", 1000.0)])
    assert floor_event_ts_5min(df2).iloc[0]["event_ts"] == "2026-06-16T00:05:00Z"


def test_aggregate_microbatch_rolls_up_per_transformer_5min() -> None:
    # Two meters in the 00:00 bucket (sub-5-min timestamps), one meter in 00:05.
    rows = [
        _row("MTR-A", "2026-06-16T00:01:00Z", 1000.0),
        _row("MTR-B", "2026-06-16T00:03:00Z", 2000.0),
        _row("MTR-A", "2026-06-16T00:06:00Z", 1500.0),
    ]
    out = aggregate_microbatch(to_frame(rows))

    assert list(out.columns) == list(GOLD_TRANSFORMER_LOAD_COLUMNS)
    assert len(out) == 2  # two distinct (transformer, 5-min) buckets
    by_key = _by_key(out)

    bucket0 = by_key[("TX-0001", "2026-06-16T00:00:00Z")]
    assert bucket0["n_meters"] == 2
    assert math.isclose(float(bucket0["total_active_power_w"]), 3000.0, rel_tol=1e-9)

    bucket5 = by_key[("TX-0001", "2026-06-16T00:05:00Z")]
    assert bucket5["n_meters"] == 1
    assert math.isclose(float(bucket5["total_active_power_w"]), 1500.0, rel_tol=1e-9)


def test_aggregate_microbatch_empty_returns_contract_columns() -> None:
    out = aggregate_microbatch(to_frame([]))
    assert list(out.columns) == list(GOLD_TRANSFORMER_LOAD_COLUMNS)
    assert out.empty


def test_upsert_inserts_new_keys() -> None:
    existing = aggregate_microbatch(to_frame([_row("MTR-A", "2026-06-16T00:01:00Z", 1000.0)]))
    incoming = aggregate_microbatch(
        to_frame(
            [
                _row("MTR-A", "2026-06-16T00:06:00Z", 1500.0),  # new bucket, same tx
                _row("MTR-C", "2026-06-16T00:01:00Z", 500.0, transformer_id="TX-0002"),  # new tx
            ]
        )
    )
    out = upsert_keep_last(existing, incoming)
    keys = set(map(tuple, out[list(MERGE_KEYS)].itertuples(index=False, name=None)))
    assert keys == {
        ("TX-0001", "2026-06-16T00:00:00Z"),
        ("TX-0001", "2026-06-16T00:05:00Z"),
        ("TX-0002", "2026-06-16T00:00:00Z"),
    }


def test_upsert_overwrites_matched_key_keep_last() -> None:
    # Same (transformer, 5-min bucket) recomputed in a later micro-batch -> the
    # later aggregate wins (whenMatchedUpdateAll), no duplicate row.
    existing = aggregate_microbatch(to_frame([_row("MTR-A", "2026-06-16T00:01:00Z", 1000.0)]))
    incoming = aggregate_microbatch(
        to_frame(
            [
                _row("MTR-A", "2026-06-16T00:01:00Z", 4000.0),
                _row("MTR-B", "2026-06-16T00:02:00Z", 4000.0),
            ]
        )
    )
    out = upsert_keep_last(existing, incoming)
    assert len(out) == 1
    row = out.iloc[0]
    assert row["n_meters"] == 2
    assert math.isclose(float(row["total_active_power_w"]), 8000.0, rel_tol=1e-9)


def test_upsert_idempotent_on_replay() -> None:
    # Re-processing the same micro-batch (after a failure) must reproduce the
    # same Gold state: the streaming MERGE is idempotent. Mirror it with a
    # double-apply of the same aggregated batch.
    batch1 = aggregate_microbatch(to_frame([_row("MTR-A", "2026-06-16T00:01:00Z", 1000.0)]))
    batch2 = aggregate_microbatch(
        to_frame(
            [
                _row("MTR-B", "2026-06-16T00:06:00Z", 2000.0),
                _row("MTR-A", "2026-06-16T00:06:00Z", 1500.0),
            ]
        )
    )
    once = upsert_keep_last(batch1, batch2)
    twice = upsert_keep_last(once, batch2)  # replay batch2

    assert len(once) == len(twice)
    once_keyed = _by_key(once)
    twice_keyed = _by_key(twice)
    assert set(once_keyed) == set(twice_keyed)
    for key, row in once_keyed.items():
        assert math.isclose(
            float(row["total_active_power_w"]),
            float(twice_keyed[key]["total_active_power_w"]),
            rel_tol=1e-9,
        )
        assert row["n_meters"] == twice_keyed[key]["n_meters"]
