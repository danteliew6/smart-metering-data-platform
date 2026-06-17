"""Tests for the continuous streaming Silver upsert (analytics.jobs.silver_stream).

The Spark/Delta MERGE in ``foreach_batch_upsert`` cannot run without a
SparkSession, so -- as elsewhere in this prototype (cf. ``dedup_by_ingest_order``)
-- the keep-last contract is pinned against the pure-Python reference
``upsert_keep_last`` that mirrors the MERGE semantics exactly.
"""

from __future__ import annotations

import json

from analytics.core.silver import SILVER_INTERVAL_COLUMNS, build_silver_interval
from analytics.jobs.silver_stream import MERGE_KEYS, upsert_keep_last
from tests.test_silver import VALID_MSG


def _msg(meter_id: str, ts: str, active_power_w: float) -> str:
    """A raw payload for a given (meter, timestamp) carrying a distinct value."""
    m = json.loads(json.dumps(VALID_MSG))
    m["meter_id"] = meter_id
    m["timestamp"] = ts
    m["measurements"]["active_power_w"] = active_power_w
    return json.dumps(m)


def _silver(*payloads: str):
    """Silver-shaped frame (parse + within-batch dedup), like a foreachBatch source."""
    return build_silver_interval(list(payloads))


def test_merge_keys_are_the_silver_natural_key() -> None:
    # The upsert keeps-last on the (meter, interval-timestamp) natural key.
    assert MERGE_KEYS == ("meter_id", "event_ts")


def test_upsert_into_empty_returns_incoming() -> None:
    incoming = _silver(_msg("MTR-1", "2026-06-16T00:15:00Z", -100.0))
    existing = _silver()  # empty frame with the contract columns
    assert existing.empty
    out = upsert_keep_last(existing, incoming)
    assert list(out.columns) == list(SILVER_INTERVAL_COLUMNS)
    assert len(out) == 1


def test_upsert_empty_incoming_keeps_existing() -> None:
    existing = _silver(_msg("MTR-1", "2026-06-16T00:15:00Z", -100.0))
    out = upsert_keep_last(existing, _silver())
    assert len(out) == 1
    assert out.iloc[0]["active_power_w"] == -100.0


def test_upsert_inserts_new_keys() -> None:
    # Disjoint keys across micro-batches -> both rows survive (insert path).
    existing = _silver(_msg("MTR-1", "2026-06-16T00:15:00Z", -100.0))
    incoming = _silver(
        _msg("MTR-2", "2026-06-16T00:15:00Z", -200.0),  # new meter
        _msg("MTR-1", "2026-06-16T00:30:00Z", -150.0),  # same meter, new interval
    )
    out = upsert_keep_last(existing, incoming)
    assert len(out) == 3
    keys = set(map(tuple, out[list(MERGE_KEYS)].itertuples(index=False, name=None)))
    assert keys == {
        ("MTR-1", "2026-06-16T00:15:00Z"),
        ("MTR-2", "2026-06-16T00:15:00Z"),
        ("MTR-1", "2026-06-16T00:30:00Z"),
    }


def test_upsert_overwrites_matched_key_keep_last() -> None:
    # Same (meter_id, event_ts) seen in a later micro-batch -> the LATER value
    # wins (whenMatchedUpdateAll), and no duplicate row is created.
    existing = _silver(_msg("MTR-1", "2026-06-16T00:15:00Z", -999.0))
    incoming = _silver(_msg("MTR-1", "2026-06-16T00:15:00Z", -111.0))  # correction
    out = upsert_keep_last(existing, incoming)
    assert len(out) == 1
    assert out.iloc[0]["active_power_w"] == -111.0


def test_upsert_mixed_update_and_insert() -> None:
    existing = _silver(
        _msg("MTR-1", "2026-06-16T00:15:00Z", -999.0),  # will be corrected
        _msg("MTR-2", "2026-06-16T00:15:00Z", -200.0),  # untouched
    )
    incoming = _silver(
        _msg("MTR-1", "2026-06-16T00:15:00Z", -111.0),  # update existing key
        _msg("MTR-3", "2026-06-16T00:15:00Z", -300.0),  # insert new key
    )
    out = upsert_keep_last(existing, incoming)
    assert len(out) == 3
    by_meter = {row["meter_id"]: row["active_power_w"] for _, row in out.iterrows()}
    assert by_meter["MTR-1"] == -111.0  # keep-last won
    assert by_meter["MTR-2"] == -200.0  # untouched survivor
    assert by_meter["MTR-3"] == -300.0  # inserted
