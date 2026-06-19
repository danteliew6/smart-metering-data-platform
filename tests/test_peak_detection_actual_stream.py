"""Tests for the continuous ACTUAL Peak Detection stream.

The Spark/Delta keep-MAX MERGE in ``foreach_batch_upsert`` cannot run without a
SparkSession, so -- as elsewhere in this prototype (cf. ``transformer_agg_stream``,
``silver_stream``) -- the streaming logic is pinned against its pure-Python
counterparts, and the foreachBatch path is exercised by feeding transformer-
aggregate fixtures through them micro-batch by micro-batch:

* :func:`compute_transformer_peaks` / :func:`compute_feeder_peaks` -- the exact
  per-(transformer/feeder, day) running-max reduction that runs inside
  ``foreachBatch`` (derive peak_value + peak_ts from a live-aggregate batch).
* :func:`upsert_keep_max` -- mirrors the Delta keep-MAX MERGE, so the
  cross-micro-batch running-max + replay-idempotency contract is testable offline.
"""

from __future__ import annotations

import math
from typing import Any

import pandas as pd

from analytics.jobs.peak_detection_actual_stream import (
    FEEDER_PEAK_KEYS,
    PEAK_ACTUAL_COLUMNS,
    PEAK_ACTUAL_FEEDER_COLUMNS,
    PEAK_KEYS,
    compute_feeder_peaks,
    compute_transformer_peaks,
    upsert_keep_max,
)

# Fixed processing-time stamp so updated_at is deterministic under test.
_NOW = "2026-06-16T12:00:00Z"


def agg_row(
    *,
    transformer_id: str,
    event_ts: str,
    total_apparent_power_va: float,
    total_active_power_w: float | None = None,
    feeder_id: str = "FDR-001",
    substation_id: str = "SS-001",
    region_id: str = "R01",
) -> dict[str, Any]:
    """Build one gold_transformer_agg_live-shaped row (the columns the peak job reads)."""
    if total_active_power_w is None:
        total_active_power_w = total_apparent_power_va
    return {
        "transformer_id": transformer_id,
        "feeder_id": feeder_id,
        "substation_id": substation_id,
        "region_id": region_id,
        "event_ts": event_ts,
        "total_active_power_w": float(total_active_power_w),
        "total_apparent_power_va": float(total_apparent_power_va),
    }


def to_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def _by_key(df: pd.DataFrame, keys: tuple[str, ...]) -> dict[tuple, Any]:
    return {tuple(r[k] for k in keys): r for _, r in df.iterrows()}


def _apply_batch(state: pd.DataFrame, batch: pd.DataFrame) -> pd.DataFrame:
    """Simulate the transformer-level foreachBatch step: compute peaks then keep-MAX upsert."""
    incoming = compute_transformer_peaks(batch, now=_NOW)
    return upsert_keep_max(state, incoming, keys=PEAK_KEYS)


# ── schema / key sanity ─────────────────────────────────────────────────────────


def test_keys_are_the_natural_peak_keys() -> None:
    # Actual peak is one record per (transformer, day); the rollup per (feeder, day).
    assert PEAK_KEYS == ("transformer_id", "day")
    assert FEEDER_PEAK_KEYS == ("feeder_id", "day")


def test_empty_batch_returns_contract_columns() -> None:
    tx = compute_transformer_peaks(to_frame([]))
    assert list(tx.columns) == list(PEAK_ACTUAL_COLUMNS)
    assert tx.empty
    fd = compute_feeder_peaks(to_frame([]))
    assert list(fd.columns) == list(PEAK_ACTUAL_FEEDER_COLUMNS)
    assert fd.empty


# ── per-(transformer, day) running max within a batch ───────────────────────────


def test_compute_picks_max_and_its_event_ts() -> None:
    rows = [
        agg_row(
            transformer_id="TX-0001",
            event_ts="2026-06-16T00:00:00Z",
            total_apparent_power_va=1000.0,
        ),
        agg_row(
            transformer_id="TX-0001",
            event_ts="2026-06-16T00:05:00Z",
            total_apparent_power_va=2500.0,
        ),
        agg_row(
            transformer_id="TX-0001",
            event_ts="2026-06-16T00:10:00Z",
            total_apparent_power_va=1800.0,
        ),
    ]
    out = compute_transformer_peaks(to_frame(rows), now=_NOW)

    assert list(out.columns) == list(PEAK_ACTUAL_COLUMNS)
    assert len(out) == 1
    row = out.iloc[0]
    assert row["transformer_id"] == "TX-0001"
    assert row["day"] == "2026-06-16"
    assert math.isclose(float(row["peak_value"]), 2500.0, rel_tol=1e-9)
    assert row["peak_ts"] == "2026-06-16T00:05:00Z"  # the interval the peak occurred
    assert row["updated_at"] == _NOW
    assert row["feeder_id"] == "FDR-001"


def test_compute_splits_by_day_and_transformer() -> None:
    rows = [
        agg_row(
            transformer_id="TX-0001", event_ts="2026-06-16T23:55:00Z", total_apparent_power_va=900.0
        ),
        agg_row(
            transformer_id="TX-0001", event_ts="2026-06-17T00:05:00Z", total_apparent_power_va=400.0
        ),
        agg_row(
            transformer_id="TX-0002", event_ts="2026-06-16T12:00:00Z", total_apparent_power_va=700.0
        ),
    ]
    out = compute_transformer_peaks(to_frame(rows), now=_NOW)
    by_key = _by_key(out, PEAK_KEYS)
    assert set(by_key) == {
        ("TX-0001", "2026-06-16"),
        ("TX-0001", "2026-06-17"),
        ("TX-0002", "2026-06-16"),
    }
    assert math.isclose(float(by_key[("TX-0001", "2026-06-16")]["peak_value"]), 900.0, rel_tol=1e-9)
    assert math.isclose(float(by_key[("TX-0001", "2026-06-17")]["peak_value"]), 400.0, rel_tol=1e-9)


def test_tie_breaks_on_earliest_event_ts() -> None:
    # Same peak value at two intervals -> the earliest interval is reported.
    rows = [
        agg_row(
            transformer_id="TX-0001",
            event_ts="2026-06-16T08:00:00Z",
            total_apparent_power_va=2000.0,
        ),
        agg_row(
            transformer_id="TX-0001",
            event_ts="2026-06-16T18:00:00Z",
            total_apparent_power_va=2000.0,
        ),
    ]
    out = compute_transformer_peaks(to_frame(rows), now=_NOW)
    assert out.iloc[0]["peak_ts"] == "2026-06-16T08:00:00Z"


def test_metric_switch_to_active_power() -> None:
    rows = [
        agg_row(
            transformer_id="TX-0001",
            event_ts="2026-06-16T00:00:00Z",
            total_apparent_power_va=5000.0,
            total_active_power_w=1000.0,
        ),
        agg_row(
            transformer_id="TX-0001",
            event_ts="2026-06-16T00:05:00Z",
            total_apparent_power_va=1000.0,
            total_active_power_w=3000.0,
        ),
    ]
    out = compute_transformer_peaks(to_frame(rows), metric="total_active_power_w", now=_NOW)
    row = out.iloc[0]
    assert math.isclose(float(row["peak_value"]), 3000.0, rel_tol=1e-9)
    assert row["peak_ts"] == "2026-06-16T00:05:00Z"


# ── cross-micro-batch running max (keep-MAX upsert) ─────────────────────────────


def test_running_max_rises_across_micro_batches() -> None:
    state = to_frame([])
    # Batch 1: morning load.
    state = _apply_batch(
        state,
        to_frame(
            [
                agg_row(
                    transformer_id="TX-0001",
                    event_ts="2026-06-16T08:00:00Z",
                    total_apparent_power_va=1200.0,
                )
            ]
        ),
    )
    # Batch 2: midday spike -> raises the day's peak.
    state = _apply_batch(
        state,
        to_frame(
            [
                agg_row(
                    transformer_id="TX-0001",
                    event_ts="2026-06-16T13:00:00Z",
                    total_apparent_power_va=3000.0,
                )
            ]
        ),
    )
    # Batch 3: evening dip -> must NOT lower the recorded peak.
    state = _apply_batch(
        state,
        to_frame(
            [
                agg_row(
                    transformer_id="TX-0001",
                    event_ts="2026-06-16T20:00:00Z",
                    total_apparent_power_va=900.0,
                )
            ]
        ),
    )

    assert len(state) == 1
    row = state.iloc[0]
    assert math.isclose(float(row["peak_value"]), 3000.0, rel_tol=1e-9)
    assert row["peak_ts"] == "2026-06-16T13:00:00Z"  # the spike interval is retained


def test_new_transformer_and_day_inserted() -> None:
    state = _apply_batch(
        to_frame([]),
        to_frame(
            [
                agg_row(
                    transformer_id="TX-0001",
                    event_ts="2026-06-16T08:00:00Z",
                    total_apparent_power_va=1200.0,
                )
            ]
        ),
    )
    state = _apply_batch(
        state,
        to_frame(
            [
                agg_row(
                    transformer_id="TX-0002",
                    event_ts="2026-06-16T09:00:00Z",
                    total_apparent_power_va=500.0,
                ),
                agg_row(
                    transformer_id="TX-0001",
                    event_ts="2026-06-17T09:00:00Z",
                    total_apparent_power_va=100.0,
                ),
            ]
        ),
    )
    keys = set(_by_key(state, PEAK_KEYS))
    assert keys == {
        ("TX-0001", "2026-06-16"),
        ("TX-0002", "2026-06-16"),
        ("TX-0001", "2026-06-17"),
    }


def test_replay_is_idempotent() -> None:
    # Re-processing the same micro-batch (after a failure) must reproduce the same
    # Gold state: keep-MAX with strict `>` makes a replayed candidate a no-op.
    batch1 = to_frame(
        [
            agg_row(
                transformer_id="TX-0001",
                event_ts="2026-06-16T08:00:00Z",
                total_apparent_power_va=1200.0,
            )
        ]
    )
    batch2 = to_frame(
        [
            agg_row(
                transformer_id="TX-0001",
                event_ts="2026-06-16T13:00:00Z",
                total_apparent_power_va=3000.0,
            )
        ]
    )

    once = _apply_batch(_apply_batch(to_frame([]), batch1), batch2)
    twice = _apply_batch(once, batch2)  # replay batch2

    assert len(once) == len(twice) == 1
    once_row = once.iloc[0]
    twice_row = twice.iloc[0]
    assert math.isclose(float(once_row["peak_value"]), float(twice_row["peak_value"]), rel_tol=1e-9)
    assert once_row["peak_ts"] == twice_row["peak_ts"]
    assert math.isclose(float(twice_row["peak_value"]), 3000.0, rel_tol=1e-9)


def test_equal_candidate_does_not_replace_keep_first_ts() -> None:
    # An incoming candidate equal to the stored peak must NOT overwrite it (strict
    # keep-MAX), so the originally-recorded peak_ts is preserved.
    state = _apply_batch(
        to_frame([]),
        to_frame(
            [
                agg_row(
                    transformer_id="TX-0001",
                    event_ts="2026-06-16T08:00:00Z",
                    total_apparent_power_va=2000.0,
                )
            ]
        ),
    )
    state = _apply_batch(
        state,
        to_frame(
            [
                agg_row(
                    transformer_id="TX-0001",
                    event_ts="2026-06-16T18:00:00Z",
                    total_apparent_power_va=2000.0,
                )
            ]
        ),
    )
    assert len(state) == 1
    assert state.iloc[0]["peak_ts"] == "2026-06-16T08:00:00Z"


# ── feeder-level rollup ─────────────────────────────────────────────────────────


def test_feeder_rollup_tracks_most_loaded_transformer() -> None:
    rows = [
        agg_row(
            transformer_id="TX-0001",
            event_ts="2026-06-16T13:00:00Z",
            total_apparent_power_va=3000.0,
            feeder_id="FDR-001",
        ),
        agg_row(
            transformer_id="TX-0002",
            event_ts="2026-06-16T14:00:00Z",
            total_apparent_power_va=4200.0,
            feeder_id="FDR-001",
        ),
        agg_row(
            transformer_id="TX-0003",
            event_ts="2026-06-16T15:00:00Z",
            total_apparent_power_va=900.0,
            feeder_id="FDR-002",
        ),
    ]
    out = compute_feeder_peaks(to_frame(rows), now=_NOW)
    by_key = _by_key(out, FEEDER_PEAK_KEYS)
    assert set(by_key) == {("FDR-001", "2026-06-16"), ("FDR-002", "2026-06-16")}

    fdr1 = by_key[("FDR-001", "2026-06-16")]
    assert math.isclose(float(fdr1["peak_value"]), 4200.0, rel_tol=1e-9)
    assert fdr1["peak_transformer_id"] == "TX-0002"  # the most-loaded transformer
    assert fdr1["peak_ts"] == "2026-06-16T14:00:00Z"


def test_feeder_rollup_running_max_across_batches() -> None:
    state = upsert_keep_max(
        to_frame([]),
        compute_feeder_peaks(
            to_frame(
                [
                    agg_row(
                        transformer_id="TX-0001",
                        event_ts="2026-06-16T08:00:00Z",
                        total_apparent_power_va=1000.0,
                    )
                ]
            ),
            now=_NOW,
        ),
        keys=FEEDER_PEAK_KEYS,
    )
    state = upsert_keep_max(
        state,
        compute_feeder_peaks(
            to_frame(
                [
                    agg_row(
                        transformer_id="TX-0002",
                        event_ts="2026-06-16T13:00:00Z",
                        total_apparent_power_va=2500.0,
                    )
                ]
            ),
            now=_NOW,
        ),
        keys=FEEDER_PEAK_KEYS,
    )
    assert len(state) == 1
    row = state.iloc[0]
    assert math.isclose(float(row["peak_value"]), 2500.0, rel_tol=1e-9)
    assert row["peak_transformer_id"] == "TX-0002"
