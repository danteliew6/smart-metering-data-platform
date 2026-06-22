"""Tests for the Spark-distributed generator.

These tests validate the distributed generator produces the same output contract
as the original single-driver generator, with correct distinct event_ts across
intervals and proper row counts.
"""

from __future__ import annotations

import json
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone

import pytest
from jsonschema import Draft202012Validator
from pyspark.sql import SparkSession

from generator import GeneratorConfig, Topology, _floor_to_interval
from generator_distributed import (
    DistributedGeneratorConfig,
    build_generation_dataframe,
)
from schema import INTERVAL_MESSAGE_SCHEMA, PHASE_COUNT


@pytest.fixture(scope="module")
def spark():
    """Provide a local SparkSession for testing."""
    spark = (
        SparkSession.builder.master("local[2]")
        .appName("test_generator_distributed")
        .config("spark.sql.shuffle.partitions", "2")
        .getOrCreate()
    )
    yield spark
    spark.stop()


def test_distributed_generator_row_count_matches_meters_times_intervals(spark):
    """Validate that the distributed generator produces exactly num_meters x max_intervals rows."""
    num_meters = 100
    max_intervals = 10
    base_config = GeneratorConfig(
        num_meters=num_meters,
        seed=42,
        interval_seconds=300,
    )
    dist_config = DistributedGeneratorConfig(
        base_config=base_config,
        output_path="/tmp/test_output",
        max_intervals=max_intervals,
        num_partitions=2,
    )

    df = build_generation_dataframe(spark, dist_config)
    row_count = df.count()

    assert row_count == num_meters * max_intervals, (
        f"Expected {num_meters * max_intervals} rows, got {row_count}"
    )


def test_distributed_generator_messages_validate_against_schema(spark):
    """Validate that messages produced by the distributed generator conform to the contract schema."""
    base_config = GeneratorConfig(
        num_meters=50,
        seed=7,
        interval_seconds=300,
        neutral_fault_rate=0.05,
        ev_burst_probability=0.3,
    )
    dist_config = DistributedGeneratorConfig(
        base_config=base_config,
        output_path="/tmp/test_output",
        max_intervals=5,
        num_partitions=1,
    )

    df = build_generation_dataframe(spark, dist_config)
    messages = [row.json_message for row in df.collect()]

    validator = Draft202012Validator(INTERVAL_MESSAGE_SCHEMA)
    for msg_str in messages[:20]:  # Validate a sample
        msg = json.loads(msg_str)
        errors = sorted(validator.iter_errors(msg), key=str)
        assert not errors, f"Message failed schema: {errors[:3]}\n{json.dumps(msg)}"


def test_distributed_generator_produces_distinct_event_timestamps(spark):
    """Validate that the distributed generator produces DISTINCT event_ts per interval.

    This is critical: the silver dedup on (meter_id, event_ts) keeps last row, so
    if intervals share the same event_ts, silver collapses them. We need 8,064
    distinct timestamps for a full 28-day span.
    """
    num_meters = 100
    max_intervals = 20
    base_config = GeneratorConfig(
        num_meters=num_meters,
        seed=42,
        interval_seconds=300,
    )
    dist_config = DistributedGeneratorConfig(
        base_config=base_config,
        output_path="/tmp/test_output",
        max_intervals=max_intervals,
        num_partitions=2,
    )

    df = build_generation_dataframe(spark, dist_config)
    messages = [json.loads(row.json_message) for row in df.collect()]

    # Extract all event_ts values
    event_timestamps = [msg["timestamp"] for msg in messages]

    # Should have exactly max_intervals distinct timestamps
    distinct_timestamps = set(event_timestamps)
    assert len(distinct_timestamps) == max_intervals, (
        f"Expected {max_intervals} distinct timestamps, got {len(distinct_timestamps)}"
    )

    # Each timestamp should appear exactly num_meters times (one per meter)
    ts_counts = Counter(event_timestamps)
    for ts, count in ts_counts.items():
        assert count == num_meters, (
            f"Timestamp {ts} appeared {count} times, expected {num_meters}"
        )


def test_distributed_generator_timestamps_are_contiguous(spark):
    """Validate that event_ts values form a contiguous sequence at the correct interval."""
    num_meters = 50
    max_intervals = 10
    base_config = GeneratorConfig(
        num_meters=num_meters,
        seed=42,
        interval_seconds=300,  # 5 minutes
        start_time=datetime(2026, 6, 16, 0, 0, 0, tzinfo=timezone.utc),
    )
    dist_config = DistributedGeneratorConfig(
        base_config=base_config,
        output_path="/tmp/test_output",
        max_intervals=max_intervals,
        num_partitions=1,
    )

    df = build_generation_dataframe(spark, dist_config)
    messages = [json.loads(row.json_message) for row in df.collect()]

    # Extract and sort unique timestamps
    unique_timestamps = sorted(set(msg["timestamp"] for msg in messages))

    # Parse timestamps
    parsed_timestamps = [
        datetime.fromisoformat(ts.replace("Z", "+00:00")) for ts in unique_timestamps
    ]

    # Check that timestamps are contiguous with 5-minute steps
    for i in range(1, len(parsed_timestamps)):
        delta = parsed_timestamps[i] - parsed_timestamps[i - 1]
        expected_delta = timedelta(seconds=300)
        assert delta == expected_delta, (
            f"Gap between timestamps {i-1} and {i} is {delta}, expected {expected_delta}"
        )


def test_distributed_generator_phase_arrays_match_device_type(spark):
    """Validate that voltage_v and current_a arrays have the correct length per device type."""
    base_config = GeneratorConfig(
        num_meters=200,
        seed=7,
        interval_seconds=300,
    )
    dist_config = DistributedGeneratorConfig(
        base_config=base_config,
        output_path="/tmp/test_output",
        max_intervals=3,
        num_partitions=1,
    )

    df = build_generation_dataframe(spark, dist_config)
    messages = [json.loads(row.json_message) for row in df.collect()]

    for msg in messages[:50]:  # Check a sample
        device_type = msg["device_type"]
        expected_phases = PHASE_COUNT[device_type]
        measurements = msg["measurements"]

        assert len(measurements["voltage_v"]) == expected_phases, (
            f"Device {device_type} voltage_v has {len(measurements['voltage_v'])} phases, "
            f"expected {expected_phases}"
        )
        assert len(measurements["current_a"]) == expected_phases, (
            f"Device {device_type} current_a has {len(measurements['current_a'])} phases, "
            f"expected {expected_phases}"
        )


def test_distributed_generator_seeded_signals_present(spark):
    """Validate that PV export, EV bursts, and neutral faults appear in output."""
    base_config = GeneratorConfig(
        num_meters=500,
        seed=7,
        interval_seconds=900,  # 15 minutes
        neutral_fault_rate=0.05,
        ev_burst_probability=1.0,  # Force EV bursts
    )
    # Generate a full day (96 intervals at 15-min) to capture diurnal signals
    dist_config = DistributedGeneratorConfig(
        base_config=base_config,
        output_path="/tmp/test_output",
        max_intervals=96,
        num_partitions=4,
    )

    df = build_generation_dataframe(spark, dist_config)
    messages = [json.loads(row.json_message) for row in df.collect()]

    pv_export = False
    ev_burst = False
    neutral = False

    for msg in messages:
        flags = set(msg["quality_flags"])
        measurements = msg["measurements"]

        if measurements["energy_export_wh"] > 0:
            pv_export = True
        if "HIGH_CURRENT_BURST" in flags:
            ev_burst = True
        if "NEUTRAL_INTEGRITY_SUSPECT" in flags:
            neutral = True

        if pv_export and ev_burst and neutral:
            break

    assert pv_export, "No PV export signal generated"
    assert ev_burst, "No EV high-current burst generated"
    assert neutral, "No neutral-integrity fault generated"


def test_distributed_generator_topology_is_stable(spark):
    """Validate that the same config produces the same meter -> grid assignments."""
    base_config = GeneratorConfig(
        num_meters=100,
        seed=42,
        interval_seconds=300,
    )
    dist_config = DistributedGeneratorConfig(
        base_config=base_config,
        output_path="/tmp/test_output",
        max_intervals=2,
        num_partitions=1,
    )

    # Generate twice with the same config
    df1 = build_generation_dataframe(spark, dist_config)
    messages1 = [json.loads(row.json_message) for row in df1.collect()]

    df2 = build_generation_dataframe(spark, dist_config)
    messages2 = [json.loads(row.json_message) for row in df2.collect()]

    # Extract (meter_id, transformer_id) pairs from first interval
    pairs1 = sorted(
        set(
            (msg["meter_id"], msg["transformer_id"])
            for msg in messages1
            if msg["timestamp"] == messages1[0]["timestamp"]
        )
    )
    pairs2 = sorted(
        set(
            (msg["meter_id"], msg["transformer_id"])
            for msg in messages2
            if msg["timestamp"] == messages2[0]["timestamp"]
        )
    )

    assert pairs1 == pairs2, "Topology changed between runs with same config"


def test_distributed_generator_deterministic_measurements_per_meter_interval(spark):
    """Validate that the same (meter_id, interval_id) produces the same measurements."""
    base_config = GeneratorConfig(
        num_meters=50,
        seed=42,
        interval_seconds=300,
    )
    dist_config = DistributedGeneratorConfig(
        base_config=base_config,
        output_path="/tmp/test_output",
        max_intervals=5,
        num_partitions=1,
    )

    # Generate twice
    df1 = build_generation_dataframe(spark, dist_config)
    messages1 = [json.loads(row.json_message) for row in df1.collect()]

    df2 = build_generation_dataframe(spark, dist_config)
    messages2 = [json.loads(row.json_message) for row in df2.collect()]

    # Sort by (meter_id, timestamp) to align
    messages1_sorted = sorted(messages1, key=lambda m: (m["meter_id"], m["timestamp"]))
    messages2_sorted = sorted(messages2, key=lambda m: (m["meter_id"], m["timestamp"]))

    # Check that a sample of measurements match (excluding ingest_uuid which is random)
    for m1, m2 in zip(messages1_sorted[:10], messages2_sorted[:10]):
        assert m1["meter_id"] == m2["meter_id"]
        assert m1["timestamp"] == m2["timestamp"]
        assert m1["measurements"]["active_power_w"] == m2["measurements"]["active_power_w"]
        assert m1["measurements"]["voltage_v"] == m2["measurements"]["voltage_v"]
        # ingest_uuid is expected to differ (uuid4 per message)


def test_distributed_generator_full_scale_topology_ids(spark):
    """Validate that the distributed generator uses the same globally-unique topology
    IDs as the single-driver generator (8000 transformers at full scale).
    """
    # Use a compact fan-out that mirrors the 1M / 8000 = 125 ratio without building 1M
    base_config = GeneratorConfig(
        num_meters=1000,  # 1000 meters / 64 transformers = ~15.6 meters/transformer
        seed=5,
        interval_seconds=300,
        num_regions=2,
        substations_per_region=2,
        feeders_per_substation=2,
        transformers_per_feeder=8,
    )
    dist_config = DistributedGeneratorConfig(
        base_config=base_config,
        output_path="/tmp/test_output",
        max_intervals=1,
        num_partitions=2,
    )

    df = build_generation_dataframe(spark, dist_config)
    messages = [json.loads(row.json_message) for row in df.collect()]

    # Count distinct topology IDs
    transformers = set(msg["transformer_id"] for msg in messages)
    feeders = set(msg["feeder_id"] for msg in messages)
    substations = set(msg["substation_id"] for msg in messages)
    regions = set(msg["region_id"] for msg in messages)

    # Expected distinct counts based on fan-out product
    n_transformers = 2 * 2 * 2 * 8  # 64
    n_feeders = 2 * 2 * 2  # 8
    n_substations = 2 * 2  # 4
    n_regions = 2

    assert len(transformers) == n_transformers
    assert len(feeders) == n_feeders
    assert len(substations) == n_substations
    assert len(regions) == n_regions


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
