"""Spark-distributed smart-meter interval-data generator.

This module replaces the single-driver loop in generator.py with a fully
distributed Spark implementation that parallelizes generation across executors.
Instead of walking a simulated clock forward one 5-min step at a time on the
driver, we build a DataFrame of (meter_id x interval_id) and generate synthetic
readings with Spark UDFs and expressions.

Design goals
------------
* **Distributed execution.** Work is partitioned across Spark executors by
  meter_id x interval_id, not a single-driver loop. Each executor generates a
  slice of the final 8B rows (1M meters x 8064 intervals) in parallel.
* **Preserve output contract.** Emits the same NDJSON record schema to the same
  landing volume path so the existing bronze_ingest Auto Loader stream works
  unchanged. Same columns, same file format, same semantics.
* **Contiguous 28-day span.** Produces 8,064 distinct event_ts values (28 days
  at 5-min cadence) so silver dedup keeps all 28 days, not a collapsed dataset.
* **Stable topology.** Uses the same deterministic meter -> grid assignment
  logic as generator.py so the topology is reproducible across runs.

Wall-clock estimate for 1M meters x 28 days (8.064B rows):
~1-2 hours on a cluster sized for distributed write (see cluster config).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    ArrayType,
    DoubleType,
    IntegerType,
    LongType,
    StringType,
    StructField,
    StructType,
)

from generator import (
    DEFAULT_INTERVAL_SECONDS,
    DEVICE_MIX,
    FIRMWARE_POOL,
    NOMINAL_FREQUENCY_HZ,
    NOMINAL_VOLTAGE_V,
    GeneratorConfig,
    MeterSpec,
    Topology,
    TransformerProfile,
    _base_load_for,
    _diurnal_factor,
    _floor_to_interval,
    _solar_irradiance,
    _weighted_device_assignment,
)
from schema import PHASE_COUNT


@dataclass(frozen=True)
class DistributedGeneratorConfig:
    """Config for the distributed generator job.

    Wraps the base GeneratorConfig with additional distributed-generation params.
    """

    base_config: GeneratorConfig
    output_path: str
    max_intervals: int = 8064  # 28 days x 288 intervals/day at 5-min cadence
    num_partitions: int | None = None  # Default: let Spark auto-partition


def _build_meter_topology_broadcast(
    spark: SparkSession, config: GeneratorConfig
) -> dict[str, Any]:
    """Build topology on driver and return as broadcast-ready dict.

    Returns a dict with:
    - meters: list of dicts (serialized MeterSpec)
    - transformers: dict[transformer_id -> serialized TransformerProfile]
    - config: serialized GeneratorConfig

    This is built once on the driver and broadcast to executors so they can
    generate measurements deterministically without re-building the topology.
    """
    topology = Topology.build(config)

    # Serialize meters as dicts
    meters_dicts = []
    for meter in topology.meters:
        meters_dicts.append({
            "meter_id": meter.meter_id,
            "device_type": meter.device_type,
            "firmware": meter.firmware,
            "region_id": meter.region_id,
            "substation_id": meter.substation_id,
            "feeder_id": meter.feeder_id,
            "transformer_id": meter.transformer_id,
            "num_phases": meter.num_phases,
            "base_load_w": meter.base_load_w,
            "has_neutral_fault": meter.has_neutral_fault,
            "diurnal_offset_h": meter.diurnal_offset_h,
        })

    # Serialize transformers as dicts
    transformers_dict = {}
    for tx_id, tx_profile in topology.transformers.items():
        transformers_dict[tx_id] = {
            "transformer_id": tx_profile.transformer_id,
            "magnitude_v": tx_profile.magnitude_v,
            "static_offset": tx_profile.static_offset,
            "load_offset_h": tx_profile.load_offset_h,
            "harmonics": tx_profile.harmonics,
        }

    return {
        "meters": meters_dicts,
        "transformers": transformers_dict,
        "config": {
            "num_meters": config.num_meters,
            "time_acceleration": config.time_acceleration,
            "interval_seconds": config.interval_seconds,
            "seed": config.seed,
            "num_regions": config.num_regions,
            "substations_per_region": config.substations_per_region,
            "feeders_per_substation": config.feeders_per_substation,
            "transformers_per_feeder": config.transformers_per_feeder,
            "neutral_fault_rate": config.neutral_fault_rate,
            "ev_burst_probability": config.ev_burst_probability,
            "pv_export_clip": config.pv_export_clip,
            "transformer_common_mode_v": config.transformer_common_mode_v,
            "start_time": config.start_time.isoformat() if config.start_time else None,
        },
    }


def _reconstruct_meter_spec(meter_dict: dict[str, Any]) -> MeterSpec:
    """Reconstruct a MeterSpec from a serialized dict."""
    return MeterSpec(
        meter_id=meter_dict["meter_id"],
        device_type=meter_dict["device_type"],
        firmware=meter_dict["firmware"],
        region_id=meter_dict["region_id"],
        substation_id=meter_dict["substation_id"],
        feeder_id=meter_dict["feeder_id"],
        transformer_id=meter_dict["transformer_id"],
        num_phases=meter_dict["num_phases"],
        base_load_w=meter_dict["base_load_w"],
        has_neutral_fault=meter_dict["has_neutral_fault"],
        diurnal_offset_h=meter_dict["diurnal_offset_h"],
    )


def _reconstruct_transformer_profile(tx_dict: dict[str, Any]) -> TransformerProfile:
    """Reconstruct a TransformerProfile from a serialized dict."""
    return TransformerProfile(
        transformer_id=tx_dict["transformer_id"],
        magnitude_v=tx_dict["magnitude_v"],
        static_offset=tx_dict["static_offset"],
        load_offset_h=tx_dict["load_offset_h"],
        harmonics=tuple(tuple(h) for h in tx_dict["harmonics"]),
    )


def _generate_measurement_row(
    meter_dict: dict[str, Any],
    transformer_dict: dict[str, Any] | None,
    event_ts_str: str,
    interval_seconds: int,
    seed: int,
    interval_id: int,
    meter_idx: int,
    ev_burst_probability: float,
    pv_export_clip: float,
) -> str:
    """Generate a single interval message as JSON string.

    This is the UDF logic that runs on executors. It receives serialized meter
    and transformer dicts, reconstructs them, and delegates to the existing
    generate_measurement logic from generator.py.

    Returns: JSON string ready to write to landing volume.
    """
    from generator import generate_measurement

    meter = _reconstruct_meter_spec(meter_dict)
    transformer = (
        _reconstruct_transformer_profile(transformer_dict) if transformer_dict else None
    )

    # Parse event timestamp
    ts = datetime.fromisoformat(event_ts_str.replace("Z", "+00:00"))

    # Build a per-message RNG seeded deterministically from the base seed, meter
    # index, and interval_id so every (meter, interval) pair produces the same
    # reading across re-runs. This mirrors the sequential RNG in generator.py but
    # makes it addressable by (meter_idx, interval_id) instead of sequential.
    # The multipliers de-correlate adjacent meters/intervals.
    message_seed = seed + 1 + (meter_idx * 1_000_003) + (interval_id * 7919)
    rng = random.Random(message_seed)

    # Reconstruct a minimal GeneratorConfig with the params generate_measurement needs
    config_stub = GeneratorConfig(
        num_meters=1,  # not used by generate_measurement
        seed=seed,
        interval_seconds=interval_seconds,
        ev_burst_probability=ev_burst_probability,
        pv_export_clip=pv_export_clip,
    )

    # Compute common-mode voltage for this timestamp if transformer is present
    common_mode_v = transformer.common_mode_v(ts) if transformer is not None else 0.0

    # Generate measurements and flags using the original logic
    measurements, flags = generate_measurement(
        meter, ts, config_stub, rng, common_mode_v=common_mode_v
    )

    # Assemble the message JSON
    message = {
        "meter_id": meter.meter_id,
        "device_type": meter.device_type,
        "firmware": meter.firmware,
        "region_id": meter.region_id,
        "substation_id": meter.substation_id,
        "transformer_id": meter.transformer_id,
        "feeder_id": meter.feeder_id,
        "timestamp": event_ts_str,
        "interval_seconds": interval_seconds,
        "measurements": measurements,
        "quality_flags": flags,
        "ingest_uuid": str(uuid.uuid4()),
    }

    return json.dumps(message)


def build_generation_dataframe(
    spark: SparkSession, dist_config: DistributedGeneratorConfig
) -> DataFrame:
    """Build a Spark DataFrame that generates all interval messages.

    Strategy:
    1. Build topology on driver (deterministic meter -> grid assignment)
    2. Broadcast topology to executors
    3. Create a DataFrame of (meter_idx, interval_id) Cartesian product
    4. For each row, call the generation UDF with the meter + interval params
    5. Write the resulting JSON strings to the landing volume

    This distributes work across executors: each executor generates a partition
    of the ~8B rows (1M meters x 8064 intervals) in parallel.
    """
    config = dist_config.base_config

    # Build topology on driver and prepare broadcast
    topology_data = _build_meter_topology_broadcast(spark, config)
    topology_broadcast = spark.sparkContext.broadcast(topology_data)

    # Create DataFrame of meter indices
    meter_df = spark.range(config.num_meters).withColumnRenamed("id", "meter_idx")

    # Create DataFrame of interval IDs
    interval_df = spark.range(dist_config.max_intervals).withColumnRenamed(
        "id", "interval_id"
    )

    # Cartesian product: meter_idx x interval_id
    # This gives us num_meters * max_intervals rows to generate
    meter_interval_df = meter_df.crossJoin(interval_df)

    # Compute event timestamp for each interval_id
    start_time = config.start_time or _floor_to_interval(
        datetime.now(timezone.utc), config.interval_seconds
    )
    start_ts_str = start_time.isoformat().replace("+00:00", "Z")

    # Add event_ts as a computed column: start_time + (interval_id * interval_seconds)
    meter_interval_df = meter_interval_df.withColumn(
        "event_ts",
        F.expr(
            f"to_timestamp('{start_ts_str}', \"yyyy-MM-dd'T'HH:mm:ss'Z'\") + "
            f"INTERVAL {config.interval_seconds} SECONDS * interval_id"
        ),
    ).withColumn(
        "event_ts_str",
        F.date_format(F.col("event_ts"), "yyyy-MM-dd'T'HH:mm:ss'Z'"),
    )

    # Register a UDF that generates the JSON message for a single (meter, interval)
    @F.udf(returnType=StringType())
    def generate_message_udf(
        meter_idx: int, interval_id: int, event_ts_str: str
    ) -> str:
        topology = topology_broadcast.value
        meter_dict = topology["meters"][meter_idx]
        transformer_dict = topology["transformers"].get(meter_dict["transformer_id"])
        cfg = topology["config"]

        return _generate_measurement_row(
            meter_dict=meter_dict,
            transformer_dict=transformer_dict,
            event_ts_str=event_ts_str,
            interval_seconds=cfg["interval_seconds"],
            seed=cfg["seed"],
            interval_id=interval_id,
            meter_idx=meter_idx,
            ev_burst_probability=cfg["ev_burst_probability"],
            pv_export_clip=cfg["pv_export_clip"],
        )

    # Generate the JSON message for each row
    output_df = meter_interval_df.withColumn(
        "json_message",
        generate_message_udf(
            F.col("meter_idx"), F.col("interval_id"), F.col("event_ts_str")
        ),
    ).select("json_message")

    # Repartition if requested (helps control parallelism and output file count)
    if dist_config.num_partitions is not None:
        output_df = output_df.repartition(dist_config.num_partitions)

    return output_df


def run_distributed_generation(dist_config: DistributedGeneratorConfig) -> None:
    """Execute the distributed generation and write to landing volume.

    Writes NDJSON files to the landing volume path matching the contract the
    existing bronze_ingest Auto Loader expects. Each output partition becomes
    one or more part-*.txt files in the landing directory.
    """
    spark = SparkSession.builder.appName("smart_metering_distributed_generator").getOrCreate()

    output_df = build_generation_dataframe(spark, dist_config)

    # Write as text (one JSON object per line) to the landing volume.
    # Mode "overwrite" clears the landing dir before writing (prevents mixing
    # old/new runs). CRITICAL: this overwrites the shared landing volume, so
    # ensure bronze_ingest is stopped and the landing dir is backed up/cleared
    # before running a full 8B-row generation. For incremental runs, switch to
    # "append" mode.
    # The format is "text" so each row (the json_message string) becomes one line.
    output_df.write.mode("overwrite").text(dist_config.output_path)

    print(
        f"Generated {dist_config.base_config.num_meters * dist_config.max_intervals:,} "
        f"messages ({dist_config.base_config.num_meters:,} meters x "
        f"{dist_config.max_intervals:,} intervals) to {dist_config.output_path}"
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-meters", type=int, default=1_000_000)
    parser.add_argument("--interval-seconds", type=int, default=DEFAULT_INTERVAL_SECONDS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--neutral-fault-rate", type=float, default=0.02)
    parser.add_argument("--ev-burst-probability", type=float, default=0.30)
    parser.add_argument("--transformer-common-mode-v", type=float, default=3.0)
    parser.add_argument(
        "--start-time",
        type=str,
        default=None,
        help="ISO-8601 UTC start, e.g. 2026-06-16T00:00:00 (default: now)",
    )
    parser.add_argument(
        "--max-intervals",
        type=int,
        default=8064,
        help="Number of 5-min intervals to generate (default: 8064 = 28 days)",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        required=True,
        help="Landing volume path for NDJSON output",
    )
    parser.add_argument(
        "--num-partitions",
        type=int,
        default=None,
        help="Number of output partitions (default: let Spark auto-partition)",
    )
    return parser


def _build_distributed_config_from_args(
    args: argparse.Namespace,
) -> DistributedGeneratorConfig:
    start = (
        datetime.fromisoformat(args.start_time).replace(tzinfo=timezone.utc)
        if args.start_time
        else None
    )
    base_config = GeneratorConfig(
        num_meters=args.num_meters,
        interval_seconds=args.interval_seconds,
        seed=args.seed,
        neutral_fault_rate=args.neutral_fault_rate,
        ev_burst_probability=args.ev_burst_probability,
        transformer_common_mode_v=args.transformer_common_mode_v,
        start_time=start,
    )
    return DistributedGeneratorConfig(
        base_config=base_config,
        output_path=args.output_path,
        max_intervals=args.max_intervals,
        num_partitions=args.num_partitions,
    )


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    dist_config = _build_distributed_config_from_args(args)
    run_distributed_generation(dist_config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
