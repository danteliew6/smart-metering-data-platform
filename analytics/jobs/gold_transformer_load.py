"""Gold job: gold_transformer_load (CONTRACT.md §5 use-case 2).

Distributed Spark roll-up of the full 28-day Silver interval fleet into one row
per ``(transformer_id, event_ts)``. This job intentionally scans the full
8B-row window and keeps aggregation on executors; it must not collect the fleet
to the driver.
"""

from __future__ import annotations

import argparse

# Entry-file import-safety: this is a spark_python_task ENTRY file. The job's
# pre-execution validation imports this module before the project wheel
# (analytics.*) is on the path, so any module-top `from analytics...` import
# fails validation (INVALID_RUN_CONFIGURATION). All analytics / pyspark imports
# are therefore done lazily inside the functions that use them (mirroring
# src/ingest_bronze.py); table FQNs are inlined here (mirroring
# analytics.jobs._common, the source of truth).
_SILVER_INTERVAL = "dante_classic_stable_catalog.smart_metering.silver_interval"
_GOLD_TRANSFORMER_LOAD = "dante_classic_stable_catalog.smart_metering.gold_transformer_load"

_NEEDED_COLUMNS = (
    "transformer_id",
    "feeder_id",
    "substation_id",
    "region_id",
    "event_ts",
    "meter_id",
    "active_power_w",
    "apparent_power_va",
    "current_phase",
)


def run(
    silver_table: str = _SILVER_INTERVAL,
    *,
    overload_fraction: float | None = None,
    imbalance_threshold: float | None = None,
) -> None:
    from analytics.core.transformer import (
        DEFAULT_IMBALANCE_THRESHOLD,
        DEFAULT_OVERLOAD_FRACTION,
        RATING_HEADROOM,
    )
    from analytics.jobs._common import get_or_create_spark, overwrite_table
    from pyspark.sql import functions as F

    if overload_fraction is None:
        overload_fraction = DEFAULT_OVERLOAD_FRACTION
    if imbalance_threshold is None:
        imbalance_threshold = DEFAULT_IMBALANCE_THRESHOLD
    spark = get_or_create_spark("gold_transformer_load")

    silver = spark.table(silver_table).select(*_NEEDED_COLUMNS)
    phase_values = F.expr("filter(current_phase, x -> x IS NOT NULL AND NOT isnan(x))")
    enriched = (
        silver.withColumn("_phase_values", phase_values)
        .withColumn(
            "_phase_mean",
            F.expr(
                "CASE WHEN size(_phase_values) > 0 "
                "THEN aggregate(_phase_values, 0D, (acc, x) -> acc + double(x)) "
                "/ size(_phase_values) ELSE 0D END"
            ),
        )
        .withColumn(
            "_imbalance",
            F.expr(
                "CASE WHEN size(_phase_values) < 2 OR _phase_mean <= 0D THEN 0D "
                "ELSE aggregate(_phase_values, 0D, "
                "(acc, x) -> greatest(acc, abs(double(x) - _phase_mean))) / _phase_mean END"
            ),
        )
    )

    rating = (
        enriched.groupBy("transformer_id")
        .agg((F.max("apparent_power_va") / F.lit(1000.0) * F.lit(RATING_HEADROOM)).alias("rating_kva"))
    )
    rolled = enriched.groupBy("transformer_id", "event_ts").agg(
        F.first("feeder_id").alias("feeder_id"),
        F.first("substation_id").alias("substation_id"),
        F.first("region_id").alias("region_id"),
        F.countDistinct("meter_id").alias("n_meters"),
        F.sum("active_power_w").alias("total_active_power_w"),
        F.sum("apparent_power_va").alias("total_apparent_power_va"),
        F.max("_imbalance").alias("phase_imbalance_ratio"),
    )
    gold = (
        rolled.join(rating, "transformer_id", "left")
        .withColumn(
            "load_factor",
            F.when(
                F.col("rating_kva") > F.lit(0.0),
                (F.col("total_apparent_power_va") / F.lit(1000.0)) / F.col("rating_kva"),
            ).otherwise(F.lit(0.0)),
        )
        .withColumn("is_overloaded", F.col("load_factor") >= F.lit(float(overload_fraction)))
        .withColumn("phase_imbalance_pct", F.col("phase_imbalance_ratio") * F.lit(100.0))
        .withColumn(
            "is_imbalanced", F.col("phase_imbalance_ratio") >= F.lit(float(imbalance_threshold))
        )
        .select(
            "transformer_id",
            "feeder_id",
            "substation_id",
            "region_id",
            "event_ts",
            "n_meters",
            "total_active_power_w",
            "total_apparent_power_va",
            "rating_kva",
            "load_factor",
            "is_overloaded",
            "phase_imbalance_pct",
            "is_imbalanced",
        )
    )
    overwrite_table(gold, _GOLD_TRANSFORMER_LOAD)


def build_arg_parser() -> argparse.ArgumentParser:
    from analytics.core.transformer import (
        DEFAULT_IMBALANCE_THRESHOLD,
        DEFAULT_OVERLOAD_FRACTION,
    )

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--silver-table", default=_SILVER_INTERVAL)
    parser.add_argument("--overload-fraction", type=float, default=DEFAULT_OVERLOAD_FRACTION)
    parser.add_argument("--imbalance-threshold", type=float, default=DEFAULT_IMBALANCE_THRESHOLD)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    run(
        silver_table=args.silver_table,
        overload_fraction=args.overload_fraction,
        imbalance_threshold=args.imbalance_threshold,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
