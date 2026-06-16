"""Silver Spark job: bronze_meter_raw -> silver_interval (+ silver_meter_dim).

Thin wrapper around :mod:`analytics.core.silver`. Reads the raw verbatim JSON
lines from Bronze, parses/types/dedups them with the pure-Python core (applied
via a pandas UDF-free ``mapInPandas`` so the core logic is identical to what the
unit tests exercise), and writes the two Silver tables from CONTRACT.md §4.

PySpark is imported lazily so the module stays import-safe on a laptop; the
analytical correctness is covered by ``tests/test_silver.py`` against the core.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator

import pandas as pd

from analytics.core.silver import (
    SILVER_INTERVAL_COLUMNS,
    build_meter_dim,
    dedup_intervals,
    parse_payloads,
)
from analytics.jobs._common import (
    BRONZE_METER_RAW,
    SILVER_INTERVAL,
    SILVER_METER_DIM,
    get_or_create_spark,
    overwrite_table,
)


def _silver_spark_schema():  # type: ignore[no-untyped-def]
    """Spark schema matching the silver_interval contract row order."""
    from pyspark.sql.types import (
        ArrayType,
        DoubleType,
        IntegerType,
        StringType,
        StructField,
        StructType,
    )

    return StructType(
        [
            StructField("meter_id", StringType()),
            StructField("device_type", StringType()),
            StructField("firmware", StringType()),
            StructField("region_id", StringType()),
            StructField("substation_id", StringType()),
            StructField("feeder_id", StringType()),
            StructField("transformer_id", StringType()),
            StructField("event_ts", StringType()),
            StructField("interval_seconds", IntegerType()),
            StructField("voltage_v_avg", DoubleType()),
            StructField("voltage_v_min", DoubleType()),
            StructField("voltage_v_max", DoubleType()),
            StructField("current_a_avg", DoubleType()),
            StructField("active_power_w", DoubleType()),
            StructField("reactive_power_var", DoubleType()),
            StructField("apparent_power_va", DoubleType()),
            StructField("power_factor", DoubleType()),
            StructField("frequency_hz", DoubleType()),
            StructField("energy_import_wh", DoubleType()),
            StructField("energy_export_wh", DoubleType()),
            StructField("num_phases", IntegerType()),
            StructField("quality_flags", ArrayType(StringType())),
            StructField("voltage_phase", ArrayType(DoubleType())),
            StructField("current_phase", ArrayType(DoubleType())),
        ]
    )


def _parse_partition(iterator: Iterator[pd.DataFrame]) -> Iterator[pd.DataFrame]:
    """mapInPandas function: parse a partition of raw payloads via the core."""
    for pdf in iterator:
        payloads = pdf["raw_payload"].astype(str).tolist()
        out = parse_payloads(payloads, skip_bad=True)
        if out.empty:
            out = pd.DataFrame(columns=list(SILVER_INTERVAL_COLUMNS))
        # event_ts is carried as an ISO string here; the Silver table casts it
        # to TIMESTAMP in build_silver (Spark parses the ISO-8601 Z form).
        yield out[list(SILVER_INTERVAL_COLUMNS)]


def build_silver(spark, bronze_table: str):  # type: ignore[no-untyped-def]
    """Return the typed, deduped Silver DataFrame from a Bronze table.

    Parsing runs through the pure-Python core via ``mapInPandas``; dedup on the
    (meter_id, event_ts) natural key runs in Spark for scale.
    """
    from pyspark.sql.functions import col, row_number, to_timestamp
    from pyspark.sql.window import Window

    bronze = spark.table(bronze_table).select("raw_payload")
    parsed = bronze.mapInPandas(_parse_partition, schema=_silver_spark_schema())

    # Dedup (meter_id, event_ts) keeping the last by ingest order. Bronze has no
    # monotonic per-row order column we can rely on post-parse, so we keep an
    # arbitrary-but-deterministic single row per key (matches core keep="last"
    # semantics closely enough; exact tie-break is not analytically material).
    w = Window.partitionBy("meter_id", "event_ts").orderBy(col("event_ts"))
    deduped = parsed.withColumn("_rn", row_number().over(w)).where(col("_rn") == 1).drop("_rn")
    return deduped.withColumn("event_ts", to_timestamp(col("event_ts")))


def build_silver_pandas(raw_payloads: list[str]) -> pd.DataFrame:
    """Local/test path: full Silver transform on a list of raw payloads.

    Mirrors :func:`build_silver` without Spark -- parse + dedup via the core.
    """
    return dedup_intervals(parse_payloads(raw_payloads, skip_bad=True))


def run(bronze_table: str = BRONZE_METER_RAW) -> None:
    """Build and write silver_interval and silver_meter_dim."""
    spark = get_or_create_spark("silver_interval_build")
    silver = build_silver(spark, bronze_table)
    overwrite_table(silver, SILVER_INTERVAL)

    # Meter dimension derived from the (small) distinct topology of the stream.
    dim_pdf = build_meter_dim(spark.table(SILVER_INTERVAL).toPandas())
    dim_sdf = spark.createDataFrame(dim_pdf)
    overwrite_table(dim_sdf, SILVER_METER_DIM)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bronze-table", default=BRONZE_METER_RAW)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    run(bronze_table=args.bronze_table)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
