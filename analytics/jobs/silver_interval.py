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
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # import only for type-checkers, never at module runtime
    import pandas as pd

# Entry-file import-safety: this module is a spark_python_task ENTRY file, so it
# must import ONLY stdlib at module load. The task's pre-execution validation
# imports this module before the project wheel (analytics.*) is on the path, so
# any module-top `import pandas` / `from analytics...` fails validation
# (INVALID_RUN_CONFIGURATION). All pandas / analytics / pyspark imports are
# therefore done lazily inside the functions that use them, mirroring
# src/ingest_bronze.py. Table FQNs are inlined here (the values mirror
# analytics.jobs._common, which stays the source of truth).
_BRONZE_METER_RAW = "dante_classic_stable_catalog.smart_metering.bronze_meter_raw"
_SILVER_INTERVAL = "dante_classic_stable_catalog.smart_metering.silver_interval"
_SILVER_METER_DIM = "dante_classic_stable_catalog.smart_metering.silver_meter_dim"

# Internal columns carried out of the parse only to make the dedup ingest-order
# deterministic; dropped before the Silver table is written.
_INGEST_TS_COL = "_ingest_ts"
_INGEST_UUID_COL = "_ingest_uuid"


def _silver_spark_schema():  # type: ignore[no-untyped-def]
    """Spark schema for the parse output: contract columns + ingest-order keys.

    The two trailing ``_ingest_*`` fields are internal tie-breakers for the
    dedup window (see :func:`build_silver`) and are dropped before write.
    """
    from pyspark.sql.types import (
        ArrayType,
        DoubleType,
        IntegerType,
        StringType,
        StructField,
        StructType,
        TimestampType,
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
            # Internal ingest-order tie-breakers for dedup (dropped before write).
            StructField(_INGEST_TS_COL, TimestampType()),
            StructField(_INGEST_UUID_COL, StringType()),
        ]
    )


def _parse_partition(iterator: Iterator[pd.DataFrame]) -> Iterator[pd.DataFrame]:
    """mapInPandas function: parse a partition of raw payloads via the core.

    Parses row-by-row so each parsed Silver row keeps the Bronze ingest metadata
    (``ingest_ts``/``ingest_uuid``) of the line it came from. That metadata is
    the ingest-order key the dedup window orders on, so the kept row is the
    latest-arriving re-emission -- matching the core's ``keep="last"`` rather
    than an arbitrary survivor (bad lines are skipped without misaligning it).
    """
    import pandas as pd

    from analytics.core.silver import (
        SILVER_INTERVAL_COLUMNS,
        SilverParseError,
        parse_payload,
    )

    parse_output_columns = (*SILVER_INTERVAL_COLUMNS, _INGEST_TS_COL, _INGEST_UUID_COL)
    for pdf in iterator:
        rows: list[dict[str, object]] = []
        for raw, ingest_ts, ingest_uuid in zip(
            pdf["raw_payload"].astype(str),
            pdf["ingest_ts"],
            pdf["ingest_uuid"].astype(str),
            strict=True,
        ):
            try:
                row = parse_payload(raw)
            except SilverParseError:
                continue
            row[_INGEST_TS_COL] = ingest_ts
            row[_INGEST_UUID_COL] = ingest_uuid
            rows.append(row)
        if rows:
            out = pd.DataFrame(rows)
        else:
            out = pd.DataFrame(columns=list(parse_output_columns))
        # event_ts is carried as an ISO string here; the Silver table casts it
        # to TIMESTAMP in build_silver (Spark parses the ISO-8601 Z form).
        yield out[list(parse_output_columns)]


def build_silver(spark, bronze_table: str):  # type: ignore[no-untyped-def]
    """Return the typed, deduped Silver DataFrame from a Bronze table.

    Parsing runs through the pure-Python core via ``mapInPandas``; dedup on the
    (meter_id, event_ts) natural key runs in Spark for scale.
    """
    from pyspark.sql.functions import col, row_number, to_timestamp
    from pyspark.sql.window import Window

    bronze = spark.table(bronze_table).select("raw_payload", "ingest_ts", "ingest_uuid")
    parsed = bronze.mapInPandas(_parse_partition, schema=_silver_spark_schema())

    # Dedup (meter_id, event_ts) keeping the LAST by ingest order, so a re-emitted
    # / corrected interval wins over an earlier one -- the same semantics as the
    # core's keep="last" (analytics.core.silver.dedup_intervals). All duplicates
    # of a key share event_ts, so we order on the Bronze ingest_ts (arrival time)
    # with ingest_uuid as a stable tie-breaker for same-millisecond arrivals, and
    # take the most-recent row. The internal _ingest_* keys are dropped post-dedup.
    w = Window.partitionBy("meter_id", "event_ts").orderBy(
        col(_INGEST_TS_COL).desc(), col(_INGEST_UUID_COL).desc()
    )
    deduped = (
        parsed.withColumn("_rn", row_number().over(w))
        .where(col("_rn") == 1)
        .drop("_rn", _INGEST_TS_COL, _INGEST_UUID_COL)
    )
    return deduped.withColumn("event_ts", to_timestamp(col("event_ts")))


def _meter_dim_spark_schema():  # type: ignore[no-untyped-def]
    """Spark schema for silver_meter_dim, matching ``SILVER_METER_DIM_COLUMNS``.

    Pinned explicitly so the distributed dim build (see :func:`build_meter_dim_spark`)
    never round-trips through the driver. The types mirror exactly what
    ``spark.createDataFrame`` previously inferred from the pandas result of
    :func:`analytics.core.silver.build_meter_dim` -- the six topology columns are
    str->string, ``install_date`` is pandas ``NaT`` (datetime64) -> timestamp, and
    ``lat``/``lon`` are ``np.nan`` (float64) -> double -- so the written table
    schema is byte-for-byte unchanged from the old toPandas path.
    """
    from pyspark.sql.types import (
        DoubleType,
        StringType,
        StructField,
        StructType,
        TimestampType,
    )

    return StructType(
        [
            StructField("meter_id", StringType()),
            StructField("device_type", StringType()),
            StructField("region_id", StringType()),
            StructField("substation_id", StringType()),
            StructField("feeder_id", StringType()),
            StructField("transformer_id", StringType()),
            StructField("install_date", TimestampType()),
            StructField("lat", DoubleType()),
            StructField("lon", DoubleType()),
        ]
    )


def build_meter_dim_spark(spark, silver_table: str):  # type: ignore[no-untyped-def]
    """Return silver_meter_dim as a Spark DataFrame -- no full-dataset driver collect.

    Distributed equivalent of :func:`analytics.core.silver.build_meter_dim`. The
    old path collected the entire silver_interval table to the driver with
    ``toPandas()`` to derive a one-row-per-meter dimension; at 8.064B rows that
    exceeds ``spark.driver.maxResultSize`` (the 30 GiB ``collectAsArrowToPython``
    failure). The dimension is the distinct meter topology (~1M rows), so the
    dedup-to-one-row-per-meter runs in Spark and only the small result is written.

    Topology is stable per meter (the generator assigns a fixed meter->grid
    chain), so every silver row for a meter carries identical topology values;
    ``dropDuplicates(["meter_id"])`` therefore yields the same per-meter values as
    the core's stable-sort + ``keep="last"`` -- one representative row per meter --
    while keeping the whole build distributed. ``install_date``/``lat``/``lon`` are
    not in the message contract, so they are emitted as typed nulls exactly as the
    core does (the app/topology layer enriches them later).
    """
    from pyspark.sql.functions import lit
    from pyspark.sql.types import DoubleType, TimestampType

    from analytics.core.silver import SILVER_METER_DIM_COLUMNS

    topology_keys = [
        "meter_id",
        "device_type",
        "region_id",
        "substation_id",
        "feeder_id",
        "transformer_id",
    ]
    dim = (
        spark.table(silver_table)
        .select(*topology_keys)
        .dropDuplicates(["meter_id"])
        .withColumn("install_date", lit(None).cast(TimestampType()))
        .withColumn("lat", lit(None).cast(DoubleType()))
        .withColumn("lon", lit(None).cast(DoubleType()))
    )
    return dim.select(*SILVER_METER_DIM_COLUMNS)


def build_silver_pandas(raw_payloads: list[str]) -> pd.DataFrame:
    """Local/test path: full Silver transform on a list of raw payloads.

    Mirrors :func:`build_silver` without Spark -- parse + dedup via the core.
    """
    from analytics.core.silver import dedup_intervals, parse_payloads

    return dedup_intervals(parse_payloads(raw_payloads, skip_bad=True))


def dedup_by_ingest_order(
    parsed: pd.DataFrame,
    ingest_ts: list,  # type: ignore[type-arg]
    ingest_uuid: list[str],
) -> pd.DataFrame:
    """Spark-free reference for the dedup ordering used in :func:`build_silver`.

    Keeps one row per (meter_id, event_ts), the latest by ingest order --
    ordered on ``ingest_ts`` (Bronze arrival time) with ``ingest_uuid`` as a
    stable tie-breaker, exactly the window in :func:`build_silver`. Lets the
    ingest-order tie-break be unit-tested without a SparkSession (no local Spark
    in this prototype's test env); the Spark path mirrors this rule.
    """
    if parsed.empty:
        return parsed
    df = parsed.copy()
    df[_INGEST_TS_COL] = ingest_ts
    df[_INGEST_UUID_COL] = ingest_uuid
    deduped = (
        df.sort_values([_INGEST_TS_COL, _INGEST_UUID_COL], kind="stable")
        .drop_duplicates(subset=["meter_id", "event_ts"], keep="last")
        .drop(columns=[_INGEST_TS_COL, _INGEST_UUID_COL])
        .reset_index(drop=True)
    )
    return deduped


def meter_dim_by_distinct(silver_interval: pd.DataFrame) -> pd.DataFrame:
    """Spark-free reference for the dedup in :func:`build_meter_dim_spark`.

    Mirrors the distributed ``select(topology) -> dropDuplicates(["meter_id"])``
    path in pandas so the dim build can be unit-tested without a SparkSession
    (this prototype's test env has no local Spark). Lets us prove that picking
    one row per meter -- rather than the core's stable-sort + ``keep="last"`` --
    yields the SAME dimension, because the generator assigns a stable
    meter->grid chain so every silver row for a meter carries identical topology
    values. ``install_date``/``lat``/``lon`` are emitted as the same typed nulls
    the core uses.
    """
    import numpy as np
    import pandas as pd

    from analytics.core.silver import SILVER_METER_DIM_COLUMNS

    if silver_interval.empty:
        return pd.DataFrame(columns=list(SILVER_METER_DIM_COLUMNS))
    topology_keys = [
        "meter_id",
        "device_type",
        "region_id",
        "substation_id",
        "feeder_id",
        "transformer_id",
    ]
    dim = (
        silver_interval[topology_keys]
        .drop_duplicates(subset=["meter_id"])
        .reset_index(drop=True)
    )
    dim["install_date"] = pd.NaT
    dim["lat"] = np.nan
    dim["lon"] = np.nan
    return dim[list(SILVER_METER_DIM_COLUMNS)]


def run(bronze_table: str = _BRONZE_METER_RAW) -> None:
    """Build and write silver_interval and silver_meter_dim."""
    from analytics.jobs._common import get_or_create_spark, overwrite_table

    spark = get_or_create_spark("silver_interval_build")
    silver = build_silver(spark, bronze_table)
    overwrite_table(silver, _SILVER_INTERVAL)

    # Meter dimension: the (small) distinct meter topology, deduped to one row
    # per meter ENTIRELY in Spark (see build_meter_dim_spark). The driver never
    # collects the full silver_interval -- at 8.064B rows the old
    # `build_meter_dim(spark.table(...).toPandas())` blew the 30 GiB driver
    # result limit (collectAsArrowToPython). Only the ~1M-row dim is written.
    dim_sdf = build_meter_dim_spark(spark, _SILVER_INTERVAL)
    overwrite_table(dim_sdf, _SILVER_METER_DIM)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bronze-table", default=_BRONZE_METER_RAW)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    run(bronze_table=args.bronze_table)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
