"""Gold job: gold_ev_pv_detection (CONTRACT.md §5 use-case 3).

Classify every meter as PV-exporting and/or EV-charging with confidences via
:func:`analytics.core.ev_pv.detect_ev_pv`, DISTRIBUTED across the cluster so it
runs at fleet (~8B-row) scale.

Two scale corrections (mirroring ``gold_grid_topology``) replace the old
``silver.select(...).toPandas()`` that collected the whole fleet to the driver
and blew ``collectAsArrowToPython > spark.driver.maxResultSize`` at 8.064B rows:

1. **Per-meter lookback selection.** EV/PV detection only needs each meter's
   recent behaviour, so a distributed ``row_number`` window keeps EXACTLY each
   meter's most-recent 576 reads (see
   :func:`analytics.ml.features.select_recent_reads` /
   :data:`~analytics.ml.features.LOOKBACK_READS`) -- preserving per-meter semantics
   for sparse/stale meters too -- thinning the ~8B-row scan to ~576M rows before
   the feature build. This reads all of (projected) Silver and shuffles by
   ``meter_id``; it is fully distributed (no driver collect).
2. **Per-meter applyInPandas.** Rows are grouped by ``meter_id`` and each meter's
   tiny window (<= 576 rows) is classified on an executor through the SAME pure
   :func:`detect_ev_pv`, writing one row/meter with a distributed Spark write --
   the driver never materialises the fleet.

The output schema is unchanged -- exactly :data:`analytics.core.ev_pv.GOLD_EV_PV_COLUMNS`.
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
_GOLD_EV_PV_DETECTION = "dante_classic_stable_catalog.smart_metering.gold_ev_pv_detection"

# event_ts is read so the lookback window (filter pushdown + per-meter ordering)
# can anchor on event-time; it is not itself part of the detection payload.
_NEEDED_COLUMNS = ("meter_id", "device_type", "active_power_w", "energy_export_wh", "event_ts")


def _detection_spark_schema():  # type: ignore[no-untyped-def]
    """Spark schema for the Gold table, matching :data:`GOLD_EV_PV_COLUMNS`.

    Pinned explicitly (rather than inferred from a driver-collected pandas frame)
    because ``applyInPandas`` requires the output schema up front. The types mirror
    exactly what ``spark.createDataFrame`` previously inferred from the pandas
    result -- str->string, int64->long (``n_intervals``/``n_bursts``),
    float64->double, bool->boolean -- so the written table schema is unchanged.
    """
    from pyspark.sql.types import (
        BooleanType,
        DoubleType,
        LongType,
        StringType,
        StructField,
        StructType,
    )

    return StructType(
        [
            StructField("meter_id", StringType(), True),
            StructField("device_type", StringType(), True),
            StructField("n_intervals", LongType(), True),
            StructField("export_fraction", DoubleType(), True),
            StructField("is_pv", BooleanType(), True),
            StructField("pv_confidence", DoubleType(), True),
            StructField("n_bursts", LongType(), True),
            StructField("burst_fraction", DoubleType(), True),
            StructField("is_ev", BooleanType(), True),
            StructField("ev_confidence", DoubleType(), True),
        ]
    )


def run(silver_table: str = _SILVER_INTERVAL) -> None:
    from analytics.core.ev_pv import detect_ev_pv
    from analytics.jobs._common import get_or_create_spark, overwrite_table
    from analytics.ml.features import LOOKBACK_READS, lookback_window, select_recent_reads

    spark = get_or_create_spark("gold_ev_pv_detection")

    # (1) Keep EXACTLY each meter's most-recent 576 reads via a distributed
    # row_number window (preserves per-meter semantics for sparse/stale meters),
    # thinning the ~8B-row scan to ~576M rows. (2) Group by meter and classify each
    # meter's tiny window on an executor via applyInPandas -- one row/meter,
    # distributed write -- so the driver never collects the fleet.
    silver = spark.table(silver_table).select(*_NEEDED_COLUMNS)
    silver = select_recent_reads(silver)

    def _classify_meter_group(pdf):  # type: ignore[no-untyped-def]  # executor; one meter per call
        # Trim to the most-recent LOOKBACK_READS reads (the same per-meter window
        # build_features uses) so detection keys off recent behaviour, then run the
        # SAME pure detect_ev_pv -- one meter in, exactly one Gold row out.
        windowed = lookback_window(pdf, lookback_reads=LOOKBACK_READS)
        return detect_ev_pv(windowed)

    gold = silver.groupBy("meter_id").applyInPandas(
        _classify_meter_group, schema=_detection_spark_schema()
    )
    overwrite_table(gold, _GOLD_EV_PV_DETECTION)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--silver-table", default=_SILVER_INTERVAL)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    run(silver_table=args.silver_table)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
