"""Gold job: gold_neutral_integrity_windows + gold_neutral_fault_events.

Windowed variant of the neutral-integrity detector (CONTRACT.md §5 use-case 1).
The existing ``gold_neutral_integrity`` job fits the per-meter V~I OLS once over
the WHOLE Silver table; this job runs the SAME per-meter regression
(:mod:`analytics.core.neutral_integrity`) over FOUR lookback windows -- 24h / 7d
/ 14d / 28d -- and:

* writes one diagnostics row per (meter, window) to a NEW Gold snapshot table
  ``gold_neutral_integrity_windows``; and
* records a DETECTION EVENT in ``gold_neutral_fault_events`` whenever a meter
  flips clean->suspect for a window since the previous snapshot.

The existing ``gold_neutral_integrity`` table/job is left untouched.

DISTRIBUTED (1M-meter scale). The detector NEVER collects the Silver fleet to
the driver. For each window the Silver table is filtered in Spark
(``event_ts >= cutoff``) and scored with ``groupBy("meter_id").applyInPandas`` --
each executor task receives ONE meter's small pandas frame and runs the existing
per-meter OLS (:func:`analytics.core.neutral_integrity.score_one_meter`, mirrored
by the pure reference :func:`detect_neutral_integrity_windows`). The ONLY driver
collect is the scalar ``max(event_ts)`` window anchor. This mirrors the
distributed pattern of ``score_site_forecast`` / ``gold_grid_topology`` /
``peak_detection_predicted``.

Flow each run (so flip detection is correct and idempotent): compute the current
windowed result, diff it against the PREVIOUS ``gold_neutral_integrity_windows``
snapshot with a Spark LEFT JOIN to find clean->suspect flips, APPEND those flip
events, then overwrite the windows snapshot. The flip diff (and event append)
read the previous snapshot BEFORE it is overwritten; diffing against the prior
snapshot means a re-run over the same data finds no new flips and logs no
duplicate events -- all in Spark, no driver collect.
"""

from __future__ import annotations

import argparse

from analytics.core.neutral_integrity import (
    EVENT_SUSPECT_FLIP,
    WINDOW_RESULT_COLUMNS,
    score_one_meter,
)

# Entry-file import-safety: this is a notebook_task ENTRY module. All analytics /
# pyspark imports are done lazily inside the functions that use them, and table
# FQNs are inlined here (mirroring analytics/jobs/gold_neutral_integrity.py and
# analytics.jobs._common, the source of truth). The core imports above are pure
# numpy/pandas (no pyspark), so they are import-safe at module top.
_SILVER_INTERVAL = "dante_classic_stable_catalog.smart_metering.silver_interval"
_GOLD_NEUTRAL_INTEGRITY_WINDOWS = (
    "dante_classic_stable_catalog.smart_metering.gold_neutral_integrity_windows"
)
_GOLD_NEUTRAL_FAULT_EVENTS = "dante_classic_stable_catalog.smart_metering.gold_neutral_fault_events"

# Per-meter applyInPandas output columns (window_days is added on the Spark side
# via a literal, so it is excluded from the per-meter return frame).
_SCORE_COLUMNS = tuple(c for c in WINDOW_RESULT_COLUMNS if c != "window_days")


def _parse_windows(raw: str) -> tuple[int, ...]:
    """Parse a comma-separated ``--window-days`` arg into a tuple of ints."""
    windows = tuple(int(p.strip()) for p in raw.split(",") if p.strip())
    if not windows:
        raise ValueError(f"no valid window-days in {raw!r}")
    return windows


def _score_spark_schema():  # type: ignore[no-untyped-def]
    """Schema the per-meter ``applyInPandas`` scorer returns (no window_days)."""
    from pyspark.sql.types import (
        BooleanType,
        DoubleType,
        StringType,
        StructField,
        StructType,
    )

    return StructType(
        [
            StructField("meter_id", StringType()),
            StructField("slope", DoubleType()),
            StructField("intercept", DoubleType()),
            StructField("r_squared", DoubleType()),
            StructField("fault_score", DoubleType()),
            StructField("is_suspect", BooleanType()),
        ]
    )


def _windows_table_schema():  # type: ignore[no-untyped-def]
    """Full ``gold_neutral_integrity_windows`` schema (for the empty-Silver write)."""
    from pyspark.sql.types import (
        BooleanType,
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
            StructField("window_days", IntegerType()),
            StructField("slope", DoubleType()),
            StructField("intercept", DoubleType()),
            StructField("r_squared", DoubleType()),
            StructField("fault_score", DoubleType()),
            StructField("is_suspect", BooleanType()),
            StructField("computed_at", TimestampType()),
        ]
    )


def _flip_events(spark, current, prev_table, F):  # type: ignore[no-untyped-def]
    """Spark-side clean->suspect flip diff (no driver collect).

    A flip = a (meter, window) that is suspect in ``current`` AND was either
    absent or NOT suspect in the previous ``prev_table`` snapshot. Implemented as
    a LEFT JOIN of the currently-suspect rows onto the previous snapshot, kept
    fully distributed. ``previous_fault_score`` carries the prior (non-suspect)
    score when a prior row exists, else NULL. Idempotent: once the previous
    snapshot already shows the meter suspect, the row is filtered out so no
    duplicate event is logged.
    """
    cur_suspect = current.where(F.col("is_suspect")).select(
        "meter_id", "window_days", "fault_score", "r_squared", "slope"
    )
    if spark.catalog.tableExists(prev_table):
        prev = spark.table(prev_table).select(
            "meter_id",
            "window_days",
            F.col("is_suspect").alias("prev_is_suspect"),
            F.col("fault_score").alias("previous_fault_score"),
        )
        joined = cur_suspect.join(prev, ["meter_id", "window_days"], "left")
        flips = joined.where(F.col("prev_is_suspect").isNull() | (~F.col("prev_is_suspect")))
    else:
        # First run: no prior snapshot -> every currently-suspect row is fresh.
        flips = cur_suspect.withColumn("previous_fault_score", F.lit(None).cast("double"))

    return flips.select(
        "meter_id",
        "window_days",
        F.lit(EVENT_SUSPECT_FLIP).alias("event_type"),
        "fault_score",
        "r_squared",
        "slope",
        "previous_fault_score",
    )


def run(
    silver_table: str = _SILVER_INTERVAL,
    *,
    windows: tuple[int, ...] | None = None,
    threshold: float | None = None,
) -> None:
    from functools import reduce

    import pandas as pd
    from pyspark.sql import functions as F

    from analytics.core.neutral_integrity import DEFAULT_FAULT_THRESHOLD, WINDOW_DAYS
    from analytics.jobs._common import get_or_create_spark, overwrite_table

    if windows is None:
        windows = WINDOW_DAYS
    if threshold is None:
        threshold = DEFAULT_FAULT_THRESHOLD

    spark = get_or_create_spark("gold_neutral_integrity_windows")

    # event_ts drives the windowing; meter_id/voltage/current drive the OLS. The
    # frame stays in Spark -- it is NEVER collected to the driver.
    silver = spark.table(silver_table).select(
        "meter_id", "event_ts", "voltage_v_avg", "current_a_avg"
    )

    # Window anchor: latest observed event_ts. This scalar aggregation is the
    # ONLY value pulled to the driver (cf. score_site_forecast). Empty Silver ->
    # write an empty windowed snapshot and stop (no events to record).
    max_row = silver.agg(F.max("event_ts").alias("max_ts")).first()
    max_ts = max_row["max_ts"] if max_row is not None else None
    if max_ts is None:
        empty = spark.createDataFrame([], schema=_windows_table_schema())
        overwrite_table(empty, _GOLD_NEUTRAL_INTEGRITY_WINDOWS)
        return
    anchor = pd.Timestamp(max_ts)

    # Capture the threshold in a closure the executors serialize, then score each
    # meter's window slice per task -- no full-fleet collect.
    def _score_one(pdf):  # type: ignore[no-untyped-def]
        return score_one_meter(pdf, threshold=threshold)[list(_SCORE_COLUMNS)]

    score_schema = _score_spark_schema()
    parts = []
    for window_days in windows:
        cutoff = (anchor - pd.Timedelta(days=int(window_days))).to_pydatetime()
        windowed = silver.where(F.col("event_ts") >= F.lit(cutoff))
        scored = (
            windowed.groupBy("meter_id")
            .applyInPandas(_score_one, schema=score_schema)
            .withColumn("window_days", F.lit(int(window_days)))
        )
        parts.append(scored)

    current = reduce(lambda a, b: a.unionByName(b), parts).select(
        "meter_id",
        "window_days",
        "slope",
        "intercept",
        "r_squared",
        "fault_score",
        "is_suspect",
    )
    # current is read twice (the event diff and the snapshot overwrite); cache so
    # the per-meter applyInPandas runs once.
    current = current.cache()

    # Detection events: Spark LEFT JOIN against the PREVIOUS snapshot. This must
    # run (and append) BEFORE the snapshot is overwritten below so the diff sees
    # last run's verdicts.
    events = _flip_events(spark, current, _GOLD_NEUTRAL_INTEGRITY_WINDOWS, F).withColumn(
        "detected_at", F.current_timestamp()
    )
    (
        events.write.format("delta")
        .mode("append")
        .option("mergeSchema", "true")
        .saveAsTable(_GOLD_NEUTRAL_FAULT_EVENTS)
    )

    # Overwrite the windowed snapshot last, stamping the run timestamp Spark-side
    # (keeps the core time-free).
    windows_df = current.withColumn("computed_at", F.current_timestamp())
    overwrite_table(windows_df, _GOLD_NEUTRAL_INTEGRITY_WINDOWS)
    current.unpersist()


def build_arg_parser() -> argparse.ArgumentParser:
    from analytics.core.neutral_integrity import DEFAULT_FAULT_THRESHOLD, WINDOW_DAYS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--silver-table", default=_SILVER_INTERVAL)
    parser.add_argument(
        "--window-days",
        default=",".join(str(w) for w in WINDOW_DAYS),
        help="comma-separated lookback windows in days (default: 1,7,14,28)",
    )
    parser.add_argument("--threshold", type=float, default=DEFAULT_FAULT_THRESHOLD)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    run(
        silver_table=args.silver_table,
        windows=_parse_windows(args.window_days),
        threshold=args.threshold,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
