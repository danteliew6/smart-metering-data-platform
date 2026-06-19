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

Flow each run (so flip detection is correct and idempotent): read the PREVIOUS
windows snapshot, compute the current windows, diff for flips, overwrite the
windows snapshot, then APPEND the flip events. Reusing the previous snapshot
(not a separate state table) means a re-run over the same data finds no new
flips and logs no duplicate events.
"""

from __future__ import annotations

import argparse

# Entry-file import-safety: this is a notebook_task ENTRY module. All analytics /
# pyspark imports are done lazily inside the functions that use them, and table
# FQNs are inlined here (mirroring analytics/jobs/gold_neutral_integrity.py and
# analytics.jobs._common, the source of truth).
_SILVER_INTERVAL = "dante_classic_stable_catalog.smart_metering.silver_interval"
_GOLD_NEUTRAL_INTEGRITY_WINDOWS = (
    "dante_classic_stable_catalog.smart_metering.gold_neutral_integrity_windows"
)
_GOLD_NEUTRAL_FAULT_EVENTS = "dante_classic_stable_catalog.smart_metering.gold_neutral_fault_events"


def _parse_windows(raw: str) -> tuple[int, ...]:
    """Parse a comma-separated ``--window-days`` arg into a tuple of ints."""
    windows = tuple(int(p.strip()) for p in raw.split(",") if p.strip())
    if not windows:
        raise ValueError(f"no valid window-days in {raw!r}")
    return windows


def _read_previous_windows(spark, table: str):  # type: ignore[no-untyped-def]
    """Return the previous windows snapshot as pandas, or None if absent.

    The first run has no prior snapshot (table does not exist yet); every
    currently-suspect (meter, window) is then a fresh detection.
    """
    if not spark.catalog.tableExists(table):
        return None
    return (
        spark.table(table).select("meter_id", "window_days", "fault_score", "is_suspect").toPandas()
    )


def run(
    silver_table: str = _SILVER_INTERVAL,
    *,
    windows: tuple[int, ...] | None = None,
    threshold: float | None = None,
) -> None:
    from pyspark.sql import functions as F

    from analytics.core.neutral_integrity import (
        DEFAULT_FAULT_THRESHOLD,
        WINDOW_DAYS,
        detect_neutral_fault_events,
        detect_neutral_integrity_windows,
    )
    from analytics.jobs._common import get_or_create_spark, overwrite_table

    if windows is None:
        windows = WINDOW_DAYS
    if threshold is None:
        threshold = DEFAULT_FAULT_THRESHOLD

    spark = get_or_create_spark("gold_neutral_integrity_windows")

    # Read the previous snapshot BEFORE overwriting it, so flip detection sees
    # last run's verdicts.
    previous = _read_previous_windows(spark, _GOLD_NEUTRAL_INTEGRITY_WINDOWS)

    # event_ts drives the windowing; meter_id/voltage/current drive the OLS.
    pdf = (
        spark.table(silver_table)
        .select("meter_id", "event_ts", "voltage_v_avg", "current_a_avg")
        .toPandas()
    )

    current = detect_neutral_integrity_windows(pdf, windows=windows, threshold=threshold)
    events = detect_neutral_fault_events(current, previous, threshold=threshold)

    # Stamp the run timestamp on the Spark side (keeps the core time-free).
    windows_df = spark.createDataFrame(current).withColumn("computed_at", F.current_timestamp())
    overwrite_table(windows_df, _GOLD_NEUTRAL_INTEGRITY_WINDOWS)

    # Detection events are an append-only log: each run adds the meters that
    # newly flipped to suspect. Skip the write when nothing flipped.
    if not events.empty:
        events_df = spark.createDataFrame(events).withColumn("detected_at", F.current_timestamp())
        (
            events_df.write.format("delta")
            .mode("append")
            .option("mergeSchema", "true")
            .saveAsTable(_GOLD_NEUTRAL_FAULT_EVENTS)
        )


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
