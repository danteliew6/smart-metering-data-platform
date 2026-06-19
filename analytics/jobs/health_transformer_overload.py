"""Daily Health Monitoring -- Transformer Overload (rolling 24h + persistence).

Daily BATCH job that reads the per-(transformer, interval) transformer aggregate
and, over a ROLLING 24-hour window per transformer, records loading and flags the
transformers that are **persistently** overloaded -- not just instantaneously over
their nameplate for one interval, but over a configurable fraction of the window.

Today the only overload signal is the per-interval instantaneous flag computed by
``analytics.core.transformer.aggregate_transformers``
(``is_overloaded = load_factor >= overload_fraction``, default 0.80) inside the
batch ``gold_transformer_load`` job. There is no rolling-24h aggregation and no
persistence identification. This job adds exactly that, on TOP of the existing
aggregate -- it does NOT change the per-interval math (``core/transformer.py`` is
imported READ-ONLY, only for the shared :data:`DEFAULT_OVERLOAD_FRACTION` default).

Input (``gold_transformer_load`` by default; ``--source-table`` can point it at the
streaming ``gold_transformer_agg_live`` instead -- both carry the same per-(transformer,
event_ts) ``load_factor``). Only three columns are read:

    transformer_id STRING, event_ts STRING (ISO-8601), load_factor DOUBLE

``load_factor`` is apparent kVA / nameplate kVA (see ``core/transformer.py``); an
interval is "overloaded" when ``load_factor >= overload_fraction``. We re-derive the
overloaded flag from ``load_factor`` HERE (rather than trusting the upstream
``is_overloaded``) so ``--overload-fraction`` is genuinely configurable at this layer
without re-running the upstream job.

Output (``gold_transformer_health``, NEW Gold table -- the app-facing contract,
column order is the contract). One row per transformer:

    transformer_id STRING, window_end TIMESTAMP, pct_intervals_overloaded DOUBLE,
    max_load_factor DOUBLE, avg_load_factor DOUBLE, hours_overloaded DOUBLE,
    is_persistently_overloaded BOOLEAN, computed_at TIMESTAMP

Window semantics: a SINGLE rolling 24h window ending at ``window_end`` (the latest
``event_ts`` in the source by default, or ``--window-end``) and starting
``--window-hours`` before it; the window is half-open ``(window_start, window_end]``.
Every transformer's stats are computed over the rows of its own intervals that fall
in that window:

  * ``pct_intervals_overloaded`` -- overloaded intervals / total intervals in window.
  * ``max_load_factor`` / ``avg_load_factor`` -- peak and mean load over the window.
  * ``hours_overloaded`` -- overloaded intervals x ``--interval-minutes`` / 60. The
    aggregate is on a fixed interval cadence (5-minute platform resolution by
    default), so the overloaded-interval count converts to hours by the interval
    duration; ``--interval-minutes`` makes the cadence configurable for a source at
    a different resolution.
  * ``is_persistently_overloaded`` -- ``pct_intervals_overloaded >= persist_fraction``
    (``--persist-fraction``, default 0.5): overloaded for at least HALF the 24h
    window, i.e. a chronic-overload alarm rather than a transient spike.

Built to SCALE to a 1M-transformer fleet: the rolling reduction is a Spark
``groupBy(transformer_id)`` over the windowed source, so it runs distributed across
the cluster and the driver NEVER collects the aggregate set (no ``toPandas`` /
``collect`` of the fleet) -- the only driver-side scalar is the single ``max(event_ts)``
used to anchor the window. The pure rolling/persistence contract is mirrored by the
Spark-free :func:`rolling_transformer_health` reference (unit-tested without a
SparkSession), exactly as ``peak_detection_predicted`` keeps
:func:`compute_transformer_peaks` for its window reduction.

PySpark / pandas / analytics are imported lazily inside the functions so this module
stays import-safe as a notebook/spark ENTRY file on a node without the project wheel
on ``sys.path`` (mirrors ``peak_detection_predicted`` / ``transformer_forecast_agg``);
table FQNs are inlined here (values mirror ``analytics.jobs._common``, the source of
truth) so the dataclass defaults need no analytics import at class time.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # import only for type-checkers, never at module runtime
    import pandas as pd

# Entry-file import-safety: this notebook-task ENTRY module is imported by the
# job's pre-execution validation before the project wheel (analytics.*) is on the
# path, so any module-top `import pandas` / `from analytics...` import fails
# validation (INVALID_RUN_CONFIGURATION). All pandas / analytics / pyspark imports
# are therefore done lazily inside the functions that use them (mirroring
# peak_detection_predicted.py / transformer_forecast_agg.py); table FQNs are inlined
# here (values mirror analytics.jobs._common, the source of truth).
_GOLD_TRANSFORMER_LOAD = "dante_classic_stable_catalog.smart_metering.gold_transformer_load"
_GOLD_TRANSFORMER_HEALTH = "dante_classic_stable_catalog.smart_metering.gold_transformer_health"

# Natural key of a gold_transformer_health row: one rolling-window health record per
# transformer.
HEALTH_KEYS: tuple[str, ...] = ("transformer_id",)

# Rolling window length in hours: the spec's rolling 24h.
DEFAULT_WINDOW_HOURS = 24.0
# Persistently overloaded when overloaded for at least this fraction of the window
# (0.5 = half of the 24h). Configurable via --persist-fraction.
DEFAULT_PERSIST_FRACTION = 0.5
# Aggregate cadence used to convert an overloaded-interval COUNT into hours. The
# platform's transformer aggregate is at 5-minute resolution; override via
# --interval-minutes for a source at a different cadence.
DEFAULT_INTERVAL_MINUTES = 5.0

# Source columns the rolling reduction reads (the grain key, the interval timestamp,
# and the per-interval load). is_overloaded is intentionally NOT read -- it bakes in
# the upstream default threshold; we re-derive overload from load_factor so
# --overload-fraction is configurable here.
_SOURCE_COLUMNS: tuple[str, ...] = ("transformer_id", "event_ts", "load_factor")

# Output schema of gold_transformer_health (one row per transformer). Column order is
# the gold contract.
GOLD_TRANSFORMER_HEALTH_COLUMNS: tuple[str, ...] = (
    "transformer_id",
    "window_end",
    "pct_intervals_overloaded",
    "max_load_factor",
    "avg_load_factor",
    "hours_overloaded",
    "is_persistently_overloaded",
    "computed_at",
)

# ISO-8601 second-precision UTC format used to pass window-bound scalars between the
# driver and Spark as timestamp string literals (matches the source event_ts format).
_ISO = "%Y-%m-%dT%H:%M:%SZ"


@dataclass(frozen=True)
class HealthTransformerOverloadConfig:
    source_table: str = _GOLD_TRANSFORMER_LOAD
    health_table: str = _GOLD_TRANSFORMER_HEALTH
    window_hours: float = DEFAULT_WINDOW_HOURS
    persist_fraction: float = DEFAULT_PERSIST_FRACTION
    interval_minutes: float = DEFAULT_INTERVAL_MINUTES
    # None -> use the core DEFAULT_OVERLOAD_FRACTION (0.80).
    overload_fraction: float | None = None
    # None -> anchor the window at the latest event_ts in the source; otherwise an
    # ISO-8601 timestamp string pinning the rolling window end (handy for backfills /
    # deterministic re-runs).
    window_end: str | None = None


def _resolve_overload_fraction(overload_fraction: float | None) -> float:
    """Return the effective overload threshold, defaulting to the core constant.

    Imports ``analytics.core.transformer.DEFAULT_OVERLOAD_FRACTION`` READ-ONLY so this
    job and the per-interval ``gold_transformer_load`` job share one default (0.80).
    """
    if overload_fraction is not None:
        return overload_fraction
    from analytics.core.transformer import DEFAULT_OVERLOAD_FRACTION

    return DEFAULT_OVERLOAD_FRACTION


def rolling_transformer_health(
    per_interval: pd.DataFrame,
    *,
    window_end: str | None = None,
    window_hours: float = DEFAULT_WINDOW_HOURS,
    overload_fraction: float | None = None,
    persist_fraction: float = DEFAULT_PERSIST_FRACTION,
    interval_minutes: float = DEFAULT_INTERVAL_MINUTES,
    computed_at: str | None = None,
) -> pd.DataFrame:
    """Spark-free reference for the rolling-24h per-transformer health reduction.

    Mirrors the Spark ``groupBy`` in :func:`run` exactly. Over the half-open window
    ``(window_end - window_hours, window_end]`` -- ``window_end`` defaulting to the
    latest ``event_ts`` in ``per_interval`` -- computes, per ``transformer_id``:
    ``pct_intervals_overloaded`` (intervals with ``load_factor >= overload_fraction``
    over total intervals in window), ``max_load_factor`` / ``avg_load_factor``,
    ``hours_overloaded`` (overloaded count x ``interval_minutes`` / 60) and the
    ``is_persistently_overloaded`` flag (``pct >= persist_fraction``).

    Returns the :data:`GOLD_TRANSFORMER_HEALTH_COLUMNS` payload. ``window_end`` and
    ``computed_at`` are emitted as ISO-8601 strings here so the reduction contract is
    unit-testable without a SparkSession; in Spark :func:`run` carries ``window_end``
    as a timestamp literal and stamps ``computed_at`` with ``current_timestamp()``.
    """
    import pandas as pd

    cols = list(GOLD_TRANSFORMER_HEALTH_COLUMNS)
    if per_interval.empty:
        return pd.DataFrame(columns=cols)

    threshold = _resolve_overload_fraction(overload_fraction)

    df = per_interval.copy()
    ts = pd.to_datetime(df["event_ts"], utc=True)
    end = ts.max() if window_end is None else pd.Timestamp(window_end, tz="UTC")
    start = end - pd.Timedelta(hours=window_hours)

    # Half-open rolling window (start, end]: keep intervals strictly after the
    # 24h-ago boundary and up to and including the window end.
    in_window = (ts > start) & (ts <= end)
    df = df[in_window]
    if df.empty:
        return pd.DataFrame(columns=cols)

    df["_load"] = df["load_factor"].astype(float)
    df["_overloaded"] = df["_load"] >= threshold

    grouped = df.groupby("transformer_id", sort=True)
    agg = grouped.agg(
        total_intervals=("_load", "size"),
        overloaded_intervals=("_overloaded", "sum"),
        max_load_factor=("_load", "max"),
        avg_load_factor=("_load", "mean"),
    ).reset_index()

    agg["pct_intervals_overloaded"] = agg["overloaded_intervals"] / agg["total_intervals"]
    agg["hours_overloaded"] = agg["overloaded_intervals"] * (interval_minutes / 60.0)
    agg["is_persistently_overloaded"] = agg["pct_intervals_overloaded"] >= persist_fraction
    agg["window_end"] = end.strftime(_ISO)
    agg["computed_at"] = computed_at

    return agg[cols].reset_index(drop=True)


def _health_spark_schema():  # type: ignore[no-untyped-def]
    """Full gold_transformer_health schema (:data:`GOLD_TRANSFORMER_HEALTH_COLUMNS`).

    Used to write an empty table when the source has no rows in the window, so re-runs
    stay idempotent and the contract column order/types are pinned.
    """
    from pyspark.sql.types import (
        BooleanType,
        DoubleType,
        StringType,
        StructField,
        StructType,
        TimestampType,
    )

    return StructType(
        [
            StructField("transformer_id", StringType()),
            StructField("window_end", TimestampType()),
            StructField("pct_intervals_overloaded", DoubleType()),
            StructField("max_load_factor", DoubleType()),
            StructField("avg_load_factor", DoubleType()),
            StructField("hours_overloaded", DoubleType()),
            StructField("is_persistently_overloaded", BooleanType()),
            StructField("computed_at", TimestampType()),
        ]
    )


def _rolling_health_spark(  # type: ignore[no-untyped-def]
    windowed,
    *,
    window_end_iso: str,
    overload_fraction: float,
    persist_fraction: float,
    interval_minutes: float,
):
    """Per-transformer rolling health via a Spark groupBy (no driver collect).

    ``windowed`` is the source already filtered to the rolling window. Re-derives the
    per-interval overloaded flag from ``load_factor >= overload_fraction``, then
    ``groupBy(transformer_id)`` aggregates the counts/stats -- the distributed
    equivalent of :func:`rolling_transformer_health`. ``window_end`` is stamped as the
    passed window-end literal and ``computed_at`` with ``current_timestamp()``.
    """
    from pyspark.sql import functions as F

    overloaded = (F.col("load_factor") >= F.lit(overload_fraction)).cast("int")
    agg = (
        windowed.withColumn("_overloaded", overloaded)
        .groupBy("transformer_id")
        .agg(
            F.count(F.lit(1)).alias("total_intervals"),
            F.sum("_overloaded").alias("overloaded_intervals"),
            F.max("load_factor").cast("double").alias("max_load_factor"),
            F.avg("load_factor").cast("double").alias("avg_load_factor"),
        )
    )
    pct = (F.col("overloaded_intervals") / F.col("total_intervals")).cast("double")
    return (
        agg.withColumn("pct_intervals_overloaded", pct)
        .withColumn(
            "hours_overloaded",
            (F.col("overloaded_intervals") * F.lit(interval_minutes / 60.0)).cast("double"),
        )
        .withColumn(
            "is_persistently_overloaded",
            F.col("pct_intervals_overloaded") >= F.lit(persist_fraction),
        )
        .withColumn("window_end", F.lit(window_end_iso).cast("timestamp"))
        .withColumn("computed_at", F.current_timestamp())
        .select(*GOLD_TRANSFORMER_HEALTH_COLUMNS)
    )


def _resolve_window_end(source, configured: str | None) -> str | None:  # type: ignore[no-untyped-def]
    """Return the rolling window-end ISO string: the configured value or latest event_ts.

    Only a single scalar (``max(event_ts)``) is pulled to the driver -- never the
    aggregate set. Returns None when the source has no rows (caller writes an empty
    table).
    """
    if configured is not None:
        return configured
    from pyspark.sql import functions as F

    row = source.select(F.max(F.to_timestamp("event_ts")).alias("m")).first()
    if row is None or row["m"] is None:
        return None
    end: datetime = row["m"]
    if end.tzinfo is None:
        end = end.replace(tzinfo=timezone.utc)
    return end.astimezone(timezone.utc).strftime(_ISO)


def run(config: HealthTransformerOverloadConfig) -> None:
    """Compute each transformer's rolling-24h health + persistence flag -> gold table.

    Spark-native end to end: reads the transformer aggregate, anchors the rolling
    window at ``window_end`` (configured or the latest ``event_ts``), filters to the
    half-open ``(window_end - window_hours, window_end]`` window, and reduces it per
    transformer with a ``groupBy``, writing ``gold_transformer_health``. The aggregate
    set is NEVER collected to the driver. If the source is empty (or has no rows in the
    window), an empty gold table is written so re-runs stay idempotent.
    """
    from pyspark.sql import functions as F

    from analytics.jobs._common import get_or_create_spark, overwrite_table

    spark = get_or_create_spark("health_transformer_overload")
    overload_fraction = _resolve_overload_fraction(config.overload_fraction)

    source = spark.table(config.source_table).select(*_SOURCE_COLUMNS)

    window_end_iso = _resolve_window_end(source, config.window_end)
    if window_end_iso is None:
        empty = spark.createDataFrame([], schema=_health_spark_schema())
        overwrite_table(empty, config.health_table)
        return

    window_end_ts = datetime.strptime(window_end_iso, _ISO).replace(tzinfo=timezone.utc)
    window_start_iso = (window_end_ts - timedelta(hours=config.window_hours)).strftime(_ISO)

    event_ts = F.to_timestamp("event_ts")
    windowed = source.filter(
        (event_ts > F.lit(window_start_iso).cast("timestamp"))
        & (event_ts <= F.lit(window_end_iso).cast("timestamp"))
    )

    if windowed.head(1) == []:
        empty = spark.createDataFrame([], schema=_health_spark_schema())
        overwrite_table(empty, config.health_table)
        return

    health = _rolling_health_spark(
        windowed,
        window_end_iso=window_end_iso,
        overload_fraction=overload_fraction,
        persist_fraction=config.persist_fraction,
        interval_minutes=config.interval_minutes,
    )
    overwrite_table(health, config.health_table)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-table", default=_GOLD_TRANSFORMER_LOAD)
    parser.add_argument("--health-table", default=_GOLD_TRANSFORMER_HEALTH)
    parser.add_argument("--window-hours", type=float, default=DEFAULT_WINDOW_HOURS)
    parser.add_argument("--persist-fraction", type=float, default=DEFAULT_PERSIST_FRACTION)
    parser.add_argument("--interval-minutes", type=float, default=DEFAULT_INTERVAL_MINUTES)
    parser.add_argument(
        "--overload-fraction",
        type=float,
        default=None,
        help="overload threshold on load_factor; None -> core DEFAULT_OVERLOAD_FRACTION (0.80)",
    )
    parser.add_argument(
        "--window-end",
        default=None,
        help="ISO-8601 rolling window end; None -> latest event_ts in the source",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    run(
        HealthTransformerOverloadConfig(
            source_table=args.source_table,
            health_table=args.health_table,
            window_hours=args.window_hours,
            persist_fraction=args.persist_fraction,
            interval_minutes=args.interval_minutes,
            overload_fraction=args.overload_fraction,
            window_end=args.window_end,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
