"""Continuous ACTUAL Peak Detection: gold_transformer_agg_live -> gold_peak_actual.

Always-on Spark Structured Streaming job that watches the LIVE transformer
aggregate (``gold_transformer_agg_live``, produced by the Wave-1
``transformer_agg_stream`` job) and, as new 5-minute reads arrive, tracks the
**running intraday MAX** load per transformer for the CURRENT day -- the *actual*
(realised) peak, as opposed to a forecast. It optionally rolls the peak up to the
feeder network level.

Design (mirrors the proven ``analytics.jobs.transformer_agg_stream`` /
``analytics.jobs.silver_stream`` patterns):

* ``readStream.option("skipChangeCommits", "true").table(source_table)`` tails the
  live transformer-aggregate Delta table. That table is written by the upstream
  ``transformer_agg_stream`` via a keep-last MERGE, so it accrues non-append
  (update) Delta commits. A plain Delta streaming read THROWS on those ("Detected
  a data update"); ``skipChangeCommits`` tells the read to tolerate (skip) change
  commits and process only newly appended aggregate rows -- the correct semantics
  for a live downstream peak tracker.
* ``writeStream`` with ``foreachBatch`` derives, **distributed in Spark** (NO
  driver ``toPandas`` / ``collect`` -- see the OOM note below), per
  ``(transformer_id, day)``, the row with the maximum load metric (default
  :data:`DEFAULT_PEAK_METRIC` = ``total_apparent_power_va``, the thermal/overload
  view) together with the ``event_ts`` at which it occurred, via a
  ``row_number()`` window (:func:`_peak_rows_spark`) that reproduces the exact
  per-group max + earliest-``event_ts`` tie-break of the pure-Python
  :func:`_peak_rows` reference.

* Driver-OOM history (the bug this module's streaming path was rewritten to fix):
  the original sink did ``batch_df.select(...).toPandas()`` -- it pulled the ENTIRE
  micro-batch onto the driver. Combined with a Delta source read from version 0
  with no rate limit, the FIRST micro-batch was the whole backlog, which the
  driver ``toPandas`` tried to materialize at once -> driver OOM ->
  FOREACH_BATCH_USER_FUNCTION_ERROR / STREAM_FAILED (a bigger cluster does not
  help -- it is an unbounded driver collect). The fix is two-fold: (1) bound each
  micro-batch with ``maxFilesPerTrigger`` on the readStream, and (2) derive the
  peaks distributed in Spark (:func:`_peak_rows_spark`). The pure-Python
  :func:`compute_transformer_peaks` / :func:`compute_feeder_peaks` are retained as
  the offline reference the unit tests pin the Spark path against.
* Those candidate peaks are MERGE-upserted into ``gold_peak_actual`` with a
  **keep-MAX** condition: a matched ``(transformer_id, day)`` key is overwritten
  only when the incoming candidate exceeds the stored peak
  (``whenMatched ... s.peak_value > t.peak_value -> updateAll``); new keys are
  inserted. This makes the running intraday max **stateful across micro-batches**
  through the table itself -- each micro-batch only ever raises a day's peak.

Why ``foreachBatch`` + keep-MAX MERGE rather than a watermarked
``outputMode("complete")`` streaming ``max()``: the keep-max MERGE keeps the peak
state in the target Delta table (durable, queryable, one row per transformer/day)
instead of in streaming aggregation state, needs no watermark / state store, and
makes the sink idempotent -- a re-processed micro-batch (after a failure / on
replay) reproduces the same Gold state because re-applying an equal-or-smaller
candidate is a no-op under the strict ``>`` keep-max condition. The checkpoint
gives at-least-once source delivery; the keep-max MERGE makes the sink
effectively exactly-once.

Day scoping: the per-day grouping key naturally scopes the running max to each
calendar day. The live source only emits current-day aggregate rows as reads
arrive, so the CURRENT day's ``(transformer_id, day)`` row accumulates its peak
across micro-batches; past days' rows are frozen once no later reads raise them.

Optional feeder rollup (``enable_feeder_rollup``, default on): writes a second
table ``gold_peak_actual_feeder`` keyed ``(feeder_id, day)`` holding the peak load
reached by the **most-loaded single transformer** on the feeder that day (a
non-coincident network-level stress indicator), with the transformer that hit it.
This uses the same associative keep-MAX merge, so it is fully correct across
micro-batches. It is deliberately NOT the *coincident* feeder load (the sum of
all transformers' loads at the same instant): a coincident sum would require
per-(feeder, interval) cross-transformer running state -- transformers for one
interval can land in different micro-batches -- which is out of scope here.

PySpark / Delta / pandas / analytics are imported lazily inside the functions so
this module stays import-safe as a notebook/spark entry file on a node without the
project wheel on ``sys.path`` (mirrors ``transformer_agg_stream`` / ``silver_stream``);
the pure peak-selection + keep-max semantics are unit-tested against
:func:`compute_transformer_peaks` / :func:`compute_feeder_peaks` / :func:`upsert_keep_max`
without a SparkSession.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # import only for type-checkers, never at module runtime
    import pandas as pd

# Entry-file import-safety: this is a streaming entry module. Its pre-execution
# validation may import it before the project wheel (analytics.*) is on the path,
# so any module-top `import pandas` / `from analytics...` fails validation. All
# pandas / analytics / pyspark / delta imports are therefore lazy, inside the
# functions that use them (mirrors transformer_agg_stream.py / silver_stream.py).
# Table FQNs are inlined here (values mirror analytics.jobs._common, the source of
# truth) so the dataclass defaults below need no analytics import at class time.
_GOLD_TRANSFORMER_AGG_LIVE = "dante_classic_stable_catalog.smart_metering.gold_transformer_agg_live"
_GOLD_PEAK_ACTUAL = "dante_classic_stable_catalog.smart_metering.gold_peak_actual"
_GOLD_PEAK_ACTUAL_FEEDER = "dante_classic_stable_catalog.smart_metering.gold_peak_actual_feeder"

# Natural key of a gold_peak_actual row: one actual-peak record per
# (transformer, calendar day). This is the keep-MAX MERGE key.
PEAK_KEYS: tuple[str, ...] = ("transformer_id", "day")
# Natural key of the optional feeder-level rollup: one record per (feeder, day).
FEEDER_PEAK_KEYS: tuple[str, ...] = ("feeder_id", "day")

# The aggregate column tracked for the peak. Apparent power (VA) is the thermal /
# overload view and is always non-negative, so it is the natural "load" metric;
# total_active_power_w is signed (PV back-feed can be negative) and is offered as
# an alternative. The value-carrying column in the output is always `peak_value`.
DEFAULT_PEAK_METRIC = "total_apparent_power_va"
ALLOWED_METRICS: tuple[str, ...] = ("total_apparent_power_va", "total_active_power_w")

# Continuous actual-peak checkpoint, a sibling of the Silver / transformer-agg
# checkpoints under the same checkpoints volume. Override on the CLI / job config.
DEFAULT_CHECKPOINT_PATH = (
    "/Volumes/dante_classic_stable_catalog/smart_metering/checkpoints/peak_actual_stream"
)

# gold_transformer_agg_live columns the peak tracker needs: topology keys, the
# 5-min interval timestamp, and the two candidate load metrics.
_NEEDED_COLUMNS = (
    "transformer_id",
    "feeder_id",
    "substation_id",
    "region_id",
    "event_ts",
    "total_active_power_w",
    "total_apparent_power_va",
)

# Output schema of gold_peak_actual (one row per transformer/day).
PEAK_ACTUAL_COLUMNS: tuple[str, ...] = (
    "transformer_id",
    "feeder_id",
    "substation_id",
    "region_id",
    "day",
    "peak_value",
    "peak_ts",
    "updated_at",
)

# Output schema of the optional gold_peak_actual_feeder rollup (one row per feeder/day).
PEAK_ACTUAL_FEEDER_COLUMNS: tuple[str, ...] = (
    "feeder_id",
    "substation_id",
    "region_id",
    "day",
    "peak_value",
    "peak_ts",
    "peak_transformer_id",
    "updated_at",
)


@dataclass(frozen=True)
class PeakDetectionActualConfig:
    source_table: str = _GOLD_TRANSFORMER_AGG_LIVE
    peak_table: str = _GOLD_PEAK_ACTUAL
    feeder_peak_table: str = _GOLD_PEAK_ACTUAL_FEEDER
    checkpoint_path: str = DEFAULT_CHECKPOINT_PATH
    # "5 minutes" for the continuous 5-min cadence (aligned to the live source's
    # resolution), or "availableNow" / "once" to drain whatever rows are present
    # and stop (handy for a one-shot catch-up or a smoke run).
    trigger: str = "5 minutes"
    # Which aggregate column to track as the peak (see ALLOWED_METRICS).
    metric: str = DEFAULT_PEAK_METRIC
    # Whether to also maintain the feeder-level rollup table.
    enable_feeder_rollup: bool = True


def _day_series(event_ts: pd.Series) -> pd.Series:
    """Map an ISO-8601 ``event_ts`` Series to its UTC calendar day (``YYYY-MM-DD``).

    ``event_ts`` is the interval timestamp the upstream aggregate carries (a
    string, e.g. ``2026-06-16T00:05:00Z``). It is parsed UTC and reduced to the
    calendar-day string used as the per-day peak key. Kept separate so the day
    derivation is unit-testable on its own.
    """
    import pandas as pd

    return pd.to_datetime(event_ts, utc=True).dt.strftime("%Y-%m-%d")


def _peak_rows(
    agg: pd.DataFrame,
    *,
    metric: str,
    group_keys: list[str],
    out_columns: list[str],
    now: str | None,
    carry_peak_transformer: bool,
) -> pd.DataFrame:
    """Reduce aggregate rows to one running-max candidate per ``group_keys``.

    For each group, selects the row with the maximum ``metric`` value, breaking
    ties on the earliest ``event_ts`` (the first interval the peak was reached),
    and emits it as a peak record (``peak_value`` = the metric, ``peak_ts`` = the
    interval timestamp). Shared by the transformer-level and feeder-level peak
    builders; the only difference is the grouping key / output columns.
    """
    import pandas as pd

    if agg.empty:
        return pd.DataFrame(columns=out_columns)

    df = agg.copy()
    df["day"] = _day_series(df["event_ts"])
    df["peak_value"] = df[metric].astype(float)
    df["peak_ts"] = df["event_ts"]
    if carry_peak_transformer:
        df["peak_transformer_id"] = df["transformer_id"]

    # Max metric per group, earliest event_ts on ties: sort then keep first row of
    # each group. Sorting keys ascending keeps groups together; peak_value
    # descending puts the max first; peak_ts ascending breaks ties to earliest.
    df = df.sort_values(
        [*group_keys, "peak_value", "peak_ts"],
        ascending=[True] * len(group_keys) + [False, True],
    )
    peaks = df.drop_duplicates(subset=group_keys, keep="first").copy()
    peaks["updated_at"] = now
    return peaks[out_columns].reset_index(drop=True)


def compute_transformer_peaks(
    agg: pd.DataFrame,
    *,
    metric: str = DEFAULT_PEAK_METRIC,
    now: str | None = None,
) -> pd.DataFrame:
    """Per-(transformer, day) actual-peak candidates from a live-aggregate batch.

    Returns the ``gold_peak_actual`` payload: for each ``(transformer_id, day)``
    in ``agg``, the row with the maximum ``metric`` and the ``event_ts`` it
    occurred at, plus the carried topology context and ``updated_at``.
    """
    return _peak_rows(
        agg,
        metric=metric,
        group_keys=list(PEAK_KEYS),
        out_columns=list(PEAK_ACTUAL_COLUMNS),
        now=now,
        carry_peak_transformer=False,
    )


def compute_feeder_peaks(
    agg: pd.DataFrame,
    *,
    metric: str = DEFAULT_PEAK_METRIC,
    now: str | None = None,
) -> pd.DataFrame:
    """Per-(feeder, day) actual-peak rollup from a live-aggregate batch.

    Returns the ``gold_peak_actual_feeder`` payload: for each ``(feeder_id, day)``,
    the peak load reached by the most-loaded single transformer on the feeder and
    the transformer that hit it. This is a non-coincident feeder stress indicator
    (the max over transformers), NOT the coincident feeder sum -- see the module
    docstring. Because it is a plain max it is associative and fully correct under
    the cross-micro-batch keep-MAX merge.
    """
    return _peak_rows(
        agg,
        metric=metric,
        group_keys=list(FEEDER_PEAK_KEYS),
        out_columns=list(PEAK_ACTUAL_FEEDER_COLUMNS),
        now=now,
        carry_peak_transformer=True,
    )


def upsert_keep_max(
    existing: pd.DataFrame,
    incoming: pd.DataFrame,
    *,
    keys: tuple[str, ...],
    value_col: str = "peak_value",
) -> pd.DataFrame:
    """Spark-free reference for the keep-MAX MERGE in :func:`foreach_batch_upsert`.

    Mirrors the Delta MERGE: a matched key is overwritten only when the incoming
    ``value_col`` strictly exceeds the stored one
    (``whenMatched ... s.peak_value > t.peak_value -> updateAll``); keys absent
    from ``existing`` are appended (``whenNotMatched -> insertAll``). ``incoming``
    is one row per key (the compute functions guarantee this).

    The strict ``>`` makes this idempotent on replay: re-applying a candidate with
    an equal (or smaller) value is a no-op, so a re-processed micro-batch
    reproduces the same state -- the contract that lets the cross-micro-batch
    running-max + replay idempotency be unit-tested without a SparkSession / Delta,
    exactly as ``transformer_agg_stream.upsert_keep_last`` is for its keep-last.
    """
    import pandas as pd

    key_list = list(keys)
    if existing.empty:
        return incoming.reset_index(drop=True)
    if incoming.empty:
        return existing.reset_index(drop=True)

    def peak_by_key(df: pd.DataFrame) -> dict[tuple, float]:
        return {
            row[:-1]: row[-1]
            for row in df[[*key_list, value_col]].itertuples(index=False, name=None)
        }

    existing_max = peak_by_key(existing)
    incoming_max = peak_by_key(incoming)

    def key_of(row: tuple) -> tuple:
        return row[: len(key_list)]

    # Existing rows survive unless an incoming candidate for the same key strictly
    # beats them (then the incoming row replaces them below).
    survivors_mask = [
        not (key_of(row) in incoming_max and incoming_max[key_of(row)] > row[len(key_list)])
        for row in existing[[*key_list, value_col]].itertuples(index=False, name=None)
    ]
    survivors = existing[survivors_mask]

    # Incoming rows apply when the key is new or strictly beats the stored peak.
    apply_mask = [
        key_of(row) not in existing_max or row[len(key_list)] > existing_max[key_of(row)]
        for row in incoming[[*key_list, value_col]].itertuples(index=False, name=None)
    ]
    applied = incoming[apply_mask]

    return pd.concat([survivors, applied], ignore_index=True)


def _peak_rows_spark(  # type: ignore[no-untyped-def]
    df,
    *,
    metric: str,
    group_keys: list[str],
    out_columns: list[str],
    now: str,
    carry_peak_transformer: bool,
):
    """Distributed Spark equivalent of :func:`_peak_rows` (NO driver collect).

    Reduces aggregate rows to one running-max candidate per ``group_keys`` using a
    ``row_number()`` window ordered by ``peak_value`` descending then ``peak_ts``
    ascending -- the exact "max metric, earliest event_ts on ties" selection the
    pure-Python ``_peak_rows`` does with ``sort_values(...).drop_duplicates(keep=
    "first")``. ``day`` is derived from ``event_ts`` in UTC (session tz pinned to
    UTC in ``run()``), matching ``_day_series``' ``to_datetime(utc=True)``.

    Exact-equivalence caveat: on an exact ``(peak_value, peak_ts)`` tie within a
    group the pure-Python path keeps whichever row sorted first (i.e. arbitrary
    input order); here ties are broken deterministically on ``transformer_id`` so
    the result is reproducible -- strictly better than the nondeterministic pandas
    order. Such a tie cannot arise at the transformer level (one aggregate row per
    ``(transformer_id, event_ts)`` => ``peak_ts`` is unique within a group); it is
    only theoretically possible at the feeder level (two transformers at identical
    load and instant).
    """
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    base = (
        df.withColumn("day", F.date_format(F.to_timestamp("event_ts"), "yyyy-MM-dd"))
        .withColumn("peak_value", F.col(metric).cast("double"))
        .withColumn("peak_ts", F.col("event_ts"))
    )
    if carry_peak_transformer:
        base = base.withColumn("peak_transformer_id", F.col("transformer_id"))

    window = Window.partitionBy(*group_keys).orderBy(
        F.col("peak_value").desc(), F.col("peak_ts").asc(), F.col("transformer_id").asc()
    )
    peaks = (
        base.withColumn("_rn", F.row_number().over(window))
        .where(F.col("_rn") == 1)
        .withColumn("updated_at", F.lit(now))
    )
    return peaks.select(*out_columns)


def _ensure_peak_table(target_table: str, template) -> None:  # type: ignore[no-untyped-def]
    """Create ``target_table`` from the peak payload's schema if it does not exist.

    Writes an empty frame with ``mode("ignore")`` so an existing table is left
    untouched and the first MERGE has a table to target (mirrors
    ``transformer_agg_stream._ensure_gold_table``).
    """
    (template.limit(0).write.format("delta").mode("ignore").saveAsTable(target_table))


def _merge_keep_max(  # type: ignore[no-untyped-def]
    spark,
    peaks_sdf,
    target_table: str,
    *,
    keys: tuple[str, ...],
) -> None:
    """Keep-MAX MERGE the candidate Spark DataFrame ``peaks_sdf`` into ``target_table``.

    Bootstraps the table on first write, then upserts: matched keys update only
    when the incoming peak beats the stored one, new keys insert. ``peaks_sdf`` is
    a distributed Spark DataFrame (never collected to the driver); an empty
    candidate is a harmless no-op (the bootstrap still carries the schema and the
    MERGE matches/inserts nothing).
    """
    from delta.tables import DeltaTable

    # Reused twice (schema bootstrap + merge); cache so the build runs once.
    peaks_sdf = peaks_sdf.persist()
    try:
        _ensure_peak_table(target_table, peaks_sdf)
        condition = " AND ".join(f"t.{k} = s.{k}" for k in keys)
        (
            DeltaTable.forName(spark, target_table)
            .alias("t")
            .merge(peaks_sdf.alias("s"), condition)
            .whenMatchedUpdateAll(condition="s.peak_value > t.peak_value")
            .whenNotMatchedInsertAll()
            .execute()
        )
    finally:
        peaks_sdf.unpersist()


def foreach_batch_upsert(  # type: ignore[no-untyped-def]
    batch_df,
    batch_id: int,
    *,
    peak_table: str,
    feeder_table: str,
    metric: str = DEFAULT_PEAK_METRIC,
    enable_feeder_rollup: bool = True,
    now: str | None = None,
) -> None:
    """foreachBatch sink: derive actual-peak candidates and keep-MAX MERGE them.

    Computes the per-(transformer, day) running-max candidates **distributed in
    Spark** via :func:`_peak_rows_spark` (NO ``toPandas`` / ``collect`` of the
    batch -- that driver collect was the OOM root cause), and keep-MAX upserts them
    into ``peak_table``; when ``enable_feeder_rollup`` is set, also maintains the
    per-(feeder, day) rollup in ``feeder_table``. ``batch_id`` is unused beyond
    logging hooks but kept in the signature to match the foreachBatch contract.
    ``now`` defaults to the current UTC instant (the processing-time ``updated_at``
    stamp); it is a parameter so the sink is deterministic under test.
    """
    from datetime import datetime, timezone

    spark = batch_df.sparkSession
    agg = batch_df.select(*_NEEDED_COLUMNS)
    if now is None:
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    tx_peaks = _peak_rows_spark(
        agg,
        metric=metric,
        group_keys=list(PEAK_KEYS),
        out_columns=list(PEAK_ACTUAL_COLUMNS),
        now=now,
        carry_peak_transformer=False,
    )
    _merge_keep_max(spark, tx_peaks, peak_table, keys=PEAK_KEYS)

    if enable_feeder_rollup:
        feeder_peaks = _peak_rows_spark(
            agg,
            metric=metric,
            group_keys=list(FEEDER_PEAK_KEYS),
            out_columns=list(PEAK_ACTUAL_FEEDER_COLUMNS),
            now=now,
            carry_peak_transformer=True,
        )
        _merge_keep_max(spark, feeder_peaks, feeder_table, keys=FEEDER_PEAK_KEYS)


def run(config: PeakDetectionActualConfig) -> None:
    """Start the continuous actual-peak detection stream; block forever."""
    from analytics.jobs._common import get_or_create_spark

    spark = get_or_create_spark("peak_actual_stream")

    # Pin the session timezone to UTC so the per-day derivation (event_ts -> day)
    # in _peak_rows_spark matches the pandas reference (to_datetime(utc=True)).
    spark.conf.set("spark.sql.session.timeZone", "UTC")

    # maxFilesPerTrigger bounds each micro-batch to at most N source Delta files.
    # WHY: the source is read from version 0 with no rate limit, so the FIRST
    # micro-batch would otherwise be the entire gold_transformer_agg_live backlog
    # in one go -- the unbounded read that drove the driver OOM. Capping at 200
    # files chunks that backlog into bounded micro-batches that drain over
    # successive triggers. 200 matches the upstream transformer_agg_stream cap and
    # is conservative for this 4-worker r5d.2xlarge cluster (the live-aggregate
    # source is far smaller per row than Silver); swap for maxBytesPerTrigger to
    # bound by size instead.
    #
    # skipChangeCommits: gold_transformer_agg_live is written by the upstream
    # transformer_agg_stream via a keep-last MERGE, so it accrues non-append
    # (update) Delta commits. A plain Delta streaming read THROWS on those
    # ("Detected a data update"); this option tells the read to tolerate (skip)
    # change commits and process only newly appended aggregate rows -- the correct
    # semantics for this live downstream peak tracker.
    stream = (
        spark.readStream.option("maxFilesPerTrigger", 200)
        .option("skipChangeCommits", "true")
        .table(config.source_table)
    )

    writer = (
        stream.writeStream.outputMode("update")
        .foreachBatch(
            lambda df, batch_id: foreach_batch_upsert(
                df,
                batch_id,
                peak_table=config.peak_table,
                feeder_table=config.feeder_peak_table,
                metric=config.metric,
                enable_feeder_rollup=config.enable_feeder_rollup,
            )
        )
        .option("checkpointLocation", config.checkpoint_path)
        .queryName("peak_actual_stream")
    )

    if config.trigger == "availableNow":
        writer = writer.trigger(availableNow=True)
    elif config.trigger == "once":
        writer = writer.trigger(once=True)
    else:
        writer = writer.trigger(processingTime=config.trigger)

    query = writer.start()
    query.awaitTermination()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-table", default=_GOLD_TRANSFORMER_AGG_LIVE)
    parser.add_argument("--peak-table", default=_GOLD_PEAK_ACTUAL)
    parser.add_argument("--feeder-peak-table", default=_GOLD_PEAK_ACTUAL_FEEDER)
    parser.add_argument("--checkpoint-path", default=DEFAULT_CHECKPOINT_PATH)
    parser.add_argument(
        "--trigger",
        default="5 minutes",
        help="processingTime string, or 'availableNow' / 'once' for a bounded drain",
    )
    parser.add_argument("--metric", default=DEFAULT_PEAK_METRIC, choices=list(ALLOWED_METRICS))
    parser.add_argument(
        "--feeder-rollup",
        default="true",
        choices=["true", "false"],
        help="maintain the optional gold_peak_actual_feeder rollup table",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    run(
        PeakDetectionActualConfig(
            source_table=args.source_table,
            peak_table=args.peak_table,
            feeder_peak_table=args.feeder_peak_table,
            checkpoint_path=args.checkpoint_path,
            trigger=args.trigger,
            metric=args.metric,
            enable_feeder_rollup=(args.feeder_rollup == "true"),
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
