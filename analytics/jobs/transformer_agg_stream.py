"""Continuous streaming Transformer Aggregation: silver_interval -> gold_transformer_agg_live.

Always-on Spark Structured Streaming job that keeps a transformer-level load
roll-up current as ``silver_interval`` grows, at **5-minute resolution**. It is
the streaming counterpart of the one-shot batch job
``analytics.jobs.gold_transformer_load`` (``toPandas`` + full overwrite), which
is left intact -- this job adds a second, live Gold table
(``gold_transformer_agg_live``) updated continuously rather than rebuilt on a
schedule.

Design (mirrors the proven ``analytics.jobs.silver_stream`` pattern):

* ``readStream.table(silver_table)`` tails the (append/upsert) Silver Delta
  table, so every new interval read flows through as it lands.
* ``writeStream`` with ``foreachBatch`` runs the *proven aggregation* over each
  micro-batch: the micro-batch is pulled to pandas (exactly like the batch job)
  and fed to :func:`aggregate_microbatch`, which floors ``event_ts`` to the
  5-minute bucket and then calls ``analytics.core.transformer.aggregate_transformers``
  **verbatim** (imported read-only -- this job never edits ``core/transformer.py``).
  So every (transformer_id, 5-min interval) rollup is computed by exactly the
  logic the core unit tests cover.
* The aggregated rows are MERGE-upserted into ``gold_transformer_agg_live`` on
  the (transformer_id, event_ts) natural key: matched keys are overwritten,
  new keys inserted. Because Structured Streaming processes micro-batches in
  order, the latest batch to touch a key wins -- keep-last across micro-batches,
  the same semantics ``silver_stream`` uses. The MERGE is idempotent, so a
  re-processed micro-batch (after a failure / on replay) reproduces the same
  Gold state: the checkpoint gives at-least-once source delivery and the MERGE
  makes the sink effectively exactly-once.

Why ``foreachBatch`` + MERGE rather than ``outputMode("complete")`` streaming
aggregation: the roll-up reuses the pandas/numpy ``aggregate_transformers``
(per-meter phase-imbalance over preserved per-phase current arrays, signed
net-power sum, rating-from-peak), which has no Spark streaming-aggregation
equivalent. Wrapping the proven transform in ``foreachBatch`` and folding the
cross-batch keep-last into an idempotent MERGE is the correct pattern.

Aggregation grain & semantics: each micro-batch is rolled up independently and
keep-last-upserted, so a 5-minute bucket's meters are expected to land in one
micro-batch (the trigger cadence is aligned to the 5-minute resolution). Late
meters for an already-written bucket would overwrite rather than add -- a known
prototype simplification, the same trade-off the per-micro-batch ``silver_stream``
keep-last makes. The nameplate ``rating_kva`` is, by default, estimated from
each micro-batch's observed peak (see ``aggregate_transformers``); supply an
explicit ``ratings_kva`` upstream if a stable nameplate is required.

PySpark / Delta / pandas / analytics are imported lazily inside the functions so
this module stays import-safe as a ``spark_python_task`` entry file on a node
without the project wheel on ``sys.path`` (mirrors ``silver_stream``); the pure
aggregation + keep-last semantics are unit-tested against
:func:`aggregate_microbatch` / :func:`upsert_keep_last` without a SparkSession.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # import only for type-checkers, never at module runtime
    import pandas as pd

# Entry-file import-safety: this is a streaming entry module. Its
# pre-execution validation may import it before the project wheel (analytics.*)
# is on the path, so any module-top `import pandas` / `from analytics...` fails
# validation. All pandas / analytics / pyspark / delta imports are therefore
# lazy, inside the functions that use them (mirrors silver_stream.py /
# gold_transformer_load.py). Table FQNs are inlined here (values mirror
# analytics.jobs._common, which stays the source of truth).
_SILVER_INTERVAL = "dante_classic_stable_catalog.smart_metering.silver_interval"
_GOLD_TRANSFORMER_AGG_LIVE = "dante_classic_stable_catalog.smart_metering.gold_transformer_agg_live"

# Natural key of a gold_transformer_agg_live row: one row per
# (transformer, 5-min interval). This is the MERGE key the upsert keeps-last on.
MERGE_KEYS: tuple[str, ...] = ("transformer_id", "event_ts")

# Aggregation resolution: 5-minute buckets (the use-case spec). event_ts is
# floored to this before the per-(transformer, interval) roll-up.
RESOLUTION = "5min"

# Continuous transformer-aggregation checkpoint, a sibling of the Bronze /
# Silver checkpoints under the same checkpoints volume. Override on the CLI /
# job config.
DEFAULT_CHECKPOINT_PATH = (
    "/Volumes/dante_classic_stable_catalog/smart_metering/checkpoints/transformer_agg_live_stream"
)

# Silver columns the roll-up needs (mirrors gold_transformer_load._NEEDED_COLUMNS):
# topology keys, the interval timestamp, the per-meter id, the power legs, and
# the per-phase current array used for phase-imbalance.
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


@dataclass(frozen=True)
class TransformerAggStreamConfig:
    silver_table: str = _SILVER_INTERVAL
    gold_table: str = _GOLD_TRANSFORMER_AGG_LIVE
    checkpoint_path: str = DEFAULT_CHECKPOINT_PATH
    # "5 minutes" for the continuous 5-min cadence (aligned to the resolution),
    # or "availableNow" / "once" to drain whatever Silver rows are present and
    # stop (handy for a one-shot catch-up or a smoke run).
    trigger: str = "5 minutes"
    # Optional overrides for the core flag thresholds; None -> core defaults.
    overload_fraction: float | None = None
    imbalance_threshold: float | None = None


def floor_event_ts_5min(silver_interval: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``silver_interval`` with ``event_ts`` floored to 5 minutes.

    ``event_ts`` is the ISO-8601 interval timestamp (a string in the Silver
    contract). It is parsed (UTC), floored to the :data:`RESOLUTION` bucket, and
    re-emitted as an ISO-8601 ``...Z`` string so the downstream group-by (and the
    gold_transformer_agg_live ``event_ts`` column) keep the same type as Silver.
    Reused by :func:`aggregate_microbatch`; kept separate so the 5-min bucketing
    is unit-testable on its own.
    """
    import pandas as pd

    if silver_interval.empty:
        return silver_interval
    df = silver_interval.copy()
    ts = pd.to_datetime(df["event_ts"], utc=True)
    df["event_ts"] = ts.dt.floor(RESOLUTION).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    return df


def aggregate_microbatch(
    silver_interval: pd.DataFrame,
    *,
    ratings_kva: dict[str, float] | None = None,
    overload_fraction: float | None = None,
    imbalance_threshold: float | None = None,
) -> pd.DataFrame:
    """Roll a Silver micro-batch up to per-(transformer, 5-min interval) load + flags.

    Floors ``event_ts`` to the 5-minute bucket, then delegates to
    ``analytics.core.transformer.aggregate_transformers`` (imported READ-ONLY) so
    the rollup math is identical to the batch job. Returns the
    ``gold_transformer_agg_live`` payload (same columns as
    ``GOLD_TRANSFORMER_LOAD_COLUMNS``, at 5-minute grain).
    """
    from analytics.core.transformer import (
        DEFAULT_IMBALANCE_THRESHOLD,
        DEFAULT_OVERLOAD_FRACTION,
        aggregate_transformers,
    )

    if overload_fraction is None:
        overload_fraction = DEFAULT_OVERLOAD_FRACTION
    if imbalance_threshold is None:
        imbalance_threshold = DEFAULT_IMBALANCE_THRESHOLD
    bucketed = floor_event_ts_5min(silver_interval)
    return aggregate_transformers(
        bucketed,
        ratings_kva=ratings_kva,
        overload_fraction=overload_fraction,
        imbalance_threshold=imbalance_threshold,
    )


def upsert_keep_last(existing: pd.DataFrame, incoming: pd.DataFrame) -> pd.DataFrame:
    """Spark-free reference for the cross-micro-batch MERGE in :func:`foreach_batch_upsert`.

    Mirrors the Delta MERGE keep-last upsert: each (transformer_id, event_ts) row
    in ``incoming`` overwrites the matching row in ``existing`` (``whenMatched`` ->
    update-all), and keys absent from ``existing`` are appended (``whenNotMatched``
    -> insert-all). ``incoming`` is one row per key (``aggregate_microbatch``
    guarantees this via the group-by), so the latest micro-batch wins -- keep-last
    across micro-batches.

    Lets the cross-batch keep-last + replay-idempotency contract be unit-tested
    without a SparkSession / Delta, exactly as ``silver_stream.upsert_keep_last``
    does for the Silver upsert.
    """
    import pandas as pd

    keys = list(MERGE_KEYS)
    if existing.empty:
        return incoming.reset_index(drop=True)
    if incoming.empty:
        return existing.reset_index(drop=True)
    incoming_keys = set(map(tuple, incoming[keys].itertuples(index=False, name=None)))
    survivors_mask = [
        key not in incoming_keys for key in existing[keys].itertuples(index=False, name=None)
    ]
    survivors = existing[survivors_mask]
    return pd.concat([survivors, incoming], ignore_index=True)


def _ensure_gold_table(target_table: str, template) -> None:  # type: ignore[no-untyped-def]
    """Create ``target_table`` from the aggregation's schema if it does not exist.

    Writes an empty frame with ``mode("ignore")`` so an existing table is left
    untouched and the first MERGE has a table to target. The schema is taken from
    the aggregated micro-batch, so it matches the batch ``gold_transformer_load``
    columns (at 5-minute grain).
    """
    (template.limit(0).write.format("delta").mode("ignore").saveAsTable(target_table))


def foreach_batch_upsert(  # type: ignore[no-untyped-def]
    batch_df,
    batch_id: int,
    target_table: str,
    *,
    overload_fraction: float | None = None,
    imbalance_threshold: float | None = None,
) -> None:
    """foreachBatch sink: aggregate a Silver micro-batch and MERGE into Gold.

    Pulls the needed Silver columns to pandas (as the batch job does), runs
    :func:`aggregate_microbatch`, then upserts the per-(transformer, 5-min)
    result into ``target_table`` keyed on :data:`MERGE_KEYS`. ``batch_id`` is
    unused beyond logging hooks but kept in the signature to match the
    foreachBatch contract. An empty / all-bad micro-batch yields no aggregated
    rows and is skipped (no MERGE, no empty-frame schema inference).
    """
    from delta.tables import DeltaTable

    spark = batch_df.sparkSession
    pdf = batch_df.select(*_NEEDED_COLUMNS).toPandas()
    gold = aggregate_microbatch(
        pdf,
        overload_fraction=overload_fraction,
        imbalance_threshold=imbalance_threshold,
    )
    if gold.empty:
        return

    gold_sdf = spark.createDataFrame(gold)
    # Reused twice (schema bootstrap + merge); cache so the build runs once.
    gold_sdf = gold_sdf.persist()
    try:
        _ensure_gold_table(target_table, gold_sdf)
        condition = " AND ".join(f"t.{k} = s.{k}" for k in MERGE_KEYS)
        (
            DeltaTable.forName(spark, target_table)
            .alias("t")
            .merge(gold_sdf.alias("s"), condition)
            .whenMatchedUpdateAll()
            .whenNotMatchedInsertAll()
            .execute()
        )
    finally:
        gold_sdf.unpersist()


def run(config: TransformerAggStreamConfig) -> None:
    """Start the continuous Silver->Gold transformer-aggregation stream; block forever."""
    from analytics.jobs._common import get_or_create_spark

    spark = get_or_create_spark("transformer_agg_live_stream")

    # skipChangeCommits: silver_interval is written by BOTH the stream_silver
    # foreachBatch MERGE (keep-last upsert) and the batch build_silver overwrite,
    # so it accrues non-append (update/overwrite) Delta commits. A plain Delta
    # streaming read THROWS on those ("Detected a data update"); this option tells
    # the read to tolerate (skip) change commits and process only newly appended
    # data -- the correct semantics for a live downstream aggregation.
    stream = spark.readStream.option("skipChangeCommits", "true").table(config.silver_table)

    writer = (
        stream.writeStream.outputMode("update")
        .foreachBatch(
            lambda df, batch_id: foreach_batch_upsert(
                df,
                batch_id,
                config.gold_table,
                overload_fraction=config.overload_fraction,
                imbalance_threshold=config.imbalance_threshold,
            )
        )
        .option("checkpointLocation", config.checkpoint_path)
        .queryName("transformer_agg_live_stream")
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
    parser.add_argument("--silver-table", default=_SILVER_INTERVAL)
    parser.add_argument("--gold-table", default=_GOLD_TRANSFORMER_AGG_LIVE)
    parser.add_argument("--checkpoint-path", default=DEFAULT_CHECKPOINT_PATH)
    parser.add_argument(
        "--trigger",
        default="5 minutes",
        help="processingTime string, or 'availableNow' / 'once' for a bounded drain",
    )
    parser.add_argument("--overload-fraction", type=float, default=None)
    parser.add_argument("--imbalance-threshold", type=float, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    run(
        TransformerAggStreamConfig(
            silver_table=args.silver_table,
            gold_table=args.gold_table,
            checkpoint_path=args.checkpoint_path,
            trigger=args.trigger,
            overload_fraction=args.overload_fraction,
            imbalance_threshold=args.imbalance_threshold,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
