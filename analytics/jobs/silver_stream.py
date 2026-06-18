"""Continuous streaming Silver job: bronze_meter_raw -> silver_interval (upsert).

Standalone Spark Structured Streaming job that keeps ``silver_interval`` current
as Bronze grows, complementing -- not replacing -- the batch rebuild in
``analytics.jobs.silver_interval`` (``build_silver`` / ``run``), which is left
intact.

Design (see also the batch job's module docstring):

* ``readStream.table(bronze_table)`` tails the append-only Bronze Delta table.
* ``writeStream`` with ``foreachBatch`` runs the *proven batch transform* over
  each micro-batch: the micro-batch DataFrame is registered as a temp view and
  fed to ``build_silver`` unchanged, so every row is parsed / typed / deduped by
  exactly the logic the unit tests cover. ``build_silver`` already dedups to one
  row per (meter_id, event_ts) **within** the batch (keep-last by Bronze ingest
  order), which is what makes it safe to use as a MERGE source.
* The deduped batch is MERGE-upserted into ``silver_interval`` on the
  (meter_id, event_ts) natural key: matched keys are overwritten, new keys
  inserted. Because Structured Streaming processes micro-batches in order, the
  latest batch to touch a key wins -- giving keep-last semantics **across**
  micro-batches too.

Why ``foreachBatch`` + MERGE rather than ``outputMode("append")``: the proven
dedup uses ``row_number()`` over a window, which is not supported in append
streaming and, even if it were, could not dedup a key against rows already
written in an earlier micro-batch. Wrapping the batch dedup in ``foreachBatch``
and folding cross-batch keep-last into an idempotent MERGE is the correct
pattern. The MERGE is idempotent, so a re-processed micro-batch (after a
failure) reproduces the same Silver state -- the checkpoint gives at-least-once
source delivery and the MERGE makes the sink effectively exactly-once.

PySpark / Delta are imported lazily inside functions so the module stays
import-safe on a laptop without Spark; the cross-batch keep-last semantics are
unit-tested against the pure-Python reference :func:`upsert_keep_last`.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # import only for type-checkers, never at module runtime
    import pandas as pd

# Entry-file import-safety: this module is a spark_python_task ENTRY file, so it
# must import ONLY stdlib at module load. The task's pre-execution validation
# imports this module before the project wheel (analytics.*) is on the path, so
# any module-top `import pandas` / `from analytics...` fails validation
# (INVALID_RUN_CONFIGURATION). All pandas / analytics / pyspark / delta imports
# are therefore done lazily inside the functions that use them, mirroring
# src/ingest_bronze.py. Table FQNs are inlined here (the values mirror
# analytics.jobs._common, which stays the source of truth) so the dataclass
# defaults below need no analytics import at class-definition time.
_BRONZE_METER_RAW = "dante_classic_stable_catalog.smart_metering.bronze_meter_raw"
_SILVER_INTERVAL = "dante_classic_stable_catalog.smart_metering.silver_interval"

# Natural key of a silver_interval row (CONTRACT.md §4 Silver): one row per
# (meter, interval timestamp). This is the MERGE key the upsert keeps-last on.
MERGE_KEYS: tuple[str, ...] = ("meter_id", "event_ts")

# Continuous Silver checkpoint, a sibling of the Bronze checkpoint under the
# same checkpoints volume (CONTRACT.md §3-§4). Override on the CLI / job config.
DEFAULT_CHECKPOINT_PATH = (
    "/Volumes/dante_classic_stable_catalog/smart_metering/checkpoints/silver_interval_stream"
)

# Stable temp-view name the micro-batch is registered under before it is fed to
# build_silver. Micro-batches run sequentially, so a single fixed name is safe.
_MICROBATCH_VIEW = "_silver_stream_microbatch"


@dataclass(frozen=True)
class StreamingSilverConfig:
    bronze_table: str = _BRONZE_METER_RAW
    silver_table: str = _SILVER_INTERVAL
    checkpoint_path: str = DEFAULT_CHECKPOINT_PATH
    # "30 seconds" for a continuous micro-batch cadence, or "availableNow" /
    # "once" to drain whatever Bronze rows are present and stop (handy for a
    # one-shot catch-up or a smoke run).
    trigger: str = "30 seconds"


def upsert_keep_last(existing: pd.DataFrame, incoming: pd.DataFrame) -> pd.DataFrame:
    """Spark-free reference for the cross-micro-batch MERGE in :func:`foreach_batch_upsert`.

    Mirrors the Delta MERGE keep-last upsert: each (meter_id, event_ts) row in
    ``incoming`` overwrites the matching row in ``existing`` (``whenMatched`` ->
    update-all), and keys absent from ``existing`` are appended (``whenNotMatched``
    -> insert-all). ``incoming`` is assumed already deduped to one row per key --
    ``build_silver`` guarantees this -- so the latest micro-batch wins, i.e.
    keep-last across micro-batches.

    Lets the cross-batch keep-last contract be unit-tested without a
    SparkSession / Delta (this prototype's test env has no local Spark), exactly
    as ``analytics.jobs.silver_interval.dedup_by_ingest_order`` does for the
    within-batch window.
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


def _ensure_silver_table(target_table: str, template) -> None:  # type: ignore[no-untyped-def]
    """Create ``target_table`` from the transform's schema if it does not exist.

    Writes an empty frame with ``mode("ignore")`` so an existing table (e.g. one
    the batch job already built) is left untouched, and a MERGE on the first
    micro-batch has a table to target. The schema is taken from the deduped
    micro-batch, so it matches what ``build_silver`` produces in the batch path.
    """
    (template.limit(0).write.format("delta").mode("ignore").saveAsTable(target_table))


def foreach_batch_upsert(batch_df, batch_id: int, target_table: str) -> None:  # type: ignore[no-untyped-def]
    """foreachBatch sink: transform a Bronze micro-batch and MERGE into Silver.

    Reuses ``build_silver`` verbatim by registering the micro-batch as a temp
    view, then upserts the deduped result into ``target_table`` keyed on
    :data:`MERGE_KEYS`. ``batch_id`` is unused beyond logging hooks but kept in
    the signature to match the foreachBatch contract.
    """
    from delta.tables import DeltaTable

    from analytics.jobs.silver_interval import build_silver

    spark = batch_df.sparkSession
    batch_df.createOrReplaceTempView(_MICROBATCH_VIEW)
    try:
        # build_silver does the parse/clean/dedup (one row per MERGE key) -- the
        # exact batch logic, just sourced from this micro-batch's temp view.
        silver_batch = build_silver(spark, _MICROBATCH_VIEW)
        # Reused twice (schema bootstrap + merge); cache so the parse runs once.
        silver_batch = silver_batch.persist()
        try:
            _ensure_silver_table(target_table, silver_batch)
            condition = " AND ".join(f"t.{k} = s.{k}" for k in MERGE_KEYS)
            (
                DeltaTable.forName(spark, target_table)
                .alias("t")
                .merge(silver_batch.alias("s"), condition)
                .whenMatchedUpdateAll()
                .whenNotMatchedInsertAll()
                .execute()
            )
        finally:
            silver_batch.unpersist()
    finally:
        spark.catalog.dropTempView(_MICROBATCH_VIEW)


def run(config: StreamingSilverConfig) -> None:
    """Start the continuous Bronze->Silver upsert stream and block forever."""
    from analytics.jobs._common import get_or_create_spark

    spark = get_or_create_spark("silver_interval_stream")

    stream = spark.readStream.table(config.bronze_table)

    writer = (
        stream.writeStream.outputMode("update")
        .foreachBatch(lambda df, batch_id: foreach_batch_upsert(df, batch_id, config.silver_table))
        .option("checkpointLocation", config.checkpoint_path)
        .queryName("silver_interval_stream")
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
    parser.add_argument("--bronze-table", default=_BRONZE_METER_RAW)
    parser.add_argument("--silver-table", default=_SILVER_INTERVAL)
    parser.add_argument("--checkpoint-path", default=DEFAULT_CHECKPOINT_PATH)
    parser.add_argument(
        "--trigger",
        default="30 seconds",
        help="processingTime string, or 'availableNow' / 'once' for a bounded drain",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    run(
        StreamingSilverConfig(
            bronze_table=args.bronze_table,
            silver_table=args.silver_table,
            checkpoint_path=args.checkpoint_path,
            trigger=args.trigger,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
