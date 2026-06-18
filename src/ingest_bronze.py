"""Bronze streaming ingest (CONTRACT.md §4 Bronze).

Spark Structured Streaming job that lands raw generator messages **verbatim**
into the Delta table::

    dante_classic_stable_catalog.smart_metering.bronze_meter_raw

with exactly the contract columns: ``raw_payload STRING``,
``ingest_uuid STRING``, ``ingest_ts TIMESTAMP``, ``source_file STRING``. The
table is append-only and the stream is checkpointed for exactly-once delivery.

Ingestion path
--------------
The generator (``generator.py stream``) writes one newline-delimited-JSON file
per simulated interval into a landing directory (a Unity Catalog **volume** in
the workspace, a local dir for testing). We read that directory with the Spark
file source using ``format("text")`` so each line is preserved exactly as
emitted -- no parsing, no schema inference, nothing dropped. The full line is
stored in ``raw_payload`` and parsing/typing is deferred to the Silver layer.

``ingest_uuid`` is extracted cheaply from the raw line (it is already present
in every message per the contract) so Bronze rows are independently traceable
without a JSON parse; ``ingest_ts`` and ``source_file`` are added at ingest
time.

This module imports PySpark lazily inside functions so the rest of the
generator package (and the smoke test) stays import-safe on machines without
Spark installed.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

CATALOG = "dante_classic_stable_catalog"
SCHEMA = "smart_metering"
BRONZE_TABLE = f"{CATALOG}.{SCHEMA}.bronze_meter_raw"

# Default landing + checkpoint locations on a Unity Catalog volume. Override on
# the CLI / job config for local runs.
DEFAULT_SOURCE_PATH = f"/Volumes/{CATALOG}/{SCHEMA}/landing/meter_raw"
DEFAULT_CHECKPOINT_PATH = f"/Volumes/{CATALOG}/{SCHEMA}/checkpoints/bronze_meter_raw"
# Auto Loader schema/metadata location. Kept separate from the writeStream
# checkpointLocation (Auto Loader stores its own schema + rescued-data state
# here) but co-located under the same checkpoints volume.
DEFAULT_SCHEMA_PATH = f"/Volumes/{CATALOG}/{SCHEMA}/checkpoints/bronze_meter_raw_schema"


@dataclass(frozen=True)
class IngestConfig:
    source_path: str = DEFAULT_SOURCE_PATH
    checkpoint_path: str = DEFAULT_CHECKPOINT_PATH
    schema_path: str = DEFAULT_SCHEMA_PATH
    target_table: str = BRONZE_TABLE
    # "30 seconds" for micro-batch cadence, or "once"/"availableNow" for a
    # bounded backfill of whatever files are present.
    trigger: str = "30 seconds"
    # Cap files per micro-batch to bound batch size at high fan-out.
    max_files_per_trigger: int = 200


def build_bronze_stream(spark: SparkSession, config: IngestConfig):  # type: ignore[name-defined] # noqa: F821
    """Return the streaming DataFrame to be written to Bronze.

    Reads raw text lines via Databricks Auto Loader (``cloudFiles``) and
    decorates them with ingest metadata. Auto Loader is resilient to the file
    source's partial-read failure mode (``[FAILED_READ_FILE.NO_HINT]``): it
    tracks discovered files in its own schema/metadata location and retries
    cleanly, rather than the raw ``format("text")`` stream choking on a file
    whose bytes were not yet fully visible. Kept separate from ``run`` so it can
    be unit-tested against a local SparkSession.
    """
    from pyspark.sql.functions import (
        col,
        current_timestamp,
        get_json_object,
    )

    raw = (
        spark.readStream.format("cloudFiles")
        .option("cloudFiles.format", "text")
        .option("cloudFiles.schemaLocation", config.schema_path)
        # Cap files per micro-batch (Auto Loader's own option name).
        .option("cloudFiles.maxFilesPerTrigger", config.max_files_per_trigger)
        .load(config.source_path)
    )

    return raw.select(
        col("value").alias("raw_payload"),
        # ingest_uuid is already in the message; pull it out without a full
        # parse so Bronze stays cheap and the column is never null for
        # well-formed rows.
        get_json_object(col("value"), "$.ingest_uuid").alias("ingest_uuid"),
        current_timestamp().alias("ingest_ts"),
        # Auto Loader exposes the source file path via the _metadata column
        # (equivalent to the previous input_file_name()).
        col("_metadata.file_path").alias("source_file"),
    )


def ensure_target(spark: SparkSession, config: IngestConfig) -> None:  # type: ignore[name-defined] # noqa: F821
    """Create the target table if it does not already exist.

    The table DDL pins the exact Bronze column contract. The catalog and schema
    are pre-provisioned by the admin/bundle and already exist, so we do NOT
    issue CREATE CATALOG / CREATE SCHEMA here: this is a Default-Storage Unity
    Catalog account whose metastore has no storage root, and
    ``CREATE CATALOG IF NOT EXISTS`` is a metastore-level op that resolves the
    metastore default-storage root *before* the IF-NOT-EXISTS short-circuit,
    raising ``[INVALID_STATE] Metastore storage root URL does not exist``. The
    managed CREATE TABLE below resolves storage against the catalog's own
    storage_root (proven healthy -- managed volumes in this schema work), so it
    is the only DDL we keep.
    """
    spark.sql(f"""
        CREATE TABLE IF NOT EXISTS {config.target_table} (
            raw_payload STRING,
            ingest_uuid STRING,
            ingest_ts   TIMESTAMP,
            source_file STRING
        ) USING DELTA
        TBLPROPERTIES (delta.appendOnly = true)
        """)


def run(config: IngestConfig) -> None:
    """Start the Bronze ingest stream and block until termination."""
    from pyspark.sql import SparkSession

    spark = SparkSession.builder.appName("bronze_meter_raw_ingest").getOrCreate()

    ensure_target(spark, config)

    stream_df = build_bronze_stream(spark, config)

    writer = (
        stream_df.writeStream.format("delta")
        .outputMode("append")
        .option("checkpointLocation", config.checkpoint_path)
        .queryName("bronze_meter_raw_ingest")
    )

    if config.trigger in ("once", "availableNow"):
        from pyspark.sql.streaming import DataStreamWriter  # noqa: F401

        if config.trigger == "once":
            writer = writer.trigger(once=True)
        else:
            writer = writer.trigger(availableNow=True)
    else:
        writer = writer.trigger(processingTime=config.trigger)

    query = writer.toTable(config.target_table)
    query.awaitTermination()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-path", default=DEFAULT_SOURCE_PATH)
    parser.add_argument("--checkpoint-path", default=DEFAULT_CHECKPOINT_PATH)
    parser.add_argument(
        "--schema-path",
        default=DEFAULT_SCHEMA_PATH,
        help="Auto Loader schema/metadata location (cloudFiles.schemaLocation)",
    )
    parser.add_argument("--target-table", default=BRONZE_TABLE)
    parser.add_argument(
        "--trigger",
        default="30 seconds",
        help="processingTime string, or 'once' / 'availableNow' for bounded runs",
    )
    parser.add_argument("--max-files-per-trigger", type=int, default=200)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    run(
        IngestConfig(
            source_path=args.source_path,
            checkpoint_path=args.checkpoint_path,
            schema_path=args.schema_path,
            target_table=args.target_table,
            trigger=args.trigger,
            max_files_per_trigger=args.max_files_per_trigger,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
