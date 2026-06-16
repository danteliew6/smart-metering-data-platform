"""Shared constants + helpers for the Silver/Gold Spark jobs.

Table names are pinned to the shared contract environment (CONTRACT.md §1, §4).
PySpark is imported lazily by the callers so this module stays import-safe.
"""

from __future__ import annotations

CATALOG = "dante_classic_stable_catalog"
SCHEMA = "smart_metering"

_PREFIX = f"{CATALOG}.{SCHEMA}"

# Bronze (owned by the generator/ingest task; read-only here).
BRONZE_METER_RAW = f"{_PREFIX}.bronze_meter_raw"

# Silver (CONTRACT.md §4 Silver).
SILVER_INTERVAL = f"{_PREFIX}.silver_interval"
SILVER_METER_DIM = f"{_PREFIX}.silver_meter_dim"

# Gold (CONTRACT.md §4 Gold -- owned by this analytics task).
GOLD_NEUTRAL_INTEGRITY = f"{_PREFIX}.gold_neutral_integrity"
GOLD_TRANSFORMER_LOAD = f"{_PREFIX}.gold_transformer_load"
GOLD_EV_PV_DETECTION = f"{_PREFIX}.gold_ev_pv_detection"
GOLD_GRID_TOPOLOGY = f"{_PREFIX}.gold_grid_topology"
# Gold output of the supervised EV/PV classifier batch-inference job (analytics.ml).
GOLD_EV_PV_PREDICTIONS = f"{_PREFIX}.gold_ev_pv_predictions"


def get_or_create_spark(app_name: str):  # type: ignore[no-untyped-def]
    """Return the active SparkSession, creating one if needed."""
    from pyspark.sql import SparkSession

    return SparkSession.builder.appName(app_name).getOrCreate()


def overwrite_table(df, target_table: str) -> None:  # type: ignore[no-untyped-def]
    """Write a Spark DataFrame to a managed Delta table, full overwrite.

    Gold tables are recomputed snapshots over a Silver window, so a schema-
    evolving overwrite is the right semantics (idempotent re-runs).
    """
    (
        df.write.format("delta")
        .mode("overwrite")
        .option("overwriteSchema", "true")
        .saveAsTable(target_table)
    )
