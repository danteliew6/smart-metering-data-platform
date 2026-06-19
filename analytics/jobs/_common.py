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
# Gold output of the dedicated PV-only batch-inference job -- the PV half of
# EV/PV detection split into its own sized pipeline (use_case pv_detection;
# analytics.jobs.gold_pv_predictions / analytics.ml.train_pv).
GOLD_PV_PREDICTIONS = f"{_PREFIX}.gold_pv_predictions"
# Gold cost-attribution snapshot: prior-day tagged Databricks spend per use_case,
# written by analytics/jobs/cost_snapshot.py. This is the canonical
# cost-attribution contract the app reads -- system.billing is NOT real-time
# (usage rows lag hours / up to a day), so the app reads this logged snapshot
# table rather than querying billing live. See analytics/README.md and
# cost_attribution/README.md.
GOLD_COST_ATTRIBUTION_DAILY = f"{_PREFIX}.gold_cost_attribution_daily"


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


def replace_partition(df, target_table: str, *, where: str) -> None:  # type: ignore[no-untyped-def]
    """Idempotently replace the rows matching ``where`` in a Delta table.

    Uses Delta ``replaceWhere`` so a re-run for a given partition predicate
    (e.g. ``usage_date = '2026-06-15'``) atomically swaps just that slice
    instead of double-appending -- the right semantics for a daily snapshot
    that may be re-run. Creates the table on first write (the predicate is a
    no-op against an empty table). ``overwriteSchema`` is intentionally NOT set
    so an accidental schema drift surfaces as an error rather than silently
    rewriting the table layout.
    """
    (
        df.write.format("delta")
        .mode("overwrite")
        .option("replaceWhere", where)
        .saveAsTable(target_table)
    )
