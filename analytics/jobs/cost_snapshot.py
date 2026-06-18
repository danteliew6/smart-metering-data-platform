"""Gold job: gold_cost_attribution_daily -- daily tagged-cost snapshot.

``system.billing.usage`` is **not** real-time: usage rows lag hours / up to a
day. An app that needs "yesterday's cost per use_case" therefore must read a
*logged snapshot* rather than query billing live. This job runs daily (paused
by default; see ``resources/cost_snapshot.yml``), prices the prior day's tagged
usage, and UPSERTs it into the ``gold_cost_attribution_daily`` Delta table that
the app reads.

Pricing follows system.billing semantics: join ``usage`` to ``list_prices`` on
``sku_name`` + ``usage_unit`` within the price effective window
(``usage_end_time >= price_start_time AND < COALESCE(price_end_time, far-future)``)
and ``cost = usage_quantity * pricing.default``. Only rows tagged
``custom_tags['project'] = 'smart-metering'`` are counted.

Output schema (column order is the app-facing contract):

    usage_date DATE, use_case STRING, layer STRING, sku_name STRING,
    usage_unit STRING, dbu_quantity DOUBLE, cost_usd DOUBLE, snapshot_ts TIMESTAMP

The SQL builder (:func:`build_snapshot_query`) and the row-shaping
(:func:`shape_snapshot_rows`) are pure and unit-tested offline; the Spark
session, ``spark.sql`` execution, and Delta write live in :func:`run`, which
imports pyspark lazily.
"""

from __future__ import annotations

import argparse
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # import only for type-checkers, never at module runtime
    import pandas as pd

# Entry-file import-safety: this is a spark_python_task ENTRY file. The job's
# pre-execution validation imports this module before the project wheel
# (analytics.*) is on the path, so any module-top `import pandas` / `from
# analytics...` import fails validation (INVALID_RUN_CONFIGURATION). All pandas /
# analytics / pyspark imports are therefore done lazily inside the functions
# that use them (mirroring src/ingest_bronze.py); the table FQN is inlined here
# (mirroring analytics.jobs._common, the source of truth).
_GOLD_COST_ATTRIBUTION_DAILY = (
    "dante_classic_stable_catalog.smart_metering.gold_cost_attribution_daily"
)

# Constant isolation filter -- the tag every smart-metering cluster carries.
PROJECT_TAG = "smart-metering"

# Far-future sentinel closing an open-ended price window (price_end_time NULL).
PRICE_WINDOW_SENTINEL = "2999-01-01"

# Source system tables.
BILLING_USAGE = "system.billing.usage"
BILLING_LIST_PRICES = "system.billing.list_prices"

# App-facing output schema -- order matters (the app mirrors this contract).
COST_ATTRIBUTION_COLUMNS: tuple[str, ...] = (
    "usage_date",
    "use_case",
    "layer",
    "sku_name",
    "usage_unit",
    "dbu_quantity",
    "cost_usd",
    "snapshot_ts",
)


def build_snapshot_query(
    target_date: str,
    *,
    project: str = PROJECT_TAG,
    usage_table: str = BILLING_USAGE,
    list_prices_table: str = BILLING_LIST_PRICES,
) -> str:
    """Return the SQL that prices + groups one day of tagged usage.

    The result has columns ``usage_date, use_case, layer, sku_name,
    usage_unit, dbu_quantity, cost_usd`` (NO ``snapshot_ts`` -- that is stamped
    in Spark on write). ``target_date`` and ``project`` are inlined as quoted
    literals; both are validated to contain no quote characters so a tagged
    value can never break out of the literal (these are operator-supplied, not
    end-user input, but the guard keeps the builder honest and testable).
    """
    _validate_literal("target_date", target_date)
    _validate_literal("project", project)
    return (
        "WITH priced AS (\n"
        "  SELECT\n"
        "    u.usage_date,\n"
        "    u.custom_tags['use_case'] AS use_case,\n"
        "    u.custom_tags['layer'] AS layer,\n"
        "    u.sku_name,\n"
        "    u.usage_unit,\n"
        "    u.usage_quantity,\n"
        "    u.usage_quantity * lp.pricing.default AS cost_usd\n"
        f"  FROM {usage_table} u\n"
        f"  LEFT JOIN {list_prices_table} lp\n"
        "    ON u.sku_name = lp.sku_name\n"
        "   AND u.usage_unit = lp.usage_unit\n"
        "   AND u.usage_end_time >= lp.price_start_time\n"
        "   AND u.usage_end_time < COALESCE(lp.price_end_time, "
        f"TIMESTAMP '{PRICE_WINDOW_SENTINEL}')\n"
        f"  WHERE u.custom_tags['project'] = '{project}'\n"
        f"    AND u.usage_date = DATE '{target_date}'\n"
        ")\n"
        "SELECT\n"
        "  usage_date,\n"
        "  COALESCE(use_case, '(untagged)') AS use_case,\n"
        "  COALESCE(layer, '(untagged)') AS layer,\n"
        "  sku_name,\n"
        "  usage_unit,\n"
        "  SUM(usage_quantity) AS dbu_quantity,\n"
        "  SUM(cost_usd) AS cost_usd\n"
        "FROM priced\n"
        "GROUP BY usage_date, use_case, layer, sku_name, usage_unit"
    )


def shape_snapshot_rows(priced: pd.DataFrame) -> pd.DataFrame:
    """Coerce the grouped query result into the exact output schema.

    Adds nothing cost-wise; just pins column order/dtypes and fills the
    untagged sentinels defensively (the SQL already COALESCEs, but a direct
    caller may pass raw rows). ``snapshot_ts`` is left to the Spark writer
    (cluster clock), so it is NOT added here -- the returned frame carries the
    seven non-timestamp columns in contract order.
    """
    import pandas as pd

    cols_no_ts = [c for c in COST_ATTRIBUTION_COLUMNS if c != "snapshot_ts"]
    if priced.empty:
        return pd.DataFrame(columns=cols_no_ts)
    out = pd.DataFrame(
        {
            "usage_date": priced["usage_date"].to_numpy(),
            "use_case": priced["use_case"].fillna("(untagged)").astype(str).to_numpy(),
            "layer": priced["layer"].fillna("(untagged)").astype(str).to_numpy(),
            "sku_name": priced["sku_name"].astype(str).to_numpy(),
            "usage_unit": priced["usage_unit"].astype(str).to_numpy(),
            "dbu_quantity": priced["dbu_quantity"].astype(float).to_numpy(),
            "cost_usd": priced["cost_usd"].astype(float).to_numpy(),
        }
    )
    return out[cols_no_ts]


def _validate_literal(name: str, value: str) -> None:
    """Reject SQL-literal-breaking characters in an inlined value."""
    if "'" in value or "\\" in value or "\n" in value:
        raise ValueError(f"{name} contains an illegal character for a SQL literal: {value!r}")


def _cost_snapshot_spark_schema():  # type: ignore[no-untyped-def]
    """Explicit Spark schema pinning the app-facing column order + types."""
    from pyspark.sql.types import (
        DateType,
        DoubleType,
        StringType,
        StructField,
        StructType,
        TimestampType,
    )

    return StructType(
        [
            StructField("usage_date", DateType()),
            StructField("use_case", StringType()),
            StructField("layer", StringType()),
            StructField("sku_name", StringType()),
            StructField("usage_unit", StringType()),
            StructField("dbu_quantity", DoubleType()),
            StructField("cost_usd", DoubleType()),
            StructField("snapshot_ts", TimestampType()),
        ]
    )


def run(
    target_date: str | None = None,
    *,
    project: str = PROJECT_TAG,
    target_table: str = _GOLD_COST_ATTRIBUTION_DAILY,
) -> None:
    """Price the target day's tagged usage and UPSERT it idempotently.

    ``target_date`` defaults to yesterday (``current_date() - 1``), resolved on
    the cluster so the job is timezone-consistent with the warehouse. The write
    uses Delta ``replaceWhere usage_date = '<date>'`` so a re-run for the same
    day swaps that partition rather than double-counting.
    """
    from pyspark.sql.functions import current_timestamp

    from analytics.jobs._common import get_or_create_spark, replace_partition

    spark = get_or_create_spark("cost_snapshot")

    if target_date is None:
        # Resolve yesterday on the cluster (single-row scalar query).
        target_date = str(spark.sql("SELECT CAST(current_date() - 1 AS STRING)").first()[0])

    query = build_snapshot_query(target_date, project=project)
    priced = spark.sql(query)

    sdf = priced.withColumn("snapshot_ts", current_timestamp()).select(*COST_ATTRIBUTION_COLUMNS)
    replace_partition(sdf, target_table, where=f"usage_date = '{target_date}'")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--target-date",
        default=None,
        help="Date (YYYY-MM-DD) to snapshot; defaults to yesterday on the cluster.",
    )
    parser.add_argument("--project", default=PROJECT_TAG)
    parser.add_argument("--target-table", default=_GOLD_COST_ATTRIBUTION_DAILY)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    run(target_date=args.target_date, project=args.project, target_table=args.target_table)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
