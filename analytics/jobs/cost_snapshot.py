"""Gold job: gold_cost_attribution_daily -- daily tagged-cost snapshot.

``system.billing.usage`` is **not** real-time: usage rows lag hours / up to a
day. An app that needs "yesterday's cost per use_case" therefore must read a
*logged snapshot* rather than query billing live. This job runs daily (paused
by default; see ``resources/cost_snapshot.yml``), re-prices a rolling
``lookback_days``-day window of tagged usage (default 7, ending yesterday), and
UPSERTs it into the ``gold_cost_attribution_daily`` Delta table that the app
reads. Re-pricing the last N days every run (rather than only "yesterday") makes
the snapshot self-healing: a day that was still empty in ``system.billing.usage``
when it was first priced (billing lags 1-3 days) is recomputed wholesale on each
of the next N-1 runs and backfills automatically once billing catches up,
instead of freezing the snapshot at a stale ``usage_date``.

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

# Pure string-building, no pandas/pyspark/analytics-runtime deps -> safe to
# import at module top (the source of truth for the shared attribution SQL).
from analytics.jobs.cost_attribution_sql import (
    BILLING_LIST_PRICES,
    BILLING_USAGE,
    PRICE_WINDOW_SENTINEL,
    PROJECT_TAG,
    attributed_cte,
)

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

# Re-exported for backwards compatibility (callers/tests import these names from
# here); the source of truth is analytics.jobs.cost_attribution_sql.
__all__ = [
    "BILLING_LIST_PRICES",
    "BILLING_USAGE",
    "PRICE_WINDOW_SENTINEL",
    "PROJECT_TAG",
]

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

# Default rolling re-price window (days), inclusive of ``target_date``. The job
# re-prices the last N days every run instead of a single day so that any day
# that was empty in ``system.billing.usage`` when it was first "yesterday"
# (billing lags 1-3 days) is recomputed wholesale on each of the next N-1 runs
# and backfills automatically once billing catches up -- this is what makes the
# snapshot self-healing rather than freezing at a stale partition. Overridable
# per run via ``--lookback-days`` / the notebook widget / the job base_parameter.
DEFAULT_LOOKBACK_DAYS = 7


def snapshot_window(
    target_date: str, lookback_days: int = DEFAULT_LOOKBACK_DAYS
) -> tuple[str, str]:
    """Return the inclusive ``(start_date, target_date)`` the snapshot re-prices.

    The window ends at ``target_date`` and spans ``lookback_days`` days, so
    ``start = target_date - (lookback_days - 1)``. Both the SQL predicate
    (:func:`build_snapshot_query`) and the ranged ``replaceWhere`` write in
    :func:`run` derive their bounds from this single helper so they can never
    drift. ``lookback_days == 1`` degenerates to a single day (start == end),
    preserving targeted single-day backfills. Dates are returned as
    ``YYYY-MM-DD`` strings; ``target_date`` is validated against
    literal-breaking characters first, so an invalid value raises before any
    SQL is built.
    """
    import datetime as dt

    _validate_literal("target_date", target_date)
    _validate_lookback(lookback_days)
    end = dt.date.fromisoformat(target_date)
    start = end - dt.timedelta(days=lookback_days - 1)
    return start.isoformat(), end.isoformat()


def build_snapshot_query(
    target_date: str,
    *,
    lookback_days: int = DEFAULT_LOOKBACK_DAYS,
    project: str = PROJECT_TAG,
    usage_table: str = BILLING_USAGE,
    list_prices_table: str = BILLING_LIST_PRICES,
) -> str:
    """Return the SQL that prices + groups a rolling window of tagged usage.

    The window is the ``lookback_days`` days ending at ``target_date`` (see
    :func:`snapshot_window`); the date predicate is therefore a ranged
    ``u.usage_date BETWEEN DATE '<start>' AND DATE '<target_date>'``. Because the
    aggregation ``GROUP BY usage_date, ...`` keeps ``usage_date`` in the key, the
    result carries one wholesale-recomputed row set *per day* in the window --
    re-pricing the window daily therefore backfills late-arriving billing without
    double-counting (the matching ranged ``replaceWhere`` in :func:`run` swaps
    every day in the window atomically rather than appending).

    The result has columns ``usage_date, use_case, layer, sku_name,
    usage_unit, dbu_quantity, cost_usd`` (NO ``snapshot_ts`` -- that is stamped
    in Spark on write). ``target_date`` and ``project`` are inlined as quoted
    literals; both are validated to contain no quote characters so a tagged
    value can never break out of the literal (these are operator-supplied, not
    end-user input, but the guard keeps the builder honest and testable).

    The priced CTE comes from :func:`analytics.jobs.cost_attribution_sql.attributed_cte`,
    which keys on ``custom_tags['use_case']`` -- the cluster tag on classic
    compute (the medallion + streaming tasks) and the job tag on the serverless
    single-task cost_snapshot job. See that module for details.
    """
    _validate_literal("project", project)
    start_date, end_date = snapshot_window(target_date, lookback_days)
    ctes = attributed_cte(
        project=project,
        date_predicate=f"u.usage_date BETWEEN DATE '{start_date}' AND DATE '{end_date}'",
        usage_table=usage_table,
        list_prices_table=list_prices_table,
    )
    return (
        f"{ctes}\n"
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


def _validate_lookback(lookback_days: int) -> None:
    """Reject a non-positive / non-integer lookback window."""
    if isinstance(lookback_days, bool) or not isinstance(lookback_days, int) or lookback_days < 1:
        raise ValueError(f"lookback_days must be an integer >= 1, got {lookback_days!r}")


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
    lookback_days: int = DEFAULT_LOOKBACK_DAYS,
    project: str = PROJECT_TAG,
    target_table: str = _GOLD_COST_ATTRIBUTION_DAILY,
) -> None:
    """Price the rolling lookback window's tagged usage and UPSERT it idempotently.

    ``target_date`` defaults to yesterday (``current_date() - 1``), resolved on
    the cluster so the job is timezone-consistent with the warehouse. The job
    re-prices the ``lookback_days`` days ending at ``target_date`` (see
    :func:`snapshot_window`) and writes them with Delta
    ``replaceWhere usage_date BETWEEN '<start>' AND '<target_date>'`` so the
    whole window's partitions are atomically swapped on every run. Because each
    day is recomputed wholesale (the query ``GROUP BY``-s ``usage_date``) and
    ``replaceWhere`` overwrites rather than appends, re-pricing the same days on
    consecutive runs never double-counts -- it just backfills any day that was
    empty in ``system.billing.usage`` when it was first priced (billing lags
    1-3 days), which is what keeps the snapshot from freezing at a stale date.
    """
    from pyspark.sql.functions import current_timestamp

    from analytics.jobs._common import get_or_create_spark, replace_partition

    spark = get_or_create_spark("cost_snapshot")

    if target_date is None:
        # Resolve yesterday on the cluster (single-row scalar query).
        target_date = str(spark.sql("SELECT CAST(current_date() - 1 AS STRING)").first()[0])

    start_date, end_date = snapshot_window(target_date, lookback_days)

    query = build_snapshot_query(target_date, lookback_days=lookback_days, project=project)
    priced = spark.sql(query)

    sdf = priced.withColumn("snapshot_ts", current_timestamp()).select(*COST_ATTRIBUTION_COLUMNS)
    replace_partition(
        sdf, target_table, where=f"usage_date BETWEEN '{start_date}' AND '{end_date}'"
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--target-date",
        default=None,
        help="End date (YYYY-MM-DD) of the snapshot window; defaults to yesterday on the cluster.",
    )
    parser.add_argument(
        "--lookback-days",
        type=int,
        default=DEFAULT_LOOKBACK_DAYS,
        help=(
            "Number of days (inclusive of --target-date) to re-price each run, so "
            "late-arriving billing backfills automatically. 1 = single-day backfill. "
            f"Default {DEFAULT_LOOKBACK_DAYS}."
        ),
    )
    parser.add_argument("--project", default=PROJECT_TAG)
    parser.add_argument("--target-table", default=_GOLD_COST_ATTRIBUTION_DAILY)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    run(
        target_date=args.target_date,
        lookback_days=args.lookback_days,
        project=args.project,
        target_table=args.target_table,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
