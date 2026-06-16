"""Thin runner for the cost-attribution queries.

Two modes, both returning pandas DataFrames:

* **live** -- run the ad-hoc billing queries (``total`` / ``by_use_case`` /
  ``by_use_case_x_sku``) loaded from the sibling ``.sql`` files against
  ``system.billing``. Use for ad-hoc analysis; remember billing lags up to a
  day.
* **snapshot** -- read the logged ``gold_cost_attribution_daily`` table the
  daily job writes. This is what the app uses for "previous-day cost per
  use_case" because billing is not real-time.

The SQL/param plumbing (loading a named query, binding the ``:start``/``:end``
date params, building the snapshot SELECT) is pure and unit-tested offline. The
actual execution (:func:`run_query`) imports ``databricks-sql-connector`` lazily
and is import-guarded so this module imports cleanly with no connector / no
warehouse present.
"""

from __future__ import annotations

import datetime as dt
import os
import re
from pathlib import Path

# Serverless Starter Warehouse (shared contract environment).
DEFAULT_WAREHOUSE_ID = "114b2f7bfa1273b1"

# The three ad-hoc live queries, by name -> .sql filename (sibling files).
LIVE_QUERIES: dict[str, str] = {
    "total": "total.sql",
    "by_use_case": "by_use_case.sql",
    "by_use_case_x_sku": "by_use_case_x_sku.sql",
}

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_SQL_DIR = Path(__file__).resolve().parent


def _validate_date(name: str, value: str) -> str:
    """Reject anything not a bare YYYY-MM-DD date (param-binding guard)."""
    if not _DATE_RE.match(value):
        raise ValueError(f"{name} must be YYYY-MM-DD, got {value!r}")
    return value


def load_query(name: str, *, sql_dir: Path | None = None) -> str:
    """Return the raw SQL text of a named live query (with ``:start``/``:end``)."""
    if name not in LIVE_QUERIES:
        raise KeyError(f"unknown query {name!r}; known: {sorted(LIVE_QUERIES)}")
    base = sql_dir or _SQL_DIR
    return (base / LIVE_QUERIES[name]).read_text()


def bind_date_params(start: str, end: str) -> dict[str, str]:
    """Validate + return the parameter dict for a live query's ``:start``/``:end``."""
    return {
        "start": _validate_date("start", start),
        "end": _validate_date("end", end),
    }


def build_snapshot_query(
    start: str,
    end: str,
    *,
    table: str | None = None,
    by_sku: bool = False,
) -> str:
    """Build a SELECT over the logged ``gold_cost_attribution_daily`` snapshot.

    Aggregates the already-priced snapshot rows over an inclusive date range.
    With ``by_sku=False`` the result is cost + dbu per use_case (the app's
    previous-day view); with ``by_sku=True`` it additionally breaks out
    sku_name + usage_unit. Dates are validated to YYYY-MM-DD and inlined as
    quoted ``DATE`` literals (operator-supplied, not end-user input).
    """
    from analytics.jobs._common import GOLD_COST_ATTRIBUTION_DAILY

    tbl = table or GOLD_COST_ATTRIBUTION_DAILY
    _validate_date("start", start)
    _validate_date("end", end)
    where = f"WHERE usage_date BETWEEN DATE '{start}' AND DATE '{end}'"
    if by_sku:
        return (
            "SELECT use_case, sku_name, usage_unit,\n"
            "  ROUND(SUM(dbu_quantity), 2) AS dbu,\n"
            "  ROUND(SUM(cost_usd), 2) AS cost_usd\n"
            f"FROM {tbl}\n"
            f"{where}\n"
            "GROUP BY use_case, sku_name, usage_unit\n"
            "ORDER BY use_case, cost_usd DESC"
        )
    return (
        "SELECT use_case,\n"
        "  ROUND(SUM(cost_usd), 2) AS cost_usd,\n"
        "  ROUND(SUM(dbu_quantity), 2) AS dbu\n"
        f"FROM {tbl}\n"
        f"{where}\n"
        "GROUP BY use_case\n"
        "ORDER BY cost_usd DESC"
    )


def run_query(
    sql: str,
    *,
    parameters: dict[str, str] | None = None,
    warehouse_id: str = DEFAULT_WAREHOUSE_ID,
    server_hostname: str | None = None,
    access_token: str | None = None,
):  # type: ignore[no-untyped-def]
    """Execute ``sql`` on the warehouse and return a pandas DataFrame.

    Imports ``databricks-sql-connector`` lazily so this module is import-safe
    offline. Connection details come from the args or, failing that, the
    standard ``DATABRICKS_SERVER_HOSTNAME`` / ``DATABRICKS_TOKEN`` env vars.
    ``parameters`` are passed through to the connector for ``:name`` binding.
    """
    from databricks import sql as dbsql  # type: ignore[import-not-found]

    hostname = server_hostname or os.environ.get("DATABRICKS_SERVER_HOSTNAME")
    token = access_token or os.environ.get("DATABRICKS_TOKEN")
    if not hostname or not token:
        raise RuntimeError(
            "Set DATABRICKS_SERVER_HOSTNAME and DATABRICKS_TOKEN (or pass "
            "server_hostname/access_token) to run a live cost-attribution query."
        )

    http_path = f"/sql/1.0/warehouses/{warehouse_id}"
    with dbsql.connect(
        server_hostname=hostname,
        http_path=http_path,
        access_token=token,
    ) as conn:
        with conn.cursor() as cur:
            cur.execute(sql, parameters or {})
            return cur.fetchall_arrow().to_pandas()


def run_live(
    name: str,
    start: str,
    end: str,
    **conn_kwargs,
):  # type: ignore[no-untyped-def]
    """Run one of the three live billing queries by name over [start, end]."""
    sql = load_query(name)
    params = bind_date_params(start, end)
    return run_query(sql, parameters=params, **conn_kwargs)


def run_snapshot(
    start: str,
    end: str,
    *,
    by_sku: bool = False,
    table: str | None = None,
    **conn_kwargs,
):  # type: ignore[no-untyped-def]
    """Read the logged snapshot table over [start, end] (the app's data path)."""
    sql = build_snapshot_query(start, end, table=table, by_sku=by_sku)
    return run_query(sql, **conn_kwargs)


def _yesterday() -> str:
    """Yesterday as YYYY-MM-DD (local clock; for CLI default convenience)."""
    return (dt.date.today() - dt.timedelta(days=1)).isoformat()
