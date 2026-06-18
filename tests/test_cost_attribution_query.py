"""Offline tests for cost_attribution.query (SQL/param builders only).

The execution path (run_query) imports databricks-sql-connector lazily and
talks to a warehouse, so it is not exercised here -- these tests assert the
pure plumbing: loading the named .sql files, validating/binding date params,
and building the snapshot SELECT.
"""

from __future__ import annotations

import pytest
from cost_attribution import query

from analytics.jobs._common import GOLD_COST_ATTRIBUTION_DAILY


def test_live_queries_load_and_share_priced_cte() -> None:
    for name in ("total", "by_use_case", "by_use_case_x_sku"):
        sql = query.load_query(name)
        # Shared attributed -> priced CTEs (classic tag + serverless identity).
        assert "WITH attributed AS (" in sql
        assert "priced AS (" in sql
        assert "a.project = 'smart-metering' OR a.ours_use_case IS NOT NULL" in sql
        assert "a.usage_quantity * lp.pricing.default AS cost_usd" in sql
        assert "COALESCE(lp.price_end_time, TIMESTAMP '2999-01-01')" in sql
        # serverless attribution: per-task notebook map + coarse job_name fallback.
        assert "usage_metadata.notebook_path LIKE '%/notebooks/" in sql
        assert ":start" in sql and ":end" in sql


def test_live_queries_match_generator() -> None:
    # The committed .sql files must equal the canonical generator output, so a
    # stale file (e.g. after the attribution map changes) fails CI. Regenerate
    # with `python -m cost_attribution._generate_sql`.
    from cost_attribution import _generate_sql

    for name, fname in _generate_sql.FILES.items():
        assert query.load_query(name) == _generate_sql.build_query(
            name
        ), f"{fname} is stale; run `python -m cost_attribution._generate_sql`"


def test_live_query_shapes_differ() -> None:
    assert "total_usd" in query.load_query("total")
    assert "GROUP BY ALL" in query.load_query("by_use_case")
    assert "sku_name" in query.load_query("by_use_case_x_sku")


def test_load_query_unknown_name() -> None:
    with pytest.raises(KeyError):
        query.load_query("nope")


def test_bind_date_params_valid() -> None:
    assert query.bind_date_params("2026-06-01", "2026-06-15") == {
        "start": "2026-06-01",
        "end": "2026-06-15",
    }


@pytest.mark.parametrize("bad", ["2026/06/01", "yesterday", "2026-6-1", "2026-06-01'"])
def test_bind_date_params_rejects_bad(bad: str) -> None:
    with pytest.raises(ValueError):
        query.bind_date_params(bad, "2026-06-15")
    with pytest.raises(ValueError):
        query.bind_date_params("2026-06-15", bad)


def test_snapshot_query_by_use_case() -> None:
    sql = query.build_snapshot_query("2026-06-15", "2026-06-15")
    assert GOLD_COST_ATTRIBUTION_DAILY in sql
    assert "WHERE usage_date BETWEEN DATE '2026-06-15' AND DATE '2026-06-15'" in sql
    assert "GROUP BY use_case" in sql
    assert "sku_name" not in sql


def test_snapshot_query_by_sku() -> None:
    sql = query.build_snapshot_query("2026-06-01", "2026-06-15", by_sku=True)
    assert "sku_name, usage_unit" in sql
    assert "GROUP BY use_case, sku_name, usage_unit" in sql


def test_snapshot_query_rejects_bad_dates() -> None:
    with pytest.raises(ValueError):
        query.build_snapshot_query("2026-06-15'; DROP TABLE x", "2026-06-15")


def test_snapshot_query_custom_table() -> None:
    sql = query.build_snapshot_query("2026-06-15", "2026-06-15", table="cat.sch.tbl")
    assert "FROM cat.sch.tbl" in sql
