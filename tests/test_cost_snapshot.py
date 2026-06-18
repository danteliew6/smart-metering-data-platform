"""Offline tests for analytics.jobs.cost_snapshot.

Covers the pure SQL builder + row-shaping. The ``run()`` path (Spark session,
``spark.sql``, Delta write) is import-guarded and cluster-only, so it is not
exercised here.
"""

from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest

from analytics.jobs._common import GOLD_COST_ATTRIBUTION_DAILY
from analytics.jobs.cost_snapshot import (
    COST_ATTRIBUTION_COLUMNS,
    build_snapshot_query,
    shape_snapshot_rows,
)


def test_query_filters_project_and_date() -> None:
    sql = build_snapshot_query("2026-06-15")
    # Isolation is now "our project tag OR our serverless identity" (so serverless
    # usage with no propagated project tag is still caught via the notebook map).
    assert "a.project = 'smart-metering' OR a.ours_use_case IS NOT NULL" in sql
    assert "a.usage_date = DATE '2026-06-15'" in sql


def test_query_prices_within_effective_window() -> None:
    sql = build_snapshot_query("2026-06-15")
    # cost = quantity * pricing.default, joined on sku + unit within window.
    assert "a.usage_quantity * lp.pricing.default AS cost_usd" in sql
    assert "a.usage_end_time >= lp.price_start_time" in sql
    assert "COALESCE(lp.price_end_time, TIMESTAMP '2999-01-01')" in sql
    assert "ON a.sku_name = lp.sku_name" in sql
    assert "AND a.usage_unit = lp.usage_unit" in sql


def test_query_groups_and_extracts_tags() -> None:
    sql = build_snapshot_query("2026-06-15")
    # use_case/layer: cluster/job tag wins, else our serverless identity (notebook
    # / job_name). Both are extracted in the shared attributed CTE.
    assert "u.custom_tags['use_case'] AS tag_use_case" in sql
    assert "u.custom_tags['layer'] AS tag_layer" in sql
    assert "COALESCE(a.tag_use_case, a.ours_use_case) AS use_case" in sql
    assert "COALESCE(a.tag_layer, a.ours_layer) AS layer" in sql
    assert "GROUP BY usage_date, use_case, layer, sku_name, usage_unit" in sql
    # snapshot_ts is stamped in Spark, NOT in the SQL.
    assert "snapshot_ts" not in sql


def test_query_attributes_serverless_via_notebook_and_jobname() -> None:
    # Serverless tasks carry no cluster custom_tags; use_case is recovered from the
    # per-task notebook (usage_metadata.notebook_path) and the coarse per-job
    # fallback (job_name) -- see analytics.jobs.cost_attribution_sql.
    sql = build_snapshot_query("2026-06-15")
    assert "usage_metadata.notebook_path LIKE '%/notebooks/gold_neutral_integrity'" in sql
    assert "usage_metadata.job_name LIKE '%smart-metering medallion analytics%'" in sql
    assert "_medallion_serverless_batch" in sql


def test_query_honors_custom_project() -> None:
    sql = build_snapshot_query("2026-06-15", project="other-proj")
    assert "a.project = 'other-proj' OR a.ours_use_case IS NOT NULL" in sql


@pytest.mark.parametrize("bad", ["2026-06-15'; DROP", "x\\y", "a\nb"])
def test_query_rejects_injection_in_date(bad: str) -> None:
    with pytest.raises(ValueError):
        build_snapshot_query(bad)


def test_query_rejects_injection_in_project() -> None:
    with pytest.raises(ValueError):
        build_snapshot_query("2026-06-15", project="x' OR '1'='1")


def test_shape_rows_exact_schema_minus_ts() -> None:
    priced = pd.DataFrame(
        {
            "usage_date": [dt.date(2026, 6, 15), dt.date(2026, 6, 15)],
            "use_case": ["ev_pv_detection", "neutral_integrity"],
            "layer": ["gold", "gold"],
            "sku_name": ["PREMIUM_JOBS_COMPUTE", "PREMIUM_JOBS_COMPUTE"],
            "usage_unit": ["DBU", "DBU"],
            "dbu_quantity": [10.0, 5.0],
            "cost_usd": [7.5, 3.25],
        }
    )
    out = shape_snapshot_rows(priced)
    # snapshot_ts is added by the Spark writer, so it is absent here.
    assert list(out.columns) == [c for c in COST_ATTRIBUTION_COLUMNS if c != "snapshot_ts"]
    assert len(out) == 2
    assert out["cost_usd"].dtype == float
    assert out["dbu_quantity"].dtype == float


def test_shape_rows_fills_untagged() -> None:
    priced = pd.DataFrame(
        {
            "usage_date": [dt.date(2026, 6, 15)],
            "use_case": [None],
            "layer": [None],
            "sku_name": ["X"],
            "usage_unit": ["DBU"],
            "dbu_quantity": [1.0],
            "cost_usd": [2.0],
        }
    )
    out = shape_snapshot_rows(priced)
    assert out.loc[0, "use_case"] == "(untagged)"
    assert out.loc[0, "layer"] == "(untagged)"


def test_shape_rows_empty() -> None:
    out = shape_snapshot_rows(pd.DataFrame())
    assert out.empty
    assert list(out.columns) == [c for c in COST_ATTRIBUTION_COLUMNS if c != "snapshot_ts"]


def test_table_constant_is_gold_namespaced() -> None:
    assert GOLD_COST_ATTRIBUTION_DAILY.endswith(".gold_cost_attribution_daily")
    assert GOLD_COST_ATTRIBUTION_DAILY.startswith("dante_classic_stable_catalog.smart_metering")
