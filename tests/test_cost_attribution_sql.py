"""Offline tests for analytics.jobs.cost_attribution_sql (pure SQL builder).

Covers the shared ``priced`` CTE that both the ad-hoc cost_attribution/*.sql
queries and the daily snapshot reuse. With Option C (medallion back on classic
clusters), attribution keys uniformly on ``custom_tags['use_case']`` -- the
cluster tag on classic compute and the job tag on the serverless single-task
cost_snapshot job.
"""

from __future__ import annotations

from analytics.jobs.cost_attribution_sql import PROJECT_TAG, attributed_cte


def test_cte_keys_on_custom_tags() -> None:
    sql = attributed_cte(date_predicate="u.usage_date = DATE '2026-06-15'")
    assert "WITH priced AS (" in sql
    assert "u.custom_tags['use_case'] AS use_case" in sql
    assert "u.custom_tags['layer'] AS layer" in sql
    assert f"WHERE u.custom_tags['project'] = '{PROJECT_TAG}'" in sql


def test_cte_prices_within_effective_window() -> None:
    sql = attributed_cte(date_predicate="u.usage_date = DATE '2026-06-15'")
    assert "u.usage_quantity * lp.pricing.default AS cost_usd" in sql
    assert "u.usage_end_time >= lp.price_start_time" in sql
    assert "COALESCE(lp.price_end_time, TIMESTAMP '2999-01-01')" in sql


def test_cte_has_no_serverless_identity_fallbacks() -> None:
    # The notebook_path map + job_name bucket were only needed while medallion ran
    # serverless; Option C (classic medallion) removes them entirely.
    sql = attributed_cte(date_predicate="u.usage_date = DATE '2026-06-15'")
    assert "notebook_path" not in sql
    assert "job_name" not in sql
    assert "_medallion_serverless_batch" not in sql


def test_cte_threads_project_date_and_tables() -> None:
    sql = attributed_cte(
        project="other-proj",
        date_predicate="u.usage_date BETWEEN :start AND :end",
        usage_table="cat.sch.usage",
        list_prices_table="cat.sch.prices",
    )
    assert "WHERE u.custom_tags['project'] = 'other-proj'" in sql
    assert "AND u.usage_date BETWEEN :start AND :end" in sql
    assert "FROM cat.sch.usage u" in sql
    assert "LEFT JOIN cat.sch.prices lp" in sql
