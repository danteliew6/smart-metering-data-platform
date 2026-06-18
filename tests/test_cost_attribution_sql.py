"""Offline tests for analytics.jobs.cost_attribution_sql (pure SQL builder).

Covers the canonical attribution map + the shared attributed/priced CTEs that
both the ad-hoc cost_attribution/*.sql queries and the daily snapshot reuse, so
classic (cluster custom_tags) and serverless (job-tag / notebook / job_name
identity) usage attribute identically.
"""

from __future__ import annotations

from analytics.jobs.cost_attribution_sql import (
    JOB_NAME_FALLBACK,
    NOTEBOOK_ATTRIBUTION,
    attributed_cte,
)


def test_notebook_map_covers_every_task_notebook() -> None:
    # One entry per notebooks/*.py task (the 9 converted tasks).
    expected = {
        "silver_interval",
        "gold_neutral_integrity",
        "gold_transformer_load",
        "gold_ev_pv_detection",
        "gold_grid_topology",
        "train_ev_pv",
        "score_ev_pv",
        "cost_snapshot",
        "silver_stream",
    }
    assert set(NOTEBOOK_ATTRIBUTION) == expected


def test_notebook_map_use_cases_match_tag_scheme() -> None:
    # use_case values mirror the classic cluster custom_tags (cost_model keys).
    assert NOTEBOOK_ATTRIBUTION["gold_transformer_load"] == ("transformer_aggregation", "gold")
    assert NOTEBOOK_ATTRIBUTION["train_ev_pv"] == ("ev_pv_detection", "ml")
    assert NOTEBOOK_ATTRIBUTION["cost_snapshot"] == ("_cost_ops", "serving")


def test_cte_precedence_tag_then_identity() -> None:
    sql = attributed_cte(date_predicate="a.usage_date = DATE '2026-06-15'")
    # tag wins, then our serverless identity (notebook map / job_name fallback).
    assert "COALESCE(a.tag_use_case, a.ours_use_case) AS use_case" in sql
    assert "COALESCE(a.tag_layer, a.ours_layer) AS layer" in sql
    assert "u.custom_tags['use_case'] AS tag_use_case" in sql


def test_cte_emits_notebook_case_for_every_notebook() -> None:
    sql = attributed_cte(date_predicate="a.usage_date = DATE '2026-06-15'")
    for nb in NOTEBOOK_ATTRIBUTION:
        assert f"usage_metadata.notebook_path LIKE '%/notebooks/{nb}'" in sql


def test_cte_emits_jobname_fallback() -> None:
    sql = attributed_cte(date_predicate="a.usage_date = DATE '2026-06-15'")
    for needle, use_case, _layer in JOB_NAME_FALLBACK:
        assert f"usage_metadata.job_name LIKE '%{needle}%'" in sql
        assert use_case in sql


def test_cte_isolation_admits_project_tag_or_our_identity() -> None:
    sql = attributed_cte(
        project="smart-metering", date_predicate="a.usage_date = DATE '2026-06-15'"
    )
    # A row is ours iff it carries our project tag OR matches our identity CASE;
    # the latter never fires on another project's generic use_case tag.
    assert "WHERE (a.project = 'smart-metering' OR a.ours_use_case IS NOT NULL)" in sql


def test_cte_threads_date_predicate_and_tables() -> None:
    sql = attributed_cte(
        date_predicate="a.usage_date BETWEEN :start AND :end",
        usage_table="cat.sch.usage",
        list_prices_table="cat.sch.prices",
    )
    assert "AND a.usage_date BETWEEN :start AND :end" in sql
    assert "FROM cat.sch.usage u" in sql
    assert "LEFT JOIN cat.sch.prices lp" in sql
