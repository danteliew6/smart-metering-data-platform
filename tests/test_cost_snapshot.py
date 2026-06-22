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
    DEFAULT_LOOKBACK_DAYS,
    build_snapshot_query,
    shape_snapshot_rows,
    snapshot_window,
)


def test_query_filters_project_and_date() -> None:
    sql = build_snapshot_query("2026-06-15")
    assert "u.custom_tags['project'] = 'smart-metering'" in sql
    # Default lookback re-prices a rolling window ending at target_date so
    # late-arriving billing backfills (start = 2026-06-15 - (7 - 1) = 2026-06-09).
    assert "u.usage_date BETWEEN DATE '2026-06-09' AND DATE '2026-06-15'" in sql


def test_query_prices_within_effective_window() -> None:
    sql = build_snapshot_query("2026-06-15")
    # cost = quantity * pricing.default, joined on sku + unit within window.
    assert "u.usage_quantity * lp.pricing.default AS cost_usd" in sql
    assert "u.usage_end_time >= lp.price_start_time" in sql
    assert "COALESCE(lp.price_end_time, TIMESTAMP '2999-01-01')" in sql
    assert "ON u.sku_name = lp.sku_name" in sql
    assert "AND u.usage_unit = lp.usage_unit" in sql


def test_query_groups_and_extracts_tags() -> None:
    sql = build_snapshot_query("2026-06-15")
    # Attribution keys on custom_tags['use_case'] -- cluster tag on classic
    # (medallion/streaming), job tag on the serverless cost_snapshot.
    assert "u.custom_tags['use_case'] AS use_case" in sql
    assert "u.custom_tags['layer'] AS layer" in sql
    assert "GROUP BY usage_date, use_case, layer, sku_name, usage_unit" in sql
    # snapshot_ts is stamped in Spark, NOT in the SQL.
    assert "snapshot_ts" not in sql
    # The serverless-only per-task identity fallbacks were dropped with Option C
    # (medallion is classic again -> full per-use_case fidelity via cluster tags).
    assert "notebook_path" not in sql
    assert "_medallion_serverless_batch" not in sql


def test_query_honors_custom_project() -> None:
    sql = build_snapshot_query("2026-06-15", project="other-proj")
    assert "u.custom_tags['project'] = 'other-proj'" in sql


def test_default_lookback_is_seven() -> None:
    # The self-healing window default; the job re-prices this many days each run.
    assert DEFAULT_LOOKBACK_DAYS == 7


def test_snapshot_window_spans_lookback_days() -> None:
    # Inclusive window ending at target_date: start = target - (N - 1).
    assert snapshot_window("2026-06-18", 7) == ("2026-06-12", "2026-06-18")
    # Default applied when omitted.
    assert snapshot_window("2026-06-18") == ("2026-06-12", "2026-06-18")
    # Crosses a month boundary correctly (date arithmetic, not string math).
    assert snapshot_window("2026-03-02", 5) == ("2026-02-26", "2026-03-02")


def test_query_lookback_window_predicate() -> None:
    # A custom lookback widens the ranged predicate accordingly.
    sql = build_snapshot_query("2026-06-18", lookback_days=3)
    assert "u.usage_date BETWEEN DATE '2026-06-16' AND DATE '2026-06-18'" in sql


def test_single_day_lookback_degenerates_to_one_day() -> None:
    # lookback_days=1 preserves targeted single-day backfills (start == end).
    assert snapshot_window("2026-06-18", 1) == ("2026-06-18", "2026-06-18")
    sql = build_snapshot_query("2026-06-18", lookback_days=1)
    assert "u.usage_date BETWEEN DATE '2026-06-18' AND DATE '2026-06-18'" in sql


@pytest.mark.parametrize("bad", [0, -3, 1.5, "7", True, None])
def test_query_rejects_bad_lookback(bad: object) -> None:
    with pytest.raises(ValueError):
        build_snapshot_query("2026-06-18", lookback_days=bad)  # type: ignore[arg-type]


def test_ranged_replace_where_matches_query_window() -> None:
    # The Delta replaceWhere in run() must cover exactly the same window the
    # query produces rows for, so all N days are atomically swapped (no
    # double-counting -- replaceWhere overwrites, GROUP BY recomputes per day).
    start, end = snapshot_window("2026-06-18", DEFAULT_LOOKBACK_DAYS)
    where = f"usage_date BETWEEN '{start}' AND '{end}'"
    assert where == "usage_date BETWEEN '2026-06-12' AND '2026-06-18'"
    sql = build_snapshot_query("2026-06-18")
    assert f"u.usage_date BETWEEN DATE '{start}' AND DATE '{end}'" in sql
    # usage_date stays in the GROUP BY key, so each day is recomputed wholesale.
    assert "GROUP BY usage_date, use_case, layer, sku_name, usage_unit" in sql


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
