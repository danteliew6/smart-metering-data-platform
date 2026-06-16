"""Tests for the measured-cost rollups + measured-vs-modeled join.

Covers the pure helpers in :mod:`app.transforms.cost` that reshape the
``gold_cost_attribution_daily`` snapshot (total / by_use_case /
by_use_case_x_sku) and align it with the cost_model estimate. No backend / no
SQL — frames are built inline.
"""

from __future__ import annotations

import pandas as pd

from app.data import schemas
from app.transforms import cost as cm


def _snapshot() -> pd.DataFrame:
    rows = [
        # use_case, layer, sku, unit, dbu, cost
        ("neutral_integrity", "gold", "JOBS_COMPUTE", "DBU", 40.0, 6.0),
        ("ev_pv_detection", "gold", "JOBS_COMPUTE", "DBU", 20.0, 3.0),
        ("ev_pv_detection", "gold", "JOBS_COMPUTE_PHOTON", "DBU", 10.0, 1.5),
        ("_silver_etl", "silver", "DLT_ADVANCED_COMPUTE", "DBU", 70.0, 25.2),
    ]
    df = pd.DataFrame(
        [
            {
                "usage_date": pd.Timestamp("2026-06-15"),
                "use_case": uc,
                "layer": layer,
                "sku_name": sku,
                "usage_unit": unit,
                "dbu_quantity": dbu,
                "cost_usd": cost,
                "snapshot_ts": pd.Timestamp("2026-06-15T02:00:00"),
            }
            for uc, layer, sku, unit, dbu, cost in rows
        ]
    )
    for col, dtype in schemas.GOLD_COST_ATTRIBUTION_DAILY.items():
        df[col] = df[col].astype(dtype)
    return df


def test_measured_total() -> None:
    assert cm.measured_total(_snapshot()) == 6.0 + 3.0 + 1.5 + 25.2


def test_measured_total_empty_is_zero() -> None:
    assert cm.measured_total(pd.DataFrame(columns=["cost_usd"])) == 0.0


def test_measured_by_use_case_rollup_and_order() -> None:
    out = cm.measured_by_use_case(_snapshot())
    assert list(out.columns) == ["use_case", "cost_usd", "dbu_quantity"]
    # One row per use_case, ev_pv_detection's two sku rows summed.
    by_uc = out.set_index("use_case")
    assert by_uc.loc["ev_pv_detection", "cost_usd"] == 4.5
    assert by_uc.loc["ev_pv_detection", "dbu_quantity"] == 30.0
    # Sorted descending by cost: _silver_etl (25.2) is first.
    assert out["use_case"].iloc[0] == "_silver_etl"
    assert out["cost_usd"].is_monotonic_decreasing


def test_measured_by_use_case_x_sku_rollup() -> None:
    out = cm.measured_by_use_case_x_sku(_snapshot())
    assert list(out.columns) == [
        "use_case",
        "sku_name",
        "usage_unit",
        "cost_usd",
        "dbu_quantity",
    ]
    # ev_pv_detection keeps its two sku rows distinct.
    ev = out[out["use_case"] == "ev_pv_detection"]
    assert set(ev["sku_name"]) == {"JOBS_COMPUTE", "JOBS_COMPUTE_PHOTON"}
    # Within a use_case, rows are ordered by descending cost.
    assert ev["cost_usd"].iloc[0] >= ev["cost_usd"].iloc[1]


def test_measured_by_use_case_x_sku_distinct_usage_units() -> None:
    # Contract lock: the same sku_name billed under two different usage_units
    # (e.g. DBU vs a serverless unit) must stay TWO distinct rows — the rollup
    # keys on (use_case, sku_name, usage_unit), so live mixed-unit data is not
    # silently merged.
    df = pd.DataFrame(
        [
            {
                "usage_date": pd.Timestamp("2026-06-15"),
                "use_case": "ev_pv_detection",
                "layer": "gold",
                "sku_name": "JOBS_COMPUTE",
                "usage_unit": unit,
                "dbu_quantity": dbu,
                "cost_usd": cost,
                "snapshot_ts": pd.Timestamp("2026-06-15T02:00:00"),
            }
            for unit, dbu, cost in [("DBU", 10.0, 1.5), ("USD_PER_HOUR", 2.0, 4.0)]
        ]
    )
    for col, dtype in schemas.GOLD_COST_ATTRIBUTION_DAILY.items():
        df[col] = df[col].astype(dtype)

    out = cm.measured_by_use_case_x_sku(df)
    same_sku = out[out["sku_name"] == "JOBS_COMPUTE"]
    assert len(same_sku) == 2
    assert set(same_sku["usage_unit"]) == {"DBU", "USD_PER_HOUR"}
    # The by-use_case rollup, by contrast, collapses both into one use_case row.
    by_uc = cm.measured_by_use_case(df)
    assert len(by_uc) == 1
    assert by_uc["cost_usd"].iloc[0] == 5.5


def test_measured_rollups_empty_frames_keep_columns() -> None:
    empty = pd.DataFrame(columns=list(schemas.GOLD_COST_ATTRIBUTION_DAILY.keys()))
    assert cm.measured_by_use_case(empty).empty
    assert list(cm.measured_by_use_case(empty).columns) == [
        "use_case",
        "cost_usd",
        "dbu_quantity",
    ]
    assert cm.measured_by_use_case_x_sku(empty).empty


def test_measured_vs_modeled_join() -> None:
    est = cm.get_estimate()
    out = cm.measured_vs_modeled(_snapshot(), est)
    assert list(out.columns) == [
        "use_case",
        "label",
        "measured_usd",
        "modeled_usd_per_month",
    ]
    by_uc = out.set_index("use_case")
    # Built use-cases line up: they carry a modeled line + a human label.
    assert pd.notna(by_uc.loc["neutral_integrity", "modeled_usd_per_month"])
    assert by_uc.loc["neutral_integrity", "label"] == "Neutral Integrity Fault Detection"
    # ev_pv_detection's measured cost is the summed sku rows.
    assert by_uc.loc["ev_pv_detection", "measured_usd"] == 4.5
    # Platform-overhead tag is measured-only: kept, but no modeled line / label.
    assert pd.isna(by_uc.loc["_silver_etl", "modeled_usd_per_month"])
    assert by_uc.loc["_silver_etl", "label"] == "_silver_etl"
    # Modeled-only use-cases (not in the snapshot) still appear (outer join).
    assert "load_forecasting" in by_uc.index
    assert pd.isna(by_uc.loc["load_forecasting", "measured_usd"])


def test_measured_vs_modeled_empty_snapshot() -> None:
    est = cm.get_estimate()
    empty = pd.DataFrame(columns=list(schemas.GOLD_COST_ATTRIBUTION_DAILY.keys()))
    out = cm.measured_vs_modeled(empty, est)
    # With no measured rows, every modeled use-case is present, measured NaN.
    assert len(out) == len(est.use_cases_prototype)
    assert out["measured_usd"].isna().all()
