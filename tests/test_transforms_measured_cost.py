"""Tests for the measured-cost rollups + monthly extrapolation.

Covers the pure helpers in :mod:`app.transforms.cost` that reshape the
``gold_cost_attribution_daily`` snapshot (total / by_use_case /
by_use_case_x_sku), derive runs-per-month from the e2e_pipeline cron, and
extrapolate the measured per-run cost to a month. No backend / no SQL — frames
are built inline.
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


def test_measured_total_dbu() -> None:
    assert cm.measured_total_dbu(_snapshot()) == 40.0 + 20.0 + 10.0 + 70.0
    assert cm.measured_total_dbu(pd.DataFrame(columns=["dbu_quantity"])) == 0.0


# ── runs-per-month from the e2e_pipeline cron ────────────────────────────────


def test_runs_per_month_daily_cron() -> None:
    # The e2e_pipeline's actual schedule: daily at 04:00.
    rpm = cm.runs_per_month_from_cron("0 0 4 * * ?")
    assert rpm is not None
    assert round(rpm, 1) == 30.4  # 365.25 / 12


def test_runs_per_month_every_six_hours() -> None:
    rpm = cm.runs_per_month_from_cron("0 0 0/6 * * ?")
    assert rpm is not None
    assert round(rpm, 1) == round(4 * 365.25 / 12, 1)


def test_runs_per_month_weekly() -> None:
    rpm = cm.runs_per_month_from_cron("0 0 4 ? * MON")
    assert rpm is not None
    assert round(rpm, 2) == round(365.25 / 12 / 7, 2)


def test_runs_per_month_unrecognised_returns_none() -> None:
    assert cm.runs_per_month_from_cron(None) is None
    assert cm.runs_per_month_from_cron("") is None
    assert cm.runs_per_month_from_cron("0 0 8-17 * * ?") is None  # hour range


def test_read_e2e_schedule_cron_from_bundle() -> None:
    # The real bundle resource ships a daily cron; default basis must derive
    # runs/month from it (not silently fall back).
    cron = cm.read_e2e_schedule_cron()
    assert cron == "0 0 4 * * ?"
    rpm, basis = cm.default_runs_per_month()
    assert rpm == 30.4
    assert "e2e_pipeline schedule" in basis


def test_read_e2e_schedule_cron_missing_file_is_none(tmp_path) -> None:  # type: ignore[no-untyped-def]
    assert cm.read_e2e_schedule_cron(tmp_path / "does_not_exist.yml") is None


# ── monthly extrapolation ─────────────────────────────────────────────────────


def test_extrapolate_monthly() -> None:
    assert cm.extrapolate_monthly(10.0, 30.0) == 300.0


def test_monthly_by_use_case_extrapolates() -> None:
    out = cm.monthly_by_use_case(_snapshot(), runs_per_month=30.0)
    assert list(out.columns) == [
        "use_case",
        "dbu_quantity",
        "cost_usd_per_run",
        "cost_usd_per_month",
    ]
    by_uc = out.set_index("use_case")
    # ev_pv_detection: 3.0 + 1.5 per run -> ×30 monthly.
    assert by_uc.loc["ev_pv_detection", "cost_usd_per_run"] == 4.5
    assert by_uc.loc["ev_pv_detection", "cost_usd_per_month"] == 4.5 * 30.0
    # The monthly total equals per-run total × runs/month.
    assert round(out["cost_usd_per_month"].sum(), 6) == round(
        cm.measured_total(_snapshot()) * 30.0, 6
    )


def test_monthly_by_use_case_x_sku_keeps_skus() -> None:
    out = cm.monthly_by_use_case_x_sku(_snapshot(), runs_per_month=30.0)
    assert list(out.columns) == [
        "use_case",
        "sku_name",
        "usage_unit",
        "dbu_quantity",
        "cost_usd_per_run",
        "cost_usd_per_month",
    ]
    ev = out[out["use_case"] == "ev_pv_detection"]
    assert set(ev["sku_name"]) == {"JOBS_COMPUTE", "JOBS_COMPUTE_PHOTON"}
    assert (ev["cost_usd_per_month"] == ev["cost_usd_per_run"] * 30.0).all()


def test_monthly_rollups_empty_snapshot() -> None:
    empty = pd.DataFrame(columns=list(schemas.GOLD_COST_ATTRIBUTION_DAILY.keys()))
    assert cm.monthly_by_use_case(empty, 30.0).empty
    assert cm.monthly_by_use_case_x_sku(empty, 30.0).empty
