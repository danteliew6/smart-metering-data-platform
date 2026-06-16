"""Tests for app.data.databricks._coerce — schema casting of SQL-connector output.

The live SQL connector returns ``DATE`` columns as Python ``datetime.date`` and
``TIMESTAMP`` columns as ``datetime``/``Timestamp`` objects. ``_coerce`` must cast
those into the schema's ``datetime64[ns]`` dtype cleanly — this is the exact path
the first live ``cost_attribution_daily`` / ``ev_pv_predictions`` queries hit, so
it is locked down here without needing a warehouse.
"""

from __future__ import annotations

import datetime as dt

import pandas as pd

from app.data import schemas
from app.data.databricks import _coerce


def test_coerce_date_objects_to_datetime64() -> None:
    # DATE column as the connector returns it: object-dtype datetime.date values.
    df = pd.DataFrame(
        {
            "usage_date": pd.Series([dt.date(2026, 6, 15), dt.date(2026, 6, 16)], dtype=object),
            "use_case": ["neutral_integrity", "ev_pv_detection"],
            "layer": ["gold", "gold"],
            "sku_name": ["JOBS_COMPUTE", "JOBS_COMPUTE"],
            "usage_unit": ["DBU", "DBU"],
            "dbu_quantity": [1.0, 2.0],
            "cost_usd": [0.15, 0.30],
            "snapshot_ts": pd.Series(
                [dt.datetime(2026, 6, 15, 2, 0), dt.datetime(2026, 6, 16, 2, 0)], dtype=object
            ),
        }
    )
    out = _coerce(df, schemas.GOLD_COST_ATTRIBUTION_DAILY)
    # Both date and timestamp columns land on datetime64[ns] without raising.
    assert str(out["usage_date"].dtype) == "datetime64[ns]"
    assert str(out["snapshot_ts"].dtype) == "datetime64[ns]"
    assert out["usage_date"].iloc[0] == pd.Timestamp("2026-06-15")
    assert out["snapshot_ts"].iloc[1] == pd.Timestamp("2026-06-16 02:00:00")
    # Full schema conformance (column order + every dtype).
    assert list(out.columns) == list(schemas.GOLD_COST_ATTRIBUTION_DAILY.keys())
    for col, dtype in schemas.GOLD_COST_ATTRIBUTION_DAILY.items():
        assert str(out[col].dtype) == dtype


def test_coerce_scored_ts_timestamp_objects_to_datetime64() -> None:
    # gold_ev_pv_predictions.scored_ts: TIMESTAMP -> datetime64[ns] path.
    df = pd.DataFrame(
        {
            "meter_id": ["MTR-000000001"],
            "device_type": ["ev_charger_site"],
            "pred_is_ev": [True],
            "pred_is_pv": [False],
            "ev_proba": [0.9],
            "pv_proba": [0.1],
            "model_version": ["7"],
            "scored_ts": pd.Series([dt.datetime(2026, 6, 16, 12, 0)], dtype=object),
        }
    )
    out = _coerce(df, schemas.GOLD_EV_PV_PREDICTIONS)
    assert str(out["scored_ts"].dtype) == "datetime64[ns]"
    assert out["scored_ts"].iloc[0] == pd.Timestamp("2026-06-16 12:00:00")


def test_coerce_string_dates_also_handled() -> None:
    # Defensive: a connector/path that hands back ISO strings still coerces.
    df = pd.DataFrame({"usage_date": ["2026-06-15"], "cost_usd": [1.0]})
    spec = {"usage_date": "datetime64[ns]", "cost_usd": "float64"}
    out = _coerce(df, spec)
    assert str(out["usage_date"].dtype) == "datetime64[ns]"
    assert out["usage_date"].iloc[0] == pd.Timestamp("2026-06-15")


def test_coerce_tolerates_missing_optional_columns() -> None:
    # _coerce only casts columns that are present (tolerant of missing optionals).
    df = pd.DataFrame({"use_case": ["neutral_integrity"], "cost_usd": [1.0]})
    out = _coerce(df, schemas.GOLD_COST_ATTRIBUTION_DAILY)
    assert list(out.columns) == ["use_case", "cost_usd"]
