"""Tests for app.transforms.gold.ev_pv_predictions (mock model synthesis).

The helper derives a plausible supervised-classifier output from the rule-based
detection frame. Pure pandas/numpy — no backend, no model.
"""

from __future__ import annotations

import pandas as pd

from app.data import schemas
from app.transforms import gold

_TS = pd.Timestamp("2026-06-15T06:00:00")


def _detection() -> pd.DataFrame:
    rows = [
        # meter_id, device_type, is_ev, is_pv
        ("MTR-000000001", "ev_charger_site", True, False),
        ("MTR-000000002", "pv_prosumer", False, True),
        ("MTR-000000003", "residential_single_phase", False, False),
    ]
    df = pd.DataFrame(
        [
            {
                "meter_id": m,
                "device_type": dt,
                "n_intervals": 96,
                "export_fraction": 0.2 if pv else 0.0,
                "is_pv": pv,
                "pv_confidence": 0.9 if pv else 0.1,
                "n_bursts": 4 if ev else 0,
                "burst_fraction": 0.04 if ev else 0.0,
                "is_ev": ev,
                "ev_confidence": 0.8 if ev else 0.0,
            }
            for m, dt, ev, pv in rows
        ]
    )
    for col, dtype in schemas.GOLD_EV_PV_DETECTION.items():
        df[col] = df[col].astype(dtype)
    return df


def test_predictions_schema_and_order() -> None:
    out = gold.ev_pv_predictions(_detection(), model_version="v1", scored_ts=_TS)
    assert list(out.columns) == list(schemas.GOLD_EV_PV_PREDICTIONS.keys())
    for col, dtype in schemas.GOLD_EV_PV_PREDICTIONS.items():
        assert str(out[col].dtype) == dtype
    assert len(out) == 3


def test_predictions_track_rule_verdicts() -> None:
    out = gold.ev_pv_predictions(_detection(), model_version="v1", scored_ts=_TS).set_index(
        "meter_id"
    )
    # The model is anchored to the rule verdict: high proba where the rule fired.
    assert out.loc["MTR-000000001", "ev_proba"] >= 0.5
    assert out.loc["MTR-000000002", "pv_proba"] >= 0.5
    assert out.loc["MTR-000000003", "ev_proba"] < 0.5
    assert out.loc["MTR-000000003", "pv_proba"] < 0.5
    # pred_is_* is the 0.5 threshold of the proba.
    assert (out["pred_is_ev"] == (out["ev_proba"] >= 0.5)).all()
    assert (out["pred_is_pv"] == (out["pv_proba"] >= 0.5)).all()


def test_predictions_deterministic_for_seed() -> None:
    a = gold.ev_pv_predictions(_detection(), model_version="v1", scored_ts=_TS, seed=7)
    b = gold.ev_pv_predictions(_detection(), model_version="v1", scored_ts=_TS, seed=7)
    pd.testing.assert_frame_equal(a, b)


def test_predictions_empty_detection() -> None:
    empty = pd.DataFrame(columns=list(schemas.GOLD_EV_PV_DETECTION.keys()))
    out = gold.ev_pv_predictions(empty, model_version="v1", scored_ts=_TS)
    assert out.empty
    assert list(out.columns) == list(schemas.GOLD_EV_PV_PREDICTIONS.keys())
