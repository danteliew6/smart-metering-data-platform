"""Offline tests for analytics.jobs.gold_ev_pv_predictions.build_predictions.

Covers the pure pandas frame-assembly (exact app-facing schema + dtypes). The
``run()`` path (UC model load + Spark write) is import-guarded and cluster-only.
"""

from __future__ import annotations

import datetime as dt

import pandas as pd

from analytics.jobs.gold_ev_pv_predictions import (
    PREDICTIONS_COLUMNS,
    build_predictions,
)
from analytics.ml.features import build_features
from analytics.ml.train_ev_pv import train_model
from tests.fixtures_analytics import (
    ev_meter_intervals,
    healthy_meter_intervals,
    pv_meter_intervals,
    to_frame,
)

_SCORED_TS = dt.datetime(2026, 6, 16, 12, 0, 0)


def _features_and_preds() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list = []
    for i in range(3):
        rows += pv_meter_intervals(f"MTR-PV{i}")
        rows += ev_meter_intervals(f"MTR-EV{i}")
        rows += healthy_meter_intervals(f"MTR-RES{i}", seed=30 + i)
    features = build_features(to_frame(rows))
    model, _ = train_model(features)
    preds = model.predict_frame(features)
    return features, preds


def test_build_predictions_exact_schema_and_order() -> None:
    features, preds = _features_and_preds()
    out = build_predictions(features, preds, model_version="7", scored_ts=_SCORED_TS)
    assert list(out.columns) == list(PREDICTIONS_COLUMNS)
    assert len(out) == len(features)


def test_build_predictions_dtypes() -> None:
    features, preds = _features_and_preds()
    out = build_predictions(features, preds, model_version="7", scored_ts=_SCORED_TS)
    assert out["meter_id"].dtype == object
    assert out["device_type"].dtype == object
    assert out["pred_is_ev"].dtype == bool
    assert out["pred_is_pv"].dtype == bool
    assert out["ev_proba"].dtype == float
    assert out["pv_proba"].dtype == float
    assert (out["model_version"] == "7").all()
    assert pd.api.types.is_datetime64_any_dtype(out["scored_ts"])


def test_build_predictions_values_round_trip() -> None:
    features, preds = _features_and_preds()
    out = build_predictions(features, preds, model_version="7", scored_ts=_SCORED_TS)
    by_meter = out.set_index("meter_id")
    assert bool(by_meter.loc["MTR-EV0", "pred_is_ev"]) is True
    assert bool(by_meter.loc["MTR-PV0", "pred_is_pv"]) is True
    assert bool(by_meter.loc["MTR-RES0", "pred_is_ev"]) is False
    # device_type is carried through verbatim from Silver.
    assert by_meter.loc["MTR-PV0", "device_type"] == "pv_prosumer"


def test_build_predictions_empty() -> None:
    out = build_predictions(
        pd.DataFrame(columns=["meter_id", "device_type"]),
        pd.DataFrame(),
        model_version="1",
        scored_ts=_SCORED_TS,
    )
    assert out.empty
    assert list(out.columns) == list(PREDICTIONS_COLUMNS)
