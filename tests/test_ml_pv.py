"""Offline tests for the split-out PV pipeline.

Covers the Spark/MLflow-free parts of:

* :mod:`analytics.ml.train_pv` -- the dedicated PV RandomForest fit + predict
  frame (reusing the shared feature builder + label derivation), and
* :mod:`analytics.jobs.gold_pv_predictions` -- the pure pandas frame-assembly
  that produces the app-facing ``gold_pv_predictions`` schema.

The ``run()`` paths (UC model load + Spark write) are import-guarded and
cluster-only, so they are not exercised here -- same convention as the combined
EV/PV tests.
"""

from __future__ import annotations

import datetime as dt

import pandas as pd

from analytics.jobs.gold_pv_predictions import (
    PREDICTIONS_COLUMNS,
    build_predictions,
)
from analytics.ml.features import build_features
from analytics.ml.train_pv import (
    PREDICTION_COLUMNS,
    REGISTERED_MODEL_NAME,
    PvClassifier,
    train_pv_model,
)
from tests.fixtures_analytics import (
    ev_meter_intervals,
    healthy_meter_intervals,
    pv_meter_intervals,
    to_frame,
)

_SCORED_TS = dt.datetime(2026, 6, 16, 12, 0, 0)


def _training_frame() -> pd.DataFrame:
    """A small labelled fleet: several EV, PV, and residential meters."""
    rows: list = []
    for i in range(4):
        rows += pv_meter_intervals(f"MTR-PV{i}")
        rows += ev_meter_intervals(f"MTR-EV{i}")
        rows += healthy_meter_intervals(f"MTR-RES{i}", seed=40 + i)
    return build_features(to_frame(rows))


def test_pv_model_name_is_uc_three_level_and_distinct_from_ev() -> None:
    from analytics.ml.train_ev_pv import REGISTERED_MODEL_NAME as EV_PV_NAME

    assert REGISTERED_MODEL_NAME == "dante_classic_stable_catalog.smart_metering.pv_classifier"
    assert REGISTERED_MODEL_NAME.count(".") == 2
    # The PV pipeline registers a SEPARATE model from the combined EV/PV one.
    assert REGISTERED_MODEL_NAME != EV_PV_NAME


def test_train_pv_model_learns_pv_from_device_type() -> None:
    features = _training_frame()
    model, metrics = train_pv_model(features)
    assert isinstance(model, PvClassifier)
    # On separable synthetic signal the training-set fit should be perfect.
    assert metrics["pv_accuracy"] == 1.0
    assert metrics["pv_positives"] == 4.0
    assert metrics["n_meters"] == 12.0


def test_pv_predict_frame_columns_and_verdicts() -> None:
    features = _training_frame()
    model, _ = train_pv_model(features)
    preds = model.predict_frame(features)
    assert list(preds.columns) == list(PREDICTION_COLUMNS)
    joined = features[["meter_id", "device_type"]].reset_index(drop=True).join(preds)
    by_meter = joined.set_index("meter_id")
    assert bool(by_meter.loc["MTR-PV0", "pred_is_pv"]) is True
    assert bool(by_meter.loc["MTR-EV0", "pred_is_pv"]) is False
    assert bool(by_meter.loc["MTR-RES0", "pred_is_pv"]) is False


def test_pv_predict_frame_probabilities_in_unit_interval() -> None:
    features = _training_frame()
    model, _ = train_pv_model(features)
    preds = model.predict_frame(features)
    assert preds["pv_proba"].between(0.0, 1.0).all()


def test_train_pv_model_handles_single_class_target() -> None:
    # A fleet with no PV meters at all -> is_pv target is all-False. The model
    # must still fit and predict P(True)=0 without raising on the missing class.
    rows: list = []
    for i in range(3):
        rows += ev_meter_intervals(f"MTR-EV{i}")
        rows += healthy_meter_intervals(f"MTR-RES{i}", seed=50 + i)
    features = build_features(to_frame(rows))
    model, metrics = train_pv_model(features)
    preds = model.predict_frame(features)
    assert metrics["pv_positives"] == 0.0
    assert (preds["pv_proba"] == 0.0).all()
    assert preds["pred_is_pv"].any() == False  # noqa: E712 -- explicit bool check


def _features_and_preds() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list = []
    for i in range(3):
        rows += pv_meter_intervals(f"MTR-PV{i}")
        rows += ev_meter_intervals(f"MTR-EV{i}")
        rows += healthy_meter_intervals(f"MTR-RES{i}", seed=60 + i)
    features = build_features(to_frame(rows))
    model, _ = train_pv_model(features)
    preds = model.predict_frame(features)
    return features, preds


def test_gold_pv_predictions_exact_schema_and_order() -> None:
    features, preds = _features_and_preds()
    out = build_predictions(features, preds, model_version="3", scored_ts=_SCORED_TS)
    assert list(out.columns) == list(PREDICTIONS_COLUMNS)
    assert len(out) == len(features)
    # gold_pv_predictions is PV-only: no EV columns leak into the payload.
    assert "pred_is_ev" not in out.columns
    assert "ev_proba" not in out.columns


def test_gold_pv_predictions_dtypes_and_values() -> None:
    features, preds = _features_and_preds()
    out = build_predictions(features, preds, model_version="3", scored_ts=_SCORED_TS)
    assert out["meter_id"].dtype == object
    assert out["device_type"].dtype == object
    assert out["pred_is_pv"].dtype == bool
    assert out["pv_proba"].dtype == float
    assert (out["model_version"] == "3").all()
    assert pd.api.types.is_datetime64_any_dtype(out["scored_ts"])
    by_meter = out.set_index("meter_id")
    assert bool(by_meter.loc["MTR-PV0", "pred_is_pv"]) is True
    assert bool(by_meter.loc["MTR-RES0", "pred_is_pv"]) is False
    assert by_meter.loc["MTR-PV0", "device_type"] == "pv_prosumer"


def test_gold_pv_predictions_empty() -> None:
    out = build_predictions(
        pd.DataFrame(columns=["meter_id", "device_type"]),
        pd.DataFrame(),
        model_version="1",
        scored_ts=_SCORED_TS,
    )
    assert out.empty
    assert list(out.columns) == list(PREDICTIONS_COLUMNS)
