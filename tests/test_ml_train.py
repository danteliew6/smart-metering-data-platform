"""Offline tests for analytics.ml.train_ev_pv (pure sklearn logic).

These exercise the Spark/MLflow-free parts: label derivation, model fit, and the
predict frame. ``run()`` (Spark read + MLflow log + UC register) is not covered
offline by design -- it is import-guarded and runs only on a cluster.
"""

from __future__ import annotations

import pandas as pd

from analytics.ml.features import build_features
from analytics.ml.train_ev_pv import (
    PREDICTION_COLUMNS,
    REGISTERED_MODEL_NAME,
    labels_from_device_type,
    train_model,
)
from tests.fixtures_analytics import (
    ev_meter_intervals,
    healthy_meter_intervals,
    pv_meter_intervals,
    to_frame,
)


def _training_frame() -> pd.DataFrame:
    """A small labelled fleet: several EV, PV, and residential meters."""
    rows: list = []
    for i in range(4):
        rows += pv_meter_intervals(f"MTR-PV{i}")
        rows += ev_meter_intervals(f"MTR-EV{i}")
        rows += healthy_meter_intervals(f"MTR-RES{i}", seed=10 + i)
    return build_features(to_frame(rows))


def test_registered_model_name_is_uc_three_level() -> None:
    assert REGISTERED_MODEL_NAME == "dante_classic_stable_catalog.smart_metering.ev_pv_classifier"
    assert REGISTERED_MODEL_NAME.count(".") == 2


def test_labels_from_device_type() -> None:
    dt = pd.Series(["ev_charger_site", "pv_prosumer", "residential_single_phase"])
    labels = labels_from_device_type(dt)
    assert labels["is_ev"].tolist() == [True, False, False]
    assert labels["is_pv"].tolist() == [False, True, False]


def test_train_model_learns_ev_pv_from_device_type() -> None:
    features = _training_frame()
    model, metrics = train_model(features)
    # On separable synthetic signal the training-set fit should be perfect.
    assert metrics["ev_accuracy"] == 1.0
    assert metrics["pv_accuracy"] == 1.0
    assert metrics["ev_positives"] == 4.0
    assert metrics["pv_positives"] == 4.0
    assert metrics["n_meters"] == 12.0


def test_predict_frame_columns_and_verdicts() -> None:
    features = _training_frame()
    model, _ = train_model(features)
    preds = model.predict_frame(features)
    assert list(preds.columns) == list(PREDICTION_COLUMNS)
    joined = features[["meter_id", "device_type"]].reset_index(drop=True).join(preds)
    by_meter = joined.set_index("meter_id")
    assert bool(by_meter.loc["MTR-EV0", "pred_is_ev"]) is True
    assert bool(by_meter.loc["MTR-EV0", "pred_is_pv"]) is False
    assert bool(by_meter.loc["MTR-PV0", "pred_is_pv"]) is True
    assert bool(by_meter.loc["MTR-PV0", "pred_is_ev"]) is False
    assert bool(by_meter.loc["MTR-RES0", "pred_is_ev"]) is False
    assert bool(by_meter.loc["MTR-RES0", "pred_is_pv"]) is False


def test_predict_frame_probabilities_in_unit_interval() -> None:
    features = _training_frame()
    model, _ = train_model(features)
    preds = model.predict_frame(features)
    for col in ("ev_proba", "pv_proba"):
        assert preds[col].between(0.0, 1.0).all()


def test_train_model_handles_single_class_target() -> None:
    # A fleet with no EV meters at all -> is_ev target is all-False. The model
    # must still fit and predict P(True)=0 without raising on the missing class.
    rows: list = []
    for i in range(3):
        rows += pv_meter_intervals(f"MTR-PV{i}")
        rows += healthy_meter_intervals(f"MTR-RES{i}", seed=20 + i)
    features = build_features(to_frame(rows))
    model, metrics = train_model(features)
    preds = model.predict_frame(features)
    assert metrics["ev_positives"] == 0.0
    assert (preds["ev_proba"] == 0.0).all()
    assert preds["pred_is_ev"].any() == False  # noqa: E712 -- explicit bool check
