"""Unit tests for analytics.ml.features (supervised feature builder)."""

from __future__ import annotations

import pandas as pd

from analytics.ml.features import (
    FEATURE_COLUMNS,
    ID_COLUMNS,
    NEEDED_COLUMNS,
    build_features,
    feature_matrix,
    meter_features,
)
from tests.fixtures_analytics import (
    ev_meter_intervals,
    healthy_meter_intervals,
    pv_meter_intervals,
    to_frame,
)


def test_meter_features_has_all_columns() -> None:
    df = to_frame(pv_meter_intervals("MTR-PV"))
    feats = meter_features(
        df["active_power_w"].to_numpy(),
        df["energy_export_wh"].to_numpy(),
        df["current_a_avg"].to_numpy(),
        meter_id="MTR-PV",
    )
    assert set(feats) == set(FEATURE_COLUMNS)


def test_pv_meter_features_show_export_signature() -> None:
    df = to_frame(pv_meter_intervals("MTR-PV"))
    feats = meter_features(
        df["active_power_w"].to_numpy(),
        df["energy_export_wh"].to_numpy(),
        df["current_a_avg"].to_numpy(),
    )
    # A PV prosumer exports on a non-trivial fraction of intervals and books
    # positive export energy; a flat residential meter does not.
    assert feats["export_fraction"] > 0.05
    assert feats["export_wh_max"] > 0.0


def test_ev_meter_features_show_burst_signature() -> None:
    df = to_frame(ev_meter_intervals("MTR-EV"))
    feats = meter_features(
        df["active_power_w"].to_numpy(),
        df["energy_export_wh"].to_numpy(),
        df["current_a_avg"].to_numpy(),
    )
    assert feats["n_bursts"] >= 2
    assert feats["power_max_w"] > feats["power_median_w"]


def test_build_features_column_order_and_one_row_per_meter() -> None:
    rows = (
        pv_meter_intervals("MTR-PV")
        + ev_meter_intervals("MTR-EV")
        + healthy_meter_intervals("MTR-RES", seed=5)
    )
    feats = build_features(to_frame(rows))
    assert list(feats.columns) == [*ID_COLUMNS, *FEATURE_COLUMNS]
    assert sorted(feats["meter_id"]) == ["MTR-EV", "MTR-PV", "MTR-RES"]
    # device_type carried through for label derivation.
    by_meter = feats.set_index("meter_id")
    assert by_meter.loc["MTR-PV", "device_type"] == "pv_prosumer"
    assert by_meter.loc["MTR-EV", "device_type"] == "ev_charger_site"


def test_feature_matrix_drops_id_columns() -> None:
    feats = build_features(to_frame(pv_meter_intervals("MTR-PV")))
    x = feature_matrix(feats)
    assert list(x.columns) == list(FEATURE_COLUMNS)
    assert "meter_id" not in x.columns


def test_build_features_empty_frame() -> None:
    out = build_features(pd.DataFrame(columns=list(NEEDED_COLUMNS)))
    assert out.empty
    assert list(out.columns) == [*ID_COLUMNS, *FEATURE_COLUMNS]
