"""Unit tests for analytics.core.ev_pv (EV / PV detection)."""

from __future__ import annotations

import pandas as pd

from analytics.core.ev_pv import (
    GOLD_EV_PV_COLUMNS,
    classify_meter,
    detect_ev_pv,
)
from tests.fixtures_analytics import (
    ev_meter_intervals,
    healthy_meter_intervals,
    pv_meter_intervals,
    to_frame,
)


def test_pv_meter_classified_pv_not_ev() -> None:
    df = to_frame(pv_meter_intervals("MTR-PV"))
    res = classify_meter(
        "MTR-PV",
        df["active_power_w"].to_numpy(),
        df["energy_export_wh"].to_numpy(),
        device_type="pv_prosumer",
    )
    assert res.is_pv is True
    assert res.is_ev is False
    assert res.pv_confidence > 0.5
    assert res.export_fraction > 0.05


def test_ev_meter_classified_ev_not_pv() -> None:
    df = to_frame(ev_meter_intervals("MTR-EV"))
    res = classify_meter(
        "MTR-EV",
        df["active_power_w"].to_numpy(),
        df["energy_export_wh"].to_numpy(),
        device_type="ev_charger_site",
    )
    assert res.is_ev is True
    assert res.is_pv is False
    assert res.n_bursts >= 2
    assert res.ev_confidence > 0.5


def test_plain_residential_neither_ev_nor_pv() -> None:
    df = to_frame(healthy_meter_intervals("MTR-RES", seed=3))
    res = classify_meter(
        "MTR-RES",
        df["active_power_w"].to_numpy(),
        df["energy_export_wh"].to_numpy(),
        device_type="residential_single_phase",
    )
    assert res.is_ev is False
    assert res.is_pv is False


def test_empty_series_is_unclassified() -> None:
    res = classify_meter("MTR-X", [], [])
    assert res.n_intervals == 0
    assert res.is_ev is False
    assert res.is_pv is False


def test_detect_over_frame_columns_and_verdicts() -> None:
    rows = (
        pv_meter_intervals("MTR-PV")
        + ev_meter_intervals("MTR-EV")
        + healthy_meter_intervals("MTR-RES", seed=5)
    )
    out = detect_ev_pv(to_frame(rows))
    assert list(out.columns) == list(GOLD_EV_PV_COLUMNS)
    by_meter = out.set_index("meter_id")
    assert bool(by_meter.loc["MTR-PV", "is_pv"]) is True
    assert bool(by_meter.loc["MTR-EV", "is_ev"]) is True
    assert bool(by_meter.loc["MTR-RES", "is_ev"]) is False
    assert bool(by_meter.loc["MTR-RES", "is_pv"]) is False


def test_detect_empty_frame() -> None:
    out = detect_ev_pv(pd.DataFrame(columns=["meter_id", "active_power_w", "energy_export_wh"]))
    assert out.empty
    assert list(out.columns) == list(GOLD_EV_PV_COLUMNS)
