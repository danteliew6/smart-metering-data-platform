"""Unit tests for analytics.ml.forecast_site (the 5-min site forecaster).

Exercises the pure per-meter forecaster on a tiny deterministic fixture: every
meter gets exactly 288 five-minute steps, the output schema is the gold
contract, and the forecast is deterministic (same input -> identical output).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from analytics.ml.forecast_site import (
    FORECAST_COLUMNS,
    HORIZON_STEPS,
    MODEL_VERSION,
    STEP_SECONDS,
    WEATHER_IS_SYNTHETIC,
    forecast_meter,
    forecast_meters,
    synthetic_weather_multiplier,
)

ANCHOR = pd.Timestamp("2026-06-16T00:00:00")


def _history(meter_id: str, *, days: int = 7, base_w: float = 1000.0) -> pd.DataFrame:
    """Deterministic 5-minute history with a clean diurnal load shape.

    ``days`` days of 5-minute intervals ending just before the anchor; usage is
    a fixed sinusoid of time-of-day plus a per-meter offset, so the seasonal
    profile is well-defined and reproducible (no RNG).
    """
    n = days * 288
    start = ANCHOR - pd.Timedelta(seconds=STEP_SECONDS * n)
    ts = [start + pd.Timedelta(seconds=STEP_SECONDS * i) for i in range(n)]
    offset = float(abs(hash(meter_id)) % 100)
    rows = []
    for t in ts:
        slot = (t.hour * 3600 + t.minute * 60 + t.second) // STEP_SECONDS
        power = base_w + offset + 400.0 * np.sin(2.0 * np.pi * slot / 288.0)
        rows.append({"meter_id": meter_id, "event_ts": t, "active_power_w": power})
    return pd.DataFrame(rows)


def test_weather_is_marked_synthetic() -> None:
    # The weather feature has no real source; it must be flagged synthetic.
    assert WEATHER_IS_SYNTHETIC is True


def test_forecast_meter_has_288_steps_and_schema() -> None:
    out = forecast_meter(_history("MTR-1"), anchor_ts=ANCHOR, meter_id="MTR-1")
    assert list(out.columns) == list(FORECAST_COLUMNS)
    assert len(out) == HORIZON_STEPS == 288
    # horizon_step is exactly 1..288, in order.
    assert out["horizon_step"].tolist() == list(range(1, 289))
    # forecast_ts is a strictly increasing 5-minute grid starting one step after
    # the anchor.
    assert out["forecast_ts"].iloc[0] == ANCHOR + pd.Timedelta(seconds=STEP_SECONDS)
    deltas = out["forecast_ts"].diff().dropna().unique()
    assert list(deltas) == [pd.Timedelta(seconds=STEP_SECONDS)]


def test_predicted_kwh_matches_power_over_step() -> None:
    out = forecast_meter(_history("MTR-1"), anchor_ts=ANCHOR, meter_id="MTR-1")
    expected = out["predicted_w"] * STEP_SECONDS / 3600.0 / 1000.0
    assert np.allclose(out["predicted_kwh"].to_numpy(), expected.to_numpy())


def test_forecast_is_deterministic() -> None:
    hist = _history("MTR-1")
    a = forecast_meter(hist, anchor_ts=ANCHOR, meter_id="MTR-1")
    b = forecast_meter(hist, anchor_ts=ANCHOR, meter_id="MTR-1")
    pd.testing.assert_frame_equal(a, b)


def test_forecast_meters_288_per_meter() -> None:
    hist = pd.concat([_history("MTR-1"), _history("MTR-2")], ignore_index=True)
    out = forecast_meters(hist, anchor_ts=ANCHOR)
    assert list(out.columns) == list(FORECAST_COLUMNS)
    counts = out.groupby("meter_id").size()
    assert counts.to_dict() == {"MTR-1": 288, "MTR-2": 288}
    assert sorted(out["meter_id"].unique()) == ["MTR-1", "MTR-2"]


def test_empty_history_yields_empty_frame() -> None:
    empty = pd.DataFrame(columns=["meter_id", "event_ts", "active_power_w"])
    out = forecast_meters(empty, anchor_ts=ANCHOR)
    assert out.empty
    assert list(out.columns) == list(FORECAST_COLUMNS)


def test_weather_toggle_changes_forecast() -> None:
    hist = _history("MTR-1")
    with_weather = forecast_meter(hist, anchor_ts=ANCHOR, meter_id="MTR-1", use_weather=True)
    without = forecast_meter(hist, anchor_ts=ANCHOR, meter_id="MTR-1", use_weather=False)
    # The synthetic weather multiplier is bounded but non-trivial, so it must
    # actually move the forecast.
    assert not np.allclose(with_weather["predicted_w"], without["predicted_w"])


def test_synthetic_weather_multiplier_is_bounded() -> None:
    ts = pd.DatetimeIndex([ANCHOR + pd.Timedelta(seconds=STEP_SECONDS * i) for i in range(288)])
    mult = synthetic_weather_multiplier(ts, "MTR-1")
    assert np.all(mult >= 0.94) and np.all(mult <= 1.06)


def test_model_version_pinned() -> None:
    assert MODEL_VERSION == "site_forecast_seasonal_v1"
