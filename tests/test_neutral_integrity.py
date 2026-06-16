"""Unit tests for analytics.core.neutral_integrity (V~I regression)."""

from __future__ import annotations

import numpy as np

from analytics.core.neutral_integrity import (
    MIN_POINTS,
    detect_neutral_integrity,
    score_meter,
)
from tests.fixtures_analytics import (
    faulted_meter_intervals,
    healthy_meter_intervals,
    to_frame,
)


def test_healthy_meter_scores_below_threshold() -> None:
    rows = healthy_meter_intervals("MTR-000000001", seed=10)
    df = to_frame(rows)
    res = score_meter(
        "MTR-000000001",
        df["voltage_v_avg"].to_numpy(),
        df["current_a_avg"].to_numpy(),
    )
    assert res.is_suspect is False
    assert res.r_squared > 0.9
    assert res.fault_score < 1.0


def test_faulted_meter_flagged() -> None:
    rows = faulted_meter_intervals("MTR-000000002", seed=11)
    df = to_frame(rows)
    res = score_meter(
        "MTR-000000002",
        df["voltage_v_avg"].to_numpy(),
        df["current_a_avg"].to_numpy(),
    )
    assert res.is_suspect is True
    assert res.fault_score >= 1.0


def test_healthy_vs_faulted_separation() -> None:
    healthy = score_meter(
        "h",
        to_frame(healthy_meter_intervals("h", seed=1))["voltage_v_avg"].to_numpy(),
        to_frame(healthy_meter_intervals("h", seed=1))["current_a_avg"].to_numpy(),
    )
    faulted = score_meter(
        "f",
        to_frame(faulted_meter_intervals("f", seed=2))["voltage_v_avg"].to_numpy(),
        to_frame(faulted_meter_intervals("f", seed=2))["current_a_avg"].to_numpy(),
    )
    # The fault score must clearly separate the two populations.
    assert faulted.fault_score > healthy.fault_score * 3


def test_too_few_points_is_benign() -> None:
    v = np.full(MIN_POINTS - 1, 230.0)
    i = np.linspace(1, 5, MIN_POINTS - 1)
    res = score_meter("short", v, i)
    assert res.is_suspect is False
    assert res.fault_score == 0.0
    assert res.n_points == MIN_POINTS - 1


def test_detect_over_frame_one_row_per_meter() -> None:
    rows = healthy_meter_intervals("MTR-A", seed=1) + faulted_meter_intervals("MTR-B", seed=2)
    out = detect_neutral_integrity(to_frame(rows))
    assert set(out["meter_id"]) == {"MTR-A", "MTR-B"}
    verdict = dict(zip(out["meter_id"], out["is_suspect"], strict=True))
    assert verdict["MTR-A"] is False or not bool(verdict["MTR-A"])
    assert bool(verdict["MTR-B"]) is True


def test_detect_empty_frame() -> None:
    import pandas as pd

    out = detect_neutral_integrity(
        pd.DataFrame(columns=["meter_id", "voltage_v_avg", "current_a_avg"])
    )
    assert out.empty
