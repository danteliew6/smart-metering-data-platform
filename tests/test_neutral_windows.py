"""Unit tests for the windowed neutral-integrity detector (24h / 7d / 14d / 28d).

Covers: window filtering anchored to the latest event_ts, all four windows
producing rows, and detection-events recorded only on a clean->suspect flip.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from analytics.core.neutral_integrity import (
    EVENT_SUSPECT_FLIP,
    WINDOW_DAYS,
    detect_neutral_fault_events,
    detect_neutral_integrity,
    detect_neutral_integrity_windows,
    filter_to_window,
    score_meter,
    score_one_meter,
)
from tests.fixtures_analytics import NOMINAL_V, faulted_meter_intervals, silver_row, to_frame

# Anchor every synthetic frame to a fixed instant so the tests are deterministic.
_ANCHOR = pd.Timestamp("2026-06-28T00:00:00Z")


def _multiday_meter(
    meter_id: str,
    *,
    days: int = 28,
    per_day: int = 24,
    faulted: bool = True,
    seed: int = 0,
) -> list[dict]:
    """Build hourly-cadence Silver rows spanning ``days`` ending at ``_ANCHOR``.

    Per-day density (>= MIN_POINTS within even the 24h window) guarantees every
    lookback window has enough points to fit a regression. ``faulted`` selects
    the neutral-fault signal (distorted V~I) vs a clean line.
    """
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    total = days * per_day
    for k in range(total):
        ts = _ANCHOR - pd.Timedelta(hours=(total - 1 - k))
        current = 2.0 + 3.0 * (1 + np.sin(k / per_day * 2 * np.pi)) + rng.normal(0, 0.05)
        current = max(current, 0.1)
        if faulted:
            distortion = 1.0 + 0.12 * np.sin(k / 3.0)
            voltage = NOMINAL_V * distortion + rng.normal(0, 6.0)
        else:
            voltage = NOMINAL_V - 0.5 * current + rng.normal(0, 0.05)
        rows.append(
            silver_row(
                meter_id=meter_id,
                event_ts=ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
                voltage_phase=[voltage],
                current_phase=[current],
                active_power_w=voltage * current,
            )
        )
    return rows


def test_filter_to_window_selects_last_n_days() -> None:
    df = pd.DataFrame(_multiday_meter("MTR-A", days=28, per_day=24))

    full = filter_to_window(df, 28)
    assert len(full) == len(df)  # 28d covers the whole 28-day frame

    # Each shorter window is a strict subset, anchored to the latest event_ts.
    counts = {w: len(filter_to_window(df, w)) for w in WINDOW_DAYS}
    assert counts[1] < counts[7] < counts[14] < counts[28]

    # The 24h window spans at most one day of timestamps.
    last_day = filter_to_window(df, 1)
    ts = pd.to_datetime(last_day["event_ts"], utc=True)
    assert ts.max() == _ANCHOR
    assert (ts.max() - ts.min()) <= pd.Timedelta(days=1)


def test_four_windows_produce_rows() -> None:
    df = pd.DataFrame(_multiday_meter("MTR-FAULT", faulted=True, seed=3))
    out = detect_neutral_integrity_windows(df)

    assert set(out["window_days"]) == set(WINDOW_DAYS)
    # One meter -> exactly one row per window.
    assert len(out) == len(WINDOW_DAYS)
    # The seeded fault is flagged in every window.
    assert out["is_suspect"].all()
    assert set(out.columns) >= {
        "meter_id",
        "window_days",
        "slope",
        "intercept",
        "r_squared",
        "fault_score",
        "is_suspect",
    }


def test_score_one_meter_runs_per_meter() -> None:
    # score_one_meter is the unit that runs inside the job's per-meter
    # applyInPandas: it consumes ONE meter's frame (never the fleet) and returns
    # exactly one diagnostics row, matching the underlying score_meter.
    frame = to_frame(faulted_meter_intervals("MTR-1", seed=2))
    out = score_one_meter(frame)
    assert len(out) == 1
    assert list(out.columns) == [
        "meter_id",
        "slope",
        "intercept",
        "r_squared",
        "fault_score",
        "is_suspect",
    ]
    row = out.iloc[0]
    assert row["meter_id"] == "MTR-1"

    ref = score_meter(
        "MTR-1",
        frame["voltage_v_avg"].to_numpy(),
        frame["current_a_avg"].to_numpy(),
    )
    assert bool(row["is_suspect"]) is ref.is_suspect
    assert float(row["fault_score"]) == ref.fault_score


def test_windowed_reference_matches_per_meter_scoring() -> None:
    # The windowed reference (which the distributed applyInPandas mirrors) must
    # equal per-window, per-meter score_one_meter — proving the result is built
    # one meter at a time, not from a fleet-wide collect.
    df = pd.DataFrame(
        _multiday_meter("MTR-A", faulted=True, seed=1)
        + _multiday_meter("MTR-B", faulted=False, seed=2)
    )
    out = detect_neutral_integrity_windows(df, windows=(7,))
    expected = {}
    windowed = filter_to_window(df, 7)
    for meter_id, grp in windowed.groupby("meter_id"):
        expected[meter_id] = bool(score_one_meter(grp).iloc[0]["is_suspect"])
    got = dict(zip(out["meter_id"], out["is_suspect"].astype(bool), strict=True))
    assert got == expected


def test_windowed_reference_matches_whole_frame_detector() -> None:
    # A single-window run with a window covering all data must equal the
    # existing whole-table detect_neutral_integrity verdicts (regression reuse).
    df = pd.DataFrame(_multiday_meter("MTR-A", faulted=True, seed=3))
    full = detect_neutral_integrity(df[["meter_id", "voltage_v_avg", "current_a_avg"]])
    out = detect_neutral_integrity_windows(df, windows=(28,))
    assert bool(out.iloc[0]["is_suspect"]) is bool(full.iloc[0]["is_suspect"])
    assert float(out.iloc[0]["fault_score"]) == float(full.iloc[0]["fault_score"])


def test_windows_empty_frame() -> None:
    out = detect_neutral_integrity_windows(
        pd.DataFrame(columns=["meter_id", "event_ts", "voltage_v_avg", "current_a_avg"])
    )
    assert out.empty


def test_detection_events_recorded_on_suspect_flip() -> None:
    # Previous snapshot: the meter was clean (not suspect) in the 7d window.
    previous = pd.DataFrame(
        [
            {
                "meter_id": "MTR-FLIP",
                "window_days": 7,
                "slope": -0.5,
                "intercept": 230.0,
                "r_squared": 0.99,
                "fault_score": 0.2,
                "is_suspect": False,
            }
        ]
    )
    # Current snapshot: the same meter is now suspect in the 7d window.
    current = pd.DataFrame(
        [
            {
                "meter_id": "MTR-FLIP",
                "window_days": 7,
                "slope": 0.1,
                "intercept": 231.0,
                "r_squared": 0.3,
                "fault_score": 2.5,
                "is_suspect": True,
            }
        ]
    )

    events = detect_neutral_fault_events(current, previous)
    assert len(events) == 1
    row = events.iloc[0]
    assert row["meter_id"] == "MTR-FLIP"
    assert int(row["window_days"]) == 7
    assert row["event_type"] == EVENT_SUSPECT_FLIP
    assert float(row["fault_score"]) == 2.5
    # previous_fault_score carries the prior (non-suspect) score.
    assert float(row["previous_fault_score"]) == 0.2


def test_no_event_when_already_suspect() -> None:
    # Already suspect in the previous snapshot -> no duplicate event (idempotent).
    prev = pd.DataFrame(
        [{"meter_id": "M", "window_days": 7, "fault_score": 2.0, "is_suspect": True}]
    )
    curr = pd.DataFrame(
        [
            {
                "meter_id": "M",
                "window_days": 7,
                "slope": 0.1,
                "intercept": 231.0,
                "r_squared": 0.3,
                "fault_score": 2.6,
                "is_suspect": True,
            }
        ]
    )
    assert detect_neutral_fault_events(curr, prev).empty


def test_first_run_flags_all_current_suspects() -> None:
    # No previous snapshot -> every currently-suspect (meter, window) is fresh.
    df = pd.DataFrame(_multiday_meter("MTR-FAULT", faulted=True, seed=5))
    current = detect_neutral_integrity_windows(df)
    events = detect_neutral_fault_events(current, None)
    assert len(events) == len(WINDOW_DAYS)
    assert (events["event_type"] == EVENT_SUSPECT_FLIP).all()
