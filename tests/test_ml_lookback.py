"""Unit tests for the 48h / 576-read lookback in analytics.ml.features.

EV/PV detection is a daily job that should only look at each meter's recent
behaviour, so :func:`analytics.ml.features.build_features` now defaults to the
last :data:`~analytics.ml.features.LOOKBACK_READS` (== 576 == 48h at 5-min
cadence) reads per meter. These tests pin:

* the window keeps exactly the most-recent ``lookback_reads`` reads, ordered by
  ``event_ts`` (not by input row order);
* meters with fewer than ``lookback_reads`` reads keep their whole series (no
  padding, no error);
* the windowing can be disabled (full history) via ``lookback_reads=None``.
"""

from __future__ import annotations

import datetime as dt

from analytics.ml.features import (
    LOOKBACK_READS,
    build_features,
    lookback_window,
    meter_features,
)
from tests.fixtures_analytics import silver_row, to_frame

# A clear "recent" signal (flat residential, no bursts) vs a clear "old" signal
# (huge EV-style bursts) so a feature read off the wrong window is unmistakable.
_RECENT_POWER_W = 1000.0
_OLD_POWER_W = 50000.0
_EPOCH = dt.datetime(2026, 6, 1, 0, 0, 0)


def _ts(i: int) -> str:
    """ISO-8601 timestamp for the i-th 5-minute interval (sortable as a string)."""
    return (_EPOCH + dt.timedelta(minutes=5 * i)).isoformat()


def _series(meter_id: str, n: int, *, active_power_w: float, start: int = 0) -> list[dict]:
    rows = []
    for i in range(start, start + n):
        current = active_power_w / 230.0
        rows.append(
            silver_row(
                meter_id=meter_id,
                event_ts=_ts(i),
                voltage_phase=[230.0],
                current_phase=[current],
                active_power_w=active_power_w,
                energy_import_wh=active_power_w * 0.25,
            )
        )
    return rows


def test_window_keeps_only_most_recent_576_reads() -> None:
    # 124 OLD high-burst reads, then 576 RECENT flat reads (700 total).
    old = _series("MTR-LB", 124, active_power_w=_OLD_POWER_W, start=0)
    recent = _series("MTR-LB", LOOKBACK_READS, active_power_w=_RECENT_POWER_W, start=124)
    feats = build_features(to_frame(old + recent))
    row = feats.set_index("meter_id").loc["MTR-LB"]
    # Only the recent 576 reads survive the window.
    assert row["n_intervals"] == float(LOOKBACK_READS)
    # ...so the old bursts are gone: max power is the recent flat level.
    assert row["power_max_w"] == _RECENT_POWER_W
    assert row["n_bursts"] == 0.0


def test_window_orders_by_event_ts_not_input_order() -> None:
    # Same data, but rows handed in newest-first (scrambled vs chronological): the
    # window must still select the recent-by-time tail, not the first 576 rows.
    old = _series("MTR-LB", 124, active_power_w=_OLD_POWER_W, start=0)
    recent = _series("MTR-LB", LOOKBACK_READS, active_power_w=_RECENT_POWER_W, start=124)
    scrambled = list(reversed(old + recent))
    feats = build_features(to_frame(scrambled))
    row = feats.set_index("meter_id").loc["MTR-LB"]
    assert row["n_intervals"] == float(LOOKBACK_READS)
    assert row["power_max_w"] == _RECENT_POWER_W


def test_disabling_lookback_uses_full_history() -> None:
    old = _series("MTR-LB", 124, active_power_w=_OLD_POWER_W, start=0)
    recent = _series("MTR-LB", LOOKBACK_READS, active_power_w=_RECENT_POWER_W, start=124)
    feats = build_features(to_frame(old + recent), lookback_reads=None)
    row = feats.set_index("meter_id").loc["MTR-LB"]
    # Full history: all 700 reads, and the old bursts reappear in power_max.
    assert row["n_intervals"] == 700.0
    assert row["power_max_w"] == _OLD_POWER_W


def test_meter_with_fewer_than_576_reads_keeps_all() -> None:
    rows = _series("MTR-SHORT", 100, active_power_w=_RECENT_POWER_W)
    feats = build_features(to_frame(rows))
    row = feats.set_index("meter_id").loc["MTR-SHORT"]
    # Fewer than the window -> the whole series is used, no padding, no error.
    assert row["n_intervals"] == 100.0


def test_lookback_window_helper_returns_recent_tail() -> None:
    rows = _series("MTR-LB", 700, active_power_w=_RECENT_POWER_W)
    frame = to_frame(rows)
    windowed = lookback_window(frame, lookback_reads=576)
    assert len(windowed) == 576
    # The tail is the most-recent-by-time slice.
    assert windowed["event_ts"].tolist() == [_ts(i) for i in range(124, 700)]


def test_lookback_window_helper_handles_missing_ts_column() -> None:
    rows = _series("MTR-LB", 700, active_power_w=_RECENT_POWER_W)
    frame = to_frame(rows).drop(columns=["event_ts"])
    # No event_ts -> falls back to the trailing rows in existing order (no error).
    windowed = lookback_window(frame, lookback_reads=576)
    assert len(windowed) == 576


def test_default_lookback_is_576() -> None:
    assert LOOKBACK_READS == 576


def test_meter_features_n_intervals_matches_window_length() -> None:
    # meter_features is the per-meter primitive build_features calls on the window.
    feats = meter_features(
        [_RECENT_POWER_W] * 576,
        [0.0] * 576,
        [_RECENT_POWER_W / 230.0] * 576,
        meter_id="MTR-LB",
    )
    assert feats["n_intervals"] == 576.0
