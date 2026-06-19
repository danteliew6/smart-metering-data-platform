"""Tests for the daily Health Monitoring — Transformer Overload (Spark-free reference).

The distributed Spark ``groupBy`` in ``analytics.jobs.health_transformer_overload.run``
is mirrored exactly by the pure :func:`rolling_transformer_health` reference, so — as
elsewhere in this prototype (cf. ``peak_detection_predicted`` /
``transformer_forecast_agg``) — the rolling-24h aggregation + persistence-flag contract
(window filtering, % intervals overloaded, max/avg load, hours overloaded, the
persistence flag, and the configurable thresholds) is unit-tested without a SparkSession.
"""

from __future__ import annotations

import pandas as pd
import pytest

from analytics.core.transformer import DEFAULT_OVERLOAD_FRACTION
from analytics.jobs.health_transformer_overload import (
    GOLD_TRANSFORMER_HEALTH_COLUMNS,
    rolling_transformer_health,
)

ANCHOR = pd.Timestamp("2026-06-19T00:00:00Z")
NOW = "2026-06-19T00:05:00Z"


def _ts(minutes: int) -> str:
    """ISO-8601 event_ts ``minutes`` after the anchor, on the 5-min grid."""
    return (ANCHOR + pd.Timedelta(minutes=minutes)).strftime("%Y-%m-%dT%H:%M:%SZ")


def _frame(rows: list[tuple[str, str, float]]) -> pd.DataFrame:
    """Build a (transformer_id, event_ts, load_factor) source frame."""
    return pd.DataFrame(rows, columns=["transformer_id", "event_ts", "load_factor"])


def _by_tx(df: pd.DataFrame) -> dict[str, pd.Series]:
    return {r["transformer_id"]: r for _, r in df.iterrows()}


def test_output_columns_are_the_gold_contract() -> None:
    out = rolling_transformer_health(
        _frame([("TX-1", _ts(0), 0.9), ("TX-1", _ts(5), 0.5)]),
        computed_at=NOW,
    )
    assert list(out.columns) == list(GOLD_TRANSFORMER_HEALTH_COLUMNS)


def test_pct_and_persistence_flag_on_a_known_window() -> None:
    # TX-A: 3 of 4 intervals overloaded (>= 0.80) -> 75% >= 0.5 -> persistent.
    # TX-B: 1 of 4 intervals overloaded -> 25% < 0.5 -> not persistent.
    rows = [
        ("TX-A", _ts(0), 0.95),
        ("TX-A", _ts(5), 0.85),
        ("TX-A", _ts(10), 0.81),
        ("TX-A", _ts(15), 0.40),
        ("TX-B", _ts(0), 0.90),
        ("TX-B", _ts(5), 0.30),
        ("TX-B", _ts(10), 0.20),
        ("TX-B", _ts(15), 0.10),
    ]
    out = rolling_transformer_health(_frame(rows), window_end=_ts(15), computed_at=NOW)
    by = _by_tx(out)

    assert by["TX-A"]["pct_intervals_overloaded"] == 0.75
    assert bool(by["TX-A"]["is_persistently_overloaded"]) is True
    assert by["TX-B"]["pct_intervals_overloaded"] == 0.25
    assert bool(by["TX-B"]["is_persistently_overloaded"]) is False
    # window_end / computed_at carried as expected.
    assert by["TX-A"]["window_end"] == _ts(15)
    assert (out["computed_at"] == NOW).all()


def test_max_avg_and_hours_overloaded() -> None:
    rows = [
        ("TX-A", _ts(0), 1.0),
        ("TX-A", _ts(5), 0.85),
        ("TX-A", _ts(10), 0.50),
        ("TX-A", _ts(15), 0.25),
    ]
    # 2 of 4 intervals overloaded (>= 0.80); 5-min cadence -> 2 * 5/60 hours.
    out = rolling_transformer_health(
        _frame(rows), window_end=_ts(15), interval_minutes=5.0, computed_at=NOW
    )
    row = _by_tx(out)["TX-A"]
    assert row["max_load_factor"] == 1.0
    assert row["avg_load_factor"] == pytest.approx(0.65)
    assert row["pct_intervals_overloaded"] == 0.5
    assert row["hours_overloaded"] == pytest.approx(2 * 5.0 / 60.0)


def test_rolling_window_excludes_rows_older_than_window_hours() -> None:
    # One interval inside the 24h window and one 25h before the end -> excluded.
    end = _ts(24 * 60)  # 24h after anchor
    rows = [
        ("TX-A", _ts(24 * 60), 0.95),  # at the window end (included)
        ("TX-A", _ts(23 * 60), 0.95),  # 1h before end (included)
        ("TX-A", _ts(0), 0.10),  # 24h before end == window_start (EXCLUDED, half-open)
        ("TX-A", _ts(-60), 0.10),  # 25h before end (excluded)
    ]
    out = rolling_transformer_health(
        _frame(rows), window_end=end, window_hours=24.0, computed_at=NOW
    )
    row = _by_tx(out)["TX-A"]
    # Only the two in-window intervals counted, both overloaded -> 100%.
    assert row["pct_intervals_overloaded"] == 1.0


def test_window_end_defaults_to_latest_event_ts() -> None:
    rows = [
        ("TX-A", _ts(0), 0.95),
        ("TX-A", _ts(30), 0.95),
        ("TX-A", _ts(60), 0.95),
    ]
    out = rolling_transformer_health(_frame(rows), computed_at=NOW)
    assert _by_tx(out)["TX-A"]["window_end"] == _ts(60)


def test_overload_fraction_is_configurable() -> None:
    rows = [
        ("TX-A", _ts(0), 0.70),
        ("TX-A", _ts(5), 0.65),
        ("TX-A", _ts(10), 0.50),
        ("TX-A", _ts(15), 0.40),
    ]
    # Default 0.80 threshold -> nothing overloaded.
    default_out = rolling_transformer_health(_frame(rows), window_end=_ts(15), computed_at=NOW)
    assert _by_tx(default_out)["TX-A"]["pct_intervals_overloaded"] == 0.0
    # Lowered threshold 0.60 -> 2 of 4 overloaded.
    lowered = rolling_transformer_health(
        _frame(rows), window_end=_ts(15), overload_fraction=0.60, computed_at=NOW
    )
    assert _by_tx(lowered)["TX-A"]["pct_intervals_overloaded"] == 0.5


def test_persist_fraction_is_configurable() -> None:
    # 2 of 4 overloaded -> 50%. Persistence flips on the persist_fraction threshold.
    rows = [
        ("TX-A", _ts(0), 0.95),
        ("TX-A", _ts(5), 0.90),
        ("TX-A", _ts(10), 0.40),
        ("TX-A", _ts(15), 0.30),
    ]
    strict = rolling_transformer_health(
        _frame(rows), window_end=_ts(15), persist_fraction=0.75, computed_at=NOW
    )
    assert bool(_by_tx(strict)["TX-A"]["is_persistently_overloaded"]) is False
    lenient = rolling_transformer_health(
        _frame(rows), window_end=_ts(15), persist_fraction=0.50, computed_at=NOW
    )
    assert bool(_by_tx(lenient)["TX-A"]["is_persistently_overloaded"]) is True


def test_default_overload_fraction_matches_core_constant() -> None:
    # load_factor exactly at the core default is overloaded (>=), just below is not.
    rows = [
        ("TX-A", _ts(0), DEFAULT_OVERLOAD_FRACTION),
        ("TX-A", _ts(5), DEFAULT_OVERLOAD_FRACTION - 0.01),
    ]
    out = rolling_transformer_health(_frame(rows), window_end=_ts(5), computed_at=NOW)
    assert _by_tx(out)["TX-A"]["pct_intervals_overloaded"] == 0.5


def test_empty_input_returns_empty_contract_frame() -> None:
    out = rolling_transformer_health(
        pd.DataFrame(columns=["transformer_id", "event_ts", "load_factor"]),
        computed_at=NOW,
    )
    assert out.empty
    assert list(out.columns) == list(GOLD_TRANSFORMER_HEALTH_COLUMNS)
