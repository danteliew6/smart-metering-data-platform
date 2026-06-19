"""Tests for the transformer-level forecast roll-up (Spark-free reference path).

The distributed Spark aggregation in ``analytics.jobs.transformer_forecast_agg.run``
is mirrored exactly by the pure :func:`aggregate_forecasts` reference, so -- as
elsewhere in this prototype (cf. ``transformer_agg_stream`` / ``silver_stream``) --
the aggregation contract (per-(transformer, forecast_ts) sum + 288-step horizon
preservation + distinct meter_count) is unit-tested without a SparkSession.
"""

from __future__ import annotations

import pandas as pd
import pytest

from analytics.jobs.transformer_forecast_agg import (
    AGG_COLUMNS,
    GROUP_KEYS,
    aggregate_forecasts,
)

HORIZON = 288  # native 5-min 24h horizon (288 steps)
ANCHOR = pd.Timestamp("2026-06-19T00:00:00Z")


def _meter_forecast(meter_id: str, *, base_w: float) -> pd.DataFrame:
    """A full 288-step site forecast for one meter on the shared 5-min grid.

    Step k carries predicted_w = base_w + k and predicted_kwh = predicted_w / 12
    (5-min energy), so the per-step values are distinct and the expected sums are
    easy to reason about.
    """
    steps = list(range(1, HORIZON + 1))
    watts = [base_w + k for k in steps]
    return pd.DataFrame(
        {
            "meter_id": meter_id,
            "forecast_ts": [ANCHOR + pd.Timedelta(minutes=5 * (k - 1)) for k in steps],
            "horizon_step": steps,
            "predicted_w": watts,
            "predicted_kwh": [w / 12.0 for w in watts],
        }
    )


def _fixture() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Three meters: two on TX-A, one on TX-B; mapping derived from silver_interval."""
    site_forecast = pd.concat(
        [
            _meter_forecast("M1", base_w=1000.0),
            _meter_forecast("M2", base_w=2000.0),
            _meter_forecast("M3", base_w=500.0),
        ],
        ignore_index=True,
    )
    # Distinct (meter_id, transformer_id) dim -- intentionally with a duplicate row
    # for M1 to prove the reference de-dups the dim before joining (no double-count).
    meter_dim = pd.DataFrame(
        {
            "meter_id": ["M1", "M1", "M2", "M3"],
            "transformer_id": ["TX-A", "TX-A", "TX-A", "TX-B"],
        }
    )
    return site_forecast, meter_dim


def test_aggregate_forecasts_sums_per_transformer_and_step() -> None:
    site_forecast, meter_dim = _fixture()
    agg = aggregate_forecasts(site_forecast, meter_dim)

    assert list(agg.columns) == list(AGG_COLUMNS)

    # TX-A = M1 + M2 summed at each step; TX-B = M3 alone.
    tx_a = agg[agg["transformer_id"] == "TX-A"].set_index("horizon_step").sort_index()
    tx_b = agg[agg["transformer_id"] == "TX-B"].set_index("horizon_step").sort_index()

    for k in range(1, HORIZON + 1):
        # M1 step k = 1000 + k, M2 step k = 2000 + k -> sum = 3000 + 2k.
        assert tx_a.loc[k, "predicted_w"] == 3000.0 + 2 * k
        # Sum of the two meters' per-step energy (summation order is float-sensitive).
        assert tx_a.loc[k, "predicted_kwh"] == pytest.approx(
            (1000.0 + k) / 12.0 + (2000.0 + k) / 12.0
        )
        # M3 step k = 500 + k, alone on TX-B.
        assert tx_b.loc[k, "predicted_w"] == 500.0 + k


def test_aggregate_forecasts_preserves_288_step_horizon() -> None:
    site_forecast, meter_dim = _fixture()
    agg = aggregate_forecasts(site_forecast, meter_dim)

    # Every transformer keeps the full 288-step horizon (no steps collapsed/lost).
    for transformer_id in ("TX-A", "TX-B"):
        rows = agg[agg["transformer_id"] == transformer_id]
        assert len(rows) == HORIZON
        assert sorted(rows["horizon_step"]) == list(range(1, HORIZON + 1))
        # forecast_ts is 1:1 with horizon_step -> the timestamp grid is preserved too.
        assert rows["forecast_ts"].nunique() == HORIZON

    # No duplicate aggregation keys overall.
    assert not agg.duplicated(subset=list(GROUP_KEYS)).any()


def test_aggregate_forecasts_meter_count_is_distinct() -> None:
    site_forecast, meter_dim = _fixture()
    agg = aggregate_forecasts(site_forecast, meter_dim)

    # M1's duplicate dim row must NOT inflate the count: TX-A has 2 meters, TX-B 1.
    tx_a = agg[agg["transformer_id"] == "TX-A"]
    tx_b = agg[agg["transformer_id"] == "TX-B"]
    assert (tx_a["meter_count"] == 2).all()
    assert (tx_b["meter_count"] == 1).all()


def test_aggregate_forecasts_drops_unmapped_meters() -> None:
    site_forecast, meter_dim = _fixture()
    # A meter with a forecast but no transformer mapping is dropped (cannot attribute).
    orphan = _meter_forecast("M-ORPHAN", base_w=9999.0)
    with_orphan = pd.concat([site_forecast, orphan], ignore_index=True)

    agg = aggregate_forecasts(with_orphan, meter_dim)
    assert set(agg["transformer_id"]) == {"TX-A", "TX-B"}


def test_aggregate_forecasts_empty_input() -> None:
    _, meter_dim = _fixture()
    empty = pd.DataFrame(
        columns=["meter_id", "forecast_ts", "horizon_step", "predicted_w", "predicted_kwh"]
    )
    agg = aggregate_forecasts(empty, meter_dim)
    assert list(agg.columns) == list(AGG_COLUMNS)
    assert agg.empty
