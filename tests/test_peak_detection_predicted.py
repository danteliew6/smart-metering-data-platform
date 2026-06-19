"""Tests for the daily PREDICTED peak detection (Spark-free reference path).

The distributed Spark window in ``analytics.jobs.peak_detection_predicted.run`` is
mirrored exactly by the pure :func:`compute_transformer_peaks` /
:func:`compute_feeder_peaks` references, so -- as elsewhere in this prototype (cf.
``transformer_forecast_agg`` / ``peak_detection_actual_stream``) -- the
peak-selection contract (per-transformer max over the horizon + the exact
forecast_ts/horizon_step it occurs at; coincident feeder rollup) is unit-tested
without a SparkSession.
"""

from __future__ import annotations

import pandas as pd
import pytest

from analytics.jobs.peak_detection_predicted import (
    PEAK_PREDICTED_COLUMNS,
    PEAK_PREDICTED_FEEDER_COLUMNS,
    compute_feeder_peaks,
    compute_transformer_peaks,
)

HORIZON = 288  # native 5-min 24h horizon (288 steps)
ANCHOR = pd.Timestamp("2026-06-19T00:00:00Z")
NOW = "2026-06-19T05:40:00Z"


def _ts(step: int) -> pd.Timestamp:
    """forecast_ts for horizon_step ``step`` on the shared 5-min grid (1-indexed)."""
    return ANCHOR + pd.Timedelta(minutes=5 * (step - 1))


def _transformer_curve(transformer_id: str, *, peak_step: int, peak_w: float) -> pd.DataFrame:
    """A full 288-step transformer forecast curve with a single distinct peak.

    Every step's predicted_w is base (100) + horizon_step EXCEPT ``peak_step``,
    which is set to ``peak_w`` (chosen > any base+step) so the peak is unambiguous
    and lands exactly at ``peak_step`` / its forecast_ts. predicted_kwh = w / 12
    (5-min energy).
    """
    steps = list(range(1, HORIZON + 1))
    watts = [(peak_w if k == peak_step else 100.0 + k) for k in steps]
    return pd.DataFrame(
        {
            "transformer_id": transformer_id,
            "forecast_ts": [_ts(k) for k in steps],
            "horizon_step": steps,
            "predicted_w": watts,
            "predicted_kwh": [w / 12.0 for w in watts],
            "meter_count": 5,
            "generated_at": ANCHOR,
        }
    )


def _fixture() -> pd.DataFrame:
    """Two transformers with peaks at different, known steps."""
    return pd.concat(
        [
            _transformer_curve("TX-0001", peak_step=120, peak_w=9000.0),
            _transformer_curve("TX-0002", peak_step=42, peak_w=5000.0),
        ],
        ignore_index=True,
    )


def test_transformer_peak_is_max_over_horizon_with_correct_ts() -> None:
    peaks = compute_transformer_peaks(_fixture(), now=NOW)

    assert list(peaks.columns) == list(PEAK_PREDICTED_COLUMNS)
    # One predicted-peak row per transformer.
    assert sorted(peaks["transformer_id"]) == ["TX-0001", "TX-0002"]

    by_tx = peaks.set_index("transformer_id")

    # TX-0001: peak = max predicted_w over the 288 steps, at step 120 / its ts.
    assert by_tx.loc["TX-0001", "predicted_peak_w"] == 9000.0
    assert by_tx.loc["TX-0001", "peak_horizon_step"] == 120
    assert by_tx.loc["TX-0001", "peak_forecast_ts"] == _ts(120)
    assert by_tx.loc["TX-0001", "predicted_peak_kwh"] == pytest.approx(9000.0 / 12.0)

    # TX-0002: peak at step 42.
    assert by_tx.loc["TX-0002", "predicted_peak_w"] == 5000.0
    assert by_tx.loc["TX-0002", "peak_horizon_step"] == 42
    assert by_tx.loc["TX-0002", "peak_forecast_ts"] == _ts(42)

    # generated_at is this job's stamp, not the upstream forecast's generated_at.
    assert (peaks["generated_at"] == NOW).all()


def test_transformer_peak_matches_brute_force_argmax() -> None:
    forecast_agg = _fixture()
    peaks = compute_transformer_peaks(forecast_agg, now=NOW).set_index("transformer_id")

    # Independent check: the reference must agree with a plain per-transformer argmax.
    for tx, grp in forecast_agg.groupby("transformer_id"):
        top = grp.loc[grp["predicted_w"].idxmax()]
        assert peaks.loc[tx, "predicted_peak_w"] == top["predicted_w"]
        assert peaks.loc[tx, "peak_forecast_ts"] == top["forecast_ts"]
        assert peaks.loc[tx, "peak_horizon_step"] == top["horizon_step"]


def test_transformer_peak_tie_breaks_to_earliest_step() -> None:
    # Two steps tie on the max predicted_w; the peak must be the EARLIER step,
    # mirroring the Spark window's orderBy(predicted_w desc, horizon_step asc).
    curve = _transformer_curve("TX-TIE", peak_step=200, peak_w=7000.0)
    curve.loc[curve["horizon_step"] == 50, "predicted_w"] = 7000.0
    peaks = compute_transformer_peaks(curve, now=NOW).set_index("transformer_id")
    assert peaks.loc["TX-TIE", "peak_horizon_step"] == 50
    assert peaks.loc["TX-TIE", "peak_forecast_ts"] == _ts(50)


def test_transformer_peak_empty_input() -> None:
    empty = pd.DataFrame(columns=list(_fixture().columns))
    peaks = compute_transformer_peaks(empty, now=NOW)
    assert list(peaks.columns) == list(PEAK_PREDICTED_COLUMNS)
    assert peaks.empty


def _transformer_dim() -> pd.DataFrame:
    """Both transformers sit on the same feeder (so the feeder peak is coincident)."""
    return pd.DataFrame(
        {
            "transformer_id": ["TX-0001", "TX-0002", "TX-0001"],  # dup row to prove de-dup
            "feeder_id": ["FDR-001", "FDR-001", "FDR-001"],
            "substation_id": ["SS-001", "SS-001", "SS-001"],
            "region_id": ["R01", "R01", "R01"],
        }
    )


def test_feeder_peak_is_coincident_sum_over_transformers() -> None:
    forecast_agg = _fixture()
    feeder = compute_feeder_peaks(forecast_agg, _transformer_dim(), now=NOW)

    assert list(feeder.columns) == list(PEAK_PREDICTED_FEEDER_COLUMNS)
    assert len(feeder) == 1
    row = feeder.iloc[0]

    # Coincident feeder curve = sum across the two transformers at each step. The
    # peak is the step whose summed predicted_w is greatest. Brute-force it.
    curve = forecast_agg.groupby("horizon_step")["predicted_w"].sum()
    best_step = int(curve.idxmax())

    assert row["feeder_id"] == "FDR-001"
    assert row["substation_id"] == "SS-001"
    assert row["region_id"] == "R01"
    assert row["peak_horizon_step"] == best_step
    assert row["peak_forecast_ts"] == _ts(best_step)
    assert row["predicted_peak_w"] == pytest.approx(curve.loc[best_step])
    # Both transformers contribute; the duplicate dim row must not inflate the count.
    assert row["transformer_count"] == 2


def test_feeder_peak_drops_unmapped_transformers() -> None:
    forecast_agg = _fixture()
    # Only TX-0002 has a feeder mapping -> the feeder peak is TX-0002's alone.
    dim = pd.DataFrame(
        {
            "transformer_id": ["TX-0002"],
            "feeder_id": ["FDR-009"],
            "substation_id": ["SS-009"],
            "region_id": ["R09"],
        }
    )
    feeder = compute_feeder_peaks(forecast_agg, dim, now=NOW)
    assert set(feeder["feeder_id"]) == {"FDR-009"}
    row = feeder.iloc[0]
    assert row["predicted_peak_w"] == 5000.0
    assert row["peak_horizon_step"] == 42
    assert row["transformer_count"] == 1


def test_feeder_peak_empty_input() -> None:
    empty = pd.DataFrame(columns=list(_fixture().columns))
    feeder = compute_feeder_peaks(empty, _transformer_dim(), now=NOW)
    assert list(feeder.columns) == list(PEAK_PREDICTED_FEEDER_COLUMNS)
    assert feeder.empty
