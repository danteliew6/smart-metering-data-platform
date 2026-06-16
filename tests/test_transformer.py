"""Unit tests for analytics.core.transformer (load roll-up + flags)."""

from __future__ import annotations

import math

import pandas as pd

from analytics.core.transformer import (
    GOLD_TRANSFORMER_LOAD_COLUMNS,
    aggregate_transformers,
    estimate_rating_kva,
    phase_imbalance,
)
from tests.fixtures_analytics import (
    healthy_meter_intervals,
    imbalanced_three_phase_intervals,
    to_frame,
)


def test_phase_imbalance_balanced_is_zero() -> None:
    assert phase_imbalance([10.0, 10.0, 10.0]) == 0.0


def test_phase_imbalance_single_phase_is_zero() -> None:
    assert phase_imbalance([10.0]) == 0.0


def test_phase_imbalance_detects_skew() -> None:
    # mean = 50/3 ~ 16.67; max dev = 30 - 16.67 = 13.33 => ratio ~ 0.8
    ratio = phase_imbalance([30.0, 10.0, 10.0])
    assert math.isclose(ratio, (30 - 50 / 3) / (50 / 3), rel_tol=1e-9)
    assert ratio > 0.2


def test_aggregate_sums_load_across_meters() -> None:
    rows = healthy_meter_intervals(
        "MTR-A", n=8, seed=1, transformer_id="TX-0001"
    ) + healthy_meter_intervals("MTR-B", n=8, seed=2, transformer_id="TX-0001")
    out = aggregate_transformers(to_frame(rows))
    assert list(out.columns) == list(GOLD_TRANSFORMER_LOAD_COLUMNS)
    # Two meters on one transformer, 8 timestamps => 8 aggregated rows.
    assert len(out) == 8
    assert (out["n_meters"] == 2).all()
    assert (out["transformer_id"] == "TX-0001").all()


def test_overload_flag_against_explicit_rating() -> None:
    rows = healthy_meter_intervals("MTR-A", n=8, seed=1, transformer_id="TX-0001")
    df = to_frame(rows)
    peak_va = df["apparent_power_va"].max()
    # Set a tiny nameplate so the transformer is clearly overloaded.
    tiny_rating = peak_va / 1000.0 * 0.1
    out = aggregate_transformers(df, ratings_kva={"TX-0001": tiny_rating})
    assert out["is_overloaded"].any()
    # And a generous nameplate clears it.
    out2 = aggregate_transformers(df, ratings_kva={"TX-0001": peak_va / 1000.0 * 100})
    assert not out2["is_overloaded"].any()


def test_imbalance_flag() -> None:
    rows = imbalanced_three_phase_intervals("MTR-3P", n=6, transformer_id="TX-0004")
    out = aggregate_transformers(to_frame(rows))
    assert out["is_imbalanced"].all()
    assert (out["phase_imbalance_pct"] > 20.0).all()


def test_estimate_rating_uses_peak_with_headroom() -> None:
    s = pd.Series([1000.0, 2000.0, 1500.0])
    rating = estimate_rating_kva(s)
    assert math.isclose(rating, 2.0 * 1.25, rel_tol=1e-9)


def test_empty_frame_returns_empty_contract_columns() -> None:
    out = aggregate_transformers(pd.DataFrame(columns=["transformer_id"]))
    assert list(out.columns) == list(GOLD_TRANSFORMER_LOAD_COLUMNS)
    assert out.empty


def test_net_active_power_signed_offsets_export() -> None:
    # An importing and an exporting meter on the same transformer/timestamp:
    # total active power should net them (signed sum).
    from tests.fixtures_analytics import silver_row

    rows = [
        silver_row(
            meter_id="MTR-IMP",
            event_ts="2026-06-16T00:00:00Z",
            voltage_phase=[230.0],
            current_phase=[5.0],
            active_power_w=1000.0,
            transformer_id="TX-0001",
        ),
        silver_row(
            meter_id="MTR-EXP",
            event_ts="2026-06-16T00:00:00Z",
            voltage_phase=[230.0],
            current_phase=[5.0],
            active_power_w=-400.0,
            transformer_id="TX-0001",
        ),
    ]
    out = aggregate_transformers(to_frame(rows))
    assert len(out) == 1
    assert math.isclose(float(out.iloc[0]["total_active_power_w"]), 600.0, rel_tol=1e-9)
