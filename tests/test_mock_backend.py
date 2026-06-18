"""Tests for the mock data backend — schema conformance + signal presence."""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from app.data import schemas
from app.data.base import FleetSummary
from tests.conftest_app import make_backend


@pytest.fixture(scope="module")
def backend():  # type: ignore[no-untyped-def]
    return make_backend()


def _assert_schema(df: pd.DataFrame, spec: dict[str, str]) -> None:
    assert list(df.columns) == list(spec.keys())
    for col, dtype in spec.items():
        assert str(df[col].dtype) == dtype, f"{col}: {df[col].dtype} != {dtype}"


def test_meter_dim_schema(backend) -> None:  # type: ignore[no-untyped-def]
    _assert_schema(backend.meter_dim(), schemas.SILVER_METER_DIM)


def test_neutral_integrity_schema(backend) -> None:  # type: ignore[no-untyped-def]
    _assert_schema(backend.neutral_integrity(), schemas.GOLD_NEUTRAL_INTEGRITY)


def test_transformer_load_schema(backend) -> None:  # type: ignore[no-untyped-def]
    _assert_schema(backend.transformer_load(), schemas.GOLD_TRANSFORMER_LOAD)


def test_ev_pv_schema(backend) -> None:  # type: ignore[no-untyped-def]
    _assert_schema(backend.ev_pv_detection(), schemas.GOLD_EV_PV_DETECTION)


def test_grid_topology_schema(backend) -> None:  # type: ignore[no-untyped-def]
    _assert_schema(backend.grid_topology(), schemas.GOLD_GRID_TOPOLOGY)


def test_ev_pv_predictions_schema(backend) -> None:  # type: ignore[no-untyped-def]
    _assert_schema(backend.ev_pv_predictions(), schemas.GOLD_EV_PV_PREDICTIONS)


def test_cost_attribution_daily_schema(backend) -> None:  # type: ignore[no-untyped-def]
    _assert_schema(backend.cost_attribution_daily(), schemas.GOLD_COST_ATTRIBUTION_DAILY)


def test_ev_pv_predictions_align_with_detection(backend) -> None:  # type: ignore[no-untyped-def]
    # One prediction row per classified meter; meter set matches the rule frame.
    rule = backend.ev_pv_detection()
    preds = backend.ev_pv_predictions()
    assert len(preds) == len(rule)
    assert set(preds["meter_id"]) == set(rule["meter_id"])
    # Probabilities are valid and pred_is_* is the 0.5 threshold of the proba.
    assert preds["ev_proba"].between(0.0, 1.0).all()
    assert preds["pv_proba"].between(0.0, 1.0).all()
    assert (preds["pred_is_ev"].fillna(False) == (preds["ev_proba"] >= 0.5)).all()
    assert (preds["pred_is_pv"].fillna(False) == (preds["pv_proba"] >= 0.5)).all()
    # A single fake model version is stamped on every row.
    assert preds["model_version"].nunique() == 1


def test_ev_pv_predictions_deterministic() -> None:
    a = make_backend().ev_pv_predictions()
    b = make_backend().ev_pv_predictions()
    pd.testing.assert_frame_equal(a, b)


def test_cost_attribution_daily_use_cases_and_total(backend) -> None:  # type: ignore[no-untyped-def]
    snap = backend.cost_attribution_daily()
    # The canonical use_case set (4 built use-cases + 5 platform/overhead tags).
    assert set(snap["use_case"]) == {
        "neutral_integrity",
        "transformer_aggregation",
        "ev_pv_detection",
        "grid_topology_mapping",
        "realtime_ingestion",
        "_silver_etl",
        "_generator",
        "_cost_ops",
        "_serving",
    }
    # A single snapshot day, positive believable total, costs all non-negative.
    assert snap["usage_date"].nunique() == 1
    assert snap["cost_usd"].ge(0.0).all()
    assert 0.0 < float(snap["cost_usd"].sum()) < 10_000.0


def test_cost_attribution_daily_latest_equals_explicit_date(backend) -> None:  # type: ignore[no-untyped-def]
    latest = backend.cost_attribution_daily()
    explicit = backend.cost_attribution_daily(latest["usage_date"].iloc[0].date())
    pd.testing.assert_frame_equal(latest, explicit)


def test_cost_attribution_daily_missing_day_is_empty(backend) -> None:  # type: ignore[no-untyped-def]
    empty = backend.cost_attribution_daily(date(2000, 1, 1))
    assert empty.empty
    assert list(empty.columns) == list(schemas.GOLD_COST_ATTRIBUTION_DAILY.keys())


def test_cost_attribution_daily_deterministic() -> None:
    a = make_backend().cost_attribution_daily()
    b = make_backend().cost_attribution_daily()
    pd.testing.assert_frame_equal(a, b)


def test_grid_topology_documented_columns_in_order() -> None:
    # Pin the 8 documented gold_grid_topology columns in order
    # (analytics/README.md + docs/CONTRACT.md, PR #3), incl. feeder_id at idx 1.
    assert list(schemas.GOLD_GRID_TOPOLOGY.keys()) == [
        "meter_id",
        "feeder_id",
        "declared_transformer_id",
        "inferred_cluster_id",
        "cluster_size",
        "dominant_transformer_id",
        "cluster_purity",
        "agrees_with_declared",
    ]


def test_grid_topology_feeder_id_consistent(backend) -> None:  # type: ignore[no-untyped-def]
    # feeder_id must match the feeder prefix of the inferred_cluster_id
    # (<feeder>-<local cluster>), since the clustering is partitioned per feeder.
    gt = backend.grid_topology()
    derived = gt["inferred_cluster_id"].str.rsplit("-", n=1).str[0]
    assert (gt["feeder_id"] == derived).all()


def test_fleet_summary_shape(backend) -> None:  # type: ignore[no-untyped-def]
    fs = backend.fleet_summary()
    assert isinstance(fs, FleetSummary)
    # Reported total honours the configured fleet size (scaled from the sample).
    assert fs.total_meters == 240
    assert fs.transformers >= 1
    assert fs.regions >= 1
    assert fs.avg_voltage_v > 0
    assert 49.0 < fs.avg_frequency_hz < 51.0


def test_fleet_summary_export_kw_unchanged_for_15min_mock(backend) -> None:  # type: ignore[no-untyped-def]
    """The cadence-aware Wh->kW refactor must not change mock numbers.

    The mock fixture is 15-min (interval_seconds=900), so 3600/interval_seconds
    == 4: the cadence-aware export_kw must equal the legacy hardcoded x4 result.
    """
    fs = backend.fleet_summary()
    df = backend._intervals_df()
    latest_df = df[df["event_ts"] == df["event_ts"].max()]
    scale = backend._config.mock_num_meters / max(backend._num_meters, 1)
    legacy_export_kw = float(latest_df["energy_export_wh"].sum() * 4 / 1000.0 * scale)
    assert abs(fs.total_export_kw - legacy_export_kw) < 1e-9


def test_load_curve_columns_and_window(backend) -> None:  # type: ignore[no-untyped-def]
    lc = backend.load_curve(hours=24)
    assert list(lc.columns) == [
        "event_ts",
        "active_power_kw",
        "apparent_power_kva",
        "export_kw",
        "meter_count",
    ]
    assert len(lc) > 0
    assert lc["active_power_kw"].gt(0).any()


def test_recent_reads_limit(backend) -> None:  # type: ignore[no-untyped-def]
    df = backend.recent_reads(limit=10)
    assert len(df) <= 10
    assert "meter_id" in df.columns


def test_determinism_same_seed() -> None:
    a = make_backend().neutral_integrity()
    b = make_backend().neutral_integrity()
    pd.testing.assert_frame_equal(a, b)


def test_device_types_within_contract(backend) -> None:  # type: ignore[no-untyped-def]
    dim = backend.meter_dim()
    assert set(dim["device_type"]).issubset(set(schemas.DEVICE_TYPES))


def test_meter_ids_match_contract_pattern(backend) -> None:  # type: ignore[no-untyped-def]
    dim = backend.meter_dim()
    assert dim["meter_id"].str.match(r"^MTR-\d{9}$").all()


def test_signal_present(backend) -> None:  # type: ignore[no-untyped-def]
    """The seeded use-case signal must actually show up."""
    ni = backend.neutral_integrity()
    ev = backend.ev_pv_detection()
    tl = backend.transformer_load()
    gt = backend.grid_topology()

    # Some meters flagged, but not all (signal discriminates).
    n_suspect = int(ni["is_suspect"].sum())
    assert 0 < n_suspect < len(ni)

    # EV detection confined to declared EV sites in the synthetic data.
    ev_meters = ev[ev["is_ev"]]
    assert (ev_meters["device_type"] == "ev_charger_site").all()
    assert int(ev["is_pv"].sum()) > 0

    # Overload/imbalance discriminate (not all, not none).
    per_tx_over = tl.groupby("transformer_id")["is_overloaded"].max()
    assert 0 < int(per_tx_over.sum()) < len(per_tx_over)

    # Topology agreement is strong on the seeded shared-transformer signal.
    assert float(gt["agrees_with_declared"].mean()) > 0.7
