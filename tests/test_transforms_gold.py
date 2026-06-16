"""Tests for app.transforms.gold — the documented Gold algorithms.

These use hand-built deterministic fixtures (not the mock backend) so they
pin the algorithm behaviour directly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.data import schemas
from app.transforms import gold


def _interval_rows(
    meter_id: str,
    *,
    voltage: np.ndarray,
    current: np.ndarray,
    device_type: str = "residential_single_phase",
    transformer_id: str = "TX-0001",
    feeder_id: str = "FDR-000",
    export: np.ndarray | None = None,
    num_phases: int = 1,
) -> pd.DataFrame:
    k = len(voltage)
    ts = pd.date_range("2026-06-16", periods=k, freq="900s")
    active = current * voltage * num_phases
    exp = export if export is not None else np.zeros(k)
    return pd.DataFrame(
        {
            "meter_id": meter_id,
            "device_type": device_type,
            "region_id": "R00",
            "substation_id": "SS-000",
            "feeder_id": feeder_id,
            "transformer_id": transformer_id,
            "event_ts": ts,
            "interval_seconds": 900,
            "voltage_v_avg": voltage,
            "voltage_v_min": voltage - 1,
            "voltage_v_max": voltage + 1,
            "current_a_avg": current,
            "active_power_w": active,
            "reactive_power_var": 0.0,
            "apparent_power_va": np.abs(active),
            "power_factor": 0.98,
            "frequency_hz": 50.0,
            "energy_import_wh": np.clip(active, 0, None) / 4,
            "energy_export_wh": exp / 4,
            "num_phases": num_phases,
        }
    )


def test_neutral_integrity_clean_vs_faulted() -> None:
    rng = np.random.default_rng(0)
    k = 96
    current = np.abs(rng.normal(5, 1, k)) + 0.5
    # Clean: voltage strongly linear in current, tight residuals → high R².
    clean_v = 230 - 1.5 * current + rng.normal(0, 0.2, k)
    # Faulted: large current-uncorrelated scatter → low R², high residual_cv.
    faulted_v = 230 - 1.5 * current + rng.normal(0, 8.0, k)

    df = pd.concat(
        [
            _interval_rows("MTR-000000001", voltage=clean_v, current=current),
            _interval_rows("MTR-000000002", voltage=faulted_v, current=current),
        ],
        ignore_index=True,
    )
    out = gold.neutral_integrity(df)
    by_meter = out.set_index("meter_id")
    assert not bool(by_meter.loc["MTR-000000001", "is_suspect"])
    assert bool(by_meter.loc["MTR-000000002", "is_suspect"])
    assert (
        by_meter.loc["MTR-000000001", "r_squared"]
        > by_meter.loc["MTR-000000002", "r_squared"]
    )


def test_neutral_integrity_schema() -> None:
    current = np.linspace(1, 5, 96)
    df = _interval_rows("MTR-000000001", voltage=230 - current, current=current)
    out = gold.neutral_integrity(df)
    assert list(out.columns) == list(schemas.GOLD_NEUTRAL_INTEGRITY.keys())


def test_transformer_overload_flag_uses_supplied_rating() -> None:
    current = np.full(96, 10.0)
    voltage = np.full(96, 230.0)
    df = _interval_rows(
        "MTR-000000001",
        voltage=voltage,
        current=current,
        num_phases=3,
        device_type="commercial_three_phase",
    )
    # apparent ≈ 230*10*3 = 6900 VA = 6.9 kVA. Rating 5 kVA → load factor 1.38.
    out = gold.transformer_load(df, ratings_kva={"TX-0001": 5.0})
    assert bool(out["is_overloaded"].all())
    # With a generous rating, not overloaded.
    out2 = gold.transformer_load(df, ratings_kva={"TX-0001": 100.0})
    assert not bool(out2["is_overloaded"].any())


def test_transformer_imbalance_detects_heavy_phase() -> None:
    # 6 single-phase meters; ids chosen so 2 land on each of phases 0/1/2.
    # Make phase-0 meters draw 3x current → imbalance.
    frames = []
    for i in range(6):
        mid = f"MTR-00000000{i}"
        phase = i % 3
        cur = np.full(96, 12.0 if phase == 0 else 4.0)
        frames.append(_interval_rows(mid, voltage=np.full(96, 230.0), current=cur))
    df = pd.concat(frames, ignore_index=True)
    out = gold.transformer_load(df)
    assert bool(out["is_imbalanced"].any())


def test_transformer_three_phase_meters_are_balanced() -> None:
    # A lone large three-phase meter must NOT register as imbalance (its load
    # spreads across all three phases).
    df = _interval_rows(
        "MTR-000000000",
        voltage=np.full(96, 230.0),
        current=np.full(96, 50.0),
        num_phases=3,
        device_type="commercial_three_phase",
    )
    out = gold.transformer_load(df)
    assert not bool(out["is_imbalanced"].any())


def test_ev_pv_detection_classifies() -> None:
    k = 96
    # PV meter: exports in ~half the intervals.
    pv_export = np.where(np.arange(k) % 2 == 0, 500.0, 0.0)
    pv = _interval_rows(
        "MTR-000000001",
        voltage=np.full(k, 230.0),
        current=np.full(k, 2.0),
        device_type="pv_prosumer",
        export=pv_export,
    )
    # EV meter: flat low current with a few big bursts.
    ev_cur = np.full(k, 2.0)
    ev_cur[[10, 20, 30]] = 40.0
    ev = _interval_rows(
        "MTR-000000002",
        voltage=np.full(k, 230.0),
        current=ev_cur,
        device_type="ev_charger_site",
    )
    # Flat residential: neither.
    res = _interval_rows(
        "MTR-000000003",
        voltage=np.full(k, 230.0),
        current=np.full(k, 2.0),
    )
    out = gold.ev_pv_detection(pd.concat([pv, ev, res], ignore_index=True))
    by = out.set_index("meter_id")
    assert bool(by.loc["MTR-000000001", "is_pv"])
    assert bool(by.loc["MTR-000000002", "is_ev"])
    assert not bool(by.loc["MTR-000000003", "is_ev"])
    assert not bool(by.loc["MTR-000000003", "is_pv"])


def test_grid_topology_recovers_shared_transformer() -> None:
    # Two groups of meters; within a group voltages are correlated (shared
    # component), across groups independent → two clusters, each agreeing.
    rng = np.random.default_rng(1)
    k = 96
    shared_a = rng.normal(0, 3, k)
    shared_b = rng.normal(0, 3, k)
    frames = []
    dim_rows = []
    for i in range(4):
        mid = f"MTR-00000000{i}"
        tx = "TX-0001"
        v = 230 + shared_a + rng.normal(0, 0.3, k)
        frames.append(
            _interval_rows(mid, voltage=v, current=np.full(k, 3.0), transformer_id=tx)
        )
        dim_rows.append({"meter_id": mid, "transformer_id": tx, "feeder_id": "FDR-000"})
    for i in range(4, 8):
        mid = f"MTR-00000000{i}"
        tx = "TX-0002"
        v = 230 + shared_b + rng.normal(0, 0.3, k)
        frames.append(
            _interval_rows(mid, voltage=v, current=np.full(k, 3.0), transformer_id=tx)
        )
        dim_rows.append({"meter_id": mid, "transformer_id": tx, "feeder_id": "FDR-000"})

    intervals = pd.concat(frames, ignore_index=True)
    dim = pd.DataFrame(dim_rows)
    dim["device_type"] = "residential_single_phase"
    dim["region_id"] = "R00"
    dim["substation_id"] = "SS-000"
    dim = dim[list(schemas.SILVER_METER_DIM.keys())]

    out = gold.grid_topology(intervals, dim, corr_threshold=0.7)
    # Perfect recovery: every meter agrees with its declared TX.
    assert bool(out["agrees_with_declared"].all())
    assert out["inferred_cluster_id"].nunique() == 2


def test_connected_components_simple() -> None:
    corr = np.array(
        [
            [1.0, 0.9, 0.0],
            [0.9, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    labels = gold._connected_components(corr, 0.7)
    assert labels[0] == labels[1]
    assert labels[2] != labels[0]
