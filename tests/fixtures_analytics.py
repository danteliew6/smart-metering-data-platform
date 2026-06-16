"""Deterministic fixtures for the analytics-core unit tests.

These builders produce Silver-shaped pandas frames (and raw Bronze payloads)
with hand-controlled signal so every analytics assertion is reproducible with a
fixed seed -- no live cluster, no generator randomness leaking into the tests.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from analytics.core.power import (
    apparent_from_active_reactive,
    reactive_from_apparent_active,
)

NOMINAL_V = 230.0


def _ts(i: int) -> str:
    """ISO-8601 UTC timestamp for the i-th 15-minute interval from midnight."""
    minutes = i * 15
    hh = (minutes // 60) % 24
    mm = minutes % 60
    return f"2026-06-16T{hh:02d}:{mm:02d}:00Z"


def silver_row(
    *,
    meter_id: str,
    event_ts: str,
    voltage_phase: list[float],
    current_phase: list[float],
    active_power_w: float,
    energy_import_wh: float = 0.0,
    energy_export_wh: float = 0.0,
    device_type: str = "residential_single_phase",
    transformer_id: str = "TX-0001",
    feeder_id: str = "FDR-001",
    substation_id: str = "SS-001",
    region_id: str = "R01",
    reactive_power_var: float = 50.0,
    interval_seconds: int = 900,
) -> dict[str, Any]:
    """Build one fully-typed silver_interval row dict."""
    apparent = float(apparent_from_active_reactive(active_power_w, reactive_power_var))
    reactive = float(reactive_from_apparent_active(apparent, active_power_w))
    v = np.asarray(voltage_phase, dtype=float)
    c = np.asarray(current_phase, dtype=float)
    return {
        "meter_id": meter_id,
        "device_type": device_type,
        "firmware": "v3.2.1",
        "region_id": region_id,
        "substation_id": substation_id,
        "feeder_id": feeder_id,
        "transformer_id": transformer_id,
        "event_ts": event_ts,
        "interval_seconds": interval_seconds,
        "voltage_v_avg": float(v.mean()),
        "voltage_v_min": float(v.min()),
        "voltage_v_max": float(v.max()),
        "current_a_avg": float(c.mean()),
        "active_power_w": float(active_power_w),
        "reactive_power_var": reactive,
        "apparent_power_va": apparent,
        "power_factor": 0.97,
        "frequency_hz": 50.0,
        "energy_import_wh": float(energy_import_wh),
        "energy_export_wh": float(energy_export_wh),
        "num_phases": len(voltage_phase),
        "quality_flags": ["VALID"],
        "voltage_phase": [float(x) for x in voltage_phase],
        "current_phase": [float(x) for x in current_phase],
    }


def healthy_meter_intervals(
    meter_id: str,
    n: int = 48,
    *,
    seed: int = 0,
    transformer_id: str = "TX-0001",
    slope_v_per_a: float = -0.5,
) -> list[dict[str, Any]]:
    """A clean meter: voltage sits on a tight line vs current (small sag).

    Current sweeps a daily-ish range; voltage = nominal + slope*current + tiny
    noise, so V~I regression is strong with low residual scatter.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        current = 2.0 + 3.0 * (1 + np.sin(i / n * 2 * np.pi)) + rng.normal(0, 0.05)
        current = max(current, 0.1)
        voltage = NOMINAL_V + slope_v_per_a * current + rng.normal(0, 0.05)
        active = voltage * current
        rows.append(
            silver_row(
                meter_id=meter_id,
                event_ts=_ts(i),
                voltage_phase=[voltage],
                current_phase=[current],
                active_power_w=active,
                energy_import_wh=active * 0.25,
                transformer_id=transformer_id,
            )
        )
    return rows


def faulted_meter_intervals(
    meter_id: str,
    n: int = 48,
    *,
    seed: int = 1,
    transformer_id: str = "TX-0001",
) -> list[dict[str, Any]]:
    """A neutral-fault meter: V~I relation distorted with heavy scatter."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        current = 2.0 + 3.0 * (1 + np.sin(i / n * 2 * np.pi)) + rng.normal(0, 0.05)
        current = max(current, 0.1)
        # Time-varying common-mode distortion + large independent voltage noise
        # breaks the clean V~I line (mirrors generator's neutral-fault model).
        distortion = 1.0 + 0.12 * np.sin(i / 3.0)
        voltage = NOMINAL_V * distortion + rng.normal(0, 6.0)
        active = voltage * current
        rows.append(
            silver_row(
                meter_id=meter_id,
                event_ts=_ts(i),
                voltage_phase=[voltage],
                current_phase=[current],
                active_power_w=active,
                energy_import_wh=active * 0.25,
                transformer_id=transformer_id,
            )
        )
    return rows


def pv_meter_intervals(
    meter_id: str,
    n: int = 48,
    *,
    transformer_id: str = "TX-0002",
) -> list[dict[str, Any]]:
    """A PV prosumer: midday intervals net-export (negative active power)."""
    rows = []
    for i in range(n):
        hour = (i * 15 / 60.0) % 24
        if 9 <= hour <= 15:  # solar midday -> export
            active = -2000.0
            imp, exp = 0.0, 500.0
        else:
            active = 600.0
            imp, exp = 150.0, 0.0
        current = abs(active) / NOMINAL_V
        rows.append(
            silver_row(
                meter_id=meter_id,
                event_ts=_ts(i),
                voltage_phase=[NOMINAL_V],
                current_phase=[current],
                active_power_w=active,
                energy_import_wh=imp,
                energy_export_wh=exp,
                device_type="pv_prosumer",
                transformer_id=transformer_id,
            )
        )
    return rows


def ev_meter_intervals(
    meter_id: str,
    n: int = 48,
    *,
    transformer_id: str = "TX-0003",
) -> list[dict[str, Any]]:
    """An EV charger site: a flat base load with several high-current bursts."""
    burst_idx = {10, 11, 30, 31, 32}
    rows = []
    for i in range(n):
        active = 1500.0 + (15000.0 if i in burst_idx else 0.0)
        current = active / NOMINAL_V / 3.0
        rows.append(
            silver_row(
                meter_id=meter_id,
                event_ts=_ts(i),
                voltage_phase=[NOMINAL_V, NOMINAL_V - 0.5, NOMINAL_V + 0.3],
                current_phase=[current, current, current],
                active_power_w=active,
                energy_import_wh=active * 0.25,
                device_type="ev_charger_site",
                transformer_id=transformer_id,
            )
        )
    return rows


def imbalanced_three_phase_intervals(
    meter_id: str,
    n: int = 24,
    *,
    transformer_id: str = "TX-0004",
) -> list[dict[str, Any]]:
    """Three-phase meter with one heavily loaded phase (imbalance signal)."""
    rows = []
    for i in range(n):
        # Phase A carries ~3x the current of B and C.
        ca, cb, cc = 30.0, 10.0, 10.0
        active = NOMINAL_V * (ca + cb + cc)
        rows.append(
            silver_row(
                meter_id=meter_id,
                event_ts=_ts(i),
                voltage_phase=[NOMINAL_V, NOMINAL_V, NOMINAL_V],
                current_phase=[ca, cb, cc],
                active_power_w=active,
                energy_import_wh=active * 0.25,
                device_type="commercial_three_phase",
                transformer_id=transformer_id,
            )
        )
    return rows


def shared_transformer_intervals(
    transformer_id: str,
    meter_ids: list[str],
    n: int = 48,
    *,
    seed: int = 7,
    common_amplitude: float = 6.0,
    private_noise: float = 0.3,
) -> list[dict[str, Any]]:
    """Meters on one transformer sharing a common-mode voltage component.

    Each meter's voltage = nominal + shared(t) + small private noise, so meters
    on the same transformer are strongly cross-correlated. Used to validate the
    topology clusterer on a signal the current generator does not yet inject.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    # Distinct common-mode waveform per transformer (shape keyed off the seed)
    # so meters on different transformers are NOT cross-correlated, while
    # meters on the same transformer share an identical common component.
    freq = 2.0 + (seed % 5)
    phase = (seed % 7) * 0.9
    common = common_amplitude * np.sin(t / n * freq * np.pi + phase)
    rows = []
    for meter_id in meter_ids:
        for i in range(n):
            voltage = NOMINAL_V + common[i] + rng.normal(0, private_noise)
            current = 5.0 + rng.normal(0, 0.1)
            active = voltage * current
            rows.append(
                silver_row(
                    meter_id=meter_id,
                    event_ts=_ts(i),
                    voltage_phase=[voltage],
                    current_phase=[current],
                    active_power_w=active,
                    energy_import_wh=active * 0.25,
                    transformer_id=transformer_id,
                )
            )
    return rows


def to_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def to_raw_payload(row_msg: dict[str, Any]) -> str:
    """Serialise a CONTRACT §3 message dict to a raw Bronze NDJSON line."""
    return json.dumps(row_msg)
