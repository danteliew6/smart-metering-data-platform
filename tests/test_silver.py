"""Unit tests for analytics.core.silver (parse / type / dedup)."""

from __future__ import annotations

import json
import math

import pytest

from analytics.core.silver import (
    SILVER_INTERVAL_COLUMNS,
    SILVER_METER_DIM_COLUMNS,
    SilverParseError,
    build_meter_dim,
    build_silver_interval,
    dedup_intervals,
    parse_payload,
    parse_payloads,
)

VALID_MSG = {
    "meter_id": "MTR-000000123",
    "device_type": "pv_prosumer",
    "firmware": "v3.2.1",
    "region_id": "R07",
    "substation_id": "SS-014",
    "transformer_id": "TX-0231",
    "feeder_id": "FDR-005",
    "timestamp": "2026-06-16T00:15:00Z",
    "interval_seconds": 900,
    "measurements": {
        "voltage_v": [230.1, 230.4, 229.8],
        "current_a": [4.21, 4.18, 4.25],
        "active_power_w": -968.2,
        "reactive_power_var": 112.4,
        "apparent_power_va": 974.7,
        "power_factor": 0.993,
        "frequency_hz": 50.01,
        "energy_import_wh": 0.0,
        "energy_export_wh": 242.0,
    },
    "quality_flags": ["PV_EXPORT"],
    "ingest_uuid": "abc",
}


def test_parse_payload_types_and_aggregates() -> None:
    row = parse_payload(json.dumps(VALID_MSG))
    assert row["meter_id"] == "MTR-000000123"
    assert row["event_ts"] == "2026-06-16T00:15:00Z"
    assert row["num_phases"] == 3
    assert math.isclose(row["voltage_v_avg"], (230.1 + 230.4 + 229.8) / 3, rel_tol=1e-9)
    assert row["voltage_v_min"] == 229.8
    assert row["voltage_v_max"] == 230.4
    # Signed active power preserved (exporting => negative).
    assert row["active_power_w"] < 0
    # Per-phase arrays preserved.
    assert row["voltage_phase"] == [230.1, 230.4, 229.8]
    assert set(SILVER_INTERVAL_COLUMNS) == set(row.keys())


def test_parse_payload_recomputes_reactive_on_magnitude() -> None:
    row = parse_payload(json.dumps(VALID_MSG))
    active = abs(row["active_power_w"])
    apparent = row["apparent_power_va"]
    reactive = row["reactive_power_var"]
    assert math.isclose(apparent**2, active**2 + reactive**2, rel_tol=1e-6)


def test_parse_payload_derives_power_factor_from_reconciled_triangle() -> None:
    # power_factor is recomputed from the reconciled |active|/apparent, not
    # carried verbatim from the message, so it stays consistent with the
    # recomputed reactive leg.
    row = parse_payload(json.dumps(VALID_MSG))
    active = abs(row["active_power_w"])
    apparent = row["apparent_power_va"]
    assert math.isclose(row["power_factor"], active / apparent, rel_tol=1e-9)
    assert 0.0 <= row["power_factor"] <= 1.0


def test_parse_payload_raises_on_bad_json() -> None:
    with pytest.raises(SilverParseError):
        parse_payload("{not json")


def test_parse_payload_raises_on_missing_field() -> None:
    broken = dict(VALID_MSG)
    del broken["meter_id"]
    with pytest.raises(SilverParseError):
        parse_payload(json.dumps(broken))


def test_parse_payloads_skips_bad_by_default() -> None:
    payloads = [json.dumps(VALID_MSG), "garbage", json.dumps(VALID_MSG)]
    df = parse_payloads(payloads)
    assert len(df) == 2


def test_parse_payloads_can_raise() -> None:
    with pytest.raises(SilverParseError):
        parse_payloads([json.dumps(VALID_MSG), "garbage"], skip_bad=False)


def test_dedup_keeps_last_per_meter_timestamp() -> None:
    a = dict(VALID_MSG)
    b = json.loads(json.dumps(VALID_MSG))
    b["measurements"]["active_power_w"] = -111.0  # corrected re-emission
    df = parse_payloads([json.dumps(a), json.dumps(b)])
    assert len(df) == 2
    deduped = dedup_intervals(df)
    assert len(deduped) == 1
    # keep="last" => the corrected value wins
    assert deduped.iloc[0]["active_power_w"] == -111.0


def test_build_silver_interval_empty() -> None:
    df = build_silver_interval([])
    assert list(df.columns) == list(SILVER_INTERVAL_COLUMNS)
    assert df.empty


def test_build_meter_dim_one_row_per_meter() -> None:
    m2 = json.loads(json.dumps(VALID_MSG))
    m2["meter_id"] = "MTR-000000999"
    m2["transformer_id"] = "TX-0010"
    silver = build_silver_interval([json.dumps(VALID_MSG), json.dumps(VALID_MSG), json.dumps(m2)])
    dim = build_meter_dim(silver)
    assert list(dim.columns) == list(SILVER_METER_DIM_COLUMNS)
    assert len(dim) == 2
    assert set(dim["meter_id"]) == {"MTR-000000123", "MTR-000000999"}
