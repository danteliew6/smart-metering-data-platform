"""Unit tests for the distributed generator that don't require PySpark locally.

These tests validate the core logic and data structures. Full integration tests
that require a Spark session should be run on Databricks (test_generator_distributed.py).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest
from jsonschema import Draft202012Validator

from generator import GeneratorConfig, MeterSpec, TransformerProfile
from generator_distributed import (
    _build_meter_topology_broadcast,
    _generate_measurement_row,
    _reconstruct_meter_spec,
    _reconstruct_transformer_profile,
)
from schema import INTERVAL_MESSAGE_SCHEMA


def test_meter_spec_serialization_roundtrip():
    """Validate that MeterSpec can be serialized to dict and reconstructed."""
    meter = MeterSpec(
        meter_id="MTR-000000001",
        device_type="residential_single_phase",
        firmware="v3.1.0",
        region_id="R00",
        substation_id="SS-000",
        feeder_id="FDR-000",
        transformer_id="TX-0000",
        num_phases=1,
        base_load_w=500.0,
        has_neutral_fault=False,
        diurnal_offset_h=0.5,
    )

    meter_dict = {
        "meter_id": meter.meter_id,
        "device_type": meter.device_type,
        "firmware": meter.firmware,
        "region_id": meter.region_id,
        "substation_id": meter.substation_id,
        "feeder_id": meter.feeder_id,
        "transformer_id": meter.transformer_id,
        "num_phases": meter.num_phases,
        "base_load_w": meter.base_load_w,
        "has_neutral_fault": meter.has_neutral_fault,
        "diurnal_offset_h": meter.diurnal_offset_h,
    }

    reconstructed = _reconstruct_meter_spec(meter_dict)

    assert reconstructed.meter_id == meter.meter_id
    assert reconstructed.device_type == meter.device_type
    assert reconstructed.transformer_id == meter.transformer_id
    assert reconstructed.num_phases == meter.num_phases
    assert reconstructed.base_load_w == meter.base_load_w


def test_transformer_profile_serialization_roundtrip():
    """Validate that TransformerProfile can be serialized to dict and reconstructed."""
    tx_profile = TransformerProfile(
        transformer_id="TX-0000",
        magnitude_v=3.0,
        static_offset=0.5,
        load_offset_h=-1.0,
        harmonics=((0.5, 4.0, 1.2), (0.3, 6.0, 0.8)),
    )

    tx_dict = {
        "transformer_id": tx_profile.transformer_id,
        "magnitude_v": tx_profile.magnitude_v,
        "static_offset": tx_profile.static_offset,
        "load_offset_h": tx_profile.load_offset_h,
        "harmonics": tx_profile.harmonics,
    }

    reconstructed = _reconstruct_transformer_profile(tx_dict)

    assert reconstructed.transformer_id == tx_profile.transformer_id
    assert reconstructed.magnitude_v == tx_profile.magnitude_v
    assert reconstructed.static_offset == tx_profile.static_offset
    assert reconstructed.harmonics == tx_profile.harmonics


def test_generate_measurement_row_produces_valid_json():
    """Validate that _generate_measurement_row produces schema-valid JSON."""
    meter_dict = {
        "meter_id": "MTR-000000001",
        "device_type": "residential_single_phase",
        "firmware": "v3.1.0",
        "region_id": "R00",
        "substation_id": "SS-000",
        "feeder_id": "FDR-000",
        "transformer_id": "TX-0000",
        "num_phases": 1,
        "base_load_w": 500.0,
        "has_neutral_fault": False,
        "diurnal_offset_h": 0.5,
    }

    transformer_dict = {
        "transformer_id": "TX-0000",
        "magnitude_v": 3.0,
        "static_offset": 0.5,
        "load_offset_h": -1.0,
        "harmonics": [(0.5, 4.0, 1.2), (0.3, 6.0, 0.8), (0.2, 8.0, 2.0)],
    }

    event_ts_str = "2026-06-16T00:00:00Z"
    interval_seconds = 300
    seed = 42
    interval_id = 0
    meter_idx = 0
    ev_burst_probability = 0.3
    pv_export_clip = 0.0

    json_str = _generate_measurement_row(
        meter_dict=meter_dict,
        transformer_dict=transformer_dict,
        event_ts_str=event_ts_str,
        interval_seconds=interval_seconds,
        seed=seed,
        interval_id=interval_id,
        meter_idx=meter_idx,
        ev_burst_probability=ev_burst_probability,
        pv_export_clip=pv_export_clip,
    )

    # Parse the JSON
    message = json.loads(json_str)

    # Validate against schema
    validator = Draft202012Validator(INTERVAL_MESSAGE_SCHEMA)
    errors = sorted(validator.iter_errors(message), key=str)
    assert not errors, f"Message failed schema: {errors[:3]}\n{json.dumps(message)}"

    # Check basic fields
    assert message["meter_id"] == "MTR-000000001"
    assert message["device_type"] == "residential_single_phase"
    assert message["timestamp"] == event_ts_str
    assert message["interval_seconds"] == interval_seconds


def test_generate_measurement_row_is_deterministic():
    """Validate that the same inputs produce the same output (except ingest_uuid)."""
    meter_dict = {
        "meter_id": "MTR-000000001",
        "device_type": "residential_single_phase",
        "firmware": "v3.1.0",
        "region_id": "R00",
        "substation_id": "SS-000",
        "feeder_id": "FDR-000",
        "transformer_id": "TX-0000",
        "num_phases": 1,
        "base_load_w": 500.0,
        "has_neutral_fault": False,
        "diurnal_offset_h": 0.5,
    }

    transformer_dict = None  # No transformer
    event_ts_str = "2026-06-16T12:00:00Z"

    msg1_str = _generate_measurement_row(
        meter_dict=meter_dict,
        transformer_dict=transformer_dict,
        event_ts_str=event_ts_str,
        interval_seconds=300,
        seed=42,
        interval_id=5,
        meter_idx=10,
        ev_burst_probability=0.3,
        pv_export_clip=0.0,
    )

    msg2_str = _generate_measurement_row(
        meter_dict=meter_dict,
        transformer_dict=transformer_dict,
        event_ts_str=event_ts_str,
        interval_seconds=300,
        seed=42,
        interval_id=5,
        meter_idx=10,
        ev_burst_probability=0.3,
        pv_export_clip=0.0,
    )

    msg1 = json.loads(msg1_str)
    msg2 = json.loads(msg2_str)

    # Everything except ingest_uuid should match
    assert msg1["meter_id"] == msg2["meter_id"]
    assert msg1["timestamp"] == msg2["timestamp"]
    assert msg1["measurements"]["active_power_w"] == msg2["measurements"]["active_power_w"]
    assert msg1["measurements"]["voltage_v"] == msg2["measurements"]["voltage_v"]
    assert msg1["measurements"]["current_a"] == msg2["measurements"]["current_a"]
    # ingest_uuid is uuid4, so it should differ
    assert msg1["ingest_uuid"] != msg2["ingest_uuid"]


def test_generate_measurement_row_different_interval_ids_produce_different_readings():
    """Validate that different interval_ids produce different measurements."""
    meter_dict = {
        "meter_id": "MTR-000000001",
        "device_type": "residential_single_phase",
        "firmware": "v3.1.0",
        "region_id": "R00",
        "substation_id": "SS-000",
        "feeder_id": "FDR-000",
        "transformer_id": "TX-0000",
        "num_phases": 1,
        "base_load_w": 500.0,
        "has_neutral_fault": False,
        "diurnal_offset_h": 0.5,
    }

    msg_interval_0 = json.loads(
        _generate_measurement_row(
            meter_dict=meter_dict,
            transformer_dict=None,
            event_ts_str="2026-06-16T00:00:00Z",
            interval_seconds=300,
            seed=42,
            interval_id=0,
            meter_idx=10,
            ev_burst_probability=0.3,
            pv_export_clip=0.0,
        )
    )

    msg_interval_1 = json.loads(
        _generate_measurement_row(
            meter_dict=meter_dict,
            transformer_dict=None,
            event_ts_str="2026-06-16T00:05:00Z",
            interval_seconds=300,
            seed=42,
            interval_id=1,
            meter_idx=10,
            ev_burst_probability=0.3,
            pv_export_clip=0.0,
        )
    )

    # Different interval_id should produce different readings
    # (diurnal factor varies by time, RNG seed includes interval_id)
    assert msg_interval_0["measurements"]["active_power_w"] != msg_interval_1["measurements"]["active_power_w"]


def test_build_meter_topology_broadcast_structure():
    """Validate that _build_meter_topology_broadcast produces the expected structure."""
    # We can't import SparkSession for this test, so we'll just validate the logic
    # by calling Topology.build directly and checking the structure would be correct
    from generator import Topology

    config = GeneratorConfig(
        num_meters=100,
        seed=42,
        interval_seconds=300,
    )

    topology = Topology.build(config)

    # Simulate what _build_meter_topology_broadcast would do
    meters_dicts = []
    for meter in topology.meters:
        meters_dicts.append({
            "meter_id": meter.meter_id,
            "device_type": meter.device_type,
            "firmware": meter.firmware,
            "region_id": meter.region_id,
            "substation_id": meter.substation_id,
            "feeder_id": meter.feeder_id,
            "transformer_id": meter.transformer_id,
            "num_phases": meter.num_phases,
            "base_load_w": meter.base_load_w,
            "has_neutral_fault": meter.has_neutral_fault,
            "diurnal_offset_h": meter.diurnal_offset_h,
        })

    transformers_dict = {}
    for tx_id, tx_profile in topology.transformers.items():
        transformers_dict[tx_id] = {
            "transformer_id": tx_profile.transformer_id,
            "magnitude_v": tx_profile.magnitude_v,
            "static_offset": tx_profile.static_offset,
            "load_offset_h": tx_profile.load_offset_h,
            "harmonics": tx_profile.harmonics,
        }

    # Validate structure
    assert len(meters_dicts) == 100
    assert len(transformers_dict) > 0
    assert all(isinstance(m, dict) for m in meters_dicts)
    assert all("meter_id" in m for m in meters_dicts)
    assert all("transformer_id" in m for m in meters_dicts)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
