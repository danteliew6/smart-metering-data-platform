"""Smoke test: generate a handful of messages and assert they are valid.

Runs locally with no Spark / no live cluster -- it exercises only the pure
generator and the JSON schema. The Bronze ingest job is validated separately
against the Databricks runtime.
"""

from __future__ import annotations

import json

import pytest
from jsonschema import Draft202012Validator

from generator import GeneratorConfig, Topology, iter_messages, run_batch
from schema import DEVICE_TYPES, INTERVAL_MESSAGE_SCHEMA, PHASE_COUNT

# A small, fast fleet that still contains every device type and at least one
# neutral fault.
SMOKE_CONFIG = GeneratorConfig(
    num_meters=500,
    time_acceleration=900.0,
    seed=7,
    neutral_fault_rate=0.05,
    ev_burst_probability=1.0,  # force EV bursts so the signal is present
)


def test_schema_is_self_consistent() -> None:
    """The schema document itself must be a valid Draft 2020-12 schema."""
    Draft202012Validator.check_schema(INTERVAL_MESSAGE_SCHEMA)


def test_messages_validate_against_contract_schema() -> None:
    validator = Draft202012Validator(INTERVAL_MESSAGE_SCHEMA)
    count = 0
    for msg in iter_messages(SMOKE_CONFIG, max_messages=SMOKE_CONFIG.num_meters * 2):
        errors = sorted(validator.iter_errors(msg), key=str)
        assert not errors, f"message failed schema: {errors[:3]}\n{json.dumps(msg)}"
        count += 1
    assert count == SMOKE_CONFIG.num_meters * 2


def test_phase_arrays_match_device_type() -> None:
    for msg in iter_messages(SMOKE_CONFIG, max_messages=SMOKE_CONFIG.num_meters):
        expected = PHASE_COUNT[str(msg["device_type"])]
        m = msg["measurements"]
        assert len(m["voltage_v"]) == expected  # type: ignore[index]
        assert len(m["current_a"]) == expected  # type: ignore[index]


def test_topology_is_stable_across_runs() -> None:
    """Same config + seed => identical meter -> grid assignment."""
    a = Topology.build(SMOKE_CONFIG).meters
    b = Topology.build(SMOKE_CONFIG).meters
    assert [m.transformer_id for m in a] == [m.transformer_id for m in b]
    assert [m.region_id for m in a] == [m.region_id for m in b]


def test_all_device_types_present() -> None:
    seen = {m.device_type for m in Topology.build(SMOKE_CONFIG).meters}
    assert seen == set(DEVICE_TYPES)


def test_seeded_signals_present() -> None:
    """PV export, EV bursts, and neutral-fault flags must all appear."""
    pv_export = ev_burst = neutral = False
    # Walk a full simulated day (96 intervals) so the diurnal solar curve fires.
    for msg in iter_messages(SMOKE_CONFIG, max_messages=SMOKE_CONFIG.num_meters * 96):
        flags = set(msg["quality_flags"])  # type: ignore[arg-type]
        meas = msg["measurements"]
        if meas["energy_export_wh"] > 0:  # type: ignore[index]
            pv_export = True
        if "HIGH_CURRENT_BURST" in flags:
            ev_burst = True
        if "NEUTRAL_INTEGRITY_SUSPECT" in flags:
            neutral = True
        if pv_export and ev_burst and neutral:
            break
    assert pv_export, "no PV export signal generated"
    assert ev_burst, "no EV high-current burst generated"
    assert neutral, "no neutral-integrity fault generated"


def test_exporting_pv_has_nonzero_power_triangle() -> None:
    """A net-exporting PV prosumer must still report real current + power.

    Regression guard for the power-triangle bug: during export the meter must
    NOT report zero apparent/reactive power or zero current -- current keeps
    flowing onto the grid. active_power_w is signed (negative when exporting).
    """
    checked = False
    for msg in iter_messages(SMOKE_CONFIG, max_messages=SMOKE_CONFIG.num_meters * 96):
        flags = set(msg["quality_flags"])  # type: ignore[arg-type]
        if "PV_EXPORT" not in flags:
            continue
        meas = msg["measurements"]  # type: ignore[assignment]
        assert meas["energy_export_wh"] > 0  # type: ignore[index]
        assert meas["energy_import_wh"] == 0  # type: ignore[index]
        assert meas["active_power_w"] < 0, "exporting meter should have negative net active power"
        assert meas["apparent_power_va"] > 0, "apparent power must be non-zero during export"
        assert meas["reactive_power_var"] >= 0  # type: ignore[index]
        assert any(c > 0 for c in meas["current_a"]), "current must flow during export"  # type: ignore[index]
        # Power triangle holds on the magnitude: apparent^2 ~= active^2 + reactive^2.
        active = abs(float(meas["active_power_w"]))  # type: ignore[arg-type]
        apparent = float(meas["apparent_power_va"])  # type: ignore[arg-type]
        reactive = float(meas["reactive_power_var"])  # type: ignore[arg-type]
        assert abs(apparent**2 - (active**2 + reactive**2)) < max(1.0, apparent)
        checked = True
        break
    assert checked, "no exporting PV prosumer found to validate"


def test_num_meters_and_acceleration_are_config() -> None:
    """Changing config changes output -- values are not hardcoded."""
    small = GeneratorConfig(num_meters=10, seed=1)
    assert len(Topology.build(small).meters) == 10
    big = GeneratorConfig(num_meters=37, seed=1)
    assert len(Topology.build(big).meters) == 37


def test_run_batch_writes_ndjson(tmp_path) -> None:
    out_file = tmp_path / "batch.ndjson"
    with out_file.open("w") as fh:
        written = run_batch(GeneratorConfig(num_meters=10, seed=3), 2, fh)
    assert written == 20
    lines = out_file.read_text().strip().splitlines()
    assert len(lines) == 20
    # Every line is independently parseable JSON.
    for line in lines:
        json.loads(line)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
