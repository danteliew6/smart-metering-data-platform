"""Canonical interval-message schema (CONTRACT.md §3).

This module is the single in-code source of truth for the raw smart-meter
interval message. The generator produces messages that validate against
``INTERVAL_MESSAGE_SCHEMA`` and the smoke test asserts conformance, so the
schema here and the contract document must never drift apart.
"""

from __future__ import annotations

from typing import Any

# Device types permitted by CONTRACT.md §3.
DEVICE_TYPES: tuple[str, ...] = (
    "residential_single_phase",
    "residential_three_phase",
    "commercial_three_phase",
    "pv_prosumer",
    "ev_charger_site",
)

# Quality flags the generator may emit. ``VALID`` is the nominal case; the
# others mark intentionally-seeded signal for the downstream detection
# use-cases.
QUALITY_FLAGS: tuple[str, ...] = (
    "VALID",
    "NEUTRAL_INTEGRITY_SUSPECT",
    "VOLTAGE_OUT_OF_RANGE",
    "HIGH_CURRENT_BURST",
    "PV_EXPORT",
)

# JSON Schema (Draft 2020-12) for one interval message. Kept dependency-light:
# validated with ``jsonschema`` in the smoke test, but also usable as plain
# documentation.
INTERVAL_MESSAGE_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "SmartMeterIntervalMessage",
    "type": "object",
    "additionalProperties": False,
    "required": [
        "meter_id",
        "device_type",
        "firmware",
        "region_id",
        "substation_id",
        "transformer_id",
        "feeder_id",
        "timestamp",
        "interval_seconds",
        "measurements",
        "quality_flags",
        "ingest_uuid",
    ],
    "properties": {
        "meter_id": {"type": "string", "pattern": r"^MTR-\d{9}$"},
        "device_type": {"type": "string", "enum": list(DEVICE_TYPES)},
        "firmware": {"type": "string", "pattern": r"^v\d+\.\d+\.\d+$"},
        "region_id": {"type": "string", "pattern": r"^R\d{2}$"},
        "substation_id": {"type": "string", "pattern": r"^SS-\d{3}$"},
        "transformer_id": {"type": "string", "pattern": r"^TX-\d{4}$"},
        "feeder_id": {"type": "string", "pattern": r"^FDR-\d{3}$"},
        "timestamp": {
            "type": "string",
            # ISO-8601 UTC, e.g. 2026-06-16T00:15:00Z
            "pattern": r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$",
        },
        "interval_seconds": {"type": "integer", "minimum": 1},
        "measurements": {
            "type": "object",
            "additionalProperties": False,
            "required": [
                "voltage_v",
                "current_a",
                "active_power_w",
                "reactive_power_var",
                "apparent_power_va",
                "power_factor",
                "frequency_hz",
                "energy_import_wh",
                "energy_export_wh",
            ],
            "properties": {
                "voltage_v": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 1,
                    "maxItems": 3,
                },
                "current_a": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 1,
                    "maxItems": 3,
                },
                "active_power_w": {"type": "number"},
                "reactive_power_var": {"type": "number"},
                "apparent_power_va": {"type": "number"},
                "power_factor": {"type": "number", "minimum": -1.0, "maximum": 1.0},
                "frequency_hz": {"type": "number"},
                "energy_import_wh": {"type": "number", "minimum": 0.0},
                "energy_export_wh": {"type": "number", "minimum": 0.0},
            },
        },
        "quality_flags": {
            "type": "array",
            "items": {"type": "string", "enum": list(QUALITY_FLAGS)},
            "minItems": 1,
        },
        "ingest_uuid": {"type": "string"},
    },
}

# Number of voltage/current phases per device type.
# Note: pv_prosumer is intentionally modeled as single-phase -- the prototype
# treats PV back-feed as residential rooftop solar on a single-phase service.
# Three-phase commercial PV is out of scope for this scaled simulation.
PHASE_COUNT: dict[str, int] = {
    "residential_single_phase": 1,
    "residential_three_phase": 3,
    "commercial_three_phase": 3,
    "pv_prosumer": 1,
    "ev_charger_site": 3,
}
