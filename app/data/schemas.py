"""Column contracts for the tables the app consumes.

These mirror the documented Gold schemas in ``analytics/README.md`` (PR #3) and
the Silver schema in ``docs/CONTRACT.md`` §4 (PR #1). They are the single
in-app source of truth for column names/dtypes: the mock backend builds frames
to these specs and the Databricks backend selects these columns, so both
backends are interchangeable behind :class:`~app.data.base.DataBackend`.

Each spec maps ``column -> pandas dtype string``. Bool columns use the nullable
``boolean`` dtype so a SQL ``NULL`` round-trips cleanly.
"""

from __future__ import annotations

# Device types (CONTRACT §3 / src/schema.py DEVICE_TYPES).
DEVICE_TYPES: tuple[str, ...] = (
    "residential_single_phase",
    "residential_three_phase",
    "commercial_three_phase",
    "pv_prosumer",
    "ev_charger_site",
)

# Quality flags (CONTRACT §3 / src/schema.py QUALITY_FLAGS).
QUALITY_FLAGS: tuple[str, ...] = (
    "VALID",
    "NEUTRAL_INTEGRITY_SUSPECT",
    "VOLTAGE_OUT_OF_RANGE",
    "HIGH_CURRENT_BURST",
    "PV_EXPORT",
)

# Phase count per device type (src/schema.py PHASE_COUNT).
PHASE_COUNT: dict[str, int] = {
    "residential_single_phase": 1,
    "residential_three_phase": 3,
    "commercial_three_phase": 3,
    "pv_prosumer": 1,
    "ev_charger_site": 3,
}

NOMINAL_VOLTAGE_V = 230.0
NOMINAL_FREQUENCY_HZ = 50.0

# ── silver_interval (CONTRACT §4) — subset the app reads ─────────────────────
SILVER_INTERVAL: dict[str, str] = {
    "meter_id": "string",
    "device_type": "string",
    "region_id": "string",
    "substation_id": "string",
    "feeder_id": "string",
    "transformer_id": "string",
    "event_ts": "datetime64[ns]",
    "interval_seconds": "int64",
    "voltage_v_avg": "float64",
    "voltage_v_min": "float64",
    "voltage_v_max": "float64",
    "current_a_avg": "float64",
    "active_power_w": "float64",
    "reactive_power_var": "float64",
    "apparent_power_va": "float64",
    "power_factor": "float64",
    "frequency_hz": "float64",
    "energy_import_wh": "float64",
    "energy_export_wh": "float64",
    "num_phases": "int64",
}

# ── silver_meter_dim (CONTRACT §4) — subset the app reads ────────────────────
# install_date / lat / lon are intentionally omitted: PR #3 emits them null for
# later enrichment (not in the message contract), and the app does not use them.
SILVER_METER_DIM: dict[str, str] = {
    "meter_id": "string",
    "device_type": "string",
    "region_id": "string",
    "substation_id": "string",
    "feeder_id": "string",
    "transformer_id": "string",
}

# ── gold_neutral_integrity (analytics/README.md, use-case 1) ─────────────────
GOLD_NEUTRAL_INTEGRITY: dict[str, str] = {
    "meter_id": "string",
    "n_points": "int64",
    "slope": "float64",
    "intercept": "float64",
    "r_squared": "float64",
    "residual_cv": "float64",
    "fault_score": "float64",
    "is_suspect": "boolean",
}

# ── gold_transformer_load (analytics/README.md, use-case 2) ──────────────────
GOLD_TRANSFORMER_LOAD: dict[str, str] = {
    "transformer_id": "string",
    "feeder_id": "string",
    "substation_id": "string",
    "region_id": "string",
    "event_ts": "datetime64[ns]",
    "n_meters": "int64",
    "total_active_power_w": "float64",
    "total_apparent_power_va": "float64",
    "rating_kva": "float64",
    "load_factor": "float64",
    "is_overloaded": "boolean",
    "phase_imbalance_pct": "float64",
    "is_imbalanced": "boolean",
}

# ── gold_ev_pv_detection (analytics/README.md, use-case 3) ───────────────────
GOLD_EV_PV_DETECTION: dict[str, str] = {
    "meter_id": "string",
    "device_type": "string",
    "n_intervals": "int64",
    "export_fraction": "float64",
    "is_pv": "boolean",
    "pv_confidence": "float64",
    "n_bursts": "int64",
    "burst_fraction": "float64",
    "is_ev": "boolean",
    "ev_confidence": "float64",
}

# ── gold_grid_topology (analytics/README.md, use-case 4 deep-dive) ───────────
GOLD_GRID_TOPOLOGY: dict[str, str] = {
    "meter_id": "string",
    "feeder_id": "string",
    "declared_transformer_id": "string",
    "inferred_cluster_id": "string",
    "cluster_size": "int64",
    "dominant_transformer_id": "string",
    "cluster_purity": "float64",
    "agrees_with_declared": "boolean",
}

# ── gold_ev_pv_predictions (analytics/jobs/gold_ev_pv_predictions.py) ─────────
# Batch inference of the supervised EV/PV classifier — the ML counterpart to the
# rule-based GOLD_EV_PV_DETECTION above. Column order mirrors the job's
# app-facing PREDICTIONS_COLUMNS contract.
GOLD_EV_PV_PREDICTIONS: dict[str, str] = {
    "meter_id": "string",
    "device_type": "string",
    "pred_is_ev": "boolean",
    "pred_is_pv": "boolean",
    "ev_proba": "float64",
    "pv_proba": "float64",
    "model_version": "string",
    "scored_ts": "datetime64[ns]",
}

# ── gold_cost_attribution_daily (analytics/jobs/cost_snapshot.py) ─────────────
# Prior-day tagged Databricks spend, one row per (use_case, layer, sku_name,
# usage_unit) for a usage_date. Column order mirrors the snapshot job's
# app-facing COST_ATTRIBUTION_COLUMNS contract. (system.billing is not
# real-time, so the app reads this logged snapshot, not live billing.)
GOLD_COST_ATTRIBUTION_DAILY: dict[str, str] = {
    "usage_date": "datetime64[ns]",
    "use_case": "string",
    "layer": "string",
    "sku_name": "string",
    "usage_unit": "string",
    "dbu_quantity": "float64",
    "cost_usd": "float64",
    "snapshot_ts": "datetime64[ns]",
}
