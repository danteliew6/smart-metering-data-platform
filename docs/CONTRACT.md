# Smart Metering Data Platform — Shared Contract

This document is the **single source of truth** for every sub-task in this repo.
All implementers MUST conform to the names, schemas, and conventions below so
that independently-built components (generator, ingest, medallion transforms,
analytics, cost model, app) interoperate without coordination.

> If a requirement here is wrong or impossible, STOP and flag it — do not
> silently diverge from the contract.

---

## 1. Target environment

| Resource | Value |
|---|---|
| Databricks CLI profile | `fevm-dante-classic-stable` |
| Workspace host | `fevm-dante-classic-stable.cloud.databricks.com` |
| Catalog | `dante_classic_stable_catalog` |
| Schema | `smart_metering` |
| SQL Warehouse | Serverless Starter Warehouse, id `114b2f7bfa1273b1` |
| GitHub account | `danteliew6` |
| Repo | `danteliew6/smart-metering-data-platform` |

Fully-qualified table prefix: `dante_classic_stable_catalog.smart_metering.`

**Do not reference any customer name anywhere** (code, comments, docs, UI).
This is a generic "smart metering data platform" prototype.

---

## 2. Scale model

- **Full-scale target (approved, now the default run):** ~1,000,000 smart
  meters at a **5-minute** interval cadence ⇒ 288 reads/meter/day ⇒ ~288M
  interval rows/day. The platform runs this **at true scale** so real
  Databricks cost can be **measured** from `system.billing` rather than
  extrapolated — DBU/cost is not linear in scale, so a measured run is the
  ground truth.
- **Bounded full-scale sample:** the generator job streams 1M meters at 5-min
  but is bounded by `--max-intervals` (default 12 ⇒ ~1 simulated hour ⇒ ~12M
  rows) so the job terminates cleanly and produces a meaningful, real-cost
  volume sample without writing an absurd amount of data. Adjustable per run.
- **Cadence is configurable:** 15-minute reads remain a fully supported cadence
  via `--interval-seconds 900` (the canonical AMI cadence). The interval is
  preserved per-row as `interval_seconds`, and all downstream energy→power
  (Wh→kW) conversions use `3600 / interval_seconds`, so mixed cadences convert
  correctly.
- **Legacy extrapolation path:** the run-rate cost estimator can still
  **extrapolate** observed per-row / per-GB economics from a smaller scaled live
  simulation (e.g. ~25,000 meters) up to the 1M-meter figure; this remains
  available but is no longer the primary cost methodology now that the
  full-scale run is measured directly.
- Generator MUST expose `num_meters`, `interval_seconds`, and a
  time-acceleration factor as config so scale and cadence are tunable without
  code changes.

---

## 3. Interval-data JSON schema (Bronze raw payload)

Each device emits JSON messages of this shape (one message = one meter, one
interval block). This is the canonical raw contract the generator produces and
Bronze ingests verbatim:

```json
{
  "meter_id": "MTR-000000123",
  "device_type": "residential_single_phase",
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
    "active_power_w": 968.2,
    "reactive_power_var": 112.4,
    "apparent_power_va": 974.7,
    "power_factor": 0.993,
    "frequency_hz": 50.01,
    "energy_import_wh": 242.0,
    "energy_export_wh": 0.0
  },
  "quality_flags": ["VALID"],
  "ingest_uuid": "..."
}
```

Notes:
- `voltage_v` / `current_a` are per-phase arrays (1 entry = single phase, 3 =
  three phase). `device_type` ∈ {`residential_single_phase`,
  `residential_three_phase`, `commercial_three_phase`, `pv_prosumer`,
  `ev_charger_site`}.
- `energy_export_wh > 0` indicates PV back-feed; EV sites show characteristic
  high-current charging bursts. These are intentionally seeded so the
  detection use-cases have signal.
- Topology keys (`region_id` → `substation_id` → `feeder_id` →
  `transformer_id` → `meter_id`) form the grid hierarchy used by Transformer
  Aggregation and Grid Topology Mapping.

---

## 4. Medallion table contract

All Delta tables, in `dante_classic_stable_catalog.smart_metering`:

### Bronze
- **`bronze_meter_raw`** — raw landed JSON, one row per message. Columns:
  `raw_payload STRING`, `ingest_uuid STRING`, `ingest_ts TIMESTAMP`,
  `source_file STRING`. Append-only streaming target.

### Silver
- **`silver_interval`** — exploded, typed, one row per (meter, timestamp,
  phase-aggregated). Columns (minimum):
  `meter_id STRING`, `device_type STRING`, `firmware STRING`,
  `region_id STRING`, `substation_id STRING`, `feeder_id STRING`,
  `transformer_id STRING`, `event_ts TIMESTAMP`, `interval_seconds INT`,
  `voltage_v_avg DOUBLE`, `voltage_v_min DOUBLE`, `voltage_v_max DOUBLE`,
  `current_a_avg DOUBLE`, `active_power_w DOUBLE`, `reactive_power_var DOUBLE`,
  `apparent_power_va DOUBLE`, `power_factor DOUBLE`, `frequency_hz DOUBLE`,
  `energy_import_wh DOUBLE`, `energy_export_wh DOUBLE`, `num_phases INT`,
  `quality_flags ARRAY<STRING>`. Per-phase arrays preserved in
  `voltage_phase ARRAY<DOUBLE>`, `current_phase ARRAY<DOUBLE>`.
- **`silver_meter_dim`** — meter dimension / topology lookup:
  `meter_id`, `device_type`, `region_id`, `substation_id`, `feeder_id`,
  `transformer_id`, `install_date`, `lat`, `lon`.

### Gold (per use-case outputs — owned by the analytics task)
- **`gold_neutral_integrity`** — neutral-integrity fault scores.
- **`gold_transformer_load`** — transformer-level aggregated load.
- **`gold_ev_pv_detection`** — per-meter EV / PV classification + confidence.
- **`gold_grid_topology`** — inferred/confirmed topology clusters.

Exact Gold columns are owned by the analytics implementer but MUST be
documented in `analytics/README.md` so the app can consume them.

---

## 5. Network-analytics use-cases

**Build (implement fully) — 4:**
1. **Neutral Integrity Fault Detection** — per-meter linear regression of
   voltage vs current; anomalous slope/residuals ⇒ suspected neutral fault.
2. **Transformer Aggregation** — roll interval load up the topology to
   transformer level; flag overload / imbalance.
3. **EV / PV Detection** — classify meters as EV-charging and/or PV-exporting
   from load-shape + `energy_export_wh` signatures.
4. **Grid Topology Mapping** — clustering on voltage-correlation to
   infer/confirm which meters share a transformer/feeder (the highlighted
   deep-dive use-case).

**Cost-model only — all 9** (the 4 above plus 5 more named in the cost model):
the run-rate estimator covers the full catalog of 9 network-analytics
use-cases, not just the built ones. The 5 model-only cases:
5. Outage detection & restoration verification
6. Voltage / VAR optimization analytics
7. Energy theft / non-technical-loss detection
8. Asset health & predictive maintenance
9. Load forecasting & demand response

---

## 6. App

A comprehensive **Databricks App (Python)** — NOT Streamlit. Use a richer
framework (e.g. Dash/Plotly or FastAPI + a JS charting frontend) that supports:
- a live streaming view of incoming interval data,
- one panel per built use-case (Neutral Integrity, Transformer Aggregation,
  EV/PV, Grid Topology — with a deeper drill-down for Grid Topology),
- the run-rate **cost estimator** with the 1M-meter extrapolation.

App reads Gold/Silver via the SQL Warehouse. Document the chosen framework and
why in `app/README.md`.

---

## 7. Conventions

- Python 3.10+, `pyproject.toml`, `ruff` + `black` clean, type hints.
- Databricks Asset Bundle (`databricks.yml`) wires jobs/pipelines/app, all
  pinned to the profile/catalog/schema above.
- Each PR is opened by its implementer and is the deliverable; the human
  merges. Each component ships with a short README and a smoke test.
- No secrets in code; rely on the CLI profile / app service principal.
