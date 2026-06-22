-- ============================================================================
-- Lakebase serving layer — source Delta tables (`app_serving_*`)
-- ============================================================================
-- These are the COMPACT, PRIMARY-KEYED result sets the Smart Metering app
-- renders. They are the SOURCES for the Lakebase synced tables (reverse ETL):
-- the app reads them from managed Postgres instead of scanning the large
-- Gold/Silver tables over the SQL warehouse on every page load.
--
-- WHY a separate serving layer (vs syncing Gold directly):
--   1. Synced tables require a PRIMARY KEY on the source; the Gold/Silver
--      tables have none. Defining PKs here avoids mutating the Gold tables
--      (this is a SERVING-layer change — it does NOT touch analytics/jobs/*).
--   2. The overview tables (fleet_summary / load_curve / recent_reads /
--      device_mix) PRE-AGGREGATE 12M silver_interval + 1M silver_meter_dim
--      rows down to a handful of rows — exactly what the UI shows — so the
--      live 5s-refresh overview no longer scans millions of rows per tick.
--   3. The per-meter analytical tables (neutral / transformer / ev_pv /
--      topology) are thin PK'd copies (narrow columns only) — compact in
--      Postgres and served via indexed reads, with no warehouse round-trip.
--
-- IDEMPOTENT: CREATE OR REPLACE rebuilds data; the ALTERs (re)assert NOT NULL
-- + PRIMARY KEY (informational RELY constraints, required by synced tables).
-- Re-run this whole script to REFRESH the serving data, then trigger the
-- synced-table pipelines (see setup_lakebase.py / docs/LAKEBASE_SERVING.md).
--
-- Target: dante_classic_stable_catalog.smart_metering  (warehouse 114b2f7bfa1273b1)
-- ============================================================================

USE CATALOG dante_classic_stable_catalog;
USE SCHEMA smart_metering;

-- ── A) Fleet summary — ONE row of overview KPIs ─────────────────────────────
-- Replaces ~6 warehouse queries (incl. 12M-row silver_interval scans + 1M-row
-- counts) that fleet_summary() runs on every 5s overview tick.
CREATE OR REPLACE TABLE app_serving_fleet_summary AS
WITH latest AS (
  SELECT max(event_ts) AS max_ts FROM silver_interval
),
win AS (
  SELECT
    count(DISTINCT s.meter_id)        AS active_meters,
    count(DISTINCT s.region_id)       AS regions,
    count(DISTINCT s.substation_id)   AS substations,
    count(DISTINCT s.feeder_id)       AS feeders,
    count(DISTINCT s.transformer_id)  AS transformers,
    max(s.event_ts)                   AS latest_ts,
    sum(s.active_power_w) / 1000.0     AS total_active_power_kw,
    sum(s.energy_export_wh * 3600.0 / s.interval_seconds) / 1000.0 AS total_export_kw,
    avg(s.voltage_v_avg)              AS avg_voltage_v,
    avg(s.frequency_hz)               AS avg_frequency_hz
  FROM silver_interval s, latest
  WHERE s.event_ts = latest.max_ts
)
SELECT
  CAST(1 AS INT)                                          AS summary_id,
  CAST((SELECT count(*) FROM silver_meter_dim) AS BIGINT) AS total_meters,
  CAST(win.active_meters AS BIGINT)                       AS active_meters,
  CAST(win.regions AS BIGINT)                             AS regions,
  CAST(win.substations AS BIGINT)                         AS substations,
  CAST(win.feeders AS BIGINT)                             AS feeders,
  CAST(win.transformers AS BIGINT)                        AS transformers,
  win.latest_ts                                           AS latest_ts,
  CAST(coalesce(win.total_active_power_kw, 0) AS DOUBLE)  AS total_active_power_kw,
  CAST(coalesce(win.total_export_kw, 0) AS DOUBLE)        AS total_export_kw,
  CAST(coalesce(win.avg_voltage_v, 0) AS DOUBLE)          AS avg_voltage_v,
  CAST(coalesce(win.avg_frequency_hz, 0) AS DOUBLE)       AS avg_frequency_hz,
  CAST((SELECT count(*) FROM gold_neutral_integrity WHERE is_suspect) AS BIGINT) AS suspect_meters,
  CAST((SELECT count(DISTINCT transformer_id) FROM gold_transformer_load WHERE is_overloaded) AS BIGINT) AS overloaded_transformers,
  CAST((SELECT count(*) FROM gold_ev_pv_detection WHERE is_ev) AS BIGINT) AS ev_sites,
  CAST((SELECT count(*) FROM gold_ev_pv_detection WHERE is_pv) AS BIGINT) AS pv_sites
FROM win;
ALTER TABLE app_serving_fleet_summary ALTER COLUMN summary_id SET NOT NULL;
ALTER TABLE app_serving_fleet_summary ADD CONSTRAINT pk_fleet_summary PRIMARY KEY (summary_id);

-- ── B) Load curve — fleet load per interval, last 48h ───────────────────────
-- Pre-aggregates silver_interval (12M rows) into one row per event_ts. The app
-- filters the trailing `hours` window (default 24h) from this small table.
CREATE OR REPLACE TABLE app_serving_load_curve AS
WITH latest AS (SELECT max(event_ts) AS max_ts FROM silver_interval)
SELECT
  s.event_ts                                                              AS event_ts,
  CAST(sum(s.active_power_w) / 1000.0 AS DOUBLE)                          AS active_power_kw,
  CAST(sum(s.apparent_power_va) / 1000.0 AS DOUBLE)                       AS apparent_power_kva,
  CAST(sum(s.energy_export_wh * 3600.0 / s.interval_seconds) / 1000.0 AS DOUBLE) AS export_kw,
  CAST(count(DISTINCT s.meter_id) AS BIGINT)                              AS meter_count
FROM silver_interval s, latest
WHERE s.event_ts > latest.max_ts - INTERVAL 48 HOURS
GROUP BY s.event_ts;
ALTER TABLE app_serving_load_curve ALTER COLUMN event_ts SET NOT NULL;
ALTER TABLE app_serving_load_curve ADD CONSTRAINT pk_load_curve PRIMARY KEY (event_ts);

-- ── C) Recent reads — latest 500 interval reads (streaming sample) ──────────
CREATE OR REPLACE TABLE app_serving_recent_reads AS
SELECT meter_id, device_type, transformer_id, event_ts,
       voltage_v_avg, current_a_avg, active_power_w,
       power_factor, frequency_hz, energy_export_wh
FROM silver_interval
ORDER BY event_ts DESC
LIMIT 500;
ALTER TABLE app_serving_recent_reads ALTER COLUMN meter_id SET NOT NULL;
ALTER TABLE app_serving_recent_reads ALTER COLUMN event_ts SET NOT NULL;
ALTER TABLE app_serving_recent_reads ADD CONSTRAINT pk_recent_reads PRIMARY KEY (meter_id, event_ts);

-- ── D) Device-type mix — counts per device_type (5 rows) ────────────────────
-- Replaces a full 1M-row silver_meter_dim pull that overview did just to count
-- meters by device_type.
CREATE OR REPLACE TABLE app_serving_device_mix AS
SELECT device_type, CAST(count(*) AS BIGINT) AS n_meters
FROM silver_meter_dim
GROUP BY device_type;
ALTER TABLE app_serving_device_mix ALTER COLUMN device_type SET NOT NULL;
ALTER TABLE app_serving_device_mix ADD CONSTRAINT pk_device_mix PRIMARY KEY (device_type);

-- ── E) Neutral integrity — per-meter (thin copy, PK meter_id) ───────────────
CREATE OR REPLACE TABLE app_serving_neutral_integrity AS
SELECT meter_id, n_points, slope, intercept, r_squared, residual_cv,
       fault_score, is_suspect
FROM gold_neutral_integrity;
ALTER TABLE app_serving_neutral_integrity ALTER COLUMN meter_id SET NOT NULL;
ALTER TABLE app_serving_neutral_integrity ADD CONSTRAINT pk_neutral_integrity PRIMARY KEY (meter_id);

-- ── F) Transformer load — per (transformer × interval) ──────────────────────
CREATE OR REPLACE TABLE app_serving_transformer_load AS
SELECT transformer_id, feeder_id, substation_id, region_id, event_ts,
       n_meters, total_active_power_w, total_apparent_power_va, rating_kva,
       load_factor, is_overloaded, phase_imbalance_pct, is_imbalanced
FROM gold_transformer_load;
ALTER TABLE app_serving_transformer_load ALTER COLUMN transformer_id SET NOT NULL;
ALTER TABLE app_serving_transformer_load ALTER COLUMN event_ts SET NOT NULL;
ALTER TABLE app_serving_transformer_load ADD CONSTRAINT pk_transformer_load PRIMARY KEY (transformer_id, event_ts);

-- ── G) EV/PV rule-based detection — per-meter ───────────────────────────────
CREATE OR REPLACE TABLE app_serving_ev_pv_detection AS
SELECT meter_id, device_type, n_intervals, export_fraction, is_pv,
       pv_confidence, n_bursts, burst_fraction, is_ev, ev_confidence
FROM gold_ev_pv_detection;
ALTER TABLE app_serving_ev_pv_detection ALTER COLUMN meter_id SET NOT NULL;
ALTER TABLE app_serving_ev_pv_detection ADD CONSTRAINT pk_ev_pv_detection PRIMARY KEY (meter_id);

-- ── H) EV/PV model predictions — per-meter ──────────────────────────────────
CREATE OR REPLACE TABLE app_serving_ev_pv_predictions AS
SELECT meter_id, device_type, pred_is_ev, pred_is_pv, ev_proba, pv_proba,
       model_version, scored_ts
FROM gold_ev_pv_predictions;
ALTER TABLE app_serving_ev_pv_predictions ALTER COLUMN meter_id SET NOT NULL;
ALTER TABLE app_serving_ev_pv_predictions ADD CONSTRAINT pk_ev_pv_predictions PRIMARY KEY (meter_id);

-- ── I) Grid topology — per-meter cluster membership ─────────────────────────
CREATE OR REPLACE TABLE app_serving_grid_topology AS
SELECT meter_id, feeder_id, declared_transformer_id, inferred_cluster_id,
       cluster_size, dominant_transformer_id, cluster_purity, agrees_with_declared
FROM gold_grid_topology;
ALTER TABLE app_serving_grid_topology ALTER COLUMN meter_id SET NOT NULL;
ALTER TABLE app_serving_grid_topology ADD CONSTRAINT pk_grid_topology PRIMARY KEY (meter_id);

-- ── J) Cost attribution daily — measured spend snapshot (tiny) ──────────────
CREATE OR REPLACE TABLE app_serving_cost_attribution_daily AS
SELECT usage_date, use_case, layer, sku_name, usage_unit,
       dbu_quantity, cost_usd, snapshot_ts
FROM gold_cost_attribution_daily;
ALTER TABLE app_serving_cost_attribution_daily ALTER COLUMN usage_date SET NOT NULL;
ALTER TABLE app_serving_cost_attribution_daily ALTER COLUMN use_case SET NOT NULL;
ALTER TABLE app_serving_cost_attribution_daily ALTER COLUMN layer SET NOT NULL;
ALTER TABLE app_serving_cost_attribution_daily ALTER COLUMN sku_name SET NOT NULL;
ALTER TABLE app_serving_cost_attribution_daily ALTER COLUMN usage_unit SET NOT NULL;
ALTER TABLE app_serving_cost_attribution_daily ADD CONSTRAINT pk_cost_attribution_daily
  PRIMARY KEY (usage_date, use_case, layer, sku_name, usage_unit);
