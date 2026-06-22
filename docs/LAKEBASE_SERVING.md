# Lakebase serving architecture

The Smart Metering app reads its data through a single interface
(`app.data.base.DataBackend`) with three interchangeable implementations:

| `DATA_BACKEND` | Backend | Reads from | Use |
|----------------|---------|-----------|-----|
| `mock` | `MockBackend` | synthetic in-process data | offline dev (default) |
| `databricks` | `DatabricksBackend` | Gold/Silver tables on the **SQL warehouse** | fallback / ad-hoc |
| `lakebase` | `LakebaseBackend` | compact `app_serving_*` tables in **Lakebase Postgres** | **production serving** |

## Why a Lakebase serving layer

The warehouse path runs analytical SQL against the large Gold/Silver tables on
*every page load* — and the overview auto-refreshes every few seconds. The
heaviest reads scan `silver_interval` (~12M rows) and `silver_meter_dim` (1M
rows), and the per-meter pages each read a full 1M-row Gold table.

Lakebase (managed Postgres, OLTP) is built for exactly this low-latency,
high-frequency read pattern. We **reverse-ETL** the small result sets the UI
actually shows into Postgres and point the app at them, so a page load becomes
a handful of indexed Postgres reads instead of multi-million-row warehouse
scans. We do **not** copy the 288M-row `gold_site_forecast` or any raw table —
only pre-aggregated / thin, primary-keyed serving tables.

## What gets synced (and why)

Defined in [`resources/serving/serving_tables.sql`](../resources/serving/serving_tables.sql).
Each is a `CREATE OR REPLACE TABLE app_serving_*` in
`dante_classic_stable_catalog.smart_metering`, with a declared **primary key**
(synced tables require one; this avoids mutating the Gold tables).

| Serving table | Rows | Shape | Replaces |
|---------------|------|-------|----------|
| `app_serving_fleet_summary` | 1 | one row of overview KPIs | ~6 warehouse queries incl. 12M-row scans, per overview tick |
| `app_serving_load_curve` | ~48 | fleet load per interval, last 48h | 12M-row `silver_interval` aggregation |
| `app_serving_recent_reads` | 500 | latest interval reads (stream sample) | `ORDER BY ... LIMIT` over `silver_interval` |
| `app_serving_device_mix` | 5 | meter count per `device_type` | full 1M-row `silver_meter_dim` pull |
| `app_serving_neutral_integrity` | 1M | per-meter (thin) | full Gold table read |
| `app_serving_transformer_load` | 96k | per transformer × interval (thin) | full Gold table read |
| `app_serving_ev_pv_detection` | 1M | per-meter rule verdicts (thin) | full Gold table read |
| `app_serving_ev_pv_predictions` | 1M | per-meter model scores (thin) | full Gold table read |
| `app_serving_grid_topology` | 1M | per-meter cluster membership (thin) | full Gold table read |
| `app_serving_cost_attribution_daily` | ~9 | measured daily spend snapshot | small, but co-located for one backend |

The full `silver_meter_dim` (1M rows) is deliberately **not** materialized —
the only thing the UI needs from it (the device-type composition) is served by
the pre-aggregated `app_serving_device_mix`, which `LakebaseBackend.device_type_mix()`
reads directly. `LakebaseBackend.meter_dim()` raises rather than silently
triggering a large scan.

This serving layer is **independent of the medallion/gold jobs**
(`analytics/jobs/*`): it only *reads* Gold/Silver and writes the `app_serving_*`
copies + their Postgres mirrors.

## Connection & auth

`LakebaseBackend` (`app/data/lakebase.py`) connects over **OAuth** as the app's
service principal:

- SQLAlchemy engine, `postgresql+psycopg` (psycopg 3), `sslmode=require`.
- The `database` resource binding in [`resources/app.yml`](../resources/app.yml)
  attaches the `smart-metering-db` instance and injects the standard
  `PG*` env vars (`PGHOST`/`PGPORT`/`PGDATABASE`/`PGUSER`/`PGPASSWORD`), read in
  `app/config.py`.
- Lakebase OAuth tokens **expire after ~1h**, so rather than rely on the
  one-shot injected `PGPASSWORD`, the backend mints and refreshes its **own**
  credential via the SDK (`generate_database_credential`) when
  `LAKEBASE_INSTANCE_NAME` is set, injecting a fresh token on every (re)connect.
  `pool_recycle` (50 min) forces pooled connections to reconnect before their
  token expires.
- A short TTL memo (`LAKEBASE_CACHE_TTL`, default 60s) collapses the duplicate
  reads a single render issues (e.g. topology reads `grid_topology` 3×).

> On macOS the local resolver can't follow the Lakebase CNAME chain; the ops
> script resolves an explicit `hostaddr` via `dig`. In the hosted Linux app this
> is unnecessary.

## Refreshing the serving tables

Run from the repo root with a profile that can reach the warehouse + instance
(default `fevm-dante-classic-stable`):

```bash
# 1. Rebuild the compact app_serving_* Delta tables from Gold/Silver
python resources/serving/setup_lakebase.py --sql-only

# 2a. Managed path (preferred): register a UC database catalog over the instance
#     and create/refresh a SNAPSHOT synced table per serving table.
python resources/serving/setup_lakebase.py
```

### Permission note — synced tables vs direct load

The managed path registers a **UC database catalog** over the Postgres
instance, which requires `CREATE CATALOG` on the metastore. In this workspace
that grant is **not** currently held by the deploying user, so catalog
registration fails with `PermissionDenied: ... CREATE CATALOG on Metastore`.

Until an admin grants `CREATE CATALOG` (or pre-registers the
`smart_metering_pg` database catalog), use the **direct-load** fallback, which
performs the same reverse-ETL by reading each `app_serving_*` Delta table over
the warehouse and `COPY`-ing it straight into the Postgres `public` schema — no
UC catalog needed:

```bash
# 2b. Direct-load fallback (no CREATE CATALOG required). --no-sql skips the
#     Delta rebuild if you just ran --sql-only.
python resources/serving/setup_lakebase.py --no-sql --direct-load
```

The direct load is point-in-time (re-run to refresh). The synced-table path is
the managed, schedulable equivalent and remains the production target once the
catalog can be registered.

> **Service-principal grant:** the deployed app connects as its own SP Postgres
> role. The direct load `GRANT SELECT ... TO PUBLIC` so that role can read; for
> tighter control, grant `SELECT` to the specific SP role instead. (Synced
> tables created via the managed path inherit UC governance and skip this step.)

## Cost note

The `smart-metering-db` instance is **Lakebase Provisioned, capacity `CU_1`**,
which carries a standing (always-on) compute cost while running — independent of
app traffic. To pause billing when the demo is idle:

```bash
databricks database stop-database-instance --name smart-metering-db --profile fevm-dante-classic-stable
databricks database start-database-instance --name smart-metering-db --profile fevm-dante-classic-stable
```

This trades the warehouse's per-query cost for a flat instance cost; it pays off
because the overview refreshes constantly. For a bigger fleet or higher QPS,
consider scaling capacity (`CU_2`+) rather than reverting to the warehouse path.
