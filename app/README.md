# Smart Metering Data Platform — Analytics App

A multi-page **Dash** analytics application over the platform's Gold/Silver
tables (see [`../docs/CONTRACT.md`](../docs/CONTRACT.md) §4–§6). It is **demoable
fully offline**: the default backend synthesises data conforming to the
documented Gold schemas, so no live Databricks tables are required. Flip one
environment variable to read the real SQL Warehouse instead.

## Why Dash (not Streamlit)

The contract (§6) explicitly rules out Streamlit and asks for a richer,
multi-page analytics framework. Dash (Plotly + Flask) gives us:

- true multi-page routing with a persistent sidebar,
- a callback model that cleanly separates **view** (this package's `pages/`)
  from **pure-Python data/transform logic** (`data/`, `transforms/`), which is
  what makes the logic unit-testable without a browser,
- first-class Plotly charts and an interactive `DataTable` for drill-downs,
- a `Dash` object that is a standard WSGI app, so it deploys as a Databricks App
  behind gunicorn with no rework.

## Pages

| Route | Page | What it shows |
|---|---|---|
| `/` | **Live Overview** | Fleet KPIs, 24h load curve, device-type mix, and a streaming-style sample of recent interval reads (refreshes every 5s). |
| `/neutral-integrity` | **Neutral Integrity** (use-case 1) | Fault-score distribution, R²-vs-residual scatter separating healthy/suspect meters, suspect table. |
| `/transformer` | **Transformer Load** (use-case 2) | Transformers by peak load factor with overload/imbalance flags; click a bar to drill into its load profile vs nameplate. |
| `/ev-pv` | **EV / PV Detection** (use-case 3) | PV/EV confidence scatters, detected-vs-declared comparison, detection table. |
| `/topology` | **Grid Topology** (use-case 4, deep-dive) | 3-level drill-down: feeder → inferred cluster → meters, with agreement against the declared transformer. |
| `/cost` | **Cost Estimate** | The MEASURED cost of one end-to-end pipeline run (latest `gold_cost_attribution_daily` snapshot), extrapolated to a month (× runs/month from the `e2e_pipeline` schedule), broken down per use-case and per SKU. No synthetic model. |

## Architecture

```
app/
  config.py            # env-driven AppConfig (backend, catalog/schema, fleet size)
  main.py              # Dash shell: sidebar + page routing (entry point)
  backend_singleton.py # process-wide cached backend
  theme.py             # colours + Plotly layout helpers
  components.py        # reusable UI (KPI cards, panels, DataTable)
  data/                # ── data-access layer (backend-switchable) ──
    base.py              # DataBackend ABC + FleetSummary
    schemas.py           # column contracts (mirror analytics/README.md Gold schemas)
    mock.py              # synthetic backend (default, offline)
    databricks.py        # live SQL-Warehouse backend (lazy import)
  transforms/          # ── pure-Python, unit-tested (no Dash, no Spark) ──
    gold.py              # derive the 4 Gold tables from interval data
    overview.py          # fleet KPIs + load curve
    topology.py          # topology drill-down helpers
    cost.py              # measured-cost rollups + monthly extrapolation
  pages/               # ── view layer (Dash layouts + callbacks) ──
    overview.py  neutral_integrity.py  transformer.py  ev_pv.py
    topology.py  cost.py
```

The **view layer never touches data directly** — it calls a `DataBackend`. The
backend returns DataFrames whose columns/dtypes match `app/data/schemas.py`, so
the mock and live backends are interchangeable. All analytics math is in
`transforms/`, which is what the test-suite exercises.

## Running

### Mock mode (default — fully offline)

```bash
uv pip install -e ".[dev]"      # or ".[app]" for just the runtime deps
uv run python -m app
# open http://localhost:8050
```

No Databricks connection, credentials, or tables required. Tune the synthetic
fleet:

```bash
MOCK_NUM_METERS=2000 MOCK_SEED=7 APP_PORT=8051 uv run python -m app
```

> The mock simulates a representative sample (capped for snappy clustering) and
> linearly scales fleet-level KPIs up to `MOCK_NUM_METERS`, mirroring the
> contract's scaled-simulation + extrapolation model (§2).

### Real mode (live Databricks SQL Warehouse)

```bash
uv pip install -e ".[app,databricks]"

export DATA_BACKEND=databricks
export DATABRICKS_HOST=<workspace-host>.cloud.databricks.com
export DATABRICKS_TOKEN=<pat>          # or rely on the app SP / CLI profile
# catalog + warehouse have no code defaults — supply them for the live backend:
export DATABRICKS_CATALOG=<catalog>
export DATABRICKS_WAREHOUSE_ID=<warehouse-id>
uv run python -m app
```

The real backend selects exactly the documented columns from
`<catalog>.smart_metering.{silver_interval, silver_meter_dim,
gold_neutral_integrity, gold_transformer_load, gold_ev_pv_detection,
gold_grid_topology}`. For the hosted deployment these coordinates are set in
[`../app.yaml`](../app.yaml); see [`../docs/DEPLOY_APP.md`](../docs/DEPLOY_APP.md).

### Configuration reference

| Variable | Default | Purpose |
|---|---|---|
| `DATA_BACKEND` | `mock` | `mock` or `databricks` |
| `DATABRICKS_HOST` | — | Workspace host (real mode) |
| `DATABRICKS_TOKEN` | — | PAT; omit to use the SP / CLI credential chain |
| `DATABRICKS_CATALOG` | — | Unity Catalog catalog (required for `databricks` backend; set by the deployment, e.g. `app.yaml`) |
| `DATABRICKS_SCHEMA` | `smart_metering` | Schema |
| `DATABRICKS_WAREHOUSE_ID` | — | SQL Warehouse id (required for `databricks` backend; set by the deployment / Apps `sql-warehouse` resource) |
| `MOCK_NUM_METERS` | `25000` | Reported fleet size (mock) |
| `MOCK_SEED` | `42` | RNG seed for reproducible synthetic data |
| `APP_HOST` / `APP_PORT` | `0.0.0.0` / `8050` | Server bind address |

## Gold schemas consumed

The app reads the Gold tables exactly as documented in
[`../analytics/README.md`](../analytics/README.md) (PR #3). The in-app column
contracts live in `app/data/schemas.py`:

- **`gold_neutral_integrity`** — `meter_id, n_points, slope, intercept,
  r_squared, residual_cv, fault_score, is_suspect`
- **`gold_transformer_load`** — `transformer_id, feeder_id, substation_id,
  region_id, event_ts, n_meters, total_active_power_w, total_apparent_power_va,
  rating_kva, load_factor, is_overloaded, phase_imbalance_pct, is_imbalanced`
- **`gold_ev_pv_detection`** — `meter_id, device_type, n_intervals,
  export_fraction, is_pv, pv_confidence, n_bursts, burst_fraction, is_ev,
  ev_confidence`
- **`gold_grid_topology`** — `meter_id, feeder_id, declared_transformer_id,
  inferred_cluster_id, cluster_size, dominant_transformer_id, cluster_purity,
  agrees_with_declared`

plus `silver_interval` / `silver_meter_dim` for the overview (CONTRACT §4).

The mock backend's `transforms/gold.py` reproduces these algorithms (OLS V~I
fit, transformer roll-up, burst/export classification, voltage-correlation
clustering) so the offline demo behaves like the real Gold jobs.

## Tests & gates

```bash
uvx ruff check app tests        # lint
uvx black --check app tests     # format
uv run mypy app                 # types (strict)
uv run pytest -q                # data layer + transforms + callback helpers
```

Coverage focuses on the testable core: backend schema-conformance and seeded
signal, each Gold algorithm against hand-built fixtures, the topology/overview
helpers, the measured-cost rollups + monthly extrapolation, and app
routing/registration.
