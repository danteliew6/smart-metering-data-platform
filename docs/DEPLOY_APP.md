# Deploying the Smart Metering Analytics App (Hosted Databricks App)

The multi-page Dash analytics app ships as a **hosted Databricks App**,
provisioned through this project's Asset Bundle. Once deployed it gets a real
workspace URL and reads the live Gold/Silver tables via a SQL Warehouse using
the app's own service principal.

- Bundle app resource: [`resources/app.yml`](../resources/app.yml) →
  `resources.apps.smart_metering_app` (app name `smart-metering-app`).
- Runtime manifest: [`app.yaml`](../app.yaml) at the repo root (run command +
  env). The app source root is the repo root, because the gunicorn entrypoint
  `app.main:server` and the `app` package's `cost_model` import both resolve
  off it.
- Python deps: [`requirements.txt`](../requirements.txt) (the Apps runtime runs
  `pip install -r requirements.txt`).

The app runs the live backend (`DATA_BACKEND=databricks`); host and
service-principal credentials are injected by the Apps runtime (never
hardcoded). Local development still defaults to the offline mock backend —
`uv run python -m app`.

---

## 1. Deploy

```bash
cd <repo-root>

# Validate (confirms the app resource parses).
databricks bundle validate -t dev -p fevm-dante-classic-stable

# Deploy: uploads the source (app.yaml, requirements.txt, app/, cost_model/, …)
# and provisions the app resource.
databricks bundle deploy -t dev -p fevm-dante-classic-stable

# Apps must be started after deploy — this creates compute and starts gunicorn.
databricks bundle run smart_metering_app -t dev -p fevm-dante-classic-stable
```

> First `bundle run` can take a few minutes while the app's compute starts and
> `pip install -r requirements.txt` runs.

## 2. Get the URL

```bash
# Either via the bundle resource …
databricks bundle summary -t dev -p fevm-dante-classic-stable     # shows the app URL once deployed

# … or directly:
databricks apps list -p fevm-dante-classic-stable
databricks apps get smart-metering-app -p fevm-dante-classic-stable   # .url field
```

Expected URL pattern (workspace_id `7474647641788932`):

```
https://smart-metering-app-7474647641788932.aws.databricksapps.com
```

Tail logs (use this first whenever something looks wrong):

```bash
databricks apps logs smart-metering-app -p fevm-dante-classic-stable
```

---

## 3. REQUIRED manual grants for the app service principal

> **Without these grants the hosted app starts but every page fails to read
> data** — the live backend will raise on the first SQL query. They are *not*
> applied by `bundle deploy`; you must run them once after the app exists.

Each deployed app runs as its own **service principal**. After the first
deploy, find that SP's id (application/client id):

```bash
databricks apps get smart-metering-app -p fevm-dante-classic-stable \
  | grep -i service_principal      # service_principal_client_id / _id / _name
```

Let `:sp` be that service principal (use the SP **application id**, or its
display name, in the `GRANT ... TO` clause — quote it with backticks). Then run
the following SQL on the **same SQL warehouse** the app uses (warehouse id
`114b2f7bfa1273b1`), e.g. via `databricks sql` or a SQL editor:

```sql
-- Unity Catalog traversal: catalog + schema.
GRANT USE CATALOG ON CATALOG dante_classic_stable_catalog              TO `:sp`;
GRANT USE SCHEMA  ON SCHEMA  dante_classic_stable_catalog.smart_metering TO `:sp`;

-- SELECT on exactly the 6 tables the app reads (app/data/databricks.py):
GRANT SELECT ON TABLE dante_classic_stable_catalog.smart_metering.silver_interval        TO `:sp`;
GRANT SELECT ON TABLE dante_classic_stable_catalog.smart_metering.silver_meter_dim        TO `:sp`;
GRANT SELECT ON TABLE dante_classic_stable_catalog.smart_metering.gold_neutral_integrity  TO `:sp`;
GRANT SELECT ON TABLE dante_classic_stable_catalog.smart_metering.gold_transformer_load   TO `:sp`;
GRANT SELECT ON TABLE dante_classic_stable_catalog.smart_metering.gold_ev_pv_detection    TO `:sp`;
GRANT SELECT ON TABLE dante_classic_stable_catalog.smart_metering.gold_grid_topology      TO `:sp`;
```

> Shortcut: `GRANT SELECT ON SCHEMA dante_classic_stable_catalog.smart_metering
> TO `:sp`;` covers all current and future tables in the schema if you prefer
> not to enumerate them.

### Warehouse access

The SP also needs to be able to use the SQL warehouse. Grant `CAN_USE` on the
warehouse (UI: SQL Warehouses → the warehouse → Permissions → add the app SP
with **Can use**), or via the CLI:

```bash
databricks warehouses set-permissions 114b2f7bfa1273b1 -p fevm-dante-classic-stable \
  --json '{"access_control_list":[{"service_principal_name":"<sp-application-id>","permission_level":"CAN_USE"}]}'
```

---

## Optional: wire the warehouse as an Apps resource

`app.yaml` sets `DATABRICKS_WAREHOUSE_ID` to the literal warehouse id so the
bundle is self-contained. The portable alternative is to add the warehouse as a
named app **resource** (key `sql-warehouse`) and reference it from `app.yaml`:

```yaml
env:
  - name: DATABRICKS_WAREHOUSE_ID
    valueFrom: sql-warehouse
```

Add the resource via the Apps UI (Configure → + Add resource → SQL warehouse,
permission **Can use**) or `databricks apps add-resource`. This also handles the
warehouse `CAN_USE` grant for the SP automatically.

---

## What changed to make this deployable

- `app/main.py` exposes a module-level `server = app.server` (the Flask WSGI
  app under Dash) so gunicorn can target `app.main:server`. `python -m app`
  still runs the same app on Dash's dev server for local work.
- `app/config.py` no longer hardcodes the dev workspace catalog/warehouse —
  those are sourced from env (set in `app.yaml`) with empty fallbacks, so the
  mock backend runs with no env set and nothing dev-specific ships in code.
- `app.yaml` (run command + live-backend env), `requirements.txt` (runtime
  deps incl. gunicorn), and `resources/app.yml` (the bundle app resource).
