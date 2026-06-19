# Deploying the Smart Metering Analytics App (Git-backed Databricks App)

The multi-page Dash analytics app ships as a **hosted Databricks App**,
provisioned through this project's Asset Bundle. Once deployed it gets a real
workspace URL and reads the live Gold/Silver tables via a SQL Warehouse using
the app's own service principal.

> **This workspace requires Git-backed apps.** `fevm-dante-classic-stable`
> rejects apps deployed from bundle-uploaded workspace files with:
> `400 INVALID_PARAMETER_VALUE — "Git repository is required for Databricks
> Apps in this workspace. Please specify a Git repository for your app …"`.
> The app is therefore configured to deploy **directly from the GitHub repo**,
> not from uploaded files. See [Git-backed mechanism](#git-backed-mechanism).

- Bundle app resource: [`resources/app.yml`](../resources/app.yml) →
  `resources.apps.smart_metering_app` (app name `smart-metering-app`). It uses
  `git_repository` + `git_source` instead of a top-level `source_code_path`.
- Runtime manifest: [`app.yaml`](../app.yaml) at the repo root (run command +
  env). The app source root is the repo root, because the gunicorn entrypoint
  `app.main:server` and the `app` package's `cost_model` import both resolve
  off it. To serve from the repo root, `git_source.source_code_path` is
  **omitted** (not set to `"."` — see [the gotcha](#gotcha-source_code_path--breaks-the-deploy)).
- Python deps: [`requirements.txt`](../requirements.txt) (the Apps runtime runs
  `pip install -r requirements.txt`).

The app runs the live backend (`DATA_BACKEND=databricks`); host and
service-principal credentials are injected by the Apps runtime (never
hardcoded). Local development still defaults to the offline mock backend —
`uv run python -m app`.

---

## Git-backed mechanism

The app resource is wired to the public GitHub repo and branch `main`:

```yaml
# resources/app.yml  (excerpt)
resources:
  apps:
    smart_metering_app:
      name: smart-metering-app
      git_repository:
        provider: gitHub        # provider enum, NOT the credential auth type
        url: https://github.com/danteliew6/smart-metering-data-platform
      git_source:
        branch: main            # source_code_path OMITTED → serves repo root
```

- `git_repository` (subfields `provider`, `url`) says **where** the repo is.
- `git_source` (subfields `branch`/`tag`/`commit` [+ optional
  `source_code_path`]) pins **which** ref to deploy. We omit `source_code_path`
  so the runtime serves the **repo root** — see the gotcha below.
- Both fields are present on the App resource in the bundle schema shipped with
  the CLI in use here (**v1.3.0**) — verify with
  `databricks bundle schema | grep -A2 git_repository`.
- There is **no** top-level `source_code_path` — that field is only for
  bundle-uploaded workspace files, which this workspace rejects.

### Gotcha: `source_code_path: "."` breaks the deploy

**Symptom.** A git-backed deploy fails even though `app.yaml` at the repo root
has a valid `command`:

```text
[BUILD] [INFO]  Cloning git repository: …/smart-metering-data-platform (branch: main)
[BUILD] [INFO]  Successfully downloaded and extracted git repository
[BUILD] [ERROR] Error deploying app: error loading app spec from app.yml
```
```text
active_deployment: FAILED
  "No command to run and no Python file found. Please add a 'command' field
   to your app.yml file."
```

**Root cause.** The deployment was configured with `git_source.source_code_path:
"."`. The Apps git-backed runtime clones/extracts the repo fine, but it does
**not** resolve the literal `"."` to the repo root, so it never finds the
root `app.yaml` and reports "no command". The manifest, its `command` list, and
its location are all correct — the bad value is the `"."`.

**Fix.** **Omit** `source_code_path`. Per the App-deployment schema
(`databricks bundle schema`, CLI v1.3.0):

> `git_source.source_code_path` — "Relative path to the app source code within
> the Git repository. **If not specified, the root of the repository is used.**"

So "repo root" is expressed by leaving the field out, *not* by `"."`. Verified
on `fevm-dante-classic-stable`: omitting it → deployment **SUCCEEDED**, app
**RUNNING**; setting `"."` → **FAILED** with the error above. Same commit, same
`app.yaml` — the only difference is the presence of `source_code_path`.

### Repo ownership and Git authentication

This app is backed by the user's **personal GitHub account `danteliew6`**:
`https://github.com/danteliew6/smart-metering-data-platform` (branch `main`).
The repo is **public**, so cloning it requires no secret.

`provider: gitHub` is the repository's provider; it is **not** a credential auth
type. The GitRepository object carries only `provider` + `url` (no
`credential_id`), so the app resource does not pin a specific credential — a
public repo clones without one.

> ⚠️ **Do NOT use the enterprise "FE field eng" credential** (git_username
> `dante-liew_data`, provider `gitHubOAuth`, credential_id `850382563458553`)
> for this app. That credential belongs to a different, enterprise account — it
> is not the owner of this repo. Right now it is the only credential registered
> in the workspace (`databricks git-credentials list`), but it must not be the
> one this app authenticates with.

**Prerequisite — a credential is only needed for a *private* repo.** Per the
Databricks Apps docs, a **public** Git-backed app clones with no credential,
whereas a **private** repo requires a registered Git credential for the app's
service principal. This repo is public, so you should not need this step. Only
if Git-backed app creation unexpectedly fails asking for a credential, register
a **`danteliew6`-scoped** PAT credential (a fine-grained or classic GitHub PAT
created under the `danteliew6` account; read access to the repo is sufficient):

```bash
# Register a danteliew6 GitHub credential (NOT the enterprise one).
# Flags per `databricks git-credentials create --help`: positional GIT_PROVIDER
# (gitHub) plus --git-username / --personal-access-token. Add
# --is-default-for-provider only if you want danteliew6 to be the workspace
# default for GitHub (it would displace the existing default).
databricks git-credentials create gitHub \
  --git-username danteliew6 \
  --personal-access-token <danteliew6-PAT> \
  -p fevm-dante-classic-stable
```

Because the repo is public, no PAT is needed for the clone itself — only run the
above for a private repo (or in the unlikely case the workspace insists on a
credential being present).

---

## 1. Deploy

```bash
cd <repo-root>

# 0. (Optional) Inspect registered git-credentials. The repo is public so no
#    credential is required to clone it; only register a danteliew6 credential
#    (see "Repo ownership and Git authentication") if app creation demands one.
#    Do NOT rely on the enterprise "FE field eng" / dante-liew_data credential.
databricks git-credentials list -p fevm-dante-classic-stable

# 1. Validate (confirms the git-backed app resource parses).
databricks bundle validate -t dev -p fevm-dante-classic-stable

# 2. Deploy: provisions the app resource pointing at the danteliew6 GitHub repo.
#    The Apps runtime clones
#    github.com/danteliew6/smart-metering-data-platform@main — no source upload.
databricks bundle deploy -t dev -p fevm-dante-classic-stable

# 3. Apps must be started after deploy — this creates compute, clones the repo,
#    runs pip install -r requirements.txt, and starts gunicorn.
databricks bundle run smart_metering_app -t dev -p fevm-dante-classic-stable
```

> Make sure branch `main` of the `danteliew6` repo is **pushed** before
> deploying — the app clones from GitHub, so only committed-and-pushed code is
> served.
>
> First `bundle run` can take a few minutes while the app's compute starts, the
> repo is cloned, and `pip install -r requirements.txt` runs.

### Verified one-shot deploy (no full `bundle deploy`)

Once the app resource exists, you can (re)deploy **just the app** from `main`
without touching any other bundle resource (jobs, the medallion pipeline) by
triggering a git-backed deployment directly. This is the exact command verified
to take the app to **RUNNING** on `fevm-dante-classic-stable` — note
`git_source` carries **no** `source_code_path` (serves repo root; see the
[gotcha](#gotcha-source_code_path--breaks-the-deploy)):

```bash
cat > /tmp/deploy.json <<'JSON'
{ "mode": "SNAPSHOT", "git_source": { "branch": "main" } }
JSON

databricks apps deploy smart-metering-app \
  --json @/tmp/deploy.json -p fevm-dante-classic-stable
```

A successful response shows `status.state: SUCCEEDED` ("App started
successfully") and resolves `git_source.resolved_commit` to the tip of `main`.
The app repository (`git_repository`) is taken from the existing app config, so
the body only needs the ref. Use `--mode AUTO_SYNC` instead of `SNAPSHOT` to
keep the app tracking new commits on `main` automatically.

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
