# Cost Attribution

Make every smart-metering Databricks workload's cost **attributable per
use-case**, so you can answer:

1. **TOTAL** smart-metering cost over a window,
2. cost **BY use_case**,
3. cost **BY use_case × SKU**.

This works by tagging every compute with `custom_tags`, then pricing
`system.billing.usage` against `system.billing.list_prices` filtered to those
tags. Because `system.billing` is **not real-time**, a daily job also snapshots
the prior day's cost into a Delta table the app reads.

## Tag scheme

Every cluster in `resources/*.yml` carries four custom tags:

| Tag | Values | Purpose |
|---|---|---|
| `project` | `smart-metering` (constant) | isolation filter — the only tag every query filters on |
| `layer` | `bronze` \| `silver` \| `gold` \| `ml` \| `serving` | medallion layer of the workload |
| `use_case` | canonical key (below) | the unit cost is attributed to |
| `component` | the `task_key` | finest grain (one task) |

A coarse job-level `tags: { project: smart-metering }` block is set on each job
as a fallback, but for **classic** compute the **cluster-level** `custom_tags`
are what carry `use_case` into `system.billing.usage.custom_tags`.

### Serverless compute & attribution (the batch tasks)

Per the compute policy, the **batch** tasks (the seven `medallion_analytics`
tasks + `cost_snapshot`) now run on **serverless** jobs compute; only the
continuous `stream_silver` upsert stays **classic** (and so keeps its
cluster-level `custom_tags` unchanged).

Serverless compute has **no cluster**, so it cannot carry the per-task cluster
`custom_tags` the classic setup relied on. What is available, verified against
this workspace's `system.billing.usage`:

- **Job-level `tags` DO propagate** into `system.billing.usage.custom_tags` for
  serverless job usage — so `custom_tags['project'] = 'smart-metering'` (set as a
  job tag on every job) still isolates our serverless rows.
- Serverless **job** usage exposes `job_id` / `job_run_id` / `job_name` and the
  job-level `custom_tags`, but **no per-task identity**:
  `usage_metadata.notebook_path`, `run_name`, and any task key are **NULL for all
  job usage** (classic and serverless alike) in this workspace.

The shared attribution SQL (`analytics/jobs/cost_attribution_sql.py`, reused by
both the daily snapshot and the three ad-hoc `.sql` files) resolves each row's
`use_case`/`layer` by precedence:

1. `custom_tags['use_case']` — classic cluster tag, **or** a serverless
   single-task job's job tag;
2. our **per-task notebook map** keyed on `usage_metadata.notebook_path` (one
   notebook ⇒ one use_case);
3. our **coarse per-job fallback** keyed on `usage_metadata.job_name`.

A row is counted as ours iff it carries our `project` tag **or** matches our
identity CASE, so another project's generic `use_case` tag is never swept in.

This gives **full per-use_case attribution** for:
- every **classic** task (path 1, cluster tags) — including `stream_silver`;
- the **single-task serverless** `cost_snapshot` job — its job-level `tags` carry
  the full `{project, layer, use_case: _cost_ops, component}` taxonomy (path 1).

**KNOWN LIMITATION — multi-task serverless job.** `medallion_analytics` is a
single job with seven tasks spanning several use_cases. Job-level tags are
job-wide (so they cannot encode a per-task `use_case`), and — as measured above —
serverless job usage exposes no per-task key, and `notebook_path` is NULL for job
usage. So path 1 and path 2 cannot fire per task today, and the seven tasks'
serverless DBUs are attributed only at **job** granularity via path 3: they land
in the **`_medallion_serverless_batch`** bucket (underscore-prefixed = internal /
excludable), not split per individual use_case. We surface this honestly rather
than faking a split. Two supported ways to recover the per-use_case split when
needed: (a) Databricks begins populating `usage_metadata.notebook_path` for
serverless job tasks — path 2 then auto-activates with no SQL change (the map is
already in place); or (b) split `medallion_analytics` into one job per use_case
so each can carry a `use_case` job tag (path 1). Per-use_case **budget policies**
are also job-level, so they do not solve the multi-task case either.

> Whenever the notebook→use_case map changes, regenerate the `.sql` files with
> `python -m cost_attribution._generate_sql` (a test asserts they stay in sync).

### Granularity fix — one cluster per use-case

The four Gold tasks previously shared one `job_cluster` (`analytics_cluster`).
A shared cluster pools all its tasks' DBUs under one set of tags, so
per-`use_case` billing is **impossible** to recover. This branch gives every
task its **own** task-scoped `new_cluster` (same spark version / node type /
workers / libraries as before) carrying its own `use_case` tag, so each
use-case's DBUs land on a distinctly-tagged cluster.

> This per-cluster tagging still applies to the **classic** `stream_silver`
> task. The **batch** tasks have since moved to **serverless** (no cluster) — see
> _Serverless compute & attribution_ above for how their `use_case` is recovered
> and the one bucketing limitation.

### Tagged workloads

| Job | Task | layer | use_case | component |
|---|---|---|---|---|
| generator_ingest | `bronze_ingest` | bronze | `realtime_ingestion` | bronze_ingest |
| generator_ingest | `generate_stream` | bronze | `_generator` | generate_stream |
| medallion_analytics | `build_silver` | silver | `_silver_etl` | build_silver |
| medallion_analytics | `gold_neutral_integrity` | gold | `neutral_integrity` | gold_neutral_integrity |
| medallion_analytics | `gold_transformer_load` | gold | `transformer_aggregation` | gold_transformer_load |
| medallion_analytics | `gold_ev_pv_detection` | gold | `ev_pv_detection` | gold_ev_pv_detection |
| medallion_analytics | `gold_grid_topology` | gold | `grid_topology_mapping` | gold_grid_topology |
| medallion_analytics | `train_ev_pv` | ml | `ev_pv_detection` | train_ev_pv |
| medallion_analytics | `score_ev_pv` | ml | `ev_pv_detection` | score_ev_pv |
| cost_snapshot | `cost_snapshot` | serving | `_cost_ops` | cost_snapshot |

The `use_case` / `layer` columns above are the **canonical** attribution for
each task. On classic compute they are cluster `custom_tags`; on serverless they
are recovered per the precedence in _Serverless compute & attribution_ (job tag
for `cost_snapshot`; the `_medallion_serverless_batch` bucket for the seven
`medallion_analytics` tasks until per-task serverless identity is available).

Notes:
- `transformer_load`'s tag value is **`transformer_aggregation`** — it matches
  the `cost_model` pricing key, not the task name.
- **`realtime_ingestion`** is a first-class use-case in its own right (real-time
  interval-data ingestion), not shared overhead.
- Underscore-prefixed values (`_silver_etl`, `_generator`, `_cost_ops`) are
  internal/shared lines, not customer-facing use-cases. `_generator` is the
  synthetic test harness and is **excludable** from real-cost extrapolation.

## Pricing semantics

All three queries share one priced CTE: join `usage` to `list_prices` on
`sku_name` + `usage_unit` within the price effective window, then multiply.

```sql
LEFT JOIN system.billing.list_prices lp
  ON u.sku_name = lp.sku_name
 AND u.usage_unit = lp.usage_unit
 AND u.usage_end_time >= lp.price_start_time
 AND u.usage_end_time <  COALESCE(lp.price_end_time, TIMESTAMP '2999-01-01')
-- cost_usd = u.usage_quantity * lp.pricing.default
WHERE u.custom_tags['project'] = 'smart-metering'
```

The far-future sentinel (`2999-01-01`) closes an open-ended price window
(`price_end_time IS NULL`, i.e. the current price).

## The three live queries (ad-hoc)

For ad-hoc analysis, run the `.sql` files directly. Each binds `:start` and
`:end` as inclusive `YYYY-MM-DD` dates:

- [`total.sql`](total.sql) — `(1)` single TOTAL number.
- [`by_use_case.sql`](by_use_case.sql) — `(2)` cost + DBU per use_case.
- [`by_use_case_x_sku.sql`](by_use_case_x_sku.sql) — `(3)` cost per use_case × SKU.

## The daily snapshot (the app's data path)

`system.billing` is **not real-time** — usage rows lag hours, up to a day. So
the app must **not** query billing live for "yesterday's cost". Instead, the
scheduled job `smart_metering_cost_snapshot`
(`analytics/jobs/cost_snapshot.py`, `resources/cost_snapshot.yml`) prices the
prior day's tagged usage every morning and UPSERTs it into:

**`dante_classic_stable_catalog.smart_metering.gold_cost_attribution_daily`**

| Column | Type | Meaning |
|---|---|---|
| `usage_date` | DATE | the billed day |
| `use_case` | STRING | use_case tag (`(untagged)` if missing) |
| `layer` | STRING | layer tag |
| `sku_name` | STRING | billing SKU |
| `usage_unit` | STRING | DBU / unit |
| `dbu_quantity` | DOUBLE | summed usage_quantity |
| `cost_usd` | DOUBLE | summed `usage_quantity × pricing.default` |
| `snapshot_ts` | TIMESTAMP | when the snapshot ran |

This table is the **canonical cost-attribution contract** the app reads. The
write is idempotent: re-running for a date replaces that date's partition
(Delta `replaceWhere`) rather than double-counting. The bundle job is **PAUSED**
by default so it never auto-runs until enabled.

## Python runner

[`query.py`](query.py) runs either mode against warehouse `114b2f7bfa1273b1`
and returns pandas DataFrames:

```python
from cost_attribution import query

# Live ad-hoc (billing lags up to a day):
df = query.run_live("by_use_case", "2026-06-01", "2026-06-15")

# Snapshot (the app's previous-day path):
df = query.run_snapshot("2026-06-15", "2026-06-15")            # per use_case
df = query.run_snapshot("2026-06-15", "2026-06-15", by_sku=True)  # × SKU
```

Connection comes from `DATABRICKS_SERVER_HOSTNAME` / `DATABRICKS_TOKEN` (or
explicit args). The connector (`databricks-sql-connector`) is an **optional**
dependency, imported lazily — `query.py` imports cleanly offline, and the
SQL/param builders are unit-tested without any warehouse.

## Integration contract with `cost_model` (later task)

`cost_model/` is **not** on this branch (it branched from `medallion`). Do not
add it here. When a later task wires measured → modeled cost, the by-`use_case`
measured cost maps onto `cost_model`'s `pricing.yaml` use_case keys:

**Measured here (have real workloads + tags):**
`neutral_integrity`, `transformer_aggregation`, `ev_pv_detection`,
`grid_topology_mapping`, and `realtime_ingestion` (its own line).

**Model-only (no workload yet — modeled cost only):**
`outage_detection`, `voltage_var_optimization`, `energy_theft_detection`,
`asset_health_maintenance`, `load_forecasting`.

**Excludable:** `_generator` (synthetic test harness); the internal `_silver_etl`
and `_cost_ops` lines are shared/overhead, allocate or exclude per the model's
policy.

A later task will:
1. Feed the **measured** per-use_case cost (from `gold_cost_attribution_daily`)
   into `cost_model`'s extrapolation to calibrate the modeled unit costs.
2. Wire the app `/cost` page to read `gold_cost_attribution_daily` so it can
   backtrack the **previous day's** cost per use_case without querying billing
   live.
