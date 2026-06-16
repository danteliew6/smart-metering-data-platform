# Medallion Analytics — Silver + Gold

This component implements the Silver transforms and the four built network-analytics
use-cases (the Gold layer) from [`../docs/CONTRACT.md`](../docs/CONTRACT.md) §4–§5.

The analytical math lives in **pure-Python** modules under `analytics/core/`
(numpy/pandas only, **no PySpark**) so it is deterministic and unit-testable on
a laptop. The Spark jobs under `analytics/jobs/` are **thin wrappers**: each
reads the relevant Silver columns into pandas and calls a core function, then
writes the result to its Gold Delta table.

```
analytics/
  core/              # pure-Python, unit-tested (numpy/pandas only)
    power.py             # power-triangle math + signed-net convention
    silver.py            # raw-payload parse / type / dedup -> silver_interval
    neutral_integrity.py # use-case 1: per-meter V~I regression
    transformer.py       # use-case 2: transformer roll-up + overload/imbalance
    ev_pv.py             # use-case 3: EV/PV classification
    topology.py          # use-case 4: voltage-correlation clustering
  jobs/              # thin Spark wrappers (lazy pyspark import)
    _common.py           # table names (CONTRACT §1/§4) + write helpers
    silver_interval.py   # bronze_meter_raw -> silver_interval (+ silver_meter_dim)
    gold_neutral_integrity.py
    gold_transformer_load.py
    gold_ev_pv_detection.py
    gold_grid_topology.py
    gold_ev_pv_predictions.py  # ML batch inference -> gold_ev_pv_predictions
  ml/                # supervised EV/PV classifier (sklearn + MLflow/UC)
    features.py          # per-meter feature builder (reused by train + score)
    train_ev_pv.py       # train RF + register to UC Model Registry
```

## Silver

`silver_interval.py` reads the verbatim JSON lines from `bronze_meter_raw`,
parses/types them through `core.silver.parse_payloads` (run via `mapInPandas`,
so the Spark path uses the *same* code the unit tests cover), dedups on the
`(meter_id, event_ts)` natural key, and writes the two Silver tables from the
contract:

- **`silver_interval`** — one typed row per (meter, interval). Per-phase
  `voltage_v` / `current_a` arrays are aggregated to avg/min/max + an avg
  current, while the raw arrays are preserved in `voltage_phase` /
  `current_phase` (the transformer use-case needs the per-phase currents). The
  **power triangle** is reconciled on the *magnitude* per the generator's sign
  convention: `active_power_w` stays the **signed net** real power (negative =
  exporting), and `apparent² = |active|² + reactive²`. For this synthetic
  prototype `reactive_power_var` (Q) is **always derived** from the reconciled
  `apparent` and `|active|` rather than trusted verbatim, and `power_factor` is
  derived from the same reconciled `|active| / apparent`, so all three legs stay
  mutually consistent.
- **`silver_meter_dim`** — one row per meter with the stable topology chain
  (`region → substation → feeder → transformer`); `install_date`/`lat`/`lon`
  are emitted null for later enrichment (not in the message contract).

## Gold — table schemas (for the app)

All tables in `dante_classic_stable_catalog.smart_metering`, full-overwrite
snapshots recomputed over a Silver window (idempotent re-runs).

### `gold_neutral_integrity` — use-case 1

Per-meter linear regression of `voltage_v_avg ~ current_a_avg`. A neutral fault
distorts the V~I relation, inflating residual scatter and weakening the fit.

| Column | Type | Meaning |
|---|---|---|
| `meter_id` | string | meter |
| `n_points` | int | intervals used in the fit |
| `slope` | double | OLS slope (V per A) |
| `intercept` | double | OLS intercept (V) |
| `r_squared` | double | fit quality (0–1) |
| `residual_cv` | double | residual std / mean voltage (scatter) |
| `fault_score` | double | blended anomaly score (`200·residual_cv + 0.5·(1−R²)`) |
| `is_suspect` | bool | `fault_score ≥ threshold` (default 1.0) |

### `gold_transformer_load` — use-case 2

Load rolled up per `(transformer_id, event_ts)` with overload + imbalance flags.

| Column | Type | Meaning |
|---|---|---|
| `transformer_id`, `feeder_id`, `substation_id`, `region_id` | string | topology |
| `event_ts` | timestamp | interval |
| `n_meters` | int | meters on the transformer this interval |
| `total_active_power_w` | double | **signed** sum (export offsets import) |
| `total_apparent_power_va` | double | summed apparent load (thermal view) |
| `rating_kva` | double | nameplate (supplied, else peak×1.25 estimate) |
| `load_factor` | double | apparent kVA / rating |
| `is_overloaded` | bool | `load_factor ≥ 0.80` |
| `phase_imbalance_pct` | double | worst per-meter `max │phase − mean│ / mean × 100` in the interval |
| `is_imbalanced` | bool | imbalance ratio `≥ 0.20` |

> **Limitation:** `phase_imbalance_pct` is the **worst single meter's** per-phase
> imbalance within the (transformer, interval) group, not the imbalance of the
> aggregate per-phase current summed across all the transformer's meters. The
> roll-up sums total active/apparent power but does not carry per-phase current
> sums, so true transformer-level phase imbalance is out of scope for this
> prototype; the per-meter-worst proxy still surfaces a transformer with a badly
> imbalanced customer.

### `gold_ev_pv_detection` — use-case 3

Per-meter classification from load shape + export signature (independent of the
`device_type` label).

| Column | Type | Meaning |
|---|---|---|
| `meter_id` | string | meter |
| `device_type` | string | declared type (for comparison only) |
| `n_intervals` | int | intervals observed |
| `export_fraction` | double | fraction of intervals net-exporting |
| `is_pv` | bool | `export_fraction ≥ 0.05` |
| `pv_confidence` | double | 0–1, saturates at ~3× threshold |
| `n_bursts` | int | high-current burst intervals (robust MAD outlier + abs floor) |
| `burst_fraction` | double | fraction of intervals that are bursts |
| `is_ev` | bool | `n_bursts ≥ 2` |
| `ev_confidence` | double | 0–1 |

### `gold_grid_topology` — use-case 4 (deep-dive)

Voltage-correlation clustering inferring shared-transformer membership, run
**per feeder** (`gold_grid_topology.map_topology_by_feeder`), with a
feeder-namespaced cluster id.

| Column | Type | Meaning |
|---|---|---|
| `meter_id` | string | meter |
| `feeder_id` | string | feeder the clustering was partitioned on |
| `declared_transformer_id` | string | transformer from the topology record |
| `inferred_cluster_id` | string | `<feeder_id>-<local cluster>` |
| `cluster_size` | int | meters in the inferred cluster |
| `dominant_transformer_id` | string | most common declared TX in the cluster |
| `cluster_purity` | double | fraction of the cluster on the dominant TX |
| `agrees_with_declared` | bool | declared TX == dominant TX |

### `gold_ev_pv_predictions` — ML (supervised EV/PV classifier)

Batch-inference output of the supervised model (see [ML](#ml--supervised-evpv-classifier)).
One row per meter, written by `analytics/jobs/gold_ev_pv_predictions.py`. This
table is the **canonical contract** the Dash app mirrors — **column order
matters**.

| Column | Type | Meaning |
|---|---|---|
| `meter_id` | string | meter |
| `device_type` | string | declared type (carried for comparison; not a model input) |
| `pred_is_ev` | boolean | model verdict: EV charger site (`ev_proba ≥ 0.5`) |
| `pred_is_pv` | boolean | model verdict: PV prosumer (`pv_proba ≥ 0.5`) |
| `ev_proba` | double | P(EV), 0–1 |
| `pv_proba` | double | P(PV), 0–1 |
| `model_version` | string | UC Model Registry version scored |
| `scored_ts` | timestamp | when the batch ran (cluster clock) |

### `gold_cost_attribution_daily` — cost attribution (canonical contract)

Prior-day Databricks spend per use-case, written by
`analytics/jobs/cost_snapshot.py` (the scheduled `smart_metering_cost_snapshot`
job, PAUSED by default). `system.billing` is **not real-time** — usage rows lag
hours, up to a day — so the app reads this **logged snapshot** rather than
querying billing live. This table is the **canonical cost-attribution
contract**; **column order matters**. The write is idempotent: re-running for a
date replaces that date's partition (Delta `replaceWhere`). See
[`../cost_attribution/README.md`](../cost_attribution/README.md) for the tag
scheme and pricing semantics.

| Column | Type | Meaning |
|---|---|---|
| `usage_date` | date | the billed day |
| `use_case` | string | `use_case` tag (`(untagged)` if missing) |
| `layer` | string | `layer` tag |
| `sku_name` | string | billing SKU |
| `usage_unit` | string | DBU / unit |
| `dbu_quantity` | double | summed `usage_quantity` |
| `cost_usd` | double | summed `usage_quantity × pricing.default` |
| `snapshot_ts` | timestamp | when the snapshot ran |

## How the Gold algorithms work

- **Neutral integrity** — OLS fit `V ~ a·I + b` per meter; the seeded fault
  injects a time-varying common-mode voltage distortion plus current noise, so
  the residual coefficient-of-variation spikes and `R²` drops. The score blends
  both; healthy meters sit well under 1.0, faulted meters clear it.
- **Transformer aggregation** — group-sum of signed active power and apparent
  power per `(transformer, interval)`; overload from apparent-kVA vs nameplate,
  imbalance from the worst per-meter `max │phase − mean│ / mean` over the
  preserved per-phase current arrays (per-meter-worst, not aggregate-phase — see
  the limitation note above).
- **EV / PV** — PV from the fraction of net-exporting intervals; EV from a
  robust burst test (`median + 5·MAD`, floored at 6 kW) requiring ≥2 bursts, so
  a flat low residential load is never mistaken for an EV site.
- **Grid topology** — pivot to a meter×timestamp voltage matrix, NaN-tolerant
  pairwise Pearson correlation, connected components of the
  `corr ≥ threshold` graph as clusters, then confirm against the declared
  transformer (dominant TX + purity per cluster, agreement per meter).

### ⚠️ Generator gap for the topology use-case

The topology clusterer keys off a **shared per-transformer voltage component**:
meters on the same secondary see correlated voltage. The current generator
(`src/generator.py`, on the base branch and final) draws each meter's base
voltage **independently** (`NOMINAL_VOLTAGE_V + rng.gauss(...)`), with **no**
common per-transformer term. So on *generated* data the cross-meter voltage
correlation is weak and inferred clusters are noise-dominated.

The algorithm is correct and is validated on deterministic fixtures that inject
a real shared component (`tests/test_topology.py`,
`tests/fixtures_analytics.shared_transformer_intervals`). To give the use-case
**live** signal, the generator should add a per-transformer common-mode voltage
offset (a shared time series per `transformer_id`) on top of the per-meter
noise. That change belongs to the generator component (a separate PR against
`src/generator.py`); per CONTRACT.md it is flagged here rather than silently
patched on this branch. Until then, run the topology Gold job against the
fixture-style data or a generator enhanced as above.

## ML — supervised EV/PV classifier

Alongside the heuristic `gold_ev_pv_detection` use-case, the `analytics/ml/`
package trains a **supervised** EV/PV classifier and scores it in batch. The
synthetic generator seeds `device_type` per meter and Silver carries it
verbatim, so it is **free ground truth**: `is_ev = (device_type ==
'ev_charger_site')`, `is_pv = (device_type == 'pv_prosumer')`.

**Model.** Two binary `RandomForestClassifier`s (one for EV, one for PV) over a
shared per-meter feature vector. The features are built by
`analytics/ml/features.py`, which **reuses** the same export-fraction and
high-current-burst signals as the heuristic detector (`analytics.core.ev_pv`)
plus power/current/export distribution moments. The **identical** feature
builder is used for training and inference, so the model is always scored on the
features it was trained on.

- **Registered model:** `dante_classic_stable_catalog.smart_metering.ev_pv_classifier`
  (Unity Catalog Model Registry; `mlflow.set_registry_uri("databricks-uc")`).
- **Logged to MLflow:** RF params, training-set accuracy/precision/recall per
  target, the pyfunc model (with signature + input example).
- **Prediction table:** `gold_ev_pv_predictions` — schema documented above. The
  batch-inference job loads the **latest** registered version, scores every
  meter, and overwrites the table (idempotent re-runs).

> The pure feature/training/inference logic (`features.py`, `train_model`,
> `build_predictions`) has **no** Spark/MLflow imports and is unit-tested
> offline (`tests/test_ml_*.py`). The Spark read, MLflow logging, UC
> registration, and model load are import-guarded inside the job `run()`
> functions and only execute on a cluster.

### Running the ML pipeline

```bash
# train -> register a new version, then batch-score the latest version
databricks bundle run smart_metering_medallion_analytics -t dev
```

Or invoke the two tasks directly (both depend on `build_silver`; `score_ev_pv`
depends on `train_ev_pv`):

```bash
python -m analytics.ml.train_ev_pv --silver-table <catalog>.<schema>.silver_interval
python -m analytics.jobs.gold_ev_pv_predictions --silver-table <catalog>.<schema>.silver_interval
```

`train_ev_pv` prints the MLflow run id and the registered model version;
`gold_ev_pv_predictions` writes `gold_ev_pv_predictions`.

## Running

### Local unit tests (no Spark)

```bash
uv pip install -e ".[dev]"
uv run pytest -q
```

The core modules and the Spark-free job helpers are fully covered; the Gold
correctness lives in `tests/test_*.py` against `analytics.core`.

### On Databricks (Asset Bundle)

`../resources/medallion_analytics.yml` defines a job that runs the Silver build
then the four Gold jobs (Silver fans out to all four). It is pinned to the same
profile/catalog/schema as the rest of the platform.

```bash
databricks bundle validate
databricks bundle deploy -t dev
databricks bundle run smart_metering_medallion_analytics -t dev
```
