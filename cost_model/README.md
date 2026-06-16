# cost_model — Run-Rate Cost Estimator

Pure-Python Databricks run-rate cost model for the Smart Metering Data
Platform.  **No Databricks connection required.**  All pricing assumptions
are externalised in [`pricing.yaml`](pricing.yaml) and labelled as tunable.

---

## Quick start

```bash
# Install (editable, from repo root)
pip install -e ".[dev]"

# Print the full cost table (two equivalent commands)
python -m cost_model
python -m cost_model.estimator

# Custom meter counts
python -m cost_model --prototype-meters 50000 --target-meters 500000

# Run tests
pytest tests/ -v
```

---

## Model overview

### Scale model (CONTRACT §2)

| Parameter | Value |
|-----------|-------|
| Prototype (live-sim) scale | 25,000 meters |
| Conceptual target scale | 1,000,000 meters |
| Interval | 15 minutes |
| Reads / meter / day | 96 |
| Prototype rows / day | 2,400,000 |
| Target rows / day | 96,000,000 |

Costs at 1M-meter scale are **linear extrapolations** from the 25k-meter
baseline (same per-row / per-GB economics).  The extrapolation factor is 40×.

### Medallion layers (CONTRACT §4)

| Layer | Table | Description |
|-------|-------|-------------|
| Bronze | `bronze_meter_raw` | Raw landed JSON; one row per message |
| Silver | `silver_interval` | Exploded, typed, one row per (meter, ts) |
| Gold | `gold_*` | Use-case-agnostic aggregation infrastructure |

> **Gold baseline is use-case-agnostic.**  It covers only the infrastructure
> cost of materialising Gold Delta tables (writes, compaction, vacuuming).
> No specific analytics logic is included.  All 9 use-cases are purely
> additive increments on top of this neutral baseline — there is no
> double-counting in the GRAND TOTAL.

### Formulas

#### Rows

```
rows_per_day   = meter_count × reads_per_meter_per_day
rows_per_month = rows_per_day × 30
```

#### Storage (GB, on-disk after compression)

```
storage_GB = (rows_per_day × retention_days × bytes_per_row_raw
              × compression_ratio) / 2^30
```

| Layer | Default retention | Compression ratio |
|-------|-------------------|-------------------|
| Bronze | 90 days | 0.40 (Snappy on JSON strings) |
| Silver | 365 days | 0.22 (Parquet columnar, typed) |
| Gold | 730 days | 0.15 (pre-aggregated, fewer columns) |

`bytes_per_row_raw` defaults to **600 bytes** (CONTRACT §3 JSON schema).

Retention defaults can be overridden via `estimate_costs()` keyword arguments.
They are not in `pricing.yaml` because they are more operational than financial,
but moving them there is a straightforward extension if you want a single
config file.

#### DBU per day

```
dbu_per_day = (rows_per_day / 1_000_000) × dbu_per_million_rows
```

| Layer | SKU | Default DBU / million rows |
|-------|-----|---------------------------|
| Bronze ingest | Streaming Jobs | 0.05 |
| Silver (DLT) | DLT Advanced | 0.12 |
| Gold infra (agnostic) | Jobs General | 0.18 |
| SQL serving | SQL Serverless | 0.05 |

#### USD per month

```
usd_per_month = dbu_per_day × 30 × dbu_rate_usd
storage_usd   = total_storage_GB × gb_per_month_usd
total_usd     = storage_usd + ingest_usd + silver_usd + gold_infra_usd + sql_usd
```

#### Default DBU rates (from `pricing.yaml`)

| SKU | Default list price |
|-----|--------------------|
| Streaming Jobs | $0.10 / DBU |
| DLT Advanced | $0.36 / DBU |
| Jobs General | $0.15 / DBU |
| SQL Serverless | $0.70 / DBU |
| Object storage | $0.023 / GB-month |

> **All rates are tunable.** Enterprise agreements typically carry 20–40%
> discounts — update `pricing.yaml` accordingly.

---

## Network-analytics use-cases (CONTRACT §5)

All 9 use-cases have incremental cost lines.  "Incremental" = marginal extra
compute/storage on top of the **neutral** baseline (Bronze + Silver + Gold
infrastructure).  There is no overlap between the Gold baseline and any
use-case increment.

```
GRAND TOTAL = baseline + UC-1 + UC-2 + … + UC-9   (no double-counting)
```

| # | Key | Description | Status |
|---|-----|-------------|--------|
| 1 | `neutral_integrity` | Neutral Integrity Fault Detection | **Built** |
| 2 | `transformer_aggregation` | Transformer Aggregation | **Built** |
| 3 | `ev_pv_detection` | EV / PV Detection | **Built** |
| 4 | `grid_topology_mapping` | Grid Topology Mapping | **Built** |
| 5 | `outage_detection` | Outage Detection & Restoration Verification | Model-only |
| 6 | `voltage_var_optimization` | Voltage / VAR Optimization Analytics | Model-only |
| 7 | `energy_theft_detection` | Energy Theft / Non-Technical-Loss Detection | Model-only |
| 8 | `asset_health_maintenance` | Asset Health & Predictive Maintenance | Model-only |
| 9 | `load_forecasting` | Load Forecasting & Demand Response | Model-only |

Incremental cost formula:

```
inc_dbu_per_day       = gold_infra_dbu_per_day × compute_fraction_of_gold
inc_storage_gb/month  = extra_storage_rate × (rows_per_month / 1_000_000)
inc_usd/month         = inc_dbu_per_day × 30 × jobs_general_usd
                      + inc_storage_gb × gb_per_month_usd
```

The `compute_fraction_of_gold` and `extra_storage_rate` for each use-case are
defined in `pricing.yaml` under `use_case_overheads` and are fully tunable.

> **Storage methodology note:** baseline storage uses full `retention_days`
> (90 / 365 / 730) to reflect the on-disk steady-state footprint of each
> medallion layer.  Per-use-case incremental storage is computed as a
> one-month footprint (`rows_per_month / 1_000_000 × extra_storage_rate`),
> representing the marginal monthly addition from enabling that use-case's
> output tables.  This is intentional: the baseline captures accumulated
> history while the incremental figure captures the marginal monthly cost
> of the new Gold output table.

---

## Importable API

```python
from cost_model.estimator import estimate_costs, CostEstimate

# Default: 25k prototype, 1M target
result: CostEstimate = estimate_costs()

# Prototype costs
print(result.prototype.total_usd_per_month)   # float
print(result.prototype.rows_per_day)           # int
print(result.prototype.total_storage_gb)       # float

# Target (1M) costs
print(result.target.total_usd_per_month)

# Use-case incremental costs (all 9, purely additive on top of baseline)
for uc in result.use_cases_prototype:
    print(uc.label, uc.incremental_usd_per_month)

# Human-readable table (GRAND TOTAL = baseline + sum of 9 increments)
print(result)   # or str(result)
```

### Custom inputs

```python
result = estimate_costs(
    prototype_meters=50_000,
    target_meters=500_000,
    reads_per_meter_per_day=96,
    bronze_retention_days=30,
    silver_retention_days=180,
    gold_retention_days=365,
    pricing_path=Path("my_custom_pricing.yaml"),
)
```

---

## CLI reference

Both commands are equivalent and produce identical output:

```
python -m cost_model [OPTIONS]
python -m cost_model.estimator [OPTIONS]

Options:
  --prototype-meters N    Live-sim meter count (default: 25000)
  --target-meters N       Extrapolation target (default: 1000000)
  --reads-per-day N       Reads/meter/day (default: 96)
  --bronze-retention DAYS (default: 90)
  --silver-retention DAYS (default: 365)
  --gold-retention DAYS   (default: 730)
  --pricing PATH          Custom pricing.yaml path
  -h / --help
```

`python -m cost_model` routes through `cost_model/__main__.py`.
`python -m cost_model.estimator` triggers the `if __name__ == "__main__"` guard
in `estimator.py`.  Both call the same `_cli()` function.

---

## Testing

```bash
pytest tests/ -v --tb=short
```

Tests cover: row counts, storage GB per layer, DBU per layer, USD costs,
40× extrapolation linearity across all metrics, all 9 use-case cost lines,
GRAND TOTAL no-double-count assertion, both CLI entry-points, importable API,
and custom pricing override.

---

## Assumptions & limitations

1. All compute cost scaling is **linear** with meter count — a valid
   approximation for batch/micro-batch workloads at these scales.
2. SQL serving cost assumes the full Silver table is scanned once per day
   (dashboard refreshes).  Ad-hoc exploration is not modelled separately.
3. **Baseline storage** uses full `retention_days` snapshots (end-of-retention
   steady-state).  **Per-use-case incremental storage** uses a one-month
   footprint to represent the marginal monthly cost of new output tables —
   the two methodologies are intentionally different; see the Storage
   methodology note above.
4. DBU rates are **list prices**; update `pricing.yaml` to reflect your
   negotiated contract rates or current promotional pricing.
5. Network egress and metadata API costs are not included (typically < 2%).
6. The Gold baseline DBU rate covers only table infrastructure (writes,
   compaction, vacuuming).  All analytics logic lives in the per-use-case
   increments to avoid any double-counting in the GRAND TOTAL.
