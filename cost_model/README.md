# cost_model — Run-Rate Cost Estimator

Pure-Python Databricks run-rate cost model for the Smart Metering Data
Platform.  **No Databricks connection required.**  All pricing assumptions
are externalised in [`pricing.yaml`](pricing.yaml) and labelled as tunable.

---

## Quick start

```bash
# Install (editable, from repo root)
pip install -e ".[dev]"

# Print the full cost table
python -m cost_model.estimator

# Custom meter counts
python -m cost_model.estimator --prototype-meters 50000 --target-meters 500000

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
| Gold | `gold_*` | Per-use-case aggregated outputs |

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

#### DBU per day

```
dbu_per_day = (rows_per_day / 1_000_000) × dbu_per_million_rows
```

| Layer | SKU | Default DBU / million rows |
|-------|-----|---------------------------|
| Bronze ingest | Streaming Jobs | 0.05 |
| Silver (DLT) | DLT Advanced | 0.12 |
| Gold / analytics | Jobs General | 0.18 |
| SQL serving | SQL Serverless | 0.05 |

#### USD per month

```
usd_per_month = dbu_per_day × 30 × dbu_rate_usd
storage_usd   = total_storage_GB × gb_per_month_usd
total_usd     = storage_usd + ingest_usd + silver_usd + gold_usd + sql_usd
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
compute/storage on top of the baseline Silver + Gold pipeline.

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
inc_dbu_per_day       = gold_dbu_per_day × compute_fraction_of_gold
inc_storage_gb/month  = extra_storage_rate × (rows_per_month / 1_000_000)
inc_usd/month         = inc_dbu_per_day × 30 × jobs_general_usd
                      + inc_storage_gb × gb_per_month_usd
```

The `compute_fraction_of_gold` and `extra_storage_rate` for each use-case are
defined in `pricing.yaml` under `use_case_overheads` and are fully tunable.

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

# Use-case incremental costs
for uc in result.use_cases_prototype:
    print(uc.label, uc.incremental_usd_per_month)

# Human-readable table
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

```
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

---

## Testing

```bash
pytest tests/ -v --tb=short
```

Tests cover: row counts, storage GB per layer, DBU per layer, USD costs,
40× extrapolation linearity across all metrics, all 9 use-case cost lines,
CLI smoke test, importable API, and custom pricing override.

---

## Assumptions & limitations

1. All compute cost scaling is **linear** with meter count — a valid
   approximation for batch/micro-batch workloads at these scales.
2. SQL serving cost assumes the full Silver table is scanned once per day
   (dashboard refreshes).  Ad-hoc exploration is not modelled separately.
3. Storage figures use **end-of-retention** snapshots, not time-series growth.
4. DBU rates are **list prices**; update `pricing.yaml` to reflect your
   negotiated contract rates or current promotional pricing.
5. Network egress and metadata API costs are not included (typically < 2%).
