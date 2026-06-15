# Smart Metering Data Platform

An end-to-end Databricks-native prototype for smart-metering / grid analytics:
synthetic interval-data generation → streaming Bronze ingest → Silver/Gold
medallion transforms → network-analytics use-cases → a comprehensive analytics
app with a run-rate cost estimator.

See [`docs/CONTRACT.md`](docs/CONTRACT.md) for the shared schema, table, and
naming contract that every component conforms to.

## Components
- **Synthetic generator + Bronze ingest** — interval-data simulator (scaled
  live sim) writing to `bronze_meter_raw`.
- **Medallion + analytics** — Silver/Gold transforms and 4 network-analytics
  use-cases (Neutral Integrity, Transformer Aggregation, EV/PV Detection, Grid
  Topology Mapping).
- **Run-rate cost estimator** — models all 9 network-analytics use-cases and
  extrapolates prototype economics to 1M meters.
- **Analytics app** — live view + per-use-case panels + cost estimator.

## Environment
Databricks profile `fevm-dante-classic-stable`, catalog
`dante_classic_stable_catalog`, schema `smart_metering`. Deployed via
Databricks Asset Bundles.
