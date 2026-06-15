# Generator + Bronze Ingest

This component produces synthetic smart-meter interval data and lands it,
verbatim, into the Bronze Delta table. It implements the generator and Bronze
parts of [`../docs/CONTRACT.md`](../docs/CONTRACT.md) (§2–§4).

## Files

| File | Purpose |
|---|---|
| `schema.py` | Canonical interval-message JSON Schema (CONTRACT §3) + device/phase constants. Single in-code source of truth. |
| `generator.py` | Config-driven synthetic generator. Stable topology, seeded PV/EV/neutral-fault/phase signal. Batch + stream modes. |
| `ingest_bronze.py` | Spark Structured Streaming job: file-source → `bronze_meter_raw`, checkpointed, append-only. |

## The message contract

Each message is one meter × one 15-minute interval, matching CONTRACT §3
exactly: topology keys (`region_id` → `substation_id` → `feeder_id` →
`transformer_id` → `meter_id`), per-phase `voltage_v` / `current_a` arrays (1
entry single-phase, 3 three-phase), derived power figures, energy import/export,
and `quality_flags`. `schema.INTERVAL_MESSAGE_SCHEMA` is enforced by the smoke
test.

## Generator

Fully config-driven via `GeneratorConfig` — **`num_meters` and
`time_acceleration` are config, never hardcoded** (CONTRACT §2). Seeded,
tunable signal:

- **PV prosumers** back-feed on a diurnal solar curve → `energy_export_wh > 0`
  and a `PV_EXPORT` flag near midday.
- **EV charger sites** emit high-current charging bursts (`HIGH_CURRENT_BURST`),
  controlled by `--ev-burst-probability`.
- **Neutral-integrity faults** distort the per-phase voltage↔current
  relationship (`--neutral-fault-rate`) so the regression detector has signal.
- **Single- vs three-phase** devices emit 1- or 3-element per-phase arrays.

The topology is deterministic for a given `(seed, num_meters, fan-out)`, so the
same meter always maps to the same transformer across runs.

### Run as a bounded batch (NDJSON to stdout or a file)

```bash
# 2 intervals × 100 meters = 200 messages to stdout
python src/generator.py --num-meters 100 batch --num-intervals 2

# Write to a file
python src/generator.py --num-meters 25000 batch --num-intervals 1 --out /tmp/meters.ndjson
```

### Run as a continuous stream (one NDJSON file per interval)

```bash
# Stream into a local landing dir; one file per simulated 15-min interval,
# delayed by interval_seconds / time_acceleration in wall-clock time.
python src/generator.py \
  --num-meters 25000 --time-acceleration 900 \
  stream --output-dir /tmp/landing/meter_raw --max-intervals 96
```

In Databricks, point `--output-dir` at the landing volume
`/Volumes/dante_classic_stable_catalog/smart_metering/landing/meter_raw`.

## Bronze ingest

`ingest_bronze.py` reads the landing directory with the Spark **file source**
(`format("text")`) so each NDJSON line is preserved exactly, then appends to
`dante_classic_stable_catalog.smart_metering.bronze_meter_raw` with the contract
columns:

| Column | Source |
|---|---|
| `raw_payload STRING` | the raw JSON line, untouched |
| `ingest_uuid STRING` | extracted from the line via `get_json_object` (no full parse) |
| `ingest_ts TIMESTAMP` | `current_timestamp()` at ingest |
| `source_file STRING` | `input_file_name()` |

The stream is **append-only** and **checkpointed** (exactly-once). The table is
created with `delta.appendOnly = true`.

### Ingestion path choice

We chose the **file source over a UC volume** (rather than a `rate` source or
direct Kafka) because:

1. it decouples the generator from the ingest cluster — the generator can run
   anywhere and just drops files;
2. whole-file pickup + `input_file_name()` gives a natural, contract-mandated
   `source_file` lineage column;
3. it lands raw text verbatim with zero parsing, which is exactly the Bronze
   contract; parsing/typing is deferred to Silver.

### Run

```bash
# Bounded backfill of whatever files are present
python src/ingest_bronze.py \
  --source-path /Volumes/dante_classic_stable_catalog/smart_metering/landing/meter_raw \
  --checkpoint-path /Volumes/dante_classic_stable_catalog/smart_metering/checkpoints/bronze_meter_raw \
  --trigger availableNow

# Continuous micro-batch
python src/ingest_bronze.py --trigger "30 seconds"
```

## Deployment (Asset Bundle)

`../databricks.yml` + `../resources/generator_ingest.yml` are pinned to profile
`fevm-dante-classic-stable`, catalog `dante_classic_stable_catalog`, schema
`smart_metering`, warehouse `114b2f7bfa1273b1`. They define the landing +
checkpoint volumes and a job with a continuous Bronze ingest task and a
generator streaming task.

```bash
databricks bundle validate
databricks bundle deploy -t dev
databricks bundle run smart_metering_generator_ingest -t dev
```

## Local checks

```bash
uv pip install -e ".[dev]"
ruff check src tests
black --check src tests
mypy src
pytest -q
```

The smoke test (`../tests/test_generator_smoke.py`) generates a few hundred
messages, validates each against the contract schema, and asserts the PV / EV /
neutral-fault / phase signals are present — all without a live cluster.
