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
  `pv_prosumer` is intentionally modeled as **single-phase** (residential
  rooftop solar); three-phase commercial PV is out of scope for this sim.
- **Per-transformer common-mode voltage** — every meter on the same
  distribution transformer shares a common voltage swing (see below).

The topology is deterministic for a given `(seed, num_meters, fan-out)`, so the
same meter always maps to the same transformer across runs.

### Per-transformer common-mode voltage (grid-topology signal)

Real meters fed by one distribution transformer see the **same** secondary-side
voltage move together: the transformer's aggregate load sags the shared bus in
the evening, and slow grid-side fluctuations drift the whole bus up and down in
lock-step. Each meter's `voltage_v` is therefore the sum of:

1. a **shared, per-transformer common-mode component** (a smooth aggregate-load
   sag plus a slow quasi-random drift built from a few low-frequency sinusoids),
   identical for every meter on that transformer at a given interval; **plus**
2. the meter's existing **independent** per-phase Gaussian variation.

This shared term is **what makes the Grid Topology Mapping use-case (use-case 4)
detectable on live generated data** — it infers which meters share a transformer
by correlating their voltage time-series. Before this component existed every
meter's voltage was drawn fully independently, so the correlation was
noise-dominated and the clustering was only fixture-validated. With it, two
meters on the same transformer are strongly correlated (~0.7) while two meters on
different transformers are not (~0.2).

- **Tunable magnitude.** `--transformer-common-mode-v` (config field
  `transformer_common_mode_v`, **default `3.0` V**) sets the RMS magnitude of the
  shared component. **At the default `3.0` V** it is sized to dominate the
  independent per-phase noise without pushing healthy-meter voltages outside the
  realistic ±10 % band — readings stay comfortably inside **207–253 V**, so the
  sag/swell `VOLTAGE_OUT_OF_RANGE` logic remains sensible. The shared swing
  reaches a few × its RMS magnitude at peak, so **large overrides (above
  ~`10.0` V) can push even healthy meters out of band on purpose** — useful for
  stress-testing the out-of-range detector. The generator emits a
  `warnings.warn(...)` when the magnitude exceeds `10.0` V
  (`COMMON_MODE_SOFT_MAX_V`) to flag this; it is a soft limit, not a hard error.
  Set it to `0.0` to restore the legacy independent-voltage behaviour.
- **Deterministic.** The shared signal is a pure function of the interval
  timestamp, with parameters drawn from an RNG seeded by `seed` **+ the
  transformer's global index**. It is disjoint from the per-message emission RNG
  (`seed + 1`), so a given `(seed, transformer)` always yields the same curve and
  enabling/disabling the component never perturbs any other seeded signal. The
  message **schema is unchanged** — `voltage_v` is the same field; only its
  *values* gain the shared component. Note: the slow drift term is anchored to
  **wall-clock epoch**, so the drift phase at a given simulation hour depends on
  the calendar `start_time` — deterministic for a fixed start date, but a
  different start date yields a different drift phase at the same hour-of-day.

### Power sign convention

`active_power_w` is the **signed net real power** at the meter:

- **positive** → importing / consuming;
- **negative** → exporting (PV back-feed onto the grid).

Current, `apparent_power_va`, and `reactive_power_var` are always derived from
the **magnitude** of the power flow, so an exporting meter still reports real
per-phase current and a non-zero power triangle — current flows whether energy
moves in or out. `energy_import_wh` and `energy_export_wh` are booked by
direction from that signed flow and both stay ≥ 0 (only one is non-zero per
interval). Silver-layer power-triangle math should use the magnitude
relationship `apparent² = active² + reactive²` on `|active_power_w|`.

### Topology bound

`transformer_id` is formatted `TX-%04d` and the schema pattern is `^TX-\d{4}$`
(max `TX-9999`). The default fan-out
(`8 × 4 × 6 × 12 = 2304` transformers) stays well inside this. **If you scale
the fan-out so the global transformer count exceeds 9999, widen both the
zero-pad width in `generator.py` and the schema pattern in `schema.py`** — they
must stay in lock-step or messages will fail validation.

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
