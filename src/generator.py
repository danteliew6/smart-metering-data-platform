"""Synthetic smart-meter interval-data generator (CONTRACT.md §2-§3).

Emits JSON messages that match the canonical interval schema exactly. The
generator is fully config-driven (number of meters, time-acceleration,
topology fan-out, and the prevalence of each seeded signal) and can run either
as a bounded batch (generate ``N`` intervals then stop) or as a continuous
stream that writes newline-delimited JSON files for the Bronze ingest job to
pick up.

Design goals
------------
* **Stable topology.** Every meter is deterministically assigned a fixed
  region -> substation -> feeder -> transformer chain derived from the config
  seed, so repeated runs map the same meter to the same grid location. This is
  what the Transformer Aggregation and Grid Topology Mapping use-cases rely on.
* **Seeded, tunable signal.** PV prosumers back-feed (``energy_export_wh > 0``)
  on a diurnal solar curve, EV-charger sites produce high-current bursts, and a
  configurable fraction of meters carry a neutral-integrity fault that distorts
  the voltage-vs-current relationship. Single- vs three-phase devices emit
  1- or 3-element per-phase arrays.

The module is import-safe and has no PySpark / Databricks dependency, so the
smoke test runs it on a laptop.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
import uuid
import warnings
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TextIO

from schema import PHASE_COUNT

# --- Physical constants for a 50 Hz / 230 V (single-phase nominal) grid -------
NOMINAL_VOLTAGE_V = 230.0
NOMINAL_FREQUENCY_HZ = 50.0
# Full-scale simulation default: 5-minute (300 s) reads. The interval-message
# schema (CONTRACT.md §2 / src/schema.py) accepts any interval_seconds >= 1; the
# canonical AMI cadence is 15-minute, but the full-scale 1M-meter run streams at
# 5-minute resolution. Override per run with --interval-seconds.
DEFAULT_INTERVAL_SECONDS = 300  # 5-minute reads (full-scale default)
FIRMWARE_POOL = ("v3.1.0", "v3.2.1", "v3.2.4", "v4.0.0")

# Soft maximum for the per-transformer common-mode magnitude. Above this, the
# shared swing can push even HEALTHY meters past the realistic 207-253 V band
# (the common-mode term reaches a few x its RMS magnitude at peak), so we warn
# rather than silently emit unrealistic voltages. Not a hard error: large values
# are still allowed for stress-testing the out-of-range detectors on purpose.
COMMON_MODE_SOFT_MAX_V = 10.0

# Mix of device types across the meter fleet (must sum to 1.0). Tunable via the
# CLI only indirectly; the proportions below are the prototype defaults.
DEVICE_MIX: dict[str, float] = {
    "residential_single_phase": 0.60,
    "residential_three_phase": 0.12,
    "commercial_three_phase": 0.10,
    "pv_prosumer": 0.13,
    "ev_charger_site": 0.05,
}


@dataclass(frozen=True)
class GeneratorConfig:
    """All knobs that shape a generation run.

    ``num_meters`` and ``time_acceleration`` are first-class config (never
    hardcoded in the emission path) per CONTRACT.md §2.
    """

    # Full-scale fleet default (1M meters). Override with --num-meters; the
    # generator emission path never hardcodes this (CONTRACT.md §2).
    num_meters: int = 1_000_000
    # Wall-clock seconds are multiplied by this to advance the simulated clock.
    # 1.0 = real time; 900.0 = one 15-min interval per simulated second. At 1M
    # meters generation (not the real-time delay) is the bottleneck, so this
    # acceleration is effectively moot but kept as-is for smaller runs.
    time_acceleration: float = 900.0
    interval_seconds: int = DEFAULT_INTERVAL_SECONDS
    seed: int = 42

    # Topology fan-out (region -> substation -> feeder -> transformer). The
    # product is the total (globally-unique) transformer count; at the 1M-meter
    # full scale 8 x 5 x 10 x 20 = 8,000 transformers gives ~125 meters per
    # transformer (1M / 8000), squarely inside the 50-200 meters/transformer
    # target. All four counts are config fields, overridable per run.
    #
    # Each level's *global* index is what gets stamped into the id (see
    # Topology.build), so count(distinct id) at each level equals the running
    # product of the fan-out (8 regions, 40 substations, 400 feeders, 8000
    # transformers) -- not a small local index that repeats across the tree.
    # The chosen counts keep every global index inside the schema's id-pattern
    # widths (region R\d{2} <=99, substation/feeder \d{3} <=999, transformer
    # \d{4} <=9999), so the message schema (src/schema.py) is unchanged.
    num_regions: int = 8
    substations_per_region: int = 5
    feeders_per_substation: int = 10
    transformers_per_feeder: int = 20

    # Prevalence of seeded signals (fractions of the fleet / of intervals).
    neutral_fault_rate: float = 0.02  # meters carrying a neutral-integrity fault
    ev_burst_probability: float = 0.30  # P(EV site is actively charging an interval)
    pv_export_clip: float = 0.0  # below this irradiance, no export

    # Approx. RMS magnitude (volts) of the per-transformer common-mode voltage
    # signal shared by every meter on the same distribution transformer. This is
    # the dominant *correlated* component that makes the Grid Topology Mapping
    # use-case detectable on live data. Set to 0.0 to disable (legacy behaviour:
    # every meter's voltage is drawn fully independently).
    transformer_common_mode_v: float = 3.0

    # Starting point of the simulated clock. ``None`` => "now", floored to the
    # interval boundary at run start.
    start_time: datetime | None = None

    def validate(self) -> None:
        if self.num_meters < 1:
            raise ValueError("num_meters must be >= 1")
        if self.time_acceleration <= 0:
            raise ValueError("time_acceleration must be > 0")
        if self.interval_seconds < 1:
            raise ValueError("interval_seconds must be >= 1")
        if not 0.0 <= self.neutral_fault_rate <= 1.0:
            raise ValueError("neutral_fault_rate must be in [0, 1]")
        if self.transformer_common_mode_v < 0.0:
            raise ValueError("transformer_common_mode_v must be >= 0")
        if self.transformer_common_mode_v > COMMON_MODE_SOFT_MAX_V:
            warnings.warn(
                f"transformer_common_mode_v={self.transformer_common_mode_v} exceeds "
                f"{COMMON_MODE_SOFT_MAX_V} V; the shared swing can push even healthy "
                "meters outside the realistic 207-253 V band (intentional only when "
                "stress-testing the VOLTAGE_OUT_OF_RANGE detector).",
                stacklevel=2,
            )


@dataclass(frozen=True)
class MeterSpec:
    """Stable, per-meter attributes fixed for the lifetime of a config/seed."""

    meter_id: str
    device_type: str
    firmware: str
    region_id: str
    substation_id: str
    feeder_id: str
    transformer_id: str
    num_phases: int
    base_load_w: float
    has_neutral_fault: bool
    # Per-meter random phase offset so diurnal curves are not all identical.
    diurnal_offset_h: float


@dataclass(frozen=True)
class TransformerProfile:
    """Per-transformer shared *common-mode* voltage signal.

    Every meter fed by the same distribution transformer sees the same
    secondary-side voltage swing: the transformer's aggregate load sags the
    shared bus in the evening, and slow grid-side fluctuations drift the whole
    bus up and down together. We model that shared component here so meters on
    one transformer have genuinely *correlated* voltage time-series -- the
    property the Grid Topology Mapping use-case relies on to cluster meters by
    transformer from voltage data alone.

    The signal is a pure, deterministic function of the timestamp. Its
    parameters are drawn from an RNG seeded by ``config.seed`` + the
    transformer's global index, so a given ``(seed, transformer)`` always yields
    the same curve and the value does not depend on which meter (or in what
    order) it is evaluated -- it never touches the per-message emission RNG.
    """

    transformer_id: str
    magnitude_v: float
    # Small static per-transformer bias (some transformers sit slightly high/low).
    static_offset: float
    # Hours offset of this transformer's aggregate-load sag curve.
    load_offset_h: float
    # Slow quasi-random drift, as (amplitude, period_hours, phase_rad) sinusoids.
    harmonics: tuple[tuple[float, float, float], ...]

    @classmethod
    def build(
        cls, transformer_id: str, transformer_global: int, config: GeneratorConfig
    ) -> TransformerProfile:
        # Independent, deterministic RNG per transformer: derived from the run
        # seed combined with the transformer's global index. Disjoint from the
        # emission RNG (seed + 1), so adding this signal does not perturb any
        # other draw. The large multiplier de-correlates adjacent transformers.
        rng = random.Random(config.seed * 1_000_003 + transformer_global)
        harmonics = tuple(
            (
                rng.uniform(0.3, 0.8),  # amplitude (normalized units)
                rng.uniform(2.0, 9.0),  # period in hours -> slow drift
                rng.uniform(0.0, 2.0 * math.pi),  # phase
            )
            for _ in range(3)
        )
        return cls(
            transformer_id=transformer_id,
            magnitude_v=config.transformer_common_mode_v,
            static_offset=rng.uniform(-0.6, 0.6),
            load_offset_h=rng.uniform(-1.5, 1.5),
            harmonics=harmonics,
        )

    def common_mode_v(self, ts: datetime) -> float:
        """Shared voltage offset (volts) for this transformer at ``ts``.

        At the default magnitude (3.0 V) the offset is bounded by construction to
        a few × ``magnitude_v`` and stays well inside the ±10 % (207-253 V)
        realistic band, while still dominating each meter's independent per-phase
        noise. Large ``magnitude_v`` overrides can push the swing out of band on
        purpose (see ``COMMON_MODE_SOFT_MAX_V``).

        Note: the slow ``drift`` term is anchored to **wall-clock epoch**
        (``ts.timestamp()``), not to the simulation start. So the drift phase at a
        given *simulation hour* depends on the calendar start date -- fully
        deterministic given the same ``start_time``, but two runs with different
        start dates see a different drift phase at "08:00". The load-sag term, by
        contrast, depends only on hour-of-day and is start-date independent.
        """
        if self.magnitude_v <= 0.0:
            return 0.0
        hour = ts.hour + ts.minute / 60.0
        # Aggregate-load sag: the shared bus droops as transformer load peaks in
        # the evening (mirrors the diurnal demand shape; negative => sag).
        load_sag = 0.6 * math.sin((hour - 9.0 + self.load_offset_h) / 24.0 * 2.0 * math.pi)
        # Slow grid-side drift common to the whole transformer. Anchored to
        # wall-clock epoch (see docstring note on start-date dependence).
        t_h = ts.timestamp() / 3600.0
        drift = sum(
            amp * math.sin(2.0 * math.pi * t_h / period + phase)
            for amp, period, phase in self.harmonics
        )
        return self.magnitude_v * (self.static_offset + drift - load_sag)


@dataclass
class Topology:
    """Deterministic meter -> grid-hierarchy assignment.

    Scale note (full-scale = 1M meters): the build is strictly **O(num_meters)**
    in both time and memory -- a single pass appends one ``MeterSpec`` per meter
    and transformer lookups/inserts are O(1) dict ops, with the transformer set
    bounded by the fan-out product (num_regions * substations * feeders *
    transformers, 8000 by default), independent of num_meters. At the 1M-meter
    full scale the round-robin assignment fills all 8000 transformers evenly
    (~125 meters each). There is no
    per-meter scan of the meter or transformer collections, so nothing is
    quadratic. The dominant cost at 1M is holding ~1M frozen ``MeterSpec``
    objects resident on the driver (order ~hundreds of MB) -- which is why the
    generator task runs on a memory-optimized driver (see generator_ingest.yml).
    Emission (iter_messages / run_stream) is likewise O(num_meters) per interval
    and streams one JSON line at a time to disk, so peak memory is the meters
    list, not the per-interval output (~1M lines / ~0.5 GB written incrementally).
    """

    config: GeneratorConfig
    meters: list[MeterSpec] = field(default_factory=list)
    transformers: dict[str, TransformerProfile] = field(default_factory=dict)

    @classmethod
    def build(cls, config: GeneratorConfig) -> Topology:
        config.validate()
        rng = random.Random(config.seed)
        device_choices = _weighted_device_assignment(config.num_meters, rng)
        meters: list[MeterSpec] = []
        transformers: dict[str, TransformerProfile] = {}
        total_transformers = (
            config.num_regions
            * config.substations_per_region
            * config.feeders_per_substation
            * config.transformers_per_feeder
        )
        for idx in range(config.num_meters):
            device_type = device_choices[idx]
            # Assign each meter to a transformer by round-robin over the full
            # (globally-unique) transformer set. With num_meters >= total
            # transformers every transformer is used and each carries either
            # floor or ceil(num_meters / total_transformers) meters -- a tight,
            # balanced fan-out (~125 meters/transformer at 1M => all in 50-200).
            # This replaces the previous scheme, which derived region/substation/
            # feeder/transformer each as a *separate* modulo of idx: those moduli
            # were coupled through idx, so the realized (region, sub, feeder,
            # transformer) tuple was periodic with period lcm(...) and the fleet
            # collapsed to 192 transformers / 6 feeders regardless of the fan-out.
            transformer_global = idx % total_transformers

            # Decompose the global transformer index into the hierarchy. Every
            # level uses its *global* index so the emitted id is globally unique:
            # count(distinct id) at each level == the running fan-out product
            # (8 regions, 40 substations, 400 feeders, 8000 transformers).
            feeder_global = transformer_global // config.transformers_per_feeder
            substation_global = feeder_global // config.feeders_per_substation
            region = substation_global // config.substations_per_region

            num_phases = PHASE_COUNT[device_type]
            base_load = _base_load_for(device_type, rng)
            has_fault = rng.random() < config.neutral_fault_rate
            transformer_id = f"TX-{transformer_global:04d}"
            if transformer_id not in transformers:
                transformers[transformer_id] = TransformerProfile.build(
                    transformer_id, transformer_global, config
                )
            meters.append(
                MeterSpec(
                    meter_id=f"MTR-{idx:09d}",
                    device_type=device_type,
                    firmware=rng.choice(FIRMWARE_POOL),
                    region_id=f"R{region:02d}",
                    substation_id=f"SS-{substation_global:03d}",
                    feeder_id=f"FDR-{feeder_global:03d}",
                    transformer_id=transformer_id,
                    num_phases=num_phases,
                    base_load_w=base_load,
                    has_neutral_fault=has_fault,
                    diurnal_offset_h=rng.uniform(-1.5, 1.5),
                )
            )
        return cls(config=config, meters=meters, transformers=transformers)


def _weighted_device_assignment(n: int, rng: random.Random) -> list[str]:
    """Assign device types so the fleet matches DEVICE_MIX proportions."""
    types = list(DEVICE_MIX.keys())
    weights = list(DEVICE_MIX.values())
    counts = [round(w * n) for w in weights]
    # Correct rounding drift so the counts sum to exactly n.
    drift = n - sum(counts)
    counts[0] += drift
    assignment: list[str] = []
    for dtype, count in zip(types, counts, strict=True):
        assignment.extend([dtype] * max(count, 0))
    assignment = assignment[:n]
    while len(assignment) < n:  # safety for pathological rounding
        assignment.append(types[0])
    rng.shuffle(assignment)
    return assignment


def _base_load_for(device_type: str, rng: random.Random) -> float:
    """Nominal active-power draw (W) baseline for a device type."""
    ranges = {
        "residential_single_phase": (150.0, 1200.0),
        "residential_three_phase": (400.0, 3500.0),
        "commercial_three_phase": (3000.0, 25000.0),
        "pv_prosumer": (150.0, 1500.0),
        "ev_charger_site": (1000.0, 7000.0),
    }
    lo, hi = ranges[device_type]
    return rng.uniform(lo, hi)


def _diurnal_factor(ts: datetime, offset_h: float) -> float:
    """A smooth 0.3..1.0 daily demand multiplier peaking in the evening."""
    hour = ts.hour + ts.minute / 60.0 + offset_h
    # Evening peak around 19:00; gentle overnight trough.
    return 0.65 + 0.35 * math.sin((hour - 9.0) / 24.0 * 2.0 * math.pi)


def _solar_irradiance(ts: datetime, offset_h: float) -> float:
    """0..1 solar curve, zero at night, peaking near local noon."""
    hour = ts.hour + ts.minute / 60.0 + offset_h
    if hour < 6.0 or hour > 18.0:
        return 0.0
    return max(0.0, math.sin((hour - 6.0) / 12.0 * math.pi))


def generate_measurement(
    meter: MeterSpec,
    ts: datetime,
    config: GeneratorConfig,
    rng: random.Random,
    common_mode_v: float = 0.0,
) -> tuple[dict[str, object], list[str]]:
    """Compute one interval's measurements + quality flags for a meter.

    Sign convention (documented in src/README.md): ``active_power_w`` is the
    **signed net real power** at the meter. Positive = importing/consuming;
    negative = exporting (PV back-feed onto the grid). Current, apparent power,
    and reactive power are always derived from the *magnitude* of the power
    flow, so an exporting meter still reports real current and a non-zero
    power triangle -- current keeps flowing whether energy moves in or out.
    """
    flags: list[str] = []
    diurnal = _diurnal_factor(ts, meter.diurnal_offset_h)
    active_w = meter.base_load_w * diurnal * rng.uniform(0.9, 1.1)

    # --- EV charger sites: characteristic high-current charging bursts -------
    if meter.device_type == "ev_charger_site" and rng.random() < config.ev_burst_probability:
        active_w += rng.uniform(7000.0, 22000.0)
        flags.append("HIGH_CURRENT_BURST")

    # --- PV prosumers: midday back-feed -> net active power can go negative --
    if meter.device_type == "pv_prosumer":
        irradiance = _solar_irradiance(ts, meter.diurnal_offset_h)
        if irradiance > config.pv_export_clip:
            pv_w = irradiance * rng.uniform(1500.0, 4000.0)
            # Net real power = consumption minus on-site generation. When this
            # is negative the meter is back-feeding; we keep active_w signed
            # rather than zeroing it (the old bug) so the power triangle below
            # is computed from the real export flow.
            active_w = active_w - pv_w
            if active_w < 0:
                flags.append("PV_EXPORT")

    # Energy is booked by direction from the signed flow; both stay >= 0 per
    # the schema (energy_import_wh / energy_export_wh have minimum 0.0).
    hours = config.interval_seconds / 3600.0
    import_wh = max(active_w, 0.0) * hours
    export_wh = max(-active_w, 0.0) * hours

    # Magnitude of the power flow drives current and the power triangle,
    # independent of direction.
    flow_w = abs(active_w)

    # --- Per-phase voltage / current -----------------------------------------
    # ``common_mode_v`` is the per-transformer signal shared by every meter on
    # this transformer (see TransformerProfile). It is added *after* the rng
    # draw so the emission RNG sequence is byte-identical to the legacy path
    # when the common-mode component is disabled. This shared term is what makes
    # voltage correlate across co-located meters for the topology use-case.
    base_v = NOMINAL_VOLTAGE_V + rng.gauss(0.0, 1.2) + common_mode_v
    voltage_v: list[float] = []
    current_a: list[float] = []
    per_phase_flow_w = flow_w / meter.num_phases if meter.num_phases else flow_w
    for phase in range(meter.num_phases):
        v = base_v + rng.gauss(0.0, 0.6) - phase * 0.3
        # |I| = |P| / V (per phase). Guard against divide-by-zero.
        i = per_phase_flow_w / v if v > 1.0 else 0.0

        # --- Neutral-integrity fault: distort the V~I relationship so the
        #     downstream linear-regression detector has anomalous slope. ------
        if meter.has_neutral_fault:
            distortion = 1.0 + 0.12 * math.sin(ts.timestamp() / 3600.0 + phase)
            v *= distortion
            i *= 1.0 / distortion + rng.gauss(0.0, 0.4)
            i = max(i, 0.0)

        voltage_v.append(round(v, 2))
        current_a.append(round(i, 3))

    if meter.has_neutral_fault and "NEUTRAL_INTEGRITY_SUSPECT" not in flags:
        flags.append("NEUTRAL_INTEGRITY_SUSPECT")

    if any(v < 207.0 or v > 253.0 for v in voltage_v):  # +/-10% of 230 V
        flags.append("VOLTAGE_OUT_OF_RANGE")

    if not flags:
        flags.append("VALID")

    # --- Derived power figures (from the flow magnitude, not net active) -----
    power_factor = round(min(1.0, max(0.80, rng.gauss(0.97, 0.02))), 3)
    apparent_va = flow_w / power_factor if power_factor > 0 else flow_w
    reactive_var = math.sqrt(max(apparent_va**2 - flow_w**2, 0.0))
    frequency_hz = round(NOMINAL_FREQUENCY_HZ + rng.gauss(0.0, 0.02), 3)

    measurements: dict[str, object] = {
        "voltage_v": voltage_v,
        "current_a": current_a,
        "active_power_w": round(active_w, 1),
        "reactive_power_var": round(reactive_var, 1),
        "apparent_power_va": round(apparent_va, 1),
        "power_factor": power_factor,
        "frequency_hz": frequency_hz,
        "energy_import_wh": round(import_wh, 1),
        "energy_export_wh": round(export_wh, 1),
    }
    return measurements, flags


def build_message(
    meter: MeterSpec,
    ts: datetime,
    config: GeneratorConfig,
    rng: random.Random,
    transformer: TransformerProfile | None = None,
) -> dict[str, object]:
    """Assemble one CONTRACT §3 interval message for a meter at a timestamp.

    ``transformer`` carries the per-transformer common-mode voltage signal
    shared by all meters on that transformer; when ``None`` the meter's voltage
    is drawn fully independently (legacy behaviour).
    """
    common_mode_v = transformer.common_mode_v(ts) if transformer is not None else 0.0
    measurements, flags = generate_measurement(meter, ts, config, rng, common_mode_v=common_mode_v)
    return {
        "meter_id": meter.meter_id,
        "device_type": meter.device_type,
        "firmware": meter.firmware,
        "region_id": meter.region_id,
        "substation_id": meter.substation_id,
        "transformer_id": meter.transformer_id,
        "feeder_id": meter.feeder_id,
        "timestamp": ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "interval_seconds": config.interval_seconds,
        "measurements": measurements,
        "quality_flags": flags,
        "ingest_uuid": str(uuid.uuid4()),
    }


def iter_messages(
    config: GeneratorConfig,
    max_messages: int | None = None,
) -> Iterator[dict[str, object]]:
    """Yield interval messages in (timestamp, meter) order.

    Walks the simulated clock forward one ``interval_seconds`` step at a time,
    emitting one message per meter per step. Stops after ``max_messages`` if
    given, otherwise runs forever (continuous stream).
    """
    topology = Topology.build(config)
    rng = random.Random(config.seed + 1)
    start = config.start_time or _floor_to_interval(
        datetime.now(timezone.utc), config.interval_seconds
    )
    emitted = 0
    step = 0
    while True:
        ts = start + timedelta(seconds=config.interval_seconds * step)
        for meter in topology.meters:
            yield build_message(
                meter, ts, config, rng, topology.transformers.get(meter.transformer_id)
            )
            emitted += 1
            if max_messages is not None and emitted >= max_messages:
                return
        step += 1


def _floor_to_interval(ts: datetime, interval_seconds: int) -> datetime:
    epoch = int(ts.timestamp())
    floored = epoch - (epoch % interval_seconds)
    return datetime.fromtimestamp(floored, tz=timezone.utc)


# --- Sinks -------------------------------------------------------------------


def run_batch(config: GeneratorConfig, num_intervals: int, out: TextIO) -> int:
    """Generate ``num_intervals`` full clock steps, NDJSON to ``out``.

    Returns the number of messages written.
    """
    max_messages = num_intervals * config.num_meters
    count = 0
    for msg in iter_messages(config, max_messages=max_messages):
        out.write(json.dumps(msg) + "\n")
        count += 1
    return count


def run_stream(
    config: GeneratorConfig,
    output_dir: Path,
    max_intervals: int | None = None,
    rotate_seconds: float = 5.0,
) -> None:
    """Continuously emit NDJSON files into ``output_dir`` for Bronze ingest.

    Each simulated interval is written to its own ``part-*.json`` file (atomic
    rename) so the Spark file-source stream picks up whole files only. The
    real-world delay between intervals is ``interval_seconds /
    time_acceleration`` so the run honours the configured clock acceleration.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    topology = Topology.build(config)
    rng = random.Random(config.seed + 1)
    start = config.start_time or _floor_to_interval(
        datetime.now(timezone.utc), config.interval_seconds
    )
    real_delay = config.interval_seconds / config.time_acceleration
    step = 0
    while max_intervals is None or step < max_intervals:
        ts = start + timedelta(seconds=config.interval_seconds * step)
        tmp = output_dir / f".part-{step:08d}.json.tmp"
        final = output_dir / f"part-{step:08d}.json"
        with tmp.open("w") as fh:
            for meter in topology.meters:
                fh.write(
                    json.dumps(
                        build_message(
                            meter, ts, config, rng, topology.transformers.get(meter.transformer_id)
                        )
                    )
                    + "\n"
                )
            # Durably flush before the rename makes the file visible under its
            # final name: the Spark file-source stream must never observe a file
            # whose bytes aren't fully on disk (-> [FAILED_READ_FILE.NO_HINT]).
            # fsync the fd while it is still open (inside the with-block).
            fh.flush()
            os.fsync(fh.fileno())
        tmp.rename(final)
        step += 1
        if max_intervals is None or step < max_intervals:
            time.sleep(max(real_delay, 0.0))


# --- CLI ---------------------------------------------------------------------


def _build_config_from_args(args: argparse.Namespace) -> GeneratorConfig:
    start = (
        datetime.fromisoformat(args.start_time).replace(tzinfo=timezone.utc)
        if args.start_time
        else None
    )
    return GeneratorConfig(
        num_meters=args.num_meters,
        time_acceleration=args.time_acceleration,
        interval_seconds=args.interval_seconds,
        seed=args.seed,
        neutral_fault_rate=args.neutral_fault_rate,
        ev_burst_probability=args.ev_burst_probability,
        transformer_common_mode_v=args.transformer_common_mode_v,
        start_time=start,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-meters", type=int, default=1_000_000)
    parser.add_argument("--time-acceleration", type=float, default=900.0)
    parser.add_argument("--interval-seconds", type=int, default=DEFAULT_INTERVAL_SECONDS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--neutral-fault-rate", type=float, default=0.02)
    parser.add_argument("--ev-burst-probability", type=float, default=0.30)
    parser.add_argument(
        "--transformer-common-mode-v",
        type=float,
        default=3.0,
        help=(
            "RMS magnitude (volts) of the per-transformer common-mode voltage "
            "signal shared by all meters on a transformer. This is the dominant "
            "correlated component the grid-topology use-case clusters on. "
            "0 disables it (legacy independent-voltage behaviour). Default: 3.0"
        ),
    )
    parser.add_argument(
        "--start-time",
        type=str,
        default=None,
        help="ISO-8601 UTC start, e.g. 2026-06-16T00:00:00 (default: now)",
    )

    sub = parser.add_subparsers(dest="mode", required=True)

    batch = sub.add_parser("batch", help="Generate N intervals of NDJSON then stop")
    batch.add_argument("--num-intervals", type=int, default=1)
    batch.add_argument(
        "--out",
        type=str,
        default="-",
        help="Output file path, or '-' for stdout (default)",
    )

    stream = sub.add_parser("stream", help="Continuously write NDJSON files")
    stream.add_argument("--output-dir", type=str, required=True)
    stream.add_argument(
        "--max-intervals",
        type=int,
        default=None,
        help="Stop after this many intervals (default: run forever)",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    config = _build_config_from_args(args)

    if args.mode == "batch":
        if args.out == "-":
            written = run_batch(config, args.num_intervals, sys.stdout)
        else:
            with open(args.out, "w") as fh:
                written = run_batch(config, args.num_intervals, fh)
            print(f"Wrote {written} messages to {args.out}", file=sys.stderr)
        return 0

    if args.mode == "stream":
        run_stream(
            config,
            Path(args.output_dir),
            max_intervals=args.max_intervals,
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
