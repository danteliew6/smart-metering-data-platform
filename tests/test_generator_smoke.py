"""Smoke test: generate a handful of messages and assert they are valid.

Runs locally with no Spark / no live cluster -- it exercises only the pure
generator and the JSON schema. The Bronze ingest job is validated separately
against the Databricks runtime.
"""

from __future__ import annotations

import json
import statistics
from collections import Counter, defaultdict

import pytest
from jsonschema import Draft202012Validator

from generator import (
    DEFAULT_INTERVAL_SECONDS,
    GeneratorConfig,
    Topology,
    _build_config_from_args,
    build_arg_parser,
    iter_messages,
    run_batch,
)
from schema import DEVICE_TYPES, INTERVAL_MESSAGE_SCHEMA, PHASE_COUNT

# A small, fast fleet that still contains every device type and at least one
# neutral fault. interval_seconds is pinned to the 15-minute canonical cadence
# (not the full-scale 5-minute default) so that "96 intervals = one simulated
# day" holds -- several tests below walk 96 intervals to exercise the full
# diurnal solar/load curve and the voltage-correlation thresholds are tuned to
# that 24h window.
SMOKE_CONFIG = GeneratorConfig(
    num_meters=500,
    time_acceleration=900.0,
    interval_seconds=900,
    seed=7,
    neutral_fault_rate=0.05,
    ev_burst_probability=1.0,  # force EV bursts so the signal is present
)


def test_schema_is_self_consistent() -> None:
    """The schema document itself must be a valid Draft 2020-12 schema."""
    Draft202012Validator.check_schema(INTERVAL_MESSAGE_SCHEMA)


def test_messages_validate_against_contract_schema() -> None:
    validator = Draft202012Validator(INTERVAL_MESSAGE_SCHEMA)
    count = 0
    for msg in iter_messages(SMOKE_CONFIG, max_messages=SMOKE_CONFIG.num_meters * 2):
        errors = sorted(validator.iter_errors(msg), key=str)
        assert not errors, f"message failed schema: {errors[:3]}\n{json.dumps(msg)}"
        count += 1
    assert count == SMOKE_CONFIG.num_meters * 2


def test_phase_arrays_match_device_type() -> None:
    for msg in iter_messages(SMOKE_CONFIG, max_messages=SMOKE_CONFIG.num_meters):
        expected = PHASE_COUNT[str(msg["device_type"])]
        m = msg["measurements"]
        assert len(m["voltage_v"]) == expected  # type: ignore[index]
        assert len(m["current_a"]) == expected  # type: ignore[index]


def test_topology_is_stable_across_runs() -> None:
    """Same config + seed => identical meter -> grid assignment."""
    a = Topology.build(SMOKE_CONFIG).meters
    b = Topology.build(SMOKE_CONFIG).meters
    assert [m.transformer_id for m in a] == [m.transformer_id for m in b]
    assert [m.region_id for m in a] == [m.region_id for m in b]


def test_all_device_types_present() -> None:
    seen = {m.device_type for m in Topology.build(SMOKE_CONFIG).meters}
    assert seen == set(DEVICE_TYPES)


def test_seeded_signals_present() -> None:
    """PV export, EV bursts, and neutral-fault flags must all appear."""
    pv_export = ev_burst = neutral = False
    # Walk a full simulated day (96 intervals) so the diurnal solar curve fires.
    for msg in iter_messages(SMOKE_CONFIG, max_messages=SMOKE_CONFIG.num_meters * 96):
        flags = set(msg["quality_flags"])  # type: ignore[arg-type]
        meas = msg["measurements"]
        if meas["energy_export_wh"] > 0:  # type: ignore[index]
            pv_export = True
        if "HIGH_CURRENT_BURST" in flags:
            ev_burst = True
        if "NEUTRAL_INTEGRITY_SUSPECT" in flags:
            neutral = True
        if pv_export and ev_burst and neutral:
            break
    assert pv_export, "no PV export signal generated"
    assert ev_burst, "no EV high-current burst generated"
    assert neutral, "no neutral-integrity fault generated"


def test_exporting_pv_has_nonzero_power_triangle() -> None:
    """A net-exporting PV prosumer must still report real current + power.

    Regression guard for the power-triangle bug: during export the meter must
    NOT report zero apparent/reactive power or zero current -- current keeps
    flowing onto the grid. active_power_w is signed (negative when exporting).
    """
    checked = False
    for msg in iter_messages(SMOKE_CONFIG, max_messages=SMOKE_CONFIG.num_meters * 96):
        flags = set(msg["quality_flags"])  # type: ignore[arg-type]
        if "PV_EXPORT" not in flags:
            continue
        meas = msg["measurements"]  # type: ignore[assignment]
        assert meas["energy_export_wh"] > 0  # type: ignore[index]
        assert meas["energy_import_wh"] == 0  # type: ignore[index]
        assert meas["active_power_w"] < 0, "exporting meter should have negative net active power"
        assert meas["apparent_power_va"] > 0, "apparent power must be non-zero during export"
        assert meas["reactive_power_var"] >= 0  # type: ignore[index]
        assert any(c > 0 for c in meas["current_a"]), "current must flow during export"  # type: ignore[index]
        # Power triangle holds on the magnitude: apparent^2 ~= active^2 + reactive^2.
        active = abs(float(meas["active_power_w"]))  # type: ignore[arg-type]
        apparent = float(meas["apparent_power_va"])  # type: ignore[arg-type]
        reactive = float(meas["reactive_power_var"])  # type: ignore[arg-type]
        assert abs(apparent**2 - (active**2 + reactive**2)) < max(1.0, apparent)
        checked = True
        break
    assert checked, "no exporting PV prosumer found to validate"


def test_num_meters_and_acceleration_are_config() -> None:
    """Changing config changes output -- values are not hardcoded."""
    small = GeneratorConfig(num_meters=10, seed=1)
    assert len(Topology.build(small).meters) == 10
    big = GeneratorConfig(num_meters=37, seed=1)
    assert len(Topology.build(big).meters) == 37


def test_topology_ids_are_globally_unique() -> None:
    """Each topology id encodes its GLOBAL index, so distinct-id counts equal the
    running fan-out product -- not a small local index that repeats across the
    hierarchy (the 192-transformer / 6-feeder collapse on the old code).

    Uses a compact fan-out (3*2*2*5 = 60 transformers) with enough meters that
    every transformer is populated, then asserts the distinct counts at every
    level match the products and that each transformer belongs to exactly one
    (region, substation, feeder) path (true global uniqueness, no aliasing).
    """
    cfg = GeneratorConfig(
        num_meters=6000,  # 100 meters/transformer at this fan-out
        seed=5,
        num_regions=3,
        substations_per_region=2,
        feeders_per_substation=2,
        transformers_per_feeder=5,
    )
    meters = Topology.build(cfg).meters

    n_transformers = (
        cfg.num_regions
        * cfg.substations_per_region
        * (cfg.feeders_per_substation * cfg.transformers_per_feeder)
    )
    n_feeders = cfg.num_regions * cfg.substations_per_region * cfg.feeders_per_substation
    n_substations = cfg.num_regions * cfg.substations_per_region

    assert len({m.transformer_id for m in meters}) == n_transformers == 60
    assert len({m.feeder_id for m in meters}) == n_feeders == 12
    assert len({m.substation_id for m in meters}) == n_substations == 6
    assert len({m.region_id for m in meters}) == cfg.num_regions == 3

    # Global uniqueness in the strong sense: a transformer_id never appears under
    # two different feeders (and a feeder never under two substations, etc.).
    tx_to_path: dict[str, tuple[str, str, str]] = {}
    for m in meters:
        path = (m.region_id, m.substation_id, m.feeder_id)
        assert tx_to_path.setdefault(m.transformer_id, path) == path

    # Emitted id VALUES still satisfy the unchanged schema id patterns.
    for m in meters[:200]:
        assert m.region_id.startswith("R") and len(m.region_id) == 3
        assert m.substation_id.startswith("SS-")
        assert m.feeder_id.startswith("FDR-")
        assert m.transformer_id.startswith("TX-")


def test_full_scale_fan_out_targets_8000_transformers() -> None:
    """The full-scale defaults give 8000 transformers at ~125 meters each -- the
    ~8000-transformer / 50-200-meters spec target. Cheap arithmetic check (no 1M
    build): asserts the configured fan-out product and the resulting ratio."""
    cfg = GeneratorConfig()  # full-scale defaults: 1M meters
    total_transformers = (
        cfg.num_regions
        * cfg.substations_per_region
        * cfg.feeders_per_substation
        * cfg.transformers_per_feeder
    )
    assert total_transformers == 8000
    meters_per_transformer = cfg.num_meters / total_transformers
    assert meters_per_transformer == 125
    assert 50 <= meters_per_transformer <= 200


def test_meters_per_transformer_in_target_band() -> None:
    """Round-robin assignment keeps every transformer in the 50-200 band. Uses a
    fan-out (2*2*2*16 = 128) and meter count (16000) chosen to mirror the 1M /
    8000 = 125 ratio without paying for a 1M build."""
    cfg = GeneratorConfig(
        num_meters=16_000,
        seed=9,
        num_regions=2,
        substations_per_region=2,
        feeders_per_substation=2,
        transformers_per_feeder=16,
    )
    meters = Topology.build(cfg).meters
    per_tx = Counter(m.transformer_id for m in meters)
    assert len(per_tx) == 128  # all transformers populated
    assert all(50 <= c <= 200 for c in per_tx.values())
    # Balanced: round-robin spreads to floor/ceil(num_meters / n_transformers).
    assert max(per_tx.values()) - min(per_tx.values()) <= 1


def test_topology_build_is_bounded_and_linear() -> None:
    """Transformer set is bounded by the fan-out product, independent of
    num_meters (the O(n)-with-bounded-transformers property): doubling the meter
    count does not grow the transformer dict, and the meters list is exactly n."""
    fan_out = dict(
        num_regions=2,
        substations_per_region=2,
        feeders_per_substation=2,
        transformers_per_feeder=2,
    )  # 16 transformers total
    small = Topology.build(GeneratorConfig(num_meters=2_000, seed=3, **fan_out))
    large = Topology.build(GeneratorConfig(num_meters=4_000, seed=3, **fan_out))
    assert len(small.meters) == 2_000
    assert len(large.meters) == 4_000
    # Transformer count is capped at the fan-out product regardless of fleet size.
    assert len(small.transformers) == len(large.transformers) == 16


def test_interval_seconds_cli_arg_wires_into_config() -> None:
    """--interval-seconds flows into GeneratorConfig.interval_seconds and is the
    interval stamped on emitted messages (full-scale run uses 300 s / 5-min)."""
    args = build_arg_parser().parse_args(
        ["--num-meters", "5", "--interval-seconds", "300", "batch", "--num-intervals", "1"]
    )
    config = _build_config_from_args(args)
    assert config.interval_seconds == 300
    msg = next(iter_messages(config, max_messages=1))
    assert msg["interval_seconds"] == 300


def test_full_scale_defaults() -> None:
    """The library defaults reflect the full-scale 1M-meter / 5-min run."""
    assert DEFAULT_INTERVAL_SECONDS == 300
    cfg = GeneratorConfig()
    assert cfg.num_meters == 1_000_000
    assert cfg.interval_seconds == 300
    # CLI defaults stay in sync with the dataclass defaults.
    args = build_arg_parser().parse_args(["batch"])
    assert args.num_meters == 1_000_000
    assert args.interval_seconds == 300


def test_run_batch_writes_ndjson(tmp_path) -> None:
    out_file = tmp_path / "batch.ndjson"
    with out_file.open("w") as fh:
        written = run_batch(GeneratorConfig(num_meters=10, seed=3), 2, fh)
    assert written == 20
    lines = out_file.read_text().strip().splitlines()
    assert len(lines) == 20
    # Every line is independently parseable JSON.
    for line in lines:
        json.loads(line)


def _collect_phase0_voltage_series(
    config: GeneratorConfig, num_intervals: int
) -> dict[str, list[list[float]]]:
    """Return {transformer_id: [per-meter phase-0 voltage series]}.

    Walks the real emission path (``iter_messages``) for ``num_intervals`` clock
    steps and records each meter's phase-0 voltage time-series, grouped by the
    transformer the meter sits on.
    """
    per_meter: dict[str, list[float]] = defaultdict(list)
    meter_tx: dict[str, str] = {}
    for msg in iter_messages(config, max_messages=config.num_meters * num_intervals):
        meter_id = str(msg["meter_id"])
        meter_tx[meter_id] = str(msg["transformer_id"])
        v0 = msg["measurements"]["voltage_v"][0]  # type: ignore[index]
        per_meter[meter_id].append(float(v0))
    by_tx: dict[str, list[list[float]]] = defaultdict(list)
    for meter_id, series in per_meter.items():
        by_tx[meter_tx[meter_id]].append(series)
    return by_tx


def test_same_transformer_voltages_more_correlated_than_different() -> None:
    """The property the Grid Topology Mapping use-case relies on.

    With the per-transformer common-mode voltage signal enabled, two meters on
    the SAME distribution transformer must have a meaningfully higher voltage
    correlation than two meters on DIFFERENT transformers. Without the shared
    component the correlation is pure noise (~0) and topology clustering on live
    data is unconvincing.
    """
    # A modest fleet over a full simulated day. Common-mode signal at its
    # default magnitude so the correlated component dominates per-meter noise.
    # interval_seconds pinned to 15-min so 96 intervals == 24h (the window the
    # correlation thresholds below are tuned against).
    # Small explicit fan-out (2*2*2*4 = 32 transformers) so the 1500-meter fleet
    # packs ~47 meters onto each transformer. The default full-scale fan-out
    # (8000 transformers) would give this small test fleet ~1 meter each, leaving
    # no co-located pairs to correlate. This test is about the common-mode signal,
    # not scale, so a compact topology is what we want here.
    config = GeneratorConfig(
        num_meters=1500,
        seed=11,
        interval_seconds=900,
        transformer_common_mode_v=3.0,
        ev_burst_probability=0.0,  # keep load noise low so the test is about voltage
        num_regions=2,
        substations_per_region=2,
        feeders_per_substation=2,
        transformers_per_feeder=4,
    )
    by_tx = _collect_phase0_voltage_series(config, num_intervals=96)

    # Transformers carrying at least two single-phase meters give clean pairs.
    multi = [series for series in by_tx.values() if len(series) >= 2]
    assert len(multi) >= 2, "need >=2 transformers with >=2 meters each for the test"

    def corr(a: list[float], b: list[float]) -> float:
        # Skip degenerate (zero-variance) series defensively.
        if statistics.pstdev(a) == 0 or statistics.pstdev(b) == 0:
            return 0.0
        return statistics.correlation(a, b)

    same_tx_corrs: list[float] = []
    for series in multi:
        same_tx_corrs.append(corr(series[0], series[1]))

    # Cross-transformer pairs: first meter of transformer i vs first of i+1.
    diff_tx_corrs: list[float] = []
    firsts = [series[0] for series in multi]
    for i in range(len(firsts) - 1):
        diff_tx_corrs.append(corr(firsts[i], firsts[i + 1]))

    mean_same = statistics.mean(same_tx_corrs)
    mean_diff = statistics.mean(diff_tx_corrs)

    # Typical observed values for this config: ~0.72 same-TX vs ~0.17 cross-TX.
    # A drop below these thresholds signals a deliberate change to the
    # common-mode signal (or a regression), not random flakiness.
    assert mean_same > mean_diff + 0.3, (
        f"same-transformer voltage correlation ({mean_same:.3f}) should clearly "
        f"exceed different-transformer correlation ({mean_diff:.3f})"
    )
    assert mean_same > 0.5, f"same-transformer correlation too weak: {mean_same:.3f}"


def test_common_mode_disabled_is_deterministic_and_uncorrelated() -> None:
    """With the signal disabled, behaviour is unchanged: re-runs are identical
    and co-located meters are NOT meaningfully correlated (pure noise)."""
    config = GeneratorConfig(
        num_meters=800,
        seed=11,
        interval_seconds=900,  # 15-min canonical so 96 intervals == 24h
        transformer_common_mode_v=0.0,
        ev_burst_probability=0.0,
        # Compact fan-out (2*2*2*4 = 32 transformers) so the 800-meter fleet has
        # co-located meters to compare (the default 8000-transformer scale would
        # give ~1 meter per transformer). See the prior test for rationale.
        num_regions=2,
        substations_per_region=2,
        feeders_per_substation=2,
        transformers_per_feeder=4,
    )
    a = [m["measurements"]["voltage_v"] for m in iter_messages(config, max_messages=800)]  # type: ignore[index]
    b = [m["measurements"]["voltage_v"] for m in iter_messages(config, max_messages=800)]  # type: ignore[index]
    assert json.dumps(a) == json.dumps(b), "disabled signal must be fully deterministic"

    by_tx = _collect_phase0_voltage_series(config, num_intervals=96)
    multi = [series for series in by_tx.values() if len(series) >= 2]
    assert multi, "expected at least one transformer with >=2 meters"
    same_tx_corrs = [
        statistics.correlation(s[0], s[1])
        for s in multi
        if statistics.pstdev(s[0]) > 0 and statistics.pstdev(s[1]) > 0
    ]
    # No shared component => correlation hovers near zero (noise).
    assert (
        abs(statistics.mean(same_tx_corrs)) < 0.2
    ), "without the common-mode signal, co-located meters should be uncorrelated"


def test_voltages_stay_in_realistic_band_with_common_mode() -> None:
    """The ±10 % sag/swell band (207-253 V) must remain sensible with the
    common-mode signal added on top of the per-phase variation."""
    config = GeneratorConfig(
        num_meters=600, seed=11, interval_seconds=900, transformer_common_mode_v=3.0
    )
    extreme = 0
    total = 0
    for msg in iter_messages(config, max_messages=config.num_meters * 32):
        for v in msg["measurements"]["voltage_v"]:  # type: ignore[index]
            total += 1
            # Correctness coupling: neutral-fault meters apply a multiplicative
            # voltage distortion (up to x1.12, see generate_measurement), so they
            # can legitimately exceed 260 V and are exempted from the hard-bound
            # assert here. They are *always* tagged NEUTRAL_INTEGRITY_SUSPECT, so
            # filtering on that flag isolates the healthy population. Only healthy
            # meters -- whose voltage is base + per-phase noise + common-mode --
            # are asserted against the 200-260 V hard bound. (A regression that
            # stopped setting the flag would surface as a failure here.)
            if "NEUTRAL_INTEGRITY_SUSPECT" not in set(msg["quality_flags"]):  # type: ignore[arg-type]
                assert 200.0 < v < 260.0, f"voltage {v} unrealistically far outside band"
            if v < 207.0 or v > 253.0:
                extreme += 1
    # The shared offset is small enough that out-of-band readings stay rare.
    assert extreme / total < 0.02, f"too many out-of-band voltages: {extreme}/{total}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
