"""Synthetic, offline data backend.

Generates a coherent fleet (topology hierarchy → meters → interval reads) and
derives the four Gold tables, all deterministic from a seed. The output frames
conform to :mod:`app.data.schemas`, so the app is fully demoable with no live
Databricks tables (CONTRACT §6).

The synthetic data is *seeded with signal* the same way the contract describes
the generator seeds it (CONTRACT §3): some meters export (PV), some show
high-current bursts (EV), some have distorted V~I relations (neutral faults),
and meters on a shared transformer see a common-mode voltage component so the
topology clustering has something real to find.

Heavy frames are built once and cached on first access.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from app.config import AppConfig
from app.data import schemas
from app.data.base import DataBackend, FleetSummary

_INTERVAL_SECONDS = 900  # 15-minute reads (CONTRACT §2)
_READS_PER_DAY = 96

# Fixed "yesterday" the synthetic cost snapshot is dated to — one day before the
# contract's example clock (see ``_build_intervals``), so the demo is
# reproducible with no wall-clock dependence.
_MOCK_SNAPSHOT_DATE = pd.Timestamp("2026-06-15")

# Fake supervised-model version the mock EV/PV predictions are stamped with.
_MOCK_MODEL_VERSION = "mock-rf-1"

# Synthetic per-(use_case, layer, sku, usage_unit) prior-day spend. Mirrors the
# tag taxonomy on the real clusters (resources/*.yml): the four built use-cases
# carry the cost_model keys, plus platform/overhead tags (_silver_etl,
# realtime_ingestion, _generator, _cost_ops, _serving). dbu is the seeded base
# DBU/day; cost = dbu × the SKU's USD/DBU rate below — so totals are believable
# and the per-use_case × sku rollup has real structure.
_DBU_RATE: dict[str, float] = {
    "JOBS_COMPUTE": 0.15,
    "JOBS_COMPUTE_PHOTON": 0.15,
    "DLT_ADVANCED_COMPUTE": 0.36,
    "SQL_SERVERLESS_COMPUTE": 0.70,
    "ALL_PURPOSE_COMPUTE": 0.55,
    "SERVERLESS_JOBS_COMPUTE": 0.30,
}

# (use_case, layer) -> list of (sku_name, usage_unit, base_dbu_per_day).
_COST_SNAPSHOT_SPEC: tuple[tuple[str, str, tuple[tuple[str, str, float], ...]], ...] = (
    ("neutral_integrity", "gold", (("JOBS_COMPUTE", "DBU", 42.0),)),
    ("transformer_aggregation", "gold", (("JOBS_COMPUTE", "DBU", 21.0),)),
    (
        "ev_pv_detection",
        "gold",
        (("JOBS_COMPUTE", "DBU", 28.0), ("JOBS_COMPUTE_PHOTON", "DBU", 9.0)),
    ),
    ("grid_topology_mapping", "gold", (("ALL_PURPOSE_COMPUTE", "DBU", 64.0),)),
    ("realtime_ingestion", "ingest", (("SERVERLESS_JOBS_COMPUTE", "DBU", 88.0),)),
    ("_silver_etl", "silver", (("DLT_ADVANCED_COMPUTE", "DBU", 73.0),)),
    ("_generator", "ingest", (("JOBS_COMPUTE", "DBU", 17.0),)),
    ("_cost_ops", "serving", (("SERVERLESS_JOBS_COMPUTE", "DBU", 4.0),)),
    ("_serving", "serving", (("SQL_SERVERLESS_COMPUTE", "DBU", 35.0),)),
)


class MockBackend(DataBackend):
    """Deterministic synthetic backend conforming to the Gold/Silver schemas."""

    name = "mock"

    def __init__(self, config: AppConfig, *, num_intervals: int = _READS_PER_DAY):
        self._config = config
        # Keep the live fleet small enough to make topology clustering snappy
        # while still honouring the configured size for fleet-level KPIs.
        self._num_meters = max(20, min(config.mock_num_meters, 4000))
        self._num_intervals = num_intervals
        self._seed = config.mock_seed

        # Lazily-built caches.
        self._dim: pd.DataFrame | None = None
        self._intervals: pd.DataFrame | None = None
        self._ratings: dict[str, float] | None = None
        self._neutral: pd.DataFrame | None = None
        self._transformer: pd.DataFrame | None = None
        self._evpv: pd.DataFrame | None = None
        self._evpv_pred: pd.DataFrame | None = None
        self._topology: pd.DataFrame | None = None
        self._cost_daily: pd.DataFrame | None = None

    # ── Topology / meter dimension ────────────────────────────────────────────
    def _build_dim(self) -> pd.DataFrame:
        rng = np.random.default_rng(self._seed)
        n = self._num_meters

        # A small topology tree: regions → substations → feeders → transformers.
        # ~40 meters/transformer so a balanced transformer's worst-interval
        # per-phase spread stays well under the 20% imbalance threshold (only
        # seeded-heavy-phase transformers should trip it).
        n_regions = max(2, n // 800)
        n_substations = max(3, n // 300)
        n_feeders = max(4, n // 120)
        n_transformers = max(8, n // 40)

        region_ids = [f"R{i:02d}" for i in range(n_regions)]
        substation_ids = [f"SS-{i:03d}" for i in range(n_substations)]
        feeder_ids = [f"FDR-{i:03d}" for i in range(n_feeders)]
        transformer_ids = [f"TX-{i:04d}" for i in range(n_transformers)]

        # Assign each transformer a fixed place in the hierarchy so the chain is
        # stable (a transformer always belongs to the same feeder/substation).
        tx_feeder = {tx: feeder_ids[i % n_feeders] for i, tx in enumerate(transformer_ids)}
        feeder_sub = {fd: substation_ids[i % n_substations] for i, fd in enumerate(feeder_ids)}
        sub_region = {ss: region_ids[i % n_regions] for i, ss in enumerate(substation_ids)}

        # Device-type mix: mostly residential, with seeded PV/EV/commercial.
        dtype_choices = np.array(schemas.DEVICE_TYPES)
        dtype_p = np.array([0.55, 0.15, 0.12, 0.12, 0.06])
        device_types = rng.choice(dtype_choices, size=n, p=dtype_p)

        meter_tx = rng.choice(transformer_ids, size=n)
        rows = []
        for i in range(n):
            tx = str(meter_tx[i])
            fd = tx_feeder[tx]
            ss = feeder_sub[fd]
            rg = sub_region[ss]
            rows.append(
                {
                    "meter_id": f"MTR-{i:09d}",
                    "device_type": str(device_types[i]),
                    "region_id": rg,
                    "substation_id": ss,
                    "feeder_id": fd,
                    "transformer_id": tx,
                }
            )
        dim = pd.DataFrame(rows)
        return _coerce(dim, schemas.SILVER_METER_DIM)

    def meter_dim(self) -> pd.DataFrame:
        if self._dim is None:
            self._dim = self._build_dim()
        return self._dim.copy()

    # ── Interval reads (silver_interval) ──────────────────────────────────────
    def _build_intervals(self) -> pd.DataFrame:
        rng = np.random.default_rng(self._seed + 1)
        dim = self.meter_dim()
        n = len(dim)
        k = self._num_intervals

        # A fixed "now" anchored to the contract's example clock so the demo is
        # reproducible (no wall-clock dependence).
        end = pd.Timestamp("2026-06-16T00:00:00")
        ts_index = pd.date_range(end=end, periods=k, freq=f"{_INTERVAL_SECONDS}s")

        hours = ts_index.hour.to_numpy() + ts_index.minute.to_numpy() / 60.0
        tx_ids = dim["transformer_id"].to_numpy()
        unique_tx = pd.unique(tx_ids)

        # Each transformer gets a distinct diurnal load *timing* (phase offset)
        # and a small common-mode voltage signature. Co-located meters thus
        # share load timing and a voltage offset, so their voltage series
        # correlate across time — the real signal the topology clusterer keys
        # off. (analytics/README.md flags that the contract generator draws each
        # meter's voltage independently with no shared term; the mock seeds one
        # so the deep-dive use-case has live signal.) The per-transformer load
        # timing is what discriminates clusters; the common-mode term is kept
        # small (~0.4 V) so it doesn't swamp the per-meter V~I relation the
        # neutral-integrity fit needs.
        tx_common: dict[str, np.ndarray] = {}
        tx_diurnal: dict[str, np.ndarray] = {}
        # Per-transformer phase-imbalance severity: most are balanced, a seeded
        # minority run a persistently heavier phase.
        tx_imbalance: dict[str, float] = {}
        for tx in unique_tx:
            load_phase = rng.uniform(-6.0, 6.0)  # hours of diurnal-peak shift
            shape = 0.45 + 0.35 * np.sin((hours - 7 - load_phase) / 24.0 * 2 * np.pi) ** 2
            tx_diurnal[tx] = shape
            # Common-mode voltage proportional to the transformer's own load
            # shape: distinct per transformer (good topology signal) yet
            # correlated with the meter's current, so the neutral V~I fit
            # absorbs it into the slope rather than treating it as scatter.
            tx_common[tx] = 6.0 * (shape - float(shape.mean()))
            tx_imbalance[tx] = float(rng.uniform(0.25, 0.45)) if rng.random() < 0.18 else 0.0

        device_types = dim["device_type"].to_numpy()
        phases = np.array([schemas.PHASE_COUNT[str(d)] for d in device_types])

        # Seeded behaviours, fixed per meter.
        is_pv = device_types == "pv_prosumer"
        is_ev = device_types == "ev_charger_site"
        # ~6% of meters carry a neutral-integrity fault.
        is_faulted = rng.random(n) < 0.06

        frames = []
        for i in range(n):
            dt = str(device_types[i])
            base_load_w = {
                "residential_single_phase": 800.0,
                "residential_three_phase": 2200.0,
                "commercial_three_phase": 9000.0,
                "pv_prosumer": 900.0,
                "ev_charger_site": 7000.0,
            }[dt]
            nph = int(phases[i])
            common = tx_common[tx_ids[i]]
            diurnal = tx_diurnal[tx_ids[i]]

            # Active power (signed net): positive = import, negative = export.
            load = base_load_w * diurnal * (1.0 + rng.normal(0, 0.05, size=k))
            export = np.zeros(k)
            if is_pv[i]:
                # Midday solar export proportional to daylight.
                solar = np.clip(np.sin((hours - 6) / 12.0 * np.pi), 0, None)
                export = solar * base_load_w * 2.2
            bursts = np.zeros(k, dtype=bool)
            if is_ev[i]:
                # A handful of charging bursts: large current spikes.
                n_burst = rng.integers(2, 6)
                burst_idx = rng.choice(k, size=int(n_burst), replace=False)
                bursts[burst_idx] = True
                load[burst_idx] += rng.uniform(7000, 11000, size=int(n_burst))

            active = load - export

            # Current first (needed for the physical voltage-drop relation).
            current = np.abs(active) / (schemas.NOMINAL_VOLTAGE_V * nph) + 0.05

            # Seeded phase imbalance: on imbalanced transformers, single-phase
            # meters on the heavy phase (phase 0) draw extra current. The
            # transform recovers this as per-phase spread. Numeric meter id mod
            # 3 → phase (matches app.transforms.gold.meter_phase).
            meter_id_str = str(dim["meter_id"].iloc[i])
            digits = "".join(ch for ch in meter_id_str if ch.isdigit())
            phase = (int(digits) if digits else 0) % 3
            severity = tx_imbalance[tx_ids[i]]
            if severity > 0 and phase == 0 and nph == 1:
                current = current * (1.0 + severity)

            # Healthy voltage falls roughly linearly with load current (line
            # impedance), plus a shared per-transformer common-mode term and
            # small noise → a clean V~I fit (high R², low residual scatter).
            line_drop = 1.5  # V per A, typical secondary line impedance proxy
            voltage = (
                schemas.NOMINAL_VOLTAGE_V
                - line_drop * current
                + common
                + rng.normal(0, 0.35, size=k)
            )
            # A neutral fault breaks the clean V~I relation: large
            # current-uncorrelated scatter inflates residual_cv and drops R².
            if is_faulted[i]:
                voltage = voltage + rng.normal(0, 6.0, size=k)

            pf = np.clip(rng.normal(0.97, 0.02, size=k), 0.6, 1.0)
            apparent = np.abs(active) / pf
            reactive = np.sqrt(np.clip(apparent**2 - active**2, 0, None))
            freq = schemas.NOMINAL_FREQUENCY_HZ + rng.normal(0, 0.02, size=k)
            energy_import = np.clip(active, 0, None) * (_INTERVAL_SECONDS / 3600.0)
            energy_export = export * (_INTERVAL_SECONDS / 3600.0)

            frame = pd.DataFrame(
                {
                    "meter_id": dim["meter_id"].iloc[i],
                    "device_type": dt,
                    "region_id": dim["region_id"].iloc[i],
                    "substation_id": dim["substation_id"].iloc[i],
                    "feeder_id": dim["feeder_id"].iloc[i],
                    "transformer_id": dim["transformer_id"].iloc[i],
                    "event_ts": ts_index,
                    "interval_seconds": _INTERVAL_SECONDS,
                    "voltage_v_avg": voltage,
                    "voltage_v_min": voltage - np.abs(rng.normal(0, 1.0, size=k)),
                    "voltage_v_max": voltage + np.abs(rng.normal(0, 1.0, size=k)),
                    "current_a_avg": current,
                    "active_power_w": active,
                    "reactive_power_var": reactive,
                    "apparent_power_va": apparent,
                    "power_factor": pf,
                    "frequency_hz": freq,
                    "energy_import_wh": energy_import,
                    "energy_export_wh": energy_export,
                    "num_phases": nph,
                }
            )
            frames.append(frame)

        intervals = pd.concat(frames, ignore_index=True)
        return _coerce(intervals, schemas.SILVER_INTERVAL)

    def _intervals_df(self) -> pd.DataFrame:
        if self._intervals is None:
            self._intervals = self._build_intervals()
        return self._intervals

    def _transformer_ratings(self) -> dict[str, float]:
        """Seed varied nameplate ratings per transformer.

        Sized against each transformer's observed peak apparent load with a
        per-transformer safety margin: most transformers have headroom (margin
        > 1.25 ⇒ load factor < 0.80), a seeded minority are undersized
        (margin < 1.25 ⇒ overloaded), so the overload flag discriminates rather
        than tripping uniformly.
        """
        if self._ratings is not None:
            return self._ratings
        rng = np.random.default_rng(self._seed + 2)
        df = self._intervals_df()
        peak_kva = (
            df.groupby(["transformer_id", "event_ts"])["apparent_power_va"]
            .sum()
            .groupby("transformer_id")
            .max()
            / 1000.0
        )
        ratings: dict[str, float] = {}
        for tx, peak in peak_kva.items():
            # ~25% undersized (margin 0.9–1.15), rest comfortable (1.3–1.9).
            if rng.random() < 0.25:
                margin = float(rng.uniform(0.9, 1.15))
            else:
                margin = float(rng.uniform(1.3, 1.9))
            ratings[str(tx)] = max(float(peak) * margin, 1.0)
        self._ratings = ratings
        return ratings

    # ── Live overview ─────────────────────────────────────────────────────────
    def fleet_summary(self) -> FleetSummary:
        from app.transforms import overview

        df = self._intervals_df()
        dim = self.meter_dim()
        latest = df["event_ts"].max()
        latest_df = df[df["event_ts"] == latest]

        scale = self._config.mock_num_meters / max(self._num_meters, 1)

        neutral = self.neutral_integrity()
        transformer = self.transformer_load()
        evpv = self.ev_pv_detection()

        return FleetSummary(
            total_meters=self._config.mock_num_meters,
            active_meters=int(round(len(latest_df) * scale)),
            regions=int(dim["region_id"].nunique()),
            substations=int(dim["substation_id"].nunique()),
            feeders=int(dim["feeder_id"].nunique()),
            transformers=int(dim["transformer_id"].nunique()),
            latest_ts=latest,
            total_active_power_kw=float(latest_df["active_power_w"].sum() / 1000.0 * scale),
            total_export_kw=float(
                # Cadence-aware Wh->kW: 3600/interval_seconds per row (4 at the
                # mock's 15-min cadence, matching the prior hardcoded x4).
                (latest_df["energy_export_wh"] * 3600.0 / latest_df["interval_seconds"]).sum()
                / 1000.0
                * scale
            ),
            avg_voltage_v=float(latest_df["voltage_v_avg"].mean()),
            avg_frequency_hz=float(latest_df["frequency_hz"].mean()),
            suspect_meters=int(round(overview.count_true(neutral, "is_suspect") * scale)),
            overloaded_transformers=int(overview.count_true(transformer, "is_overloaded")),
            ev_sites=int(round(overview.count_true(evpv, "is_ev") * scale)),
            pv_sites=int(round(overview.count_true(evpv, "is_pv") * scale)),
        )

    def load_curve(self, hours: int = 24) -> pd.DataFrame:
        from app.transforms import overview

        df = self._intervals_df()
        scale = self._config.mock_num_meters / max(self._num_meters, 1)
        return overview.fleet_load_curve(df, hours=hours, scale=scale)

    def recent_reads(self, limit: int = 200) -> pd.DataFrame:
        df = self._intervals_df()
        latest_ts = df["event_ts"].max()
        recent = df[df["event_ts"] == latest_ts]
        cols = [
            "meter_id",
            "device_type",
            "transformer_id",
            "event_ts",
            "voltage_v_avg",
            "current_a_avg",
            "active_power_w",
            "power_factor",
            "frequency_hz",
            "energy_export_wh",
        ]
        return recent[cols].head(limit).reset_index(drop=True)

    # ── Gold tables (derived from the interval frame) ─────────────────────────
    def neutral_integrity(self) -> pd.DataFrame:
        if self._neutral is None:
            from app.transforms import gold

            self._neutral = gold.neutral_integrity(self._intervals_df())
        return self._neutral.copy()

    def transformer_load(self) -> pd.DataFrame:
        if self._transformer is None:
            from app.transforms import gold

            self._transformer = gold.transformer_load(
                self._intervals_df(), self._transformer_ratings()
            )
        return self._transformer.copy()

    def ev_pv_detection(self) -> pd.DataFrame:
        if self._evpv is None:
            from app.transforms import gold

            self._evpv = gold.ev_pv_detection(self._intervals_df())
        return self._evpv.copy()

    def grid_topology(self) -> pd.DataFrame:
        if self._topology is None:
            from app.transforms import gold

            self._topology = gold.grid_topology(
                self._intervals_df(),
                self.meter_dim(),
                max_meters=self._config.mock_max_meters_for_topology,
            )
        return self._topology.copy()

    # ── ML predictions & measured cost ────────────────────────────────────────
    def ev_pv_predictions(self) -> pd.DataFrame:
        if self._evpv_pred is None:
            from app.transforms import gold

            # Derive a plausible model output from the rule verdicts so the
            # offline demo shows a realistic rule-vs-model comparison. Seeded off
            # the config seed for determinism.
            self._evpv_pred = gold.ev_pv_predictions(
                self.ev_pv_detection(),
                model_version=_MOCK_MODEL_VERSION,
                scored_ts=_MOCK_SNAPSHOT_DATE + pd.Timedelta(hours=6),
                seed=self._seed + 3,
            )
        return self._evpv_pred.copy()

    def cost_attribution_daily(self, usage_date: date | None = None) -> pd.DataFrame:
        """Synthetic prior-day cost snapshot (one fixed day).

        The mock has a single seeded snapshot day (:data:`_MOCK_SNAPSHOT_DATE`).
        A request for ``None`` (latest) or that exact date returns the rows; any
        other date returns an empty (schema-shaped) frame, matching the live
        backend's "no rows for that day" behaviour.
        """
        snapshot = self._build_cost_daily()
        if usage_date is not None and pd.Timestamp(usage_date) != _MOCK_SNAPSHOT_DATE:
            return snapshot.iloc[0:0].copy()
        return snapshot.copy()

    def _build_cost_daily(self) -> pd.DataFrame:
        if self._cost_daily is not None:
            return self._cost_daily
        rng = np.random.default_rng(self._seed + 4)
        snapshot_ts = _MOCK_SNAPSHOT_DATE + pd.Timedelta(hours=2)
        rows: list[dict[str, object]] = []
        for use_case, layer, skus in _COST_SNAPSHOT_SPEC:
            for sku_name, usage_unit, base_dbu in skus:
                # ±8% seeded variation around the base DBU so totals look real.
                dbu = float(base_dbu * (1.0 + rng.uniform(-0.08, 0.08)))
                cost = dbu * _DBU_RATE[sku_name]
                rows.append(
                    {
                        "usage_date": _MOCK_SNAPSHOT_DATE,
                        "use_case": use_case,
                        "layer": layer,
                        "sku_name": sku_name,
                        "usage_unit": usage_unit,
                        "dbu_quantity": round(dbu, 2),
                        "cost_usd": round(cost, 2),
                        "snapshot_ts": snapshot_ts,
                    }
                )
        df = pd.DataFrame(rows)
        self._cost_daily = _coerce(df, schemas.GOLD_COST_ATTRIBUTION_DAILY)
        return self._cost_daily


def _coerce(df: pd.DataFrame, spec: dict[str, str]) -> pd.DataFrame:
    """Order columns per the schema spec and cast to the declared dtypes."""
    out = df[list(spec.keys())].copy()
    for col, dtype in spec.items():
        out[col] = out[col].astype(dtype)
    return out
