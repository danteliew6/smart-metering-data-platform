"""Derive the four Gold tables from a Silver interval frame.

These reproduce the *documented* Gold algorithms from ``analytics/README.md``
(PR #3) closely enough to give the mock backend realistic, schema-conforming
output. They are intentionally pure-Python (numpy/pandas) and deterministic —
the same shape the analytics component uses for its own unit tests — so the app
demo matches what the real Gold jobs would emit.

Column outputs conform to :mod:`app.data.schemas`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.data import schemas

# Thresholds from analytics/README.md.
_FAULT_THRESHOLD = 1.0
_OVERLOAD_LOAD_FACTOR = 0.80
_IMBALANCE_RATIO = 0.20
_PV_EXPORT_FRACTION = 0.05
_EV_MIN_BURSTS = 2
_TOPOLOGY_CORR_THRESHOLD = 0.7


def neutral_integrity(intervals: pd.DataFrame) -> pd.DataFrame:
    """Per-meter OLS fit of ``voltage_v_avg ~ current_a_avg`` → fault score.

    ``fault_score = 200·residual_cv + 0.5·(1 − R²)`` (analytics/README.md).
    """
    rows: list[dict[str, object]] = []
    for meter_id, g in intervals.groupby("meter_id", sort=False):
        x = g["current_a_avg"].to_numpy(dtype=float)
        y = g["voltage_v_avg"].to_numpy(dtype=float)
        n = len(x)
        slope, intercept, r2, resid_cv = _ols_stats(x, y)
        fault_score = 200.0 * resid_cv + 0.5 * (1.0 - r2)
        rows.append(
            {
                "meter_id": meter_id,
                "n_points": n,
                "slope": slope,
                "intercept": intercept,
                "r_squared": r2,
                "residual_cv": resid_cv,
                "fault_score": fault_score,
                "is_suspect": bool(fault_score >= _FAULT_THRESHOLD),
            }
        )
    df = pd.DataFrame(rows)
    return _coerce(df, schemas.GOLD_NEUTRAL_INTEGRITY)


def _ols_stats(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float, float]:
    """Return (slope, intercept, r_squared, residual_cv) for ``y ~ x``."""
    n = len(x)
    mean_y = float(np.mean(y)) if n else 0.0
    if n < 2 or np.allclose(x, x[0]):
        return 0.0, mean_y, 0.0, 0.0
    slope, intercept = np.polyfit(x, y, 1)
    pred = slope * x + intercept
    resid = y - pred
    ss_res = float(np.sum(resid**2))
    ss_tot = float(np.sum((y - mean_y) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    resid_std = float(np.std(resid))
    resid_cv = resid_std / mean_y if mean_y else 0.0
    return float(slope), float(intercept), float(r2), float(resid_cv)


def meter_phase(meter_ids: pd.Series) -> pd.Series:
    """Deterministic A/B/C secondary-phase assignment from the meter id.

    Which secondary phase a *single-phase* service connects to is a stable grid
    attribute. Silver does not carry it as a column, so we derive it
    reproducibly from the numeric meter id (``MTR-<digits>``) mod 3 — for
    sequential ids this is a balanced round-robin, so a transformer's meters are
    evenly spread across phases unless imbalance is genuinely present.
    Three-phase meters draw balanced current across all phases and so are not
    assigned a single phase (see :func:`transformer_load`).
    """
    return meter_ids.apply(_id_phase).astype("int64")


def _id_phase(meter_id: str) -> int:
    digits = "".join(ch for ch in meter_id if ch.isdigit())
    return (int(digits) if digits else 0) % 3


def _phase_current_totals(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Per-(group, phase) current totals.

    Single-phase meters load their assigned phase; three-phase meters split
    their current evenly across all three phases (balanced draw). Returns a
    frame indexed by ``keys`` with columns 0/1/2 = phase current totals.
    """
    single = df[df["num_phases"] == 1].copy()
    single["phase"] = meter_phase(single["meter_id"])
    parts = [single.groupby([*keys, "phase"])["current_a_avg"].sum().reset_index()]
    three = df[df["num_phases"] != 1]
    if not three.empty:
        per_phase = three.groupby(keys)["current_a_avg"].sum() / 3.0
        for ph in (0, 1, 2):
            block = per_phase.reset_index()
            block["phase"] = ph
            parts.append(block)
    allp = pd.concat(parts, ignore_index=True)
    return allp.pivot_table(
        index=keys,
        columns="phase",
        values="current_a_avg",
        aggfunc="sum",
        fill_value=0.0,
    )


def transformer_load(
    intervals: pd.DataFrame, ratings_kva: dict[str, float] | None = None
) -> pd.DataFrame:
    """Roll interval load up to ``(transformer_id, event_ts)`` with flags.

    ``ratings_kva`` supplies per-transformer nameplate ratings (analytics
    README: "rating_kva = nameplate (supplied, else peak×1.25 estimate)"). When
    a transformer is absent from the map, the peak×1.25 estimate is used.
    """
    df = intervals.copy()

    keys = ["transformer_id", "feeder_id", "substation_id", "region_id", "event_ts"]
    agg = (
        df.groupby(keys, sort=False)
        .agg(
            n_meters=("meter_id", "nunique"),
            total_active_power_w=("active_power_w", "sum"),
            total_apparent_power_va=("apparent_power_va", "sum"),
        )
        .reset_index()
    )

    # Per-phase current totals → phase imbalance per (transformer, interval).
    # NOTE: this uses an aggregate per-transformer per-phase current spread
    # (max-phase vs mean-phase across summed phase currents). That differs
    # methodologically from the live Gold job's definition in
    # analytics/README.md ("worst-interval (max_phase − mean)/mean" over the
    # preserved per-phase arrays of a single meter). Both flag the same
    # condition, but mock and live phase_imbalance_pct values are not directly
    # comparable.
    pivot = _phase_current_totals(df, keys)
    phase_mean = pivot.mean(axis=1)
    phase_max = pivot.max(axis=1)
    mean_safe = phase_mean.replace(0, np.nan)
    imbalance = ((phase_max - phase_mean) / mean_safe).fillna(0.0)
    imbalance_df = imbalance.reset_index(name="imbalance")
    agg = agg.merge(imbalance_df, on=keys, how="left")

    # Nameplate rating: supplied where known, else peak apparent × 1.25.
    peak_estimate = (
        agg.groupby("transformer_id")["total_apparent_power_va"].transform("max") / 1000.0 * 1.25
    )
    if ratings_kva:
        supplied = agg["transformer_id"].map(ratings_kva)
        agg["rating_kva"] = supplied.fillna(peak_estimate).clip(lower=1.0)
    else:
        agg["rating_kva"] = peak_estimate.clip(lower=1.0)
    agg["load_factor"] = (agg["total_apparent_power_va"] / 1000.0) / agg["rating_kva"]
    agg["is_overloaded"] = agg["load_factor"] >= _OVERLOAD_LOAD_FACTOR

    agg["phase_imbalance_pct"] = (agg["imbalance"] * 100.0).clip(lower=0.0)
    agg["is_imbalanced"] = agg["imbalance"] >= _IMBALANCE_RATIO

    return _coerce(agg, schemas.GOLD_TRANSFORMER_LOAD)


def ev_pv_detection(intervals: pd.DataFrame) -> pd.DataFrame:
    """Per-meter EV/PV classification from export fraction + current bursts."""
    rows: list[dict[str, object]] = []
    for meter_id, g in intervals.groupby("meter_id", sort=False):
        n = len(g)
        export = g["energy_export_wh"].to_numpy(dtype=float)
        current = g["current_a_avg"].to_numpy(dtype=float)
        device_type = str(g["device_type"].iloc[0])

        export_fraction = float(np.mean(export > 0.0)) if n else 0.0
        is_pv = export_fraction >= _PV_EXPORT_FRACTION
        pv_confidence = float(min(1.0, export_fraction / (3 * _PV_EXPORT_FRACTION)))

        n_bursts, burst_fraction = _burst_stats(current)
        is_ev = n_bursts >= _EV_MIN_BURSTS
        ev_confidence = float(min(1.0, n_bursts / 5.0))

        rows.append(
            {
                "meter_id": meter_id,
                "device_type": device_type,
                "n_intervals": n,
                "export_fraction": export_fraction,
                "is_pv": bool(is_pv),
                "pv_confidence": pv_confidence,
                "n_bursts": int(n_bursts),
                "burst_fraction": burst_fraction,
                "is_ev": bool(is_ev),
                "ev_confidence": ev_confidence,
            }
        )
    df = pd.DataFrame(rows)
    return _coerce(df, schemas.GOLD_EV_PV_DETECTION)


def ev_pv_predictions(
    detection: pd.DataFrame,
    *,
    model_version: str,
    scored_ts: pd.Timestamp,
    seed: int = 0,
) -> pd.DataFrame:
    """Synthesize a ``gold_ev_pv_predictions`` frame from the rule verdicts.

    The mock backend has no trained model, so this derives a *plausible*
    supervised-classifier output from the rule-based :func:`ev_pv_detection`
    frame: each meter's ``ev_proba``/``pv_proba`` is anchored to the rule verdict
    (high when the rule fired, low when it didn't) with seeded Gaussian noise, so
    the model mostly agrees with the rules but disagrees at the margins — exactly
    the rule-vs-model comparison the EV/PV page draws. ``pred_is_*`` is the
    ``proba ≥ 0.5`` threshold. Deterministic for a given seed. Output conforms to
    :data:`app.data.schemas.GOLD_EV_PV_PREDICTIONS`.
    """
    if detection.empty:
        return _coerce(
            pd.DataFrame(columns=list(schemas.GOLD_EV_PV_PREDICTIONS.keys())),
            schemas.GOLD_EV_PV_PREDICTIONS,
        )
    rng = np.random.default_rng(seed)
    n = len(detection)
    is_ev = detection["is_ev"].fillna(False).to_numpy(dtype=bool)
    is_pv = detection["is_pv"].fillna(False).to_numpy(dtype=bool)

    # Anchor each probability to the rule verdict, then jitter; clip to (0, 1).
    ev_proba = np.clip(np.where(is_ev, 0.78, 0.18) + rng.normal(0, 0.16, size=n), 0.001, 0.999)
    pv_proba = np.clip(np.where(is_pv, 0.80, 0.16) + rng.normal(0, 0.16, size=n), 0.001, 0.999)

    out = pd.DataFrame(
        {
            "meter_id": detection["meter_id"].to_numpy(),
            "device_type": detection["device_type"].to_numpy(),
            "pred_is_ev": ev_proba >= 0.5,
            "pred_is_pv": pv_proba >= 0.5,
            "ev_proba": ev_proba,
            "pv_proba": pv_proba,
            "model_version": model_version,
            "scored_ts": pd.Timestamp(scored_ts),
        }
    )
    return _coerce(out, schemas.GOLD_EV_PV_PREDICTIONS)


def _burst_stats(current: np.ndarray, abs_floor: float = 8.0) -> tuple[int, float]:
    """Robust burst test: ``median + 5·MAD`` with an absolute current floor.

    Mirrors analytics/README.md's EV test (robust MAD outlier + abs floor). The
    floor rejects flat low-residential loads; the MAD term catches the
    characteristic charging spikes. The default floor is calibrated to the
    avg-per-phase current the platform's Silver layer reports, not raw kW.
    """
    n = len(current)
    if n == 0:
        return 0, 0.0
    median = float(np.median(current))
    mad = float(np.median(np.abs(current - median))) or 1e-9
    threshold = max(median + 5.0 * mad, abs_floor)
    n_bursts = int(np.sum(current >= threshold))
    return n_bursts, float(n_bursts / n)


def grid_topology(
    intervals: pd.DataFrame,
    meter_dim: pd.DataFrame,
    *,
    max_meters: int = 600,
    corr_threshold: float = _TOPOLOGY_CORR_THRESHOLD,
) -> pd.DataFrame:
    """Voltage-correlation clustering per feeder → inferred TX membership.

    Pivots to a meter×timestamp voltage matrix, builds the
    ``corr ≥ threshold`` graph per feeder, takes connected components as
    clusters, and confirms against the declared transformer.
    """
    # Cap fleet size so the O(m²) correlation stays interactive in the demo.
    meters = meter_dim["meter_id"].tolist()
    if len(meters) > max_meters:
        meters = meters[:max_meters]
    iv = intervals[intervals["meter_id"].isin(meters)]
    dim = meter_dim[meter_dim["meter_id"].isin(meters)]

    all_rows: list[dict[str, object]] = []
    for feeder_id, fdim in dim.groupby("feeder_id", sort=False):
        fmeters = fdim["meter_id"].tolist()
        if len(fmeters) < 2:
            # Singletons form their own cluster, trivially agreeing.
            for _, r in fdim.iterrows():
                all_rows.append(_singleton_row(r, feeder_id))
            continue
        fiv = iv[iv["meter_id"].isin(fmeters)]
        vmat = fiv.pivot_table(index="event_ts", columns="meter_id", values="voltage_v_avg")
        corr = vmat.corr(min_periods=2).fillna(0.0)
        labels = _connected_components(corr.to_numpy(), corr_threshold)
        col_meters = list(corr.columns)
        declared = dict(zip(fdim["meter_id"], fdim["transformer_id"], strict=True))
        all_rows.extend(_cluster_rows(col_meters, labels, declared, str(feeder_id)))

    df = pd.DataFrame(all_rows)
    return _coerce(df, schemas.GOLD_GRID_TOPOLOGY)


def _singleton_row(r: pd.Series, feeder_id: object) -> dict[str, object]:
    tx = r["transformer_id"]
    return {
        "meter_id": r["meter_id"],
        "feeder_id": str(feeder_id),
        "declared_transformer_id": tx,
        "inferred_cluster_id": f"{feeder_id}-0",
        "cluster_size": 1,
        "dominant_transformer_id": tx,
        "cluster_purity": 1.0,
        "agrees_with_declared": True,
    }


def _cluster_rows(
    meters: list[str],
    labels: np.ndarray,
    declared: dict[str, str],
    feeder_id: str,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for label in np.unique(labels):
        idx = np.where(labels == label)[0]
        members = [meters[i] for i in idx]
        declared_txs = [declared.get(m, "UNKNOWN") for m in members]
        dominant = pd.Series(declared_txs).mode().iloc[0]
        purity = float(np.mean([t == dominant for t in declared_txs]))
        cluster_id = f"{feeder_id}-{int(label)}"
        for m, dtx in zip(members, declared_txs, strict=True):
            rows.append(
                {
                    "meter_id": m,
                    "feeder_id": feeder_id,
                    "declared_transformer_id": dtx,
                    "inferred_cluster_id": cluster_id,
                    "cluster_size": len(members),
                    "dominant_transformer_id": dominant,
                    "cluster_purity": purity,
                    "agrees_with_declared": bool(dtx == dominant),
                }
            )
    return rows


def _connected_components(corr: np.ndarray, threshold: float) -> np.ndarray:
    """Label connected components of the ``corr ≥ threshold`` graph (BFS)."""
    n = corr.shape[0]
    adj = corr >= threshold
    labels = np.full(n, -1, dtype=int)
    current = 0
    for start in range(n):
        if labels[start] != -1:
            continue
        stack = [start]
        labels[start] = current
        while stack:
            node = stack.pop()
            neighbours = np.where(adj[node])[0]
            for nb in neighbours:
                if labels[nb] == -1:
                    labels[nb] = current
                    stack.append(int(nb))
        current += 1
    return labels


def _coerce(df: pd.DataFrame, spec: dict[str, str]) -> pd.DataFrame:
    out = df[list(spec.keys())].copy()
    for col, dtype in spec.items():
        out[col] = out[col].astype(dtype)
    return out
