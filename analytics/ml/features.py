"""Per-meter feature builder for the supervised EV / PV classifier.

Shared verbatim by training (:mod:`analytics.ml.train_ev_pv`) and batch
inference (``analytics.jobs.gold_ev_pv_predictions``) so the model is always
scored on the identical feature definition it was trained on.

The signal is **the same** the heuristic detector keys off
(:mod:`analytics.core.ev_pv`): we reuse :func:`analytics.core.ev_pv.classify_meter`
for the export-fraction and high-current-burst measures rather than re-deriving
them, and add a few raw distribution moments (power/current/export) that give a
supervised model more to separate on. Pure numpy/pandas -- no Spark, no MLflow.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pandas as pd

from analytics.core.ev_pv import _mad, classify_meter

# Ordered feature vector. Column order is part of the model contract: training
# fits on these columns in this order and inference must reproduce it exactly.
FEATURE_COLUMNS: tuple[str, ...] = (
    "n_intervals",
    "export_fraction",
    "burst_fraction",
    "n_bursts",
    "power_mean_w",
    "power_std_w",
    "power_min_w",
    "power_max_w",
    "power_median_w",
    "power_mad_w",
    "current_mean_a",
    "current_std_a",
    "current_max_a",
    "export_wh_mean",
    "export_wh_max",
)

# Columns identifying a meter, carried alongside the features (not fed to the model).
ID_COLUMNS: tuple[str, ...] = ("meter_id", "device_type")

# Silver columns the feature builder consumes.
NEEDED_COLUMNS: tuple[str, ...] = (
    "meter_id",
    "device_type",
    "active_power_w",
    "energy_export_wh",
    "current_a_avg",
)


def _safe_std(x: npt.NDArray[np.float64]) -> float:
    return float(np.std(x)) if x.size else 0.0


def meter_features(
    active_power_w: npt.ArrayLike,
    energy_export_wh: npt.ArrayLike,
    current_a_avg: npt.ArrayLike,
    *,
    meter_id: str = "",
) -> dict[str, float]:
    """Feature vector for a single meter's interval series.

    Reuses :func:`analytics.core.ev_pv.classify_meter` for the export-fraction
    and burst signals (so the supervised model sees the same primitives the
    heuristic uses) and adds power/current/export distribution moments.
    """
    p = np.asarray(active_power_w, dtype=np.float64)
    cur = np.asarray(current_a_avg, dtype=np.float64)
    cur = cur[np.isfinite(cur)]

    # Reuse the heuristic's own export-fraction and burst computation verbatim.
    res = classify_meter(meter_id, active_power_w, energy_export_wh)
    exp = np.asarray(energy_export_wh, dtype=np.float64)

    if p.size == 0:
        power_stats = dict(
            power_mean_w=0.0,
            power_std_w=0.0,
            power_min_w=0.0,
            power_max_w=0.0,
            power_median_w=0.0,
            power_mad_w=0.0,
        )
    else:
        power_stats = dict(
            power_mean_w=float(np.mean(p)),
            power_std_w=_safe_std(p),
            power_min_w=float(np.min(p)),
            power_max_w=float(np.max(p)),
            power_median_w=float(np.median(p)),
            power_mad_w=float(_mad(p)),
        )

    return {
        "n_intervals": float(res.n_intervals),
        "export_fraction": float(res.export_fraction),
        "burst_fraction": float(res.burst_fraction),
        "n_bursts": float(res.n_bursts),
        **power_stats,
        "current_mean_a": float(np.mean(cur)) if cur.size else 0.0,
        "current_std_a": _safe_std(cur),
        "current_max_a": float(np.max(cur)) if cur.size else 0.0,
        "export_wh_mean": float(np.mean(exp)) if exp.size else 0.0,
        "export_wh_max": float(np.max(exp)) if exp.size else 0.0,
    }


def build_features(silver_interval: pd.DataFrame) -> pd.DataFrame:
    """Build the per-meter feature matrix from a Silver-interval frame.

    Returns one row per meter with ``meter_id``, ``device_type`` and the
    :data:`FEATURE_COLUMNS`, in that order. ``device_type`` is carried through
    for label derivation (training) and reporting (inference); it is never a
    model input.
    """
    out_columns = [*ID_COLUMNS, *FEATURE_COLUMNS]
    if silver_interval.empty:
        return pd.DataFrame(columns=out_columns)

    rows: list[dict[str, object]] = []
    for meter_id, grp in silver_interval.groupby("meter_id", sort=True):
        device_type = str(grp["device_type"].iloc[0]) if "device_type" in grp else ""
        feats = meter_features(
            grp["active_power_w"].to_numpy(dtype=np.float64),
            grp["energy_export_wh"].to_numpy(dtype=np.float64),
            grp["current_a_avg"].to_numpy(dtype=np.float64),
            meter_id=str(meter_id),
        )
        rows.append({"meter_id": str(meter_id), "device_type": device_type, **feats})
    return pd.DataFrame(rows)[out_columns]


def feature_matrix(features: pd.DataFrame) -> pd.DataFrame:
    """Select just the ordered model-input columns from a feature frame."""
    return features[list(FEATURE_COLUMNS)]
