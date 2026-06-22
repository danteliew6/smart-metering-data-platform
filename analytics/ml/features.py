"""Per-meter feature builder for the supervised EV / PV classifier.

Shared verbatim by training (:mod:`analytics.ml.train_ev_pv`) and batch
inference (``analytics.jobs.gold_ev_pv_predictions``) so the model is always
scored on the identical feature definition it was trained on.

The signal is **the same** the heuristic detector keys off
(:mod:`analytics.core.ev_pv`): we reuse :func:`analytics.core.ev_pv.classify_meter`
for the export-fraction and high-current-burst measures rather than re-deriving
them, and add a few raw distribution moments (power/current/export) that give a
supervised model more to separate on.

The per-meter feature primitives (:func:`meter_features`, :func:`build_features`,
:func:`lookback_window`) are pure numpy/pandas -- no Spark, no MLflow. The
*distributed* helpers at the bottom (:func:`filter_recent_window`,
:func:`build_features_distributed`, :func:`feature_spark_schema`) add the Spark
wiring the medallion jobs use to build features at fleet (~8B-row) scale without
collecting the row-scaling Silver frame to the driver; they import ``pyspark``
lazily so this module still imports cleanly off-cluster.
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

# Per-meter event-time column used to order a meter's interval series so the
# lookback window keeps the most RECENT reads (see LOOKBACK_READS).
TS_COLUMN: str = "event_ts"

# Recent-history lookback. EV/PV detection is a *daily* job that only needs each
# meter's recent behaviour, so features are built from the last LOOKBACK_READS
# reads per meter rather than the meter's whole Silver history. At the 5-minute
# interval cadence 576 reads == the last 48 hours -- this is the default for both
# training and batch scoring (the medallion jobs pick it up via this code, no
# YAML/widget change needed). Override per-call via build_features(..., lookback_reads=N),
# or pass None / a non-positive value to disable windowing and use full history.
LOOKBACK_READS: int = 576

# Silver interval cadence (minutes). The fleet emits one read per meter every
# 5 minutes, so LOOKBACK_READS (576) reads == 48h. This translates the
# read-count lookback into the TIME predicate that :func:`filter_recent_window`
# pushes down to the Silver scan, bounding the read to ~LOOKBACK_READS reads/meter
# (~576M rows at fleet scale) instead of the full ~8B-row history.
LOOKBACK_INTERVAL_MINUTES: float = 5.0

# Silver columns the feature builder consumes. TS_COLUMN is included so the read
# pulls the event-time needed to order each meter's lookback window; it is used
# only for windowing and is never itself a model feature.
NEEDED_COLUMNS: tuple[str, ...] = (
    "meter_id",
    "device_type",
    "active_power_w",
    "energy_export_wh",
    "current_a_avg",
    TS_COLUMN,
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


def lookback_window(
    grp: pd.DataFrame,
    *,
    lookback_reads: int | None = LOOKBACK_READS,
    ts_col: str = TS_COLUMN,
) -> pd.DataFrame:
    """Restrict one meter's interval rows to its most-recent ``lookback_reads``.

    Orders the group by ``ts_col`` ascending and keeps the trailing window, so
    the features see only recent behaviour (default: the last 48h == 576 reads
    at 5-min cadence). Graceful at the edges:

    * fewer than ``lookback_reads`` rows -> the whole (sorted) group is kept (no
      padding -- ``n_intervals`` records the true count downstream);
    * ``lookback_reads`` is ``None`` or non-positive -> windowing is disabled and
      the group is returned unchanged (full history);
    * ``ts_col`` absent -> cannot order by time, so the trailing ``lookback_reads``
      rows in existing order are kept (still bounds the window correctly for the
      common case where Silver is already event-time ordered).
    """
    if lookback_reads is None or lookback_reads <= 0:
        return grp
    ordered = grp.sort_values(ts_col) if ts_col in grp.columns else grp
    if len(ordered) <= lookback_reads:
        return ordered
    return ordered.tail(lookback_reads)


def build_features(
    silver_interval: pd.DataFrame,
    *,
    lookback_reads: int | None = LOOKBACK_READS,
    ts_col: str = TS_COLUMN,
) -> pd.DataFrame:
    """Build the per-meter feature matrix from a Silver-interval frame.

    Returns one row per meter with ``meter_id``, ``device_type`` and the
    :data:`FEATURE_COLUMNS`, in that order. ``device_type`` is carried through
    for label derivation (training) and reporting (inference); it is never a
    model input.

    Each meter's series is first restricted to its most-recent
    ``lookback_reads`` reads (default :data:`LOOKBACK_READS` == last 48h at 5-min
    cadence) via :func:`lookback_window`; pass ``lookback_reads=None`` to build
    over the full history instead.
    """
    out_columns = [*ID_COLUMNS, *FEATURE_COLUMNS]
    if silver_interval.empty:
        return pd.DataFrame(columns=out_columns)

    rows: list[dict[str, object]] = []
    for meter_id, grp in silver_interval.groupby("meter_id", sort=True):
        window = lookback_window(grp, lookback_reads=lookback_reads, ts_col=ts_col)
        device_type = str(window["device_type"].iloc[0]) if "device_type" in window else ""
        feats = meter_features(
            window["active_power_w"].to_numpy(dtype=np.float64),
            window["energy_export_wh"].to_numpy(dtype=np.float64),
            window["current_a_avg"].to_numpy(dtype=np.float64),
            meter_id=str(meter_id),
        )
        rows.append({"meter_id": str(meter_id), "device_type": device_type, **feats})
    return pd.DataFrame(rows)[out_columns]


def feature_matrix(features: pd.DataFrame) -> pd.DataFrame:
    """Select just the ordered model-input columns from a feature frame."""
    return features[list(FEATURE_COLUMNS)]


# ── Distributed (Spark) feature build ────────────────────────────────────────
# Everything above is driver/executor-agnostic numpy/pandas. The helpers below
# add the Spark wiring the medallion jobs use to build features at fleet scale
# WITHOUT collecting the row-scaling Silver frame (~8B rows) to the driver -- the
# `silver.select(...).toPandas()` pattern that blows
# collectAsArrowToPython > spark.driver.maxResultSize. pyspark is imported lazily
# inside each so this module still imports cleanly off-cluster (tests, the app).


def lookback_window_minutes(
    lookback_reads: int | None = LOOKBACK_READS,
    *,
    interval_minutes: float = LOOKBACK_INTERVAL_MINUTES,
) -> float:
    """Minutes spanned by ``lookback_reads`` reads at the fleet cadence.

    ``LOOKBACK_READS`` (576) * ``LOOKBACK_INTERVAL_MINUTES`` (5) == 2880 == 48h.
    ``None`` falls back to :data:`LOOKBACK_READS`.
    """
    reads = LOOKBACK_READS if lookback_reads is None else lookback_reads
    return float(reads) * float(interval_minutes)


def filter_recent_window(
    silver_interval,  # type: ignore[no-untyped-def]  # pyspark.sql.DataFrame
    *,
    lookback_reads: int | None = LOOKBACK_READS,
    ts_col: str = TS_COLUMN,
    interval_minutes: float = LOOKBACK_INTERVAL_MINUTES,
):  # -> pyspark.sql.DataFrame
    """Spark: restrict a Silver-interval DataFrame to the recent lookback window.

    Anchored to ``max(ts_col)`` IN THE DATA (not wall-clock now -- the Silver
    window may be historical, matching the existing feature semantics), this keeps
    rows at or after ``anchor - lookback_window_minutes`` and pushes that timestamp
    predicate down to the Delta scan, so Spark reads only the recent window
    (~``lookback_reads`` reads/meter == ~576M rows at fleet scale) instead of the
    full ~8B-row history.

    The window is a SUPERSET of each meter's last ``lookback_reads`` reads (sized
    to exactly that many reads at the 5-min cadence, plus the inclusive boundary),
    so the per-meter :func:`lookback_window` applied inside :func:`build_features`
    then trims to EXACTLY the last ``lookback_reads`` reads -- the feature
    definition is unchanged, only the heavy read is now bounded.

    ``lookback_reads`` ``None`` / non-positive disables the filter (full history);
    an empty input (no ``max``) is returned unchanged. Computing ``max(ts)`` is a
    single-scalar action (``first()`` of one aggregated Row) -- NOT a
    row/meter-scaling driver collect.
    """
    from datetime import timedelta

    from pyspark.sql import functions as F

    if lookback_reads is None or lookback_reads <= 0:
        return silver_interval
    anchor_row = silver_interval.agg(F.max(F.col(ts_col)).alias("_anchor_ts")).first()
    anchor = None if anchor_row is None else anchor_row["_anchor_ts"]
    if anchor is None:
        return silver_interval
    cutoff = anchor - timedelta(
        minutes=lookback_window_minutes(lookback_reads, interval_minutes=interval_minutes)
    )
    return silver_interval.where(F.col(ts_col) >= F.lit(cutoff))


def feature_spark_schema():  # type: ignore[no-untyped-def]  # -> pyspark.sql.types.StructType
    """Spark output schema for the per-meter feature table (ID_COLUMNS + FEATURE_COLUMNS).

    Pinned explicitly because ``applyInPandas`` needs the output schema up front.
    Id columns are strings; every feature is a float64 -> ``DoubleType``, matching
    what ``spark.createDataFrame`` previously inferred from the driver-built pandas
    feature frame, so the feature table is byte-for-byte unchanged.
    """
    from pyspark.sql.types import DoubleType, StringType, StructField, StructType

    fields = [StructField(c, StringType(), True) for c in ID_COLUMNS]
    fields += [StructField(c, DoubleType(), True) for c in FEATURE_COLUMNS]
    return StructType(fields)


def build_features_distributed(
    silver_interval,  # type: ignore[no-untyped-def]  # pyspark.sql.DataFrame (column-selected)
    *,
    lookback_reads: int | None = LOOKBACK_READS,
    ts_col: str = TS_COLUMN,
):  # -> pyspark.sql.DataFrame
    """Spark: build the per-meter feature matrix distributed, one row per meter.

    Groups the (already :func:`filter_recent_window`-filtered) Silver frame by
    ``meter_id`` and runs :func:`build_features` on each meter's pandas group --
    tiny (<= ``lookback_reads`` rows) -- via ``applyInPandas``, so the feature
    build never collects the fleet to the driver. Returns a Spark DataFrame with
    exactly ID_COLUMNS + FEATURE_COLUMNS (one row per meter), identical in schema
    and per-meter values to the old driver-side ``build_features(silver.toPandas())``
    (``build_features`` already groups by meter internally, so per-group ==
    whole-frame).
    """
    schema = feature_spark_schema()

    def _build_group(pdf):  # type: ignore[no-untyped-def]  # executor; one meter per call
        return build_features(pdf, lookback_reads=lookback_reads, ts_col=ts_col)

    return silver_interval.groupBy("meter_id").applyInPandas(_build_group, schema=schema)
