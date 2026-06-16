"""Transformer Aggregation (CONTRACT.md §5 use-case 2).

Roll per-meter interval load up the topology to the transformer level and flag
overload and phase imbalance. Aggregation is per (transformer_id, event_ts):

* **total load** -- sum of net active power across the transformer's meters
  (signed, so PV back-feed offsets consumption), plus the sum of apparent power
  for the thermal/overload view.
* **overload** -- apparent kVA versus the transformer's nameplate rating. Since
  the message contract carries no nameplate, the rating is supplied by the
  caller (or estimated from the observed peak via :func:`estimate_rating_kva`).
* **phase imbalance** -- on three-phase services the per-phase currents should
  be roughly equal; the imbalance ratio is the max deviation of any phase from
  the mean phase current, per IEC/NEMA practice.

Pure numpy/pandas, no Spark.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Flag overload when apparent load exceeds this fraction of nameplate kVA.
DEFAULT_OVERLOAD_FRACTION = 0.80
# Flag phase imbalance above this ratio (max phase deviation / mean), e.g. 0.20
# = 20% imbalance, a common distribution-network alarm threshold.
DEFAULT_IMBALANCE_THRESHOLD = 0.20
# When deriving a rating from observed data, size nameplate as peak apparent
# load times this headroom factor.
RATING_HEADROOM = 1.25

GOLD_TRANSFORMER_LOAD_COLUMNS: tuple[str, ...] = (
    "transformer_id",
    "feeder_id",
    "substation_id",
    "region_id",
    "event_ts",
    "n_meters",
    "total_active_power_w",
    "total_apparent_power_va",
    "rating_kva",
    "load_factor",
    "is_overloaded",
    "phase_imbalance_pct",
    "is_imbalanced",
)


def phase_imbalance(phase_currents: np.ndarray) -> float:
    """Max-deviation phase-imbalance ratio for one set of phase currents.

    ``max |phase - mean| / mean`` over the phases, i.e. how far the most
    extreme phase departs from the average in either direction. Returns 0.0 for
    single-phase (nothing to imbalance) or when the mean current is ~0.
    """
    arr = np.asarray(phase_currents, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size < 2:
        return 0.0
    mean = float(np.mean(arr))
    if mean <= 0.0:
        return 0.0
    return float(np.max(np.abs(arr - mean)) / mean)


def estimate_rating_kva(apparent_va_series: pd.Series) -> float:
    """Estimate a transformer nameplate (kVA) from observed apparent load.

    Sizes the rating as the observed peak apparent load times
    :data:`RATING_HEADROOM`, so a transformer that never approaches its own
    historical peak is not flagged. Used only when the caller supplies no
    explicit nameplate.
    """
    if apparent_va_series.empty:
        return 0.0
    peak_va = float(apparent_va_series.max())
    return peak_va / 1000.0 * RATING_HEADROOM


def aggregate_transformers(
    silver_interval: pd.DataFrame,
    *,
    ratings_kva: dict[str, float] | None = None,
    overload_fraction: float = DEFAULT_OVERLOAD_FRACTION,
    imbalance_threshold: float = DEFAULT_IMBALANCE_THRESHOLD,
) -> pd.DataFrame:
    """Roll Silver intervals up to per-(transformer, timestamp) load + flags.

    ``ratings_kva`` maps transformer_id -> nameplate kVA; any transformer not in
    the map gets a rating estimated from its own observed peak. Returns the
    ``gold_transformer_load`` payload, one row per (transformer_id, event_ts).
    """
    cols = list(GOLD_TRANSFORMER_LOAD_COLUMNS)
    if silver_interval.empty:
        return pd.DataFrame(columns=cols)

    ratings_kva = ratings_kva or {}
    df = silver_interval.copy()

    # Phase imbalance is computed per row (per meter) from the preserved
    # per-phase current array, then reduced to the WORST (max) per-meter
    # imbalance within each (transformer, interval) group below. NOTE: this is
    # the worst single meter's phase imbalance, not the imbalance of the
    # aggregate per-phase current summed across the transformer's meters -- the
    # latter would need per-phase sums, which this roll-up does not carry. A
    # known limitation for this prototype; documented in analytics/README.md.
    df["_imbalance"] = df["current_phase"].apply(phase_imbalance)

    grouped = df.groupby(["transformer_id", "event_ts"], sort=True)
    agg = grouped.agg(
        feeder_id=("feeder_id", "first"),
        substation_id=("substation_id", "first"),
        region_id=("region_id", "first"),
        n_meters=("meter_id", "nunique"),
        total_active_power_w=("active_power_w", "sum"),
        total_apparent_power_va=("apparent_power_va", "sum"),
        phase_imbalance_ratio=("_imbalance", "max"),
    ).reset_index()

    # Per-transformer rating: explicit override, else estimate from observed peak.
    peak_by_tx = (
        df.groupby("transformer_id")["apparent_power_va"].max().div(1000.0).mul(RATING_HEADROOM)
    )

    def _rating(tx: str) -> float:
        if tx in ratings_kva:
            return float(ratings_kva[tx])
        return float(peak_by_tx.get(tx, 0.0))

    agg["rating_kva"] = agg["transformer_id"].map(_rating)
    apparent_kva = agg["total_apparent_power_va"] / 1000.0
    with np.errstate(divide="ignore", invalid="ignore"):
        agg["load_factor"] = np.where(
            agg["rating_kva"] > 0.0, apparent_kva / agg["rating_kva"], 0.0
        )
    agg["is_overloaded"] = agg["load_factor"] >= overload_fraction
    agg["phase_imbalance_pct"] = agg["phase_imbalance_ratio"] * 100.0
    agg["is_imbalanced"] = agg["phase_imbalance_ratio"] >= imbalance_threshold

    return agg[cols]
