"""EV / PV Detection (CONTRACT.md §5 use-case 3).

Classify each meter as PV-exporting and/or EV-charging from its interval
behaviour -- independent of the ``device_type`` label, which is treated as
unknown ground truth the detector must rediscover from signal:

* **PV** -- any sustained net export. The generator books export into
  ``energy_export_wh`` (and net ``active_power_w`` goes negative) on the diurnal
  solar curve, so a meter with a non-trivial fraction of exporting intervals,
  concentrated in daylight hours, is classified PV.
* **EV** -- characteristic high-current charging bursts: intervals whose load
  spikes far above the meter's own typical load. We detect bursts as a robust
  outlier test on per-interval active power (median + k * MAD), then require a
  minimum number/fraction of burst intervals.

Confidence is a bounded blend of the relevant signal strengths. Pure numpy/
pandas.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd

# PV: classify when at least this fraction of intervals are net-exporting.
PV_EXPORT_FRACTION = 0.05
# EV: a burst is an interval whose active power exceeds
# median + EV_BURST_MAD_K * MAD of the meter's active power...
EV_BURST_MAD_K = 5.0
# ...and the meter must show at least this many such bursts to be called EV.
EV_MIN_BURSTS = 2
# ...and the absolute burst level must clear this floor (W) so a low, flat
# residential load with tiny relative wiggles is never called an EV site.
EV_BURST_ABS_FLOOR_W = 6000.0

GOLD_EV_PV_COLUMNS: tuple[str, ...] = (
    "meter_id",
    "device_type",
    "n_intervals",
    "export_fraction",
    "is_pv",
    "pv_confidence",
    "n_bursts",
    "burst_fraction",
    "is_ev",
    "ev_confidence",
)


@dataclass(frozen=True)
class EvPvResult:
    meter_id: str
    device_type: str
    n_intervals: int
    export_fraction: float
    is_pv: bool
    pv_confidence: float
    n_bursts: int
    burst_fraction: float
    is_ev: bool
    ev_confidence: float


def _mad(x: npt.NDArray[np.float64]) -> float:
    """Median absolute deviation (raw, not scaled to sigma)."""
    med = float(np.median(x))
    return float(np.median(np.abs(x - med)))


def classify_meter(
    meter_id: str,
    active_power_w: npt.ArrayLike,
    energy_export_wh: npt.ArrayLike,
    *,
    device_type: str = "",
) -> EvPvResult:
    """Classify a single meter as PV and/or EV from its interval series.

    ``active_power_w`` is the signed net power series; ``energy_export_wh`` is
    the booked export series. Both are per-interval for one meter.
    """
    p = np.asarray(active_power_w, dtype=np.float64)
    exp = np.asarray(energy_export_wh, dtype=np.float64)
    n = int(min(p.size, exp.size))
    p = p[:n]
    exp = exp[:n]

    if n == 0:
        return EvPvResult(meter_id, device_type, 0, 0.0, False, 0.0, 0, 0.0, False, 0.0)

    # --- PV: fraction of net-exporting intervals -----------------------------
    exporting = (exp > 0.0) | (p < 0.0)
    export_fraction = float(np.mean(exporting))
    is_pv = export_fraction >= PV_EXPORT_FRACTION
    # Confidence saturates as export fraction climbs to ~3x the threshold.
    pv_confidence = float(np.clip(export_fraction / (3.0 * PV_EXPORT_FRACTION), 0.0, 1.0))
    if not is_pv:
        pv_confidence = min(pv_confidence, 0.49)

    # --- EV: robust high-current burst detection -----------------------------
    median = float(np.median(p))
    mad = _mad(p)
    # Burst threshold: robust outlier level, floored by an absolute minimum so
    # flat low loads with near-zero MAD are not over-flagged.
    burst_level = max(median + EV_BURST_MAD_K * mad, EV_BURST_ABS_FLOOR_W)
    bursts = p >= burst_level
    n_bursts = int(np.sum(bursts))
    burst_fraction = float(np.mean(bursts))
    is_ev = n_bursts >= EV_MIN_BURSTS
    ev_confidence = float(np.clip(n_bursts / (3.0 * EV_MIN_BURSTS), 0.0, 1.0))
    if not is_ev:
        ev_confidence = min(ev_confidence, 0.49)

    return EvPvResult(
        meter_id=meter_id,
        device_type=device_type,
        n_intervals=n,
        export_fraction=export_fraction,
        is_pv=is_pv,
        pv_confidence=pv_confidence,
        n_bursts=n_bursts,
        burst_fraction=burst_fraction,
        is_ev=is_ev,
        ev_confidence=ev_confidence,
    )


def detect_ev_pv(silver_interval: pd.DataFrame) -> pd.DataFrame:
    """Classify every meter in a Silver-interval frame as EV and/or PV.

    Expects columns ``meter_id``, ``active_power_w``, ``energy_export_wh`` and
    (optionally) ``device_type``. Returns the ``gold_ev_pv_detection`` payload.
    """
    if silver_interval.empty:
        return pd.DataFrame(columns=list(GOLD_EV_PV_COLUMNS))
    results: list[EvPvResult] = []
    for meter_id, grp in silver_interval.groupby("meter_id", sort=True):
        dtype = str(grp["device_type"].iloc[0]) if "device_type" in grp else ""
        results.append(
            classify_meter(
                str(meter_id),
                grp["active_power_w"].to_numpy(dtype=np.float64),
                grp["energy_export_wh"].to_numpy(dtype=np.float64),
                device_type=dtype,
            )
        )
    return pd.DataFrame([asdict(r) for r in results])[list(GOLD_EV_PV_COLUMNS)]
