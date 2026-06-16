"""Power-triangle math (CONTRACT.md §4 Silver, generator sign convention).

The generator (``src/generator.py``) emits ``active_power_w`` as the **signed
net real power** at the meter: positive = importing/consuming, negative =
exporting (PV back-feed). ``apparent_power_va`` and ``reactive_power_var`` are
always derived from the *magnitude* of the flow, so the power triangle holds on
``|active_power_w|``::

    apparent**2 = |active|**2 + reactive**2

These helpers reconstruct / reconcile the triangle and expose the signed-net
direction so the Silver layer can carry both a clean magnitude triangle and the
signed net power per the generator's convention. All functions are pure and
vectorised over numpy arrays (scalars work too).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


def apparent_from_active_reactive(
    active_w: npt.ArrayLike,
    reactive_var: npt.ArrayLike,
) -> FloatArray:
    """Apparent power (VA) from the magnitude triangle ``S = sqrt(P^2 + Q^2)``.

    Uses ``|active|`` so a signed (possibly negative, exporting) active power
    still yields a positive apparent power.
    """
    active = np.abs(np.asarray(active_w, dtype=np.float64))
    reactive = np.asarray(reactive_var, dtype=np.float64)
    return np.sqrt(active**2 + reactive**2)


def reactive_from_apparent_active(
    apparent_va: npt.ArrayLike,
    active_w: npt.ArrayLike,
) -> FloatArray:
    """Reactive power (var) from ``Q = sqrt(S^2 - P^2)``, clamped at zero.

    The clamp guards against tiny negative values from rounding when ``S`` and
    ``|P|`` are nearly equal (high power factor).
    """
    apparent = np.asarray(apparent_va, dtype=np.float64)
    active = np.abs(np.asarray(active_w, dtype=np.float64))
    return np.sqrt(np.maximum(apparent**2 - active**2, 0.0))


def power_factor(active_w: npt.ArrayLike, apparent_va: npt.ArrayLike) -> FloatArray:
    """Power factor ``|P| / S`` in [0, 1]; 0 where apparent power is ~0."""
    active = np.abs(np.asarray(active_w, dtype=np.float64))
    apparent = np.asarray(apparent_va, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        pf = np.where(apparent > 0.0, active / apparent, 0.0)
    return np.clip(pf, 0.0, 1.0)


def signed_net_power_w(
    energy_import_wh: npt.ArrayLike,
    energy_export_wh: npt.ArrayLike,
    interval_seconds: npt.ArrayLike,
) -> FloatArray:
    """Signed net real power (W) from booked import/export energy.

    Mirrors the generator's convention: positive when net-importing, negative
    when net-exporting. Average power over the interval is energy / time, so
    ``P_net = (import_wh - export_wh) * 3600 / interval_seconds``.
    """
    imp = np.asarray(energy_import_wh, dtype=np.float64)
    exp = np.asarray(energy_export_wh, dtype=np.float64)
    secs = np.asarray(interval_seconds, dtype=np.float64)
    hours = np.where(secs > 0.0, secs / 3600.0, np.nan)
    return (imp - exp) / hours


@dataclass(frozen=True)
class PowerTriangle:
    """A reconciled power triangle for one interval.

    ``active_w`` keeps the generator's signed-net convention; ``apparent_va``
    and ``reactive_var`` are magnitudes; ``is_exporting`` is the direction.
    """

    active_w: float
    reactive_var: float
    apparent_va: float
    power_factor: float
    is_exporting: bool


def reconcile_triangle(
    active_w: float,
    reactive_var: float | None = None,
    apparent_va: float | None = None,
) -> PowerTriangle:
    """Reconcile a single interval's power triangle, filling missing legs.

    Given the signed ``active_w`` plus whichever of reactive/apparent is
    available, derive the rest on the magnitude triangle. If both reactive and
    apparent are supplied they are trusted as-is (the generator already keeps
    them consistent); only genuinely missing legs are computed.
    """
    if apparent_va is None and reactive_var is None:
        # No reactive information at all -> assume unity power factor.
        reactive_var = 0.0
    if apparent_va is None:
        apparent_va = float(apparent_from_active_reactive(active_w, reactive_var or 0.0))
    if reactive_var is None:
        reactive_var = float(reactive_from_apparent_active(apparent_va, active_w))
    pf = float(power_factor(active_w, apparent_va))
    return PowerTriangle(
        active_w=float(active_w),
        reactive_var=float(reactive_var),
        apparent_va=float(apparent_va),
        power_factor=pf,
        is_exporting=active_w < 0.0,
    )
