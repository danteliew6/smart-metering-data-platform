"""Neutral Integrity Fault Detection (CONTRACT.md §5 use-case 1).

Per-meter linear regression of voltage vs current. On a healthy service the
per-interval average voltage and current sit on a tight, near-linear relation
(small line-impedance sag as load rises), so an ordinary-least-squares fit has
a small, stable slope and low residual scatter. A neutral-integrity fault
distorts the voltage<->current relationship (the generator injects a
time-varying common-mode distortion plus current noise on faulted meters), which
inflates the residual scatter and destabilises the slope.

The detector fits ``voltage ~ a * current + b`` per meter and emits a fault
score from the normalised residual scatter and the slope anomaly. Everything is
pure numpy so it is deterministic and unit-testable.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd

# Minimum intervals required to fit a meaningful regression.
MIN_POINTS = 8

# A meter is flagged when its fault score exceeds this. The score is a unitless
# blend (see :func:`score_meter`) calibrated so healthy meters sit well below
# 1.0 and faulted meters (with the generator's seeded distortion) sit above it.
DEFAULT_FAULT_THRESHOLD = 1.0


@dataclass(frozen=True)
class NeutralIntegrityResult:
    """Per-meter regression diagnostics + fault verdict."""

    meter_id: str
    n_points: int
    slope: float
    intercept: float
    r_squared: float
    residual_cv: float  # residual std / mean voltage (unitless scatter)
    fault_score: float
    is_suspect: bool


def _ols(x: npt.NDArray[np.float64], y: npt.NDArray[np.float64]) -> tuple[float, float]:
    """Ordinary least squares ``y ~ slope * x + intercept``.

    Returns ``(slope, intercept)``. Slope is 0 if ``x`` has no variance.
    """
    x_mean = float(np.mean(x))
    y_mean = float(np.mean(y))
    var_x = float(np.sum((x - x_mean) ** 2))
    if var_x <= 0.0:
        return 0.0, y_mean
    cov_xy = float(np.sum((x - x_mean) * (y - y_mean)))
    slope = cov_xy / var_x
    intercept = y_mean - slope * x_mean
    return slope, intercept


def score_meter(
    meter_id: str,
    voltage: npt.ArrayLike,
    current: npt.ArrayLike,
    *,
    threshold: float = DEFAULT_FAULT_THRESHOLD,
) -> NeutralIntegrityResult:
    """Fit V~I for one meter and score it for a suspected neutral fault.

    ``voltage`` / ``current`` are per-interval averages for a single meter. The
    fault score blends two signals, both of which a neutral fault inflates:

    * **residual scatter** -- the coefficient of variation of the regression
      residuals (residual std divided by mean voltage). A clean V~I line has
      tiny residuals; the seeded fault injects scatter.
    * **fit weakness** -- ``1 - r_squared``. A healthy meter explains most of
      the (small) voltage variation with current; a faulted meter does not.

    Both terms are scaled so a healthy meter scores well below ``threshold``.
    """
    v = np.asarray(voltage, dtype=np.float64)
    i = np.asarray(current, dtype=np.float64)
    n = int(min(v.size, i.size))
    v = v[:n]
    i = i[:n]

    if n < MIN_POINTS:
        # Not enough data to judge -- report a benign, explicitly low score.
        return NeutralIntegrityResult(
            meter_id=meter_id,
            n_points=n,
            slope=0.0,
            intercept=float(np.mean(v)) if n else 0.0,
            r_squared=0.0,
            residual_cv=0.0,
            fault_score=0.0,
            is_suspect=False,
        )

    slope, intercept = _ols(i, v)
    predicted = slope * i + intercept
    residuals = v - predicted
    resid_std = float(np.std(residuals))
    v_mean = float(np.mean(v))
    residual_cv = resid_std / v_mean if v_mean > 0 else 0.0

    ss_res = float(np.sum(residuals**2))
    ss_tot = float(np.sum((v - v_mean) ** 2))
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    # Blend: residual scatter dominates (the fault's primary fingerprint),
    # fit-weakness is a secondary corroborating term. The 200x / 0.5x scalings
    # map a clean meter's ~0.003 CV and high R^2 to a sub-threshold score while
    # the seeded fault's inflated scatter clears it.
    fault_score = 200.0 * residual_cv + 0.5 * max(0.0, 1.0 - r_squared)
    return NeutralIntegrityResult(
        meter_id=meter_id,
        n_points=n,
        slope=slope,
        intercept=intercept,
        r_squared=r_squared,
        residual_cv=residual_cv,
        fault_score=fault_score,
        is_suspect=fault_score >= threshold,
    )


def detect_neutral_integrity(
    silver_interval: pd.DataFrame,
    *,
    threshold: float = DEFAULT_FAULT_THRESHOLD,
) -> pd.DataFrame:
    """Score every meter in a Silver-interval frame for neutral-integrity fault.

    Expects columns ``meter_id``, ``voltage_v_avg``, ``current_a_avg``. Returns
    one row per meter with the regression diagnostics + verdict. This is the
    ``gold_neutral_integrity`` payload.
    """
    result_columns = list(NeutralIntegrityResult.__dataclass_fields__.keys())
    if silver_interval.empty:
        return pd.DataFrame(columns=result_columns)
    results: list[NeutralIntegrityResult] = []
    for meter_id, grp in silver_interval.groupby("meter_id", sort=True):
        results.append(
            score_meter(
                str(meter_id),
                grp["voltage_v_avg"].to_numpy(dtype=np.float64),
                grp["current_a_avg"].to_numpy(dtype=np.float64),
                threshold=threshold,
            )
        )
    return pd.DataFrame([asdict(r) for r in results])
