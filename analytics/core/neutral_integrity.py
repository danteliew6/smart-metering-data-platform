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

# Lookback windows (in days) the windowed detector evaluates each run. 24h / 7d
# / 14d / 28d give a short-term "is something happening right now" view plus
# progressively longer baselines so a slow drift and an abrupt flip both surface.
WINDOW_DAYS: tuple[int, ...] = (1, 7, 14, 28)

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


# ── Windowed detection (24h / 7d / 14d / 28d) ────────────────────────────────

# Columns of the windowed Gold payload (gold_neutral_integrity_windows). The
# job appends ``computed_at`` (a Spark timestamp) on write -- the pure core
# stays time-free so it is deterministic and unit-testable.
WINDOW_RESULT_COLUMNS: tuple[str, ...] = (
    "meter_id",
    "window_days",
    "slope",
    "intercept",
    "r_squared",
    "fault_score",
    "is_suspect",
)

# Per-meter diagnostics columns (WINDOW_RESULT_COLUMNS minus ``window_days``,
# which the job stamps per window). This is the frame :func:`score_one_meter`
# returns -- the unit that runs inside the job's per-meter ``applyInPandas``.
_SCORE_COLUMNS: tuple[str, ...] = tuple(c for c in WINDOW_RESULT_COLUMNS if c != "window_days")


def score_one_meter(
    meter_frame: pd.DataFrame,
    *,
    threshold: float = DEFAULT_FAULT_THRESHOLD,
) -> pd.DataFrame:
    """Score ONE meter's interval frame -> a single-row diagnostics frame.

    This is the per-meter unit the windowed Gold job runs inside
    ``groupBy("meter_id").applyInPandas`` -- each executor task receives one
    meter's rows, so the fleet is NEVER collected to the driver. It reuses the
    existing per-meter OLS V~I detector (:func:`score_meter`) unchanged and
    returns the ``meter_id, slope, intercept, r_squared, fault_score,
    is_suspect`` columns (``window_days`` is stamped by the job per window).
    """
    if meter_frame.empty:
        return pd.DataFrame(columns=list(_SCORE_COLUMNS))
    res = score_meter(
        str(meter_frame["meter_id"].iloc[0]),
        meter_frame["voltage_v_avg"].to_numpy(dtype=np.float64),
        meter_frame["current_a_avg"].to_numpy(dtype=np.float64),
        threshold=threshold,
    )
    return pd.DataFrame(
        [
            {
                "meter_id": res.meter_id,
                "slope": res.slope,
                "intercept": res.intercept,
                "r_squared": res.r_squared,
                "fault_score": res.fault_score,
                "is_suspect": res.is_suspect,
            }
        ]
    )


# Columns of the detection-event log (gold_neutral_fault_events). The job
# appends ``detected_at`` on write (same rationale as above).
FAULT_EVENT_COLUMNS: tuple[str, ...] = (
    "meter_id",
    "window_days",
    "event_type",
    "fault_score",
    "r_squared",
    "slope",
    "previous_fault_score",
)

# The only event type emitted today: a meter that was NOT suspect in the prior
# snapshot for a given window and IS suspect now -- a clean->suspect flip.
EVENT_SUSPECT_FLIP = "suspect_flip"


def filter_to_window(
    silver_interval: pd.DataFrame,
    window_days: int,
    *,
    anchor: pd.Timestamp | str | None = None,
) -> pd.DataFrame:
    """Return the Silver rows whose ``event_ts`` falls in the last ``window_days``.

    The window is ``(anchor - window_days, anchor]`` where ``anchor`` defaults
    to the latest observed ``event_ts`` in the frame (so the filter is anchored
    to the data, not wall-clock -- deterministic and testable, and robust to a
    late/early batch). Rows on the cutoff boundary are kept (``>=``).
    """
    if silver_interval.empty:
        return silver_interval
    ts = pd.to_datetime(silver_interval["event_ts"], utc=True)
    anchor_ts = pd.to_datetime(anchor, utc=True) if anchor is not None else ts.max()
    cutoff = anchor_ts - pd.Timedelta(days=window_days)
    return silver_interval[ts >= cutoff]


def detect_neutral_integrity_windows(
    silver_interval: pd.DataFrame,
    *,
    windows: tuple[int, ...] = WINDOW_DAYS,
    threshold: float = DEFAULT_FAULT_THRESHOLD,
    anchor: pd.Timestamp | str | None = None,
) -> pd.DataFrame:
    """Run the per-meter V~I regression over each lookback window.

    Pure pandas REFERENCE for the distributed job
    (:mod:`analytics.jobs.gold_neutral_integrity_windows`): for every window the
    Silver frame is filtered to the last N days (:func:`filter_to_window`) and
    each meter is scored independently with :func:`score_one_meter` -- exactly
    the per-meter unit the job runs inside ``groupBy("meter_id").applyInPandas``.
    Returns one row per (meter, window) -- the ``gold_neutral_integrity_windows``
    payload (minus ``computed_at``, which the job stamps on write).
    """
    if silver_interval.empty:
        return pd.DataFrame(columns=list(WINDOW_RESULT_COLUMNS))
    # Anchor once across all windows so every window shares the same reference
    # point (otherwise a shorter window with an earlier max would drift).
    ts = pd.to_datetime(silver_interval["event_ts"], utc=True)
    anchor_ts = pd.to_datetime(anchor, utc=True) if anchor is not None else ts.max()

    frames: list[pd.DataFrame] = []
    for window_days in windows:
        windowed = filter_to_window(silver_interval, window_days, anchor=anchor_ts)
        # Per-meter, mirroring the distributed applyInPandas (one meter per task).
        for _, grp in windowed.groupby("meter_id", sort=True):
            scored = score_one_meter(grp, threshold=threshold)
            scored = scored.assign(window_days=int(window_days))
            frames.append(scored[list(WINDOW_RESULT_COLUMNS)])
    if not frames:
        return pd.DataFrame(columns=list(WINDOW_RESULT_COLUMNS))
    return pd.concat(frames, ignore_index=True)


def detect_neutral_fault_events(
    current_windows: pd.DataFrame,
    previous_windows: pd.DataFrame | None = None,
    *,
    threshold: float = DEFAULT_FAULT_THRESHOLD,
) -> pd.DataFrame:
    """Emit a detection event for every (meter, window) that flipped to suspect.

    Compares the current windowed result against the previous snapshot (the
    last ``gold_neutral_integrity_windows`` write). A row is emitted when a
    meter is suspect now for a given window but was NOT suspect in the previous
    snapshot for that same window -- i.e. a clean->suspect transition. When
    there is no previous snapshot, every currently-suspect (meter, window) is a
    fresh detection. This makes re-runs naturally idempotent: once the previous
    snapshot already shows the meter suspect, no duplicate event is logged.

    Pure pandas REFERENCE for the Spark LEFT JOIN in
    :func:`analytics.jobs.gold_neutral_integrity_windows._flip_events`.
    ``previous_fault_score`` carries the prior (non-suspect) score when a prior
    row existed for that (meter, window), else ``None``.
    """
    if current_windows.empty:
        return pd.DataFrame(columns=list(FAULT_EVENT_COLUMNS))

    # (meter, window) -> (was_suspect, prior_fault_score) for every prior row.
    prior: dict[tuple[str, int], tuple[bool, float]] = {}
    if previous_windows is not None and not previous_windows.empty:
        for _, row in previous_windows.iterrows():
            key = (str(row["meter_id"]), int(row["window_days"]))
            prior[key] = (bool(row["is_suspect"]), float(row["fault_score"]))

    events: list[dict[str, object]] = []
    for _, row in current_windows.iterrows():
        if not bool(row["is_suspect"]):
            continue
        key = (str(row["meter_id"]), int(row["window_days"]))
        prev = prior.get(key)
        if prev is not None and prev[0]:
            # Already flagged in the prior snapshot -- not a new flip.
            continue
        events.append(
            {
                "meter_id": str(row["meter_id"]),
                "window_days": int(row["window_days"]),
                "event_type": EVENT_SUSPECT_FLIP,
                "fault_score": float(row["fault_score"]),
                "r_squared": float(row["r_squared"]),
                "slope": float(row["slope"]),
                "previous_fault_score": prev[1] if prev is not None else None,
            }
        )
    return pd.DataFrame(events, columns=list(FAULT_EVENT_COLUMNS))
