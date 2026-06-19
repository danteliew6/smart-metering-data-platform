"""Per-meter 5-minute site-usage forecaster (the Site Forecasts use case).

Predicts the next 24h of consumption at **5-MINUTE** resolution (288 steps) for
each meter from its recent consumption history (the last 7 days of
``silver_interval``). Pure numpy/pandas: no Spark, no MLflow, no Databricks
imports, so it is unit-testable offline AND is the identical code path the
distributed Spark scorer runs per meter via ``groupBy(meter_id).applyInPandas``
(see :mod:`analytics.jobs.score_site_forecast`).

Model. A deterministic seasonal **time-of-day profile** forecaster: for each
5-minute slot of the day (288 slots) average the meter's historical usage in
that slot over the lookback window, then project that daily profile forward 288
steps. Missing slots fall back to the meter's overall mean. This is
intentionally lightweight and embarrassingly parallel -- one small frame per
meter (<= 7d x 288 = 2016 rows) -- so it scales to 1M meters without ever
collecting the fleet to the driver (mirroring the per-feeder fan-out that fixed
the gold_grid_topology driver-OOM).

Weather. A local-weather demand signal is supported as an OPTIONAL feature, but
**no real weather source exists** in this platform, so it is **SYNTHETIC**: a
deterministic diurnal temperature proxy derived from the forecast timestamp and
a stable per-meter hash, applied as a small bounded multiplier. It is clearly
marked synthetic (:data:`WEATHER_IS_SYNTHETIC`) and can be disabled
(``use_weather=False``). Never mistake it for a real exogenous input.
"""

from __future__ import annotations

import hashlib

import numpy as np
import numpy.typing as npt
import pandas as pd

# Forecast cadence + horizon: 5-minute steps, 288 steps == the next 24 hours.
STEP_SECONDS = 300
HORIZON_STEPS = 288
SLOTS_PER_DAY = 86_400 // STEP_SECONDS  # == 288 five-minute slots in a day
# History window the seasonal profile is averaged over.
LOOKBACK_DAYS = 7

# Stamped into gold_site_forecast.model_version (the source of truth for the
# job + tests). Bump when the forecasting logic changes.
MODEL_VERSION = "site_forecast_seasonal_v1"

# The weather feature is SYNTHETIC (no real weather source exists). Surfaced as a
# module constant so callers/readers can assert/branch on it explicitly.
WEATHER_IS_SYNTHETIC = True
# Bounded diurnal demand multiplier amplitude for the synthetic weather signal,
# so the multiplier stays within [1 - amp, 1 + amp] and never dominates the
# learned seasonal profile.
WEATHER_AMPLITUDE = 0.05

# Silver columns the forecaster consumes.
NEEDED_COLUMNS: tuple[str, ...] = ("meter_id", "event_ts", "active_power_w")

# Output column order produced by the forecaster (the per-meter contract). The
# gold table adds ``model_version`` + ``generated_at`` (stamped by the Spark
# job); see analytics.jobs.score_site_forecast.GOLD_OUTPUT_COLUMNS.
FORECAST_COLUMNS: tuple[str, ...] = (
    "meter_id",
    "forecast_ts",
    "horizon_step",
    "predicted_w",
    "predicted_kwh",
)


def _slot_of_day(ts: pd.DatetimeIndex | pd.Series) -> npt.NDArray[np.int64]:
    """Map timestamps to their 5-minute slot-of-day index in ``[0, 288)``."""
    idx = pd.DatetimeIndex(ts)
    seconds = idx.hour * 3600 + idx.minute * 60 + idx.second
    return (np.asarray(seconds, dtype=np.int64) // STEP_SECONDS).astype(np.int64)


def _meter_phase(meter_id: str) -> float:
    """Stable per-meter phase in ``[0, 2*pi)`` for the synthetic weather signal.

    Uses a SHA-256 hash (NOT the builtin ``hash``, which is salted per process)
    so the synthetic signal -- and therefore the whole forecast -- is
    deterministic across runs and processes.
    """
    digest = hashlib.sha256(meter_id.encode("utf-8")).hexdigest()
    return (int(digest, 16) % 10_000) / 10_000.0 * 2.0 * np.pi


def synthetic_weather_multiplier(
    forecast_ts: pd.DatetimeIndex,
    meter_id: str,
) -> npt.NDArray[np.float64]:
    """SYNTHETIC, deterministic diurnal demand multiplier for ``forecast_ts``.

    There is no real weather source, so this stands in for a local-weather
    feature: a bounded diurnal sinusoid (peaking mid-afternoon) phase-shifted by
    a stable per-meter hash. Bounded to ``[1 - WEATHER_AMPLITUDE, 1 +
    WEATHER_AMPLITUDE]``. See :data:`WEATHER_IS_SYNTHETIC`.
    """
    idx = pd.DatetimeIndex(forecast_ts)
    hours = idx.hour + idx.minute / 60.0 + idx.second / 3600.0
    phase = _meter_phase(meter_id)
    diurnal = np.sin(2.0 * np.pi * (np.asarray(hours, dtype=np.float64) - 15.0) / 24.0 + phase)
    return 1.0 + WEATHER_AMPLITUDE * diurnal


def seasonal_profile(history: pd.DataFrame) -> tuple[npt.NDArray[np.float64], float]:
    """Per-slot mean usage profile + overall-mean fallback for one meter.

    Returns a length-288 array of mean ``active_power_w`` per 5-minute slot of
    the day (``NaN`` for slots with no history) and the overall mean used to
    backfill empty slots. An empty history yields an all-``NaN`` profile and a
    ``0.0`` fallback.
    """
    profile = np.full(SLOTS_PER_DAY, np.nan, dtype=np.float64)
    if history.empty:
        return profile, 0.0

    slot = _slot_of_day(pd.to_datetime(history["event_ts"]))
    power = history["active_power_w"].to_numpy(dtype=np.float64)
    means = pd.DataFrame({"slot": slot, "power": power}).groupby("slot")["power"].mean()
    profile[means.index.to_numpy()] = means.to_numpy()
    overall = float(np.nanmean(power)) if power.size else 0.0
    return profile, overall


def forecast_meter(
    history: pd.DataFrame,
    *,
    anchor_ts: pd.Timestamp | str,
    meter_id: str,
    use_weather: bool = True,
) -> pd.DataFrame:
    """Forecast the next 288 five-minute steps for a single meter.

    ``history`` is this meter's recent ``silver_interval`` rows (``event_ts`` +
    ``active_power_w``). ``anchor_ts`` is the forecast origin; step ``h`` in
    ``1..288`` predicts ``anchor_ts + h * 5min``. Returns exactly
    :data:`FORECAST_COLUMNS` (288 rows). ``predicted_kwh`` is the energy over one
    5-minute step at the predicted average power. Pure pandas/numpy.
    """
    anchor = pd.Timestamp(anchor_ts)
    steps = np.arange(1, HORIZON_STEPS + 1, dtype=np.int64)
    forecast_ts = pd.DatetimeIndex(
        [anchor + pd.Timedelta(seconds=STEP_SECONDS * int(s)) for s in steps]
    )

    profile, overall = seasonal_profile(history)
    slots = _slot_of_day(forecast_ts)
    predicted_w = profile[slots]
    predicted_w = np.where(np.isnan(predicted_w), overall, predicted_w).astype(np.float64)
    if use_weather:
        predicted_w = predicted_w * synthetic_weather_multiplier(forecast_ts, meter_id)

    # Energy (kWh) over one 5-minute step at the predicted average power (W):
    # W * (STEP_SECONDS / 3600) hours / 1000 W-per-kW.
    predicted_kwh = predicted_w * STEP_SECONDS / 3600.0 / 1000.0

    out = pd.DataFrame(
        {
            "meter_id": str(meter_id),
            "forecast_ts": forecast_ts,
            "horizon_step": steps.astype(np.int32),
            "predicted_w": predicted_w,
            "predicted_kwh": predicted_kwh,
        }
    )
    return out[list(FORECAST_COLUMNS)]


def forecast_meters(
    history: pd.DataFrame,
    *,
    anchor_ts: pd.Timestamp | str,
    use_weather: bool = True,
) -> pd.DataFrame:
    """Run :func:`forecast_meter` independently per ``meter_id`` and concatenate.

    The single code path used both by the offline tests (many meters in one
    frame) and by the distributed Spark scorer (one meter per ``applyInPandas``
    group), so per-meter semantics and the output schema are produced once.
    Returns 288 rows per meter, columns exactly :data:`FORECAST_COLUMNS`.
    """
    cols = list(FORECAST_COLUMNS)
    if history.empty:
        return pd.DataFrame(columns=cols)
    parts: list[pd.DataFrame] = []
    for meter_id, grp in history.groupby("meter_id", sort=True):
        parts.append(
            forecast_meter(
                grp,
                anchor_ts=anchor_ts,
                meter_id=str(meter_id),
                use_weather=use_weather,
            )
        )
    return pd.concat(parts, ignore_index=True)[cols]
