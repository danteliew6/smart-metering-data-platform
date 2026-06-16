"""Silver transform core (CONTRACT.md §4 Silver).

Pure-Python parsing + typing + dedup of the raw Bronze interval payloads into
the ``silver_interval`` row shape. The Spark Silver job (``analytics.jobs.
silver_interval``) reuses :func:`parse_payload` row-wise and applies the same
dedup rule; keeping the logic here makes it unit-testable without Spark.

Bronze stores the raw generator JSON line verbatim in ``raw_payload`` (see
``src/ingest_bronze.py``). Silver explodes one message into one typed row,
phase-aggregating the per-phase voltage/current arrays while preserving the raw
arrays, and recomputing the power triangle on the magnitude per the generator's
sign convention (see :mod:`analytics.core.power`).
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from analytics.core.power import (
    apparent_from_active_reactive,
    power_factor,
    reactive_from_apparent_active,
)

# Columns of the silver_interval contract row, in order (CONTRACT.md §4 Silver).
SILVER_INTERVAL_COLUMNS: tuple[str, ...] = (
    "meter_id",
    "device_type",
    "firmware",
    "region_id",
    "substation_id",
    "feeder_id",
    "transformer_id",
    "event_ts",
    "interval_seconds",
    "voltage_v_avg",
    "voltage_v_min",
    "voltage_v_max",
    "current_a_avg",
    "active_power_w",
    "reactive_power_var",
    "apparent_power_va",
    "power_factor",
    "frequency_hz",
    "energy_import_wh",
    "energy_export_wh",
    "num_phases",
    "quality_flags",
    "voltage_phase",
    "current_phase",
)


class SilverParseError(ValueError):
    """Raised when a raw payload cannot be parsed into a Silver row."""


def parse_payload(raw_payload: str) -> dict[str, Any]:
    """Parse one raw Bronze JSON line into a typed ``silver_interval`` dict.

    Raises :class:`SilverParseError` on malformed JSON or a missing required
    field so the caller (Spark job) can route bad rows to a quarantine sink
    rather than silently dropping them.
    """
    try:
        msg = json.loads(raw_payload)
    except (json.JSONDecodeError, TypeError) as exc:
        raise SilverParseError(f"invalid JSON: {exc}") from exc

    try:
        meas = msg["measurements"]
        voltage = [float(v) for v in meas["voltage_v"]]
        current = [float(c) for c in meas["current_a"]]
        active_w = float(meas["active_power_w"])
        reactive_var = float(meas["reactive_power_var"])
        apparent_va = float(meas["apparent_power_va"])

        if not voltage or not current:
            raise SilverParseError("empty voltage/current arrays")

        # Reconcile the power triangle on the magnitude. The generator already
        # keeps these consistent, but recomputing makes Silver robust to any
        # upstream rounding drift and fills a leg if one is absent. For this
        # synthetic prototype Q (reactive) is ALWAYS derived from the reconciled
        # S and |P| rather than trusted verbatim; we then derive power_factor
        # from the same reconciled |P|/S so all three legs stay mutually
        # consistent (rather than carrying the upstream power_factor unchanged
        # while reactive is recomputed).
        if apparent_va <= 0.0:
            apparent_va = float(apparent_from_active_reactive(active_w, reactive_var))
        reactive_var = float(reactive_from_apparent_active(apparent_va, active_w))
        pf = float(power_factor(active_w, apparent_va))

        return {
            "meter_id": str(msg["meter_id"]),
            "device_type": str(msg["device_type"]),
            "firmware": str(msg.get("firmware", "")),
            "region_id": str(msg["region_id"]),
            "substation_id": str(msg["substation_id"]),
            "feeder_id": str(msg["feeder_id"]),
            "transformer_id": str(msg["transformer_id"]),
            "event_ts": str(msg["timestamp"]),
            "interval_seconds": int(msg["interval_seconds"]),
            "voltage_v_avg": float(np.mean(voltage)),
            "voltage_v_min": float(np.min(voltage)),
            "voltage_v_max": float(np.max(voltage)),
            "current_a_avg": float(np.mean(current)),
            "active_power_w": active_w,
            "reactive_power_var": reactive_var,
            "apparent_power_va": apparent_va,
            "power_factor": pf,
            "frequency_hz": float(meas.get("frequency_hz", 0.0)),
            "energy_import_wh": float(meas.get("energy_import_wh", 0.0)),
            "energy_export_wh": float(meas.get("energy_export_wh", 0.0)),
            "num_phases": len(voltage),
            "quality_flags": list(msg.get("quality_flags", [])),
            "voltage_phase": voltage,
            "current_phase": current,
        }
    except SilverParseError:
        raise
    except (KeyError, TypeError, ValueError) as exc:
        raise SilverParseError(f"missing/invalid field: {exc}") from exc


def parse_payloads(raw_payloads: list[str], *, skip_bad: bool = True) -> pd.DataFrame:
    """Parse a batch of raw payloads into a Silver-shaped DataFrame.

    With ``skip_bad`` (default) malformed lines are dropped; set it to ``False``
    to surface the first parse error. The result is *not* yet deduped -- call
    :func:`dedup_intervals`.
    """
    rows: list[dict[str, Any]] = []
    for payload in raw_payloads:
        try:
            rows.append(parse_payload(payload))
        except SilverParseError:
            if not skip_bad:
                raise
    if not rows:
        return pd.DataFrame(columns=list(SILVER_INTERVAL_COLUMNS))
    df = pd.DataFrame(rows)
    return df[list(SILVER_INTERVAL_COLUMNS)]


def dedup_intervals(df: pd.DataFrame) -> pd.DataFrame:
    """Drop duplicate (meter_id, event_ts) rows, keeping the last seen.

    At-least-once ingest can land the same interval twice. The natural key for
    a Silver interval row is (meter_id, event_ts); we keep the last occurrence
    so a re-emitted/corrected message wins over an earlier one.
    """
    if df.empty:
        return df
    return (
        df.sort_values(["meter_id", "event_ts"], kind="stable")
        .drop_duplicates(subset=["meter_id", "event_ts"], keep="last")
        .reset_index(drop=True)
    )


def build_silver_interval(raw_payloads: list[str], *, skip_bad: bool = True) -> pd.DataFrame:
    """Full Silver transform for a batch: parse + type + dedup."""
    return dedup_intervals(parse_payloads(raw_payloads, skip_bad=skip_bad))


# Columns of the silver_meter_dim contract row (CONTRACT.md §4 Silver).
SILVER_METER_DIM_COLUMNS: tuple[str, ...] = (
    "meter_id",
    "device_type",
    "region_id",
    "substation_id",
    "feeder_id",
    "transformer_id",
    "install_date",
    "lat",
    "lon",
)


def build_meter_dim(silver_interval: pd.DataFrame) -> pd.DataFrame:
    """Derive the meter dimension / topology lookup from Silver intervals.

    The interval stream is the source of topology truth (the generator assigns
    a stable meter->grid chain). ``install_date``/``lat``/``lon`` are not in the
    message contract, so they are emitted as nulls for the app/topology layer to
    enrich later -- the dimension's job here is the stable topology mapping.
    """
    if silver_interval.empty:
        return pd.DataFrame(columns=list(SILVER_METER_DIM_COLUMNS))
    keys = [
        "meter_id",
        "device_type",
        "region_id",
        "substation_id",
        "feeder_id",
        "transformer_id",
    ]
    dim = (
        silver_interval[keys]
        .sort_values("meter_id", kind="stable")
        .drop_duplicates(subset=["meter_id"], keep="last")
        .reset_index(drop=True)
    )
    dim["install_date"] = pd.NaT
    dim["lat"] = np.nan
    dim["lon"] = np.nan
    return dim[list(SILVER_METER_DIM_COLUMNS)]
