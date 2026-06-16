"""Abstract data-backend interface.

The whole app reads data only through :class:`DataBackend`. Each method returns
a :class:`pandas.DataFrame` whose columns match the specs in
:mod:`app.data.schemas`, so the mock and Databricks backends are
interchangeable. Views never see SQL or synthetic-generation details.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class FleetSummary:
    """Fleet-level KPIs for the live overview page."""

    total_meters: int
    active_meters: int
    regions: int
    substations: int
    feeders: int
    transformers: int
    latest_ts: pd.Timestamp | None
    total_active_power_kw: float
    total_export_kw: float
    avg_voltage_v: float
    avg_frequency_hz: float
    suspect_meters: int
    overloaded_transformers: int
    ev_sites: int
    pv_sites: int


class DataBackend(ABC):
    """Read interface over the platform's Silver/Gold tables."""

    name: str

    # ── Live overview ────────────────────────────────────────────────────────
    @abstractmethod
    def fleet_summary(self) -> FleetSummary:
        """Fleet-level KPIs aggregated across the latest interval window."""

    @abstractmethod
    def load_curve(self, hours: int = 24) -> pd.DataFrame:
        """Fleet load curve: one row per interval with summed active/apparent
        power and export. Columns: ``event_ts``, ``active_power_kw``,
        ``apparent_power_kva``, ``export_kw``, ``meter_count``.
        """

    @abstractmethod
    def recent_reads(self, limit: int = 200) -> pd.DataFrame:
        """A sampling of the most recent ``silver_interval`` rows (streaming
        view). Columns are a subset of :data:`app.data.schemas.SILVER_INTERVAL`.
        """

    # ── Use-case Gold tables ──────────────────────────────────────────────────
    @abstractmethod
    def neutral_integrity(self) -> pd.DataFrame:
        """``gold_neutral_integrity`` rows."""

    @abstractmethod
    def transformer_load(self) -> pd.DataFrame:
        """``gold_transformer_load`` rows (per transformer × interval)."""

    @abstractmethod
    def ev_pv_detection(self) -> pd.DataFrame:
        """``gold_ev_pv_detection`` rows."""

    @abstractmethod
    def grid_topology(self) -> pd.DataFrame:
        """``gold_grid_topology`` rows."""

    @abstractmethod
    def meter_dim(self) -> pd.DataFrame:
        """``silver_meter_dim`` rows (topology lookup)."""
