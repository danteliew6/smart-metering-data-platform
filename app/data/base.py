"""Abstract data-backend interface.

The whole app reads data only through :class:`DataBackend`. Each method returns
a :class:`pandas.DataFrame` whose columns match the specs in
:mod:`app.data.schemas`, so the mock and Databricks backends are
interchangeable. Views never see SQL or synthetic-generation details.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import date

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
        """``gold_ev_pv_detection`` rows (the rule-based classifier)."""

    @abstractmethod
    def grid_topology(self) -> pd.DataFrame:
        """``gold_grid_topology`` rows."""

    @abstractmethod
    def meter_dim(self) -> pd.DataFrame:
        """``silver_meter_dim`` rows (topology lookup)."""

    def device_type_mix(self) -> pd.DataFrame:
        """Meter counts per ``device_type`` for the overview composition chart.

        Columns: ``device_type``, ``count``. The default derives this from
        :meth:`meter_dim`, so the mock/warehouse backends need no extra method.
        Backends that can serve a pre-aggregated count (e.g. Lakebase, which
        reads a tiny ``app_serving_device_mix`` table instead of pulling the
        full 1M-row meter dimension on every overview tick) override this.
        """
        from app.transforms.overview import device_type_mix as _mix

        return _mix(self.meter_dim())

    # ── ML predictions & measured cost ────────────────────────────────────────
    @abstractmethod
    def ev_pv_predictions(self) -> pd.DataFrame:
        """``gold_ev_pv_predictions`` rows — the supervised EV/PV model's batch
        inference output (columns per
        :data:`app.data.schemas.GOLD_EV_PV_PREDICTIONS`). This is the ML
        counterpart to :meth:`ev_pv_detection`'s rule-based verdicts: one row per
        scored meter carrying ``pred_is_ev``/``pred_is_pv`` and the model's
        ``ev_proba``/``pv_proba`` confidences plus the ``model_version`` that
        produced them. May be empty if the ``score_ev_pv`` job has not run yet;
        callers must handle an empty frame gracefully.
        """

    @abstractmethod
    def cost_attribution_daily(self, usage_date: date | None = None) -> pd.DataFrame:
        """``gold_cost_attribution_daily`` rows for a single ``usage_date``
        (columns per :data:`app.data.schemas.GOLD_COST_ATTRIBUTION_DAILY`).

        Returns every ``(use_case, layer, sku_name, usage_unit)`` row recorded
        for that day — the MEASURED prior-day Databricks spend the daily cost
        snapshot job logs. When ``usage_date`` is ``None`` the most recent
        available day is returned; when it is given, exactly that day's rows are
        returned (empty if none). The snapshot is not real-time (it reflects the
        last snapshot run over ``system.billing``); callers must handle an empty
        frame gracefully.
        """
