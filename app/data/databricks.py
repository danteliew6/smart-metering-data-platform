"""Live Databricks SQL Warehouse backend.

Reads the platform's Silver/Gold tables (CONTRACT §1) over the SQL connector.
Imported only when ``DATA_BACKEND=databricks`` so the app runs offline with no
``databricks-sql-connector`` installed. Queries select exactly the documented
columns (:mod:`app.data.schemas`) so the returned frames match the mock
backend's shape.

Auth: a ``DATABRICKS_TOKEN`` PAT if provided, else the connector's default
credential chain (CLI profile / app service principal — CONTRACT §7).
"""

from __future__ import annotations

from datetime import date
from typing import Any

import pandas as pd

from app.config import AppConfig
from app.data import schemas
from app.data.base import DataBackend, FleetSummary


class DatabricksBackend(DataBackend):
    """SQL-Warehouse-backed implementation of :class:`DataBackend`."""

    name = "databricks"

    def __init__(self, config: AppConfig):
        self._config = config
        self._conn: Any = None  # opened lazily on first query

    # ── Connection ────────────────────────────────────────────────────────────
    def _connection(self) -> Any:
        if self._conn is not None:
            return self._conn
        try:
            from databricks import sql
        except ImportError as exc:  # pragma: no cover - env-dependent
            raise RuntimeError(
                "DATA_BACKEND=databricks requires the 'databricks' extra: "
                "uv pip install -e '.[databricks]'"
            ) from exc

        if not self._config.host:
            raise RuntimeError("DATABRICKS_HOST must be set for the databricks backend")
        if not self._config.warehouse_id:
            raise RuntimeError("DATABRICKS_WAREHOUSE_ID must be set for the databricks backend")
        if not self._config.catalog:
            raise RuntimeError("DATABRICKS_CATALOG must be set for the databricks backend")

        http_path = f"/sql/1.0/warehouses/{self._config.warehouse_id}"
        kwargs: dict[str, object] = {
            "server_hostname": self._config.host,
            "http_path": http_path,
        }
        if self._config.token:
            kwargs["access_token"] = self._config.token
        self._conn = sql.connect(**kwargs)
        return self._conn

    def _query(self, query: str) -> pd.DataFrame:
        conn = self._connection()
        with conn.cursor() as cur:
            cur.execute(query)
            return cur.fetchall_arrow().to_pandas()

    def _select(self, table: str, spec: dict[str, str], limit: int | None = None) -> pd.DataFrame:
        cols = ", ".join(spec.keys())
        sql_text = f"SELECT {cols} FROM {self._config.table(table)}"
        if limit is not None:
            sql_text += f" LIMIT {int(limit)}"
        df = self._query(sql_text)
        return _coerce(df, spec)

    # ── Live overview ─────────────────────────────────────────────────────────
    def fleet_summary(self) -> FleetSummary:
        prefix = self._config.table_prefix
        latest_window = f"""
            WITH latest AS (
                SELECT max(event_ts) AS max_ts FROM {prefix}.silver_interval
            )
            SELECT
                count(DISTINCT s.meter_id) AS active_meters,
                count(DISTINCT s.region_id) AS regions,
                count(DISTINCT s.substation_id) AS substations,
                count(DISTINCT s.feeder_id) AS feeders,
                count(DISTINCT s.transformer_id) AS transformers,
                max(s.event_ts) AS latest_ts,
                sum(s.active_power_w) / 1000.0 AS active_kw,
                -- Energy (Wh) over one interval -> average power (kW). The factor
                -- is 3600/interval_seconds (4 at 15-min, 12 at 5-min), applied
                -- PER ROW so mixed-cadence windows convert correctly.
                sum(s.energy_export_wh * 3600.0 / s.interval_seconds) / 1000.0 AS export_kw,
                avg(s.voltage_v_avg) AS avg_voltage,
                avg(s.frequency_hz) AS avg_freq
            FROM {prefix}.silver_interval s, latest
            WHERE s.event_ts = latest.max_ts
        """
        row = self._query(latest_window).iloc[0]

        total_meters = int(
            self._query(f"SELECT count(*) AS c FROM {prefix}.silver_meter_dim").iloc[0]["c"]
        )
        suspect = self._scalar(
            f"SELECT count(*) AS c FROM {prefix}.gold_neutral_integrity WHERE is_suspect"
        )
        overloaded = self._scalar(
            f"SELECT count(DISTINCT transformer_id) AS c "
            f"FROM {prefix}.gold_transformer_load WHERE is_overloaded"
        )
        ev = self._scalar(f"SELECT count(*) AS c FROM {prefix}.gold_ev_pv_detection WHERE is_ev")
        pv = self._scalar(f"SELECT count(*) AS c FROM {prefix}.gold_ev_pv_detection WHERE is_pv")

        latest_ts = row["latest_ts"]
        return FleetSummary(
            total_meters=total_meters,
            active_meters=int(row["active_meters"]),
            regions=int(row["regions"]),
            substations=int(row["substations"]),
            feeders=int(row["feeders"]),
            transformers=int(row["transformers"]),
            latest_ts=pd.Timestamp(latest_ts) if latest_ts is not None else None,
            total_active_power_kw=float(row["active_kw"] or 0.0),
            total_export_kw=float(row["export_kw"] or 0.0),
            avg_voltage_v=float(row["avg_voltage"] or 0.0),
            avg_frequency_hz=float(row["avg_freq"] or 0.0),
            suspect_meters=suspect,
            overloaded_transformers=overloaded,
            ev_sites=ev,
            pv_sites=pv,
        )

    def _scalar(self, query: str) -> int:
        df = self._query(query)
        if df.empty:
            return 0
        value: Any = df.iloc[0, 0]
        return int(value)

    def load_curve(self, hours: int = 24) -> pd.DataFrame:
        prefix = self._config.table_prefix
        query = f"""
            WITH latest AS (
                SELECT max(event_ts) AS max_ts FROM {prefix}.silver_interval
            )
            SELECT
                event_ts,
                sum(active_power_w) / 1000.0 AS active_power_kw,
                sum(apparent_power_va) / 1000.0 AS apparent_power_kva,
                -- Cadence-aware Wh->kW: 3600/interval_seconds per row (see fleet_summary).
                sum(energy_export_wh * 3600.0 / interval_seconds) / 1000.0 AS export_kw,
                count(DISTINCT meter_id) AS meter_count
            FROM {prefix}.silver_interval, latest
            WHERE event_ts > latest.max_ts - INTERVAL {int(hours)} HOURS
            GROUP BY event_ts
            ORDER BY event_ts
        """
        df = self._query(query)
        df["event_ts"] = pd.to_datetime(df["event_ts"])
        df["meter_count"] = df["meter_count"].astype("int64")
        return df

    def recent_reads(self, limit: int = 200) -> pd.DataFrame:
        prefix = self._config.table_prefix
        query = f"""
            SELECT meter_id, device_type, transformer_id, event_ts,
                   voltage_v_avg, current_a_avg, active_power_w,
                   power_factor, frequency_hz, energy_export_wh
            FROM {prefix}.silver_interval
            ORDER BY event_ts DESC
            LIMIT {int(limit)}
        """
        df = self._query(query)
        df["event_ts"] = pd.to_datetime(df["event_ts"])
        return df.reset_index(drop=True)

    # ── Gold tables ───────────────────────────────────────────────────────────
    def neutral_integrity(self) -> pd.DataFrame:
        return self._select("gold_neutral_integrity", schemas.GOLD_NEUTRAL_INTEGRITY)

    def transformer_load(self) -> pd.DataFrame:
        return self._select("gold_transformer_load", schemas.GOLD_TRANSFORMER_LOAD)

    def ev_pv_detection(self) -> pd.DataFrame:
        return self._select("gold_ev_pv_detection", schemas.GOLD_EV_PV_DETECTION)

    def grid_topology(self) -> pd.DataFrame:
        return self._select("gold_grid_topology", schemas.GOLD_GRID_TOPOLOGY)

    def meter_dim(self) -> pd.DataFrame:
        return self._select("silver_meter_dim", schemas.SILVER_METER_DIM)

    # ── ML predictions & measured cost ────────────────────────────────────────
    def ev_pv_predictions(self) -> pd.DataFrame:
        return self._select("gold_ev_pv_predictions", schemas.GOLD_EV_PV_PREDICTIONS)

    def cost_attribution_daily(self, usage_date: date | None = None) -> pd.DataFrame:
        """Read one day of ``gold_cost_attribution_daily``.

        Filters to the requested ``usage_date`` (inlined as a ``DATE`` literal),
        or — when ``None`` — to the table's most recent ``usage_date`` via a
        correlated subquery, so a single round-trip returns exactly the latest
        day's per-(use_case, sku) rows.
        """
        spec = schemas.GOLD_COST_ATTRIBUTION_DAILY
        cols = ", ".join(spec.keys())
        table = self._config.table("gold_cost_attribution_daily")
        if usage_date is None:
            where = f"usage_date = (SELECT max(usage_date) FROM {table})"
        else:
            where = f"usage_date = DATE '{usage_date.isoformat()}'"
        sql_text = f"SELECT {cols} FROM {table} WHERE {where}"
        return _coerce(self._query(sql_text), spec)


def _coerce(df: pd.DataFrame, spec: dict[str, str]) -> pd.DataFrame:
    """Order/cast columns to the schema spec (tolerant of missing optionals).

    datetime64 targets are routed through :func:`pandas.to_datetime` rather than
    a bare ``.astype``: the SQL connector returns ``DATE`` columns as Python
    ``datetime.date`` objects and ``TIMESTAMP`` columns as ``datetime``/
    ``Timestamp`` objects, and ``to_datetime`` coerces all of those (plus
    strings and already-datetime columns) cleanly, whereas a raw
    ``astype("datetime64[ns]")`` on an object column of ``datetime.date`` is
    fragile across pandas versions. This is the path the live
    ``cost_attribution_daily`` (``usage_date``/``snapshot_ts``) and
    ``ev_pv_predictions`` (``scored_ts``) queries hit.
    """
    present = [c for c in spec.keys() if c in df.columns]
    out = df[present].copy()
    for col in present:
        target = spec[col]
        if target.startswith("datetime64"):
            out[col] = pd.to_datetime(out[col])
        else:
            out[col] = out[col].astype(target)
    return out
