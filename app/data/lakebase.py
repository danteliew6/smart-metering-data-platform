"""Lakebase (managed Postgres) serving backend — the production serving path.

Reads the compact ``app_serving_*`` tables that are reverse-ETL'd from the
Gold/Silver Delta tables into the Lakebase Postgres instance (see
``resources/serving/serving_tables.sql`` + ``setup_lakebase.py`` and
``docs/LAKEBASE_SERVING.md``). Every view the app renders maps to a small,
primary-keyed table here, so a page load is a handful of indexed Postgres reads
instead of multi-million-row scans on the SQL warehouse on every tick.

Imported only when ``DATA_BACKEND=lakebase`` so the app still runs offline with
no Postgres driver installed (mock backend). Returned frames are coerced to the
exact :mod:`app.data.schemas` specs, so this backend is drop-in interchangeable
with the mock and Databricks backends behind :class:`DataBackend`.

Auth: OAuth over the app's service principal. When ``LAKEBASE_INSTANCE_NAME`` is
set (the Apps ``database`` resource binding), the backend mints and *refreshes*
its own short-lived database credential via the SDK — Lakebase OAuth tokens
expire after ~1h, so a one-shot injected ``PGPASSWORD`` is not enough for a
long-running app. Each physical connection is opened with a currently-valid
token, and the token's expiry is stamped on the connection: a ``checkout`` guard
retires any pooled connection whose token is at/near expiry so it reconnects
with a fresh one. Because the staleness check keys off the token's *own* expiry
(not the connection's age), a connection can never outlive the specific token it
was opened with. When no instance name is set, the injected ``PGPASSWORD`` is
used as a static password (fine for short-lived / local runs).
"""

from __future__ import annotations

import re
import threading
import time
import uuid
from collections.abc import Callable
from datetime import date, datetime, timezone
from typing import Any

import pandas as pd

from app.config import AppConfig
from app.data import schemas
from app.data.base import DataBackend, FleetSummary

# Lakebase OAuth tokens live ~1h. We never let a connection be opened — or
# reused — with a token that is within this margin of expiry, and we refresh the
# cached token the same margin ahead of time. Used as the fallback lifetime when
# the SDK does not report an explicit expiry.
_TOKEN_LIFETIME_FALLBACK_S = 60 * 60
_TOKEN_REFRESH_MARGIN_S = 5 * 60
# Backstop pool recycle: even if the per-connection token check below somehow
# missed, no physical connection lives longer than a token could.
_POOL_RECYCLE_S = _TOKEN_LIFETIME_FALLBACK_S - _TOKEN_REFRESH_MARGIN_S

# Strict SQL identifier: a leading letter/underscore then letters/digits/
# underscores. Schema and table names are env-configurable, so every identifier
# that reaches a query string is validated against this and rejected otherwise
# (defence against SQL identifier injection).
_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _safe_identifier(value: str, what: str) -> str:
    """Return ``value`` if it is a valid SQL identifier, else raise ``ValueError``.

    Schema / table-prefix come from env vars (``LAKEBASE_SCHEMA`` /
    ``LAKEBASE_TABLE_PREFIX``), so they are untrusted input as far as SQL
    construction is concerned. Rejecting anything outside ``_IDENTIFIER_RE``
    means the values can never carry a quote, semicolon, or whitespace into the
    quoted identifier we build, closing the injection vector entirely.
    """
    if not _IDENTIFIER_RE.match(value):
        raise ValueError(
            f"Invalid Lakebase {what} {value!r}: identifiers must match "
            f"{_IDENTIFIER_RE.pattern} (a letter or underscore followed by "
            "letters, digits, or underscores)"
        )
    return value


class LakebaseBackend(DataBackend):
    """Lakebase-Postgres-backed implementation of :class:`DataBackend`."""

    name = "lakebase"

    def __init__(self, config: AppConfig):
        self._config = config
        self._engine: Any = None  # SQLAlchemy Engine, created lazily
        self._token: str | None = None
        # Monotonic deadline after which the cached token must not be handed out.
        self._token_expiry = 0.0
        self._token_lock = threading.Lock()
        # Tiny TTL memo: a single page render can request the same table several
        # times (e.g. topology reads grid_topology ×3); this collapses those
        # into one round-trip without holding data stale across refresh ticks.
        self._cache: dict[str, tuple[float, Any]] = {}
        self._cache_lock = threading.Lock()

    # ── Connection ────────────────────────────────────────────────────────────
    def _oauth_token(self) -> tuple[str, float]:
        """Return ``(token, monotonic_expiry)`` for a currently-valid token.

        The token is cached and reused until it is within
        ``_TOKEN_REFRESH_MARGIN_S`` of expiry, then a fresh one is minted. The
        expiry is returned alongside the token so the caller (``do_connect``)
        can stamp it on the physical connection and guarantee that connection is
        never reused past its own token's lifetime — see ``_engine_obj``.
        """
        now = time.monotonic()
        with self._token_lock:
            if self._token is None or now >= (self._token_expiry - _TOKEN_REFRESH_MARGIN_S):
                from databricks.sdk import WorkspaceClient

                # In the hosted app the SDK picks up the service principal's
                # injected credentials; locally it uses the CLI profile.
                w = WorkspaceClient()
                cred = w.database.generate_database_credential(
                    request_id=str(uuid.uuid4()),
                    instance_names=[self._config.lakebase_instance],
                )
                self._token = cred.token
                self._token_expiry = now + _credential_lifetime_s(cred)
            return self._token, self._token_expiry  # type: ignore[return-value]

    def _engine_obj(self) -> Any:
        if self._engine is not None:
            return self._engine
        try:
            from sqlalchemy import create_engine, event
            from sqlalchemy.engine import URL
        except ImportError as exc:  # pragma: no cover - env-dependent
            raise RuntimeError(
                "DATA_BACKEND=lakebase requires the 'lakebase' extra: "
                "uv pip install -e '.[lakebase]'"
            ) from exc

        cfg = self._config
        if not cfg.lakebase_host:
            raise RuntimeError("PGHOST must be set for the lakebase backend")
        if not cfg.lakebase_database:
            raise RuntimeError("PGDATABASE must be set for the lakebase backend")
        if not cfg.lakebase_user:
            raise RuntimeError("PGUSER must be set for the lakebase backend")

        use_oauth = bool(cfg.lakebase_instance)
        url = URL.create(
            "postgresql+psycopg",
            username=cfg.lakebase_user,
            # OAuth: password is injected per-connection below. Otherwise use the
            # static injected PGPASSWORD.
            password=None if use_oauth else (cfg.lakebase_password or None),
            host=cfg.lakebase_host,
            port=cfg.lakebase_port,
            database=cfg.lakebase_database,
        )
        engine = create_engine(
            url,
            pool_pre_ping=True,
            # Backstop only: the per-connection token check below is the real
            # guarantee. Recycle well within a token's lifetime regardless
            # (no-op for the static-password path).
            pool_recycle=_POOL_RECYCLE_S,
            connect_args={"sslmode": "require"},
        )
        if use_oauth:
            event.listens_for(engine, "do_connect")(self._inject_token)
            event.listens_for(engine, "checkout")(self._reject_stale_token)

        self._engine = engine
        return engine

    def _token_is_stale(self, expiry: float) -> bool:
        """True if a token expiring at monotonic ``expiry`` is within the refresh
        margin of expiry (and so must not be opened/reused with)."""
        return time.monotonic() >= (expiry - _TOKEN_REFRESH_MARGIN_S)

    def _inject_token(self, dialect, conn_rec, cargs, cparams) -> None:  # noqa: ANN001
        """``do_connect`` hook: open every physical connection with a currently
        valid token and stamp that token's expiry on the connection record, so
        :meth:`_reject_stale_token` can retire the connection before its token
        dies — decoupling token lifetime from connection age."""
        token, expiry = self._oauth_token()
        cparams["password"] = token
        conn_rec.info["token_expiry"] = expiry

    def _reject_stale_token(self, dbapi_conn, conn_rec, conn_proxy) -> None:  # noqa: ANN001
        """``checkout`` hook: a pooled connection carries the token it was opened
        with. If that token is at/near expiry, invalidate the connection so the
        pool transparently discards it and reconnects with a fresh token (via
        :meth:`_inject_token`). This is what stops a connection from outliving
        the specific token it was opened with."""
        from sqlalchemy.exc import DisconnectionError

        if self._token_is_stale(conn_rec.info.get("token_expiry", 0.0)):
            raise DisconnectionError(
                "Lakebase OAuth token for this connection has expired; "
                "reconnecting with a fresh token"
            )

    def _table(self, name: str) -> str:
        """Quoted ``schema.app_serving_<name>`` identifier.

        Both the env-configurable schema and the (prefix + ``name``) table
        identifier are validated against a strict identifier regex before being
        interpolated, so neither can inject SQL via the quoted form.
        """
        cfg = self._config
        schema = _safe_identifier(cfg.lakebase_schema, "schema")
        table = _safe_identifier(f"{cfg.lakebase_table_prefix}{name}", "table name")
        return f'"{schema}"."{table}"'

    def _read(
        self,
        sql: str,
        spec: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
    ) -> pd.DataFrame:
        from sqlalchemy import text

        with self._engine_obj().connect() as conn:
            df = pd.read_sql(text(sql), conn, params=params or {})
        return _coerce(df, spec) if spec is not None else df

    def _cached(self, key: str, fn: Callable[[], pd.DataFrame]) -> pd.DataFrame:
        ttl = self._config.lakebase_cache_ttl
        if ttl <= 0:
            return fn()
        now = time.monotonic()
        with self._cache_lock:
            hit = self._cache.get(key)
            if hit is not None and (now - hit[0]) < ttl:
                return hit[1].copy()
        df = fn()
        with self._cache_lock:
            self._cache[key] = (now, df.copy())
        return df

    # ── Live overview ─────────────────────────────────────────────────────────
    def fleet_summary(self) -> FleetSummary:
        df = self._cached(
            "fleet_summary",
            lambda: self._read(f"SELECT * FROM {self._table('fleet_summary')} LIMIT 1"),
        )
        if df.empty:
            raise RuntimeError(
                "app_serving_fleet_summary is empty — run "
                "resources/serving/setup_lakebase.py to (re)build the serving layer"
            )
        row = df.iloc[0]
        latest_ts = row["latest_ts"]
        return FleetSummary(
            total_meters=int(row["total_meters"]),
            active_meters=int(row["active_meters"]),
            regions=int(row["regions"]),
            substations=int(row["substations"]),
            feeders=int(row["feeders"]),
            transformers=int(row["transformers"]),
            latest_ts=pd.Timestamp(latest_ts) if latest_ts is not None else None,
            total_active_power_kw=float(row["total_active_power_kw"] or 0.0),
            total_export_kw=float(row["total_export_kw"] or 0.0),
            avg_voltage_v=float(row["avg_voltage_v"] or 0.0),
            avg_frequency_hz=float(row["avg_frequency_hz"] or 0.0),
            suspect_meters=int(row["suspect_meters"]),
            overloaded_transformers=int(row["overloaded_transformers"]),
            ev_sites=int(row["ev_sites"]),
            pv_sites=int(row["pv_sites"]),
        )

    def load_curve(self, hours: int = 24) -> pd.DataFrame:
        # Trailing `hours` window off the serving table's own max event_ts (the
        # table holds 48h; the UI slices the requested sub-window).
        sql = f"""
            SELECT event_ts, active_power_kw, apparent_power_kva,
                   export_kw, meter_count
            FROM {self._table('load_curve')}
            WHERE event_ts > (
                SELECT max(event_ts) FROM {self._table('load_curve')}
            ) - make_interval(hours => :hours)
            ORDER BY event_ts
        """
        df = self._cached(
            f"load_curve:{hours}", lambda: self._read(sql, params={"hours": int(hours)})
        )
        df = df.copy()
        df["event_ts"] = pd.to_datetime(df["event_ts"])
        df["meter_count"] = df["meter_count"].astype("int64")
        return df

    def recent_reads(self, limit: int = 200) -> pd.DataFrame:
        sql = f"""
            SELECT meter_id, device_type, transformer_id, event_ts,
                   voltage_v_avg, current_a_avg, active_power_w,
                   power_factor, frequency_hz, energy_export_wh
            FROM {self._table('recent_reads')}
            ORDER BY event_ts DESC
            LIMIT :limit
        """
        df = self._read(sql, params={"limit": int(limit)})
        df["event_ts"] = pd.to_datetime(df["event_ts"])
        return df.reset_index(drop=True)

    def device_type_mix(self) -> pd.DataFrame:
        """Pre-aggregated device-type counts (the ``app_serving_device_mix``
        table), avoiding a full 1M-row meter-dimension pull on every overview
        tick. Returns the ``device_type`` / ``count`` shape the page expects.
        """
        df = self._cached(
            "device_mix",
            lambda: self._read(
                f"SELECT device_type, n_meters AS count FROM {self._table('device_mix')}"
            ),
        ).copy()
        df["count"] = df["count"].astype("int64")
        return df.sort_values("count", ascending=False).reset_index(drop=True)

    # ── Gold use-case tables ────────────────────────────────────────────────────
    def neutral_integrity(self) -> pd.DataFrame:
        return self._cached(
            "neutral_integrity",
            lambda: self._read(
                self._select_sql("neutral_integrity", schemas.GOLD_NEUTRAL_INTEGRITY),
                schemas.GOLD_NEUTRAL_INTEGRITY,
            ),
        )

    def transformer_load(self) -> pd.DataFrame:
        return self._cached(
            "transformer_load",
            lambda: self._read(
                self._select_sql("transformer_load", schemas.GOLD_TRANSFORMER_LOAD),
                schemas.GOLD_TRANSFORMER_LOAD,
            ),
        )

    def ev_pv_detection(self) -> pd.DataFrame:
        return self._cached(
            "ev_pv_detection",
            lambda: self._read(
                self._select_sql("ev_pv_detection", schemas.GOLD_EV_PV_DETECTION),
                schemas.GOLD_EV_PV_DETECTION,
            ),
        )

    def grid_topology(self) -> pd.DataFrame:
        return self._cached(
            "grid_topology",
            lambda: self._read(
                self._select_sql("grid_topology", schemas.GOLD_GRID_TOPOLOGY),
                schemas.GOLD_GRID_TOPOLOGY,
            ),
        )

    def meter_dim(self) -> pd.DataFrame:
        """Not materialized on the Lakebase serving path.

        The full ~1M-row ``silver_meter_dim`` is exactly what the serving layer
        exists to avoid pulling: the overview's only need for it — the
        device-type composition — is served by the pre-aggregated
        :meth:`device_type_mix` instead, and no page reads the raw dimension.
        Kept explicit so a future caller fails loudly rather than silently
        triggering a large scan.
        """
        raise NotImplementedError(
            "LakebaseBackend does not materialize silver_meter_dim (the 1M-row "
            "dimension the serving layer avoids); use device_type_mix() for the "
            "overview composition, or read meter topology from grid_topology()."
        )

    # ── ML predictions & measured cost ────────────────────────────────────────
    def ev_pv_predictions(self) -> pd.DataFrame:
        return self._cached(
            "ev_pv_predictions",
            lambda: self._read(
                self._select_sql("ev_pv_predictions", schemas.GOLD_EV_PV_PREDICTIONS),
                schemas.GOLD_EV_PV_PREDICTIONS,
            ),
        )

    def cost_attribution_daily(self, usage_date: date | None = None) -> pd.DataFrame:
        spec = schemas.GOLD_COST_ATTRIBUTION_DAILY
        cols = ", ".join(spec.keys())
        table = self._table("cost_attribution_daily")
        if usage_date is None:
            where = f"usage_date = (SELECT max(usage_date) FROM {table})"
            params: dict[str, Any] = {}
        else:
            where = "usage_date = :usage_date"
            params = {"usage_date": usage_date.isoformat()}
        sql = f"SELECT {cols} FROM {table} WHERE {where}"
        return self._read(sql, spec, params=params)

    def _select_sql(self, name: str, spec: dict[str, str]) -> str:
        cols = ", ".join(spec.keys())
        return f"SELECT {cols} FROM {self._table(name)}"


def _credential_lifetime_s(cred: Any) -> float:
    """Seconds the freshly-minted ``cred`` is valid for, from *now*.

    Prefer the SDK's reported ``expiration_time`` (so we track the token's real
    lifetime rather than an assumption); fall back to ``_TOKEN_LIFETIME_FALLBACK_S``
    if it is absent/unparseable. Always clamped to ``> _TOKEN_REFRESH_MARGIN_S``
    so a clock skew or oddly-short expiry can't make every connection look
    instantly stale.
    """
    exp = getattr(cred, "expiration_time", None)
    lifetime: float = _TOKEN_LIFETIME_FALLBACK_S
    if exp is not None:
        try:
            if isinstance(exp, str):
                exp = datetime.fromisoformat(exp.replace("Z", "+00:00"))
            if exp.tzinfo is None:
                exp = exp.replace(tzinfo=timezone.utc)
            remaining = (exp - datetime.now(timezone.utc)).total_seconds()
            if remaining > 0:
                lifetime = remaining
        except (ValueError, TypeError, AttributeError):
            pass
    return max(lifetime, _TOKEN_REFRESH_MARGIN_S + 1)


def _coerce(df: pd.DataFrame, spec: dict[str, str]) -> pd.DataFrame:
    """Order/cast columns to the schema spec (tolerant of missing optionals).

    Mirrors the Databricks backend's coercion so the Postgres-served frames are
    byte-for-byte interchangeable with the warehouse ones. ``datetime64`` targets
    route through :func:`pandas.to_datetime` (psycopg returns DATE/TIMESTAMP as
    Python ``date``/``datetime`` objects); ``boolean`` columns round-trip
    Postgres NULLs cleanly via the nullable dtype.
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
