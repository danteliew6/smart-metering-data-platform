"""Runtime configuration for the analytics app.

Everything that differs between *offline demo* and *live Databricks* is captured
here and driven by environment variables, so the same code runs in both modes
with no edits. Defaults are chosen so the app runs **offline against the mock
backend** out of the box (CONTRACT §6 — "Default to mock so it runs offline").

Environment variables
----------------------
``DATA_BACKEND``        ``mock`` (default) or ``databricks``.
``DATABRICKS_CATALOG``  Unity Catalog catalog (no baked-in default — set by the
                        deployment, e.g. ``app.yaml``; empty under mock).
``DATABRICKS_SCHEMA``   Schema (default ``smart_metering``).
``DATABRICKS_WAREHOUSE_ID``  SQL Warehouse id (no baked-in default — set by the
                        deployment / Apps ``sql-warehouse`` resource).
``DATABRICKS_HOST``     Workspace host, e.g. ``adb-xxx.cloud.databricks.com``
                        (injected by the Apps runtime when hosted).
``DATABRICKS_TOKEN``    PAT for the SQL connector (else CLI/SP auth is used).
``MOCK_NUM_METERS``     Synthetic fleet size for the mock backend (default 25000).
``MOCK_SEED``           RNG seed for reproducible synthetic data (default 42).
``APP_HOST`` / ``APP_PORT``  Bind address for the Dash server.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from enum import Enum

# Workspace coordinates are intentionally NOT baked in as code defaults: the
# live catalog/warehouse belong to the deployment environment, not the source
# tree. They are sourced from the environment (the hosted app sets them in
# ``app.yaml`` / via the Apps ``sql-warehouse`` resource) and fall back to empty
# so the offline mock backend — which needs none of them — runs with zero env
# set (CONTRACT §6 "default to mock so it runs offline"). The databricks backend
# validates that the required ones are present before connecting.
DEFAULT_CATALOG = ""
DEFAULT_SCHEMA = "smart_metering"
DEFAULT_WAREHOUSE_ID = ""
DEFAULT_MOCK_NUM_METERS = 25_000
DEFAULT_MOCK_SEED = 42


DEFAULT_LAKEBASE_SCHEMA = "public"
DEFAULT_LAKEBASE_TABLE_PREFIX = "app_serving_"


class Backend(str, Enum):
    """Selectable data backends."""

    MOCK = "mock"
    DATABRICKS = "databricks"
    # Managed-Postgres serving layer: reads the compact ``app_serving_*`` tables
    # (reverse-ETL'd from Gold/Silver) over OAuth, instead of scanning the large
    # Gold/Silver tables on the SQL warehouse on every page load.
    LAKEBASE = "lakebase"


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class AppConfig:
    """Immutable resolved configuration for one app run."""

    backend: Backend = Backend.MOCK
    catalog: str = DEFAULT_CATALOG
    schema: str = DEFAULT_SCHEMA
    warehouse_id: str = DEFAULT_WAREHOUSE_ID
    host: str | None = None
    token: str | None = None

    mock_num_meters: int = DEFAULT_MOCK_NUM_METERS
    mock_seed: int = DEFAULT_MOCK_SEED

    # ── Lakebase (managed Postgres) serving backend ──────────────────────────
    # Connection coordinates come from the Apps `database` resource binding
    # (auto-injected PG* env vars). lakebase_instance lets the app mint/refresh
    # its own OAuth credential via the SDK (more robust than a one-shot injected
    # PGPASSWORD, which expires after ~1h). All empty under mock/databricks.
    lakebase_instance: str = ""
    lakebase_host: str = ""
    lakebase_port: int = 5432
    lakebase_database: str = ""
    lakebase_user: str = ""
    lakebase_password: str = ""
    lakebase_schema: str = DEFAULT_LAKEBASE_SCHEMA
    lakebase_table_prefix: str = DEFAULT_LAKEBASE_TABLE_PREFIX
    # Seconds to memoize the heavy per-meter reads (collapses the duplicate
    # fetches a single page render issues, e.g. grid_topology ×3).
    lakebase_cache_ttl: int = 60

    server_host: str = "0.0.0.0"
    server_port: int = 8050

    # Topology drill-down is heavy; cap mock fleet for snappy clustering demos.
    mock_max_meters_for_topology: int = 600

    extra: dict[str, str] = field(default_factory=dict)

    @property
    def table_prefix(self) -> str:
        """Fully-qualified ``catalog.schema.`` prefix (CONTRACT §1)."""
        return f"{self.catalog}.{self.schema}"

    def table(self, name: str) -> str:
        """Fully-qualified name for a table in the platform schema."""
        return f"{self.table_prefix}.{name}"


def load_config() -> AppConfig:
    """Build an :class:`AppConfig` from the process environment."""
    backend_raw = os.environ.get("DATA_BACKEND", Backend.MOCK.value).strip().lower()
    try:
        backend = Backend(backend_raw)
    except ValueError:
        backend = Backend.MOCK

    return AppConfig(
        backend=backend,
        catalog=os.environ.get("DATABRICKS_CATALOG", DEFAULT_CATALOG),
        schema=os.environ.get("DATABRICKS_SCHEMA", DEFAULT_SCHEMA),
        warehouse_id=os.environ.get("DATABRICKS_WAREHOUSE_ID", DEFAULT_WAREHOUSE_ID),
        host=os.environ.get("DATABRICKS_HOST"),
        token=os.environ.get("DATABRICKS_TOKEN"),
        mock_num_meters=_env_int("MOCK_NUM_METERS", DEFAULT_MOCK_NUM_METERS),
        mock_seed=_env_int("MOCK_SEED", DEFAULT_MOCK_SEED),
        # Lakebase: prefer the resource-binding PG* env vars; LAKEBASE_INSTANCE_NAME
        # enables SDK-based OAuth token refresh. Schema/prefix have safe defaults.
        lakebase_instance=os.environ.get("LAKEBASE_INSTANCE_NAME", ""),
        lakebase_host=os.environ.get("PGHOST", ""),
        lakebase_port=_env_int("PGPORT", 5432),
        lakebase_database=os.environ.get("PGDATABASE", ""),
        lakebase_user=os.environ.get("PGUSER", ""),
        lakebase_password=os.environ.get("PGPASSWORD", ""),
        lakebase_schema=os.environ.get("LAKEBASE_SCHEMA", DEFAULT_LAKEBASE_SCHEMA),
        lakebase_table_prefix=os.environ.get(
            "LAKEBASE_TABLE_PREFIX", DEFAULT_LAKEBASE_TABLE_PREFIX
        ),
        lakebase_cache_ttl=_env_int("LAKEBASE_CACHE_TTL", 60),
        server_host=os.environ.get("APP_HOST", "0.0.0.0"),
        server_port=_env_int("APP_PORT", 8050),
    )
