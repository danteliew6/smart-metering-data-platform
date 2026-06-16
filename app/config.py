"""Runtime configuration for the analytics app.

Everything that differs between *offline demo* and *live Databricks* is captured
here and driven by environment variables, so the same code runs in both modes
with no edits. Defaults are chosen so the app runs **offline against the mock
backend** out of the box (CONTRACT §6 — "Default to mock so it runs offline").

Environment variables
----------------------
``DATA_BACKEND``        ``mock`` (default) or ``databricks``.
``DATABRICKS_CATALOG``  Unity Catalog catalog (default from CONTRACT §1).
``DATABRICKS_SCHEMA``   Schema (default ``smart_metering``).
``DATABRICKS_WAREHOUSE_ID``  SQL Warehouse id (default from CONTRACT §1).
``DATABRICKS_HOST``     Workspace host, e.g. ``adb-xxx.cloud.databricks.com``.
``DATABRICKS_TOKEN``    PAT for the SQL connector (else CLI/SP auth is used).
``MOCK_NUM_METERS``     Synthetic fleet size for the mock backend (default 25000).
``MOCK_SEED``           RNG seed for reproducible synthetic data (default 42).
``APP_HOST`` / ``APP_PORT``  Bind address for the Dash server.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from enum import Enum

# Contract-pinned defaults (CONTRACT §1). The live prototype scale is ~25k
# meters (CONTRACT §2); the mock backend honours that by default.
DEFAULT_CATALOG = "dante_classic_stable_catalog"
DEFAULT_SCHEMA = "smart_metering"
DEFAULT_WAREHOUSE_ID = "114b2f7bfa1273b1"
DEFAULT_MOCK_NUM_METERS = 25_000
DEFAULT_MOCK_SEED = 42


class Backend(str, Enum):
    """Selectable data backends."""

    MOCK = "mock"
    DATABRICKS = "databricks"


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
        server_host=os.environ.get("APP_HOST", "0.0.0.0"),
        server_port=_env_int("APP_PORT", 8050),
    )
