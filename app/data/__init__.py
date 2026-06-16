"""Backend-switchable data-access layer.

The app talks to data only through :class:`~app.data.base.DataBackend`. Two
implementations exist:

* :class:`~app.data.mock.MockBackend` — synthetic data conforming to the
  documented Gold/Silver schemas (CONTRACT §4, ``analytics/README.md``). Fully
  offline; the default.
* :class:`~app.data.databricks.DatabricksBackend` — live reads from the SQL
  Warehouse (CONTRACT §1).

Use :func:`get_backend` to construct the one selected by config/env.
"""

from __future__ import annotations

from app.config import AppConfig, Backend, load_config
from app.data.base import DataBackend, FleetSummary

__all__ = ["DataBackend", "FleetSummary", "get_backend"]


def get_backend(config: AppConfig | None = None) -> DataBackend:
    """Return the configured data backend.

    Defaults to the offline mock backend. The Databricks backend is imported
    lazily so the app runs with no ``databricks-sql-connector`` installed.
    """
    cfg = config if config is not None else load_config()

    if cfg.backend is Backend.DATABRICKS:
        from app.data.databricks import DatabricksBackend

        return DatabricksBackend(cfg)

    from app.data.mock import MockBackend

    return MockBackend(cfg)
