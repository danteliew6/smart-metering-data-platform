"""Process-wide data backend singleton.

The backend (mock or Databricks) is built once per process and shared by every
page/callback. The mock backend caches its synthetic frames, so this also keeps
the demo snappy. Kept in its own module so pages import it without importing the
Dash app (avoids circular imports).
"""

from __future__ import annotations

from app.config import AppConfig, load_config
from app.data import DataBackend, get_backend

_backend: DataBackend | None = None
_config: AppConfig | None = None


def get_config() -> AppConfig:
    """Return the process config, loading it from the environment once."""
    global _config
    if _config is None:
        _config = load_config()
    return _config


def backend() -> DataBackend:
    """Return the shared data backend, constructing it on first use."""
    global _backend
    if _backend is None:
        _backend = get_backend(get_config())
    return _backend


def reset() -> None:
    """Drop the cached backend/config (used by tests)."""
    global _backend, _config
    _backend = None
    _config = None
