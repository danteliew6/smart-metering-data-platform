"""Shared helpers for the app test-suite.

Imported by the app test modules (not a pytest ``conftest.py`` so it doesn't
interfere with the existing cost-model tests).
"""

from __future__ import annotations

from app.config import AppConfig
from app.data.mock import MockBackend

# A small, deterministic fleet keeps tests fast while preserving signal.
TEST_CONFIG = AppConfig(mock_num_meters=240, mock_seed=42)


def make_backend() -> MockBackend:
    return MockBackend(TEST_CONFIG)
