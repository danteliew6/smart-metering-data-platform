"""Tests for app.config — env-driven configuration."""

from __future__ import annotations

import pytest

from app.config import (
    DEFAULT_CATALOG,
    DEFAULT_SCHEMA,
    DEFAULT_WAREHOUSE_ID,
    AppConfig,
    Backend,
    load_config,
)


def test_defaults_are_offline_mock() -> None:
    cfg = AppConfig()
    assert cfg.backend is Backend.MOCK
    assert cfg.catalog == DEFAULT_CATALOG
    assert cfg.schema == DEFAULT_SCHEMA
    assert cfg.warehouse_id == DEFAULT_WAREHOUSE_ID


def test_table_prefix_and_table() -> None:
    cfg = AppConfig(catalog="cat", schema="sch")
    assert cfg.table_prefix == "cat.sch"
    assert cfg.table("silver_interval") == "cat.sch.silver_interval"


def test_load_config_defaults_to_mock(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("DATA_BACKEND", "MOCK_NUM_METERS", "MOCK_SEED", "APP_PORT"):
        monkeypatch.delenv(var, raising=False)
    cfg = load_config()
    assert cfg.backend is Backend.MOCK


def test_load_config_reads_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATA_BACKEND", "databricks")
    monkeypatch.setenv("MOCK_NUM_METERS", "1234")
    monkeypatch.setenv("MOCK_SEED", "7")
    monkeypatch.setenv("APP_PORT", "9000")
    cfg = load_config()
    assert cfg.backend is Backend.DATABRICKS
    assert cfg.mock_num_meters == 1234
    assert cfg.mock_seed == 7
    assert cfg.server_port == 9000


def test_load_config_bad_backend_falls_back_to_mock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DATA_BACKEND", "nonsense")
    assert load_config().backend is Backend.MOCK


def test_load_config_bad_int_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MOCK_NUM_METERS", "not-a-number")
    cfg = load_config()
    assert cfg.mock_num_meters == AppConfig().mock_num_meters
