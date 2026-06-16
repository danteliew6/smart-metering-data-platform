"""Tests for the Dash app shell, routing, and the data-backend factory."""

from __future__ import annotations

import pandas as pd

from app import backend_singleton as bk
from app.config import AppConfig, Backend
from app.data import get_backend
from app.data.mock import MockBackend


def test_get_backend_defaults_to_mock() -> None:
    backend = get_backend(AppConfig())
    assert isinstance(backend, MockBackend)
    assert backend.name == "mock"


def test_get_backend_databricks_is_lazy() -> None:
    # Constructing the Databricks backend must not require a live connection or
    # the optional connector — the connection is opened lazily on first query.
    backend = get_backend(AppConfig(backend=Backend.DATABRICKS, host=None))
    assert backend.name == "databricks"


def test_backend_singleton_caches(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    bk.reset()
    monkeypatch.setenv("DATA_BACKEND", "mock")
    monkeypatch.setenv("MOCK_NUM_METERS", "120")
    first = bk.backend()
    second = bk.backend()
    assert first is second
    bk.reset()


def test_create_app_registers_callbacks(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    bk.reset()
    monkeypatch.setenv("MOCK_NUM_METERS", "120")
    from app.main import ROUTES, create_app

    app = create_app()
    # Every page registers at least one callback; plus the router callback.
    assert len(app.callback_map) >= len(ROUTES)
    bk.reset()


def test_all_page_layouts_construct(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    bk.reset()
    monkeypatch.setenv("MOCK_NUM_METERS", "120")
    from app.main import ROUTES

    for _path, _label, layout_fn in ROUTES:
        layout = layout_fn()
        assert layout is not None
    bk.reset()


def test_overview_helpers_produce_figures(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    bk.reset()
    monkeypatch.setenv("MOCK_NUM_METERS", "120")
    from app.pages import overview

    b = bk.backend()
    fig = overview._load_curve_fig(b)
    assert len(fig.data) == 3  # active, apparent, export
    assert overview._device_mix_fig(b) is not None
    table = overview._recent_table(b)
    assert table is not None
    bk.reset()


def test_transformer_per_transformer_collapse(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    bk.reset()
    monkeypatch.setenv("MOCK_NUM_METERS", "200")
    from app.pages import transformer

    b = bk.backend()
    per_tx = transformer._per_transformer(b.transformer_load())
    # One row per transformer, sorted by peak load factor descending.
    assert per_tx["transformer_id"].is_unique
    assert per_tx["peak_load_factor"].is_monotonic_decreasing
    assert isinstance(per_tx, pd.DataFrame)
    bk.reset()
