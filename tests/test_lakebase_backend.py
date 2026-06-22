"""Lakebase serving-backend tests — OAuth token lifetime coupling and SQL
identifier-injection hardening.

These exercise the connection/auth path without a live Postgres: the SDK
credential mint is mocked and the SQLAlchemy ``do_connect`` / ``checkout`` hooks
are driven directly with fake connection records, so the per-connection token
guarantees and the identifier validation are unit-tested deterministically.
"""

from __future__ import annotations

import dataclasses

import pytest

from app.config import AppConfig, Backend
from app.data import lakebase as lb
from app.data.lakebase import LakebaseBackend, _credential_lifetime_s, _safe_identifier


class _FakeCred:
    def __init__(self, token: str, expiration_time=None):
        self.token = token
        self.expiration_time = expiration_time


class _FakeConnRec:
    """Stand-in for SQLAlchemy's ConnectionPoolEntry (only ``.info`` is used)."""

    def __init__(self):
        self.info: dict = {}


def _oauth_config(**overrides) -> AppConfig:
    base = dict(
        backend=Backend.LAKEBASE,
        lakebase_instance="smart-metering-db",
        lakebase_host="pg.example",
        lakebase_database="smart_metering",
        lakebase_user="sp-user",
    )
    base.update(overrides)
    return AppConfig(**base)


def _patch_sdk(monkeypatch, tokens):
    """Make WorkspaceClient().database.generate_database_credential() return the
    next token from ``tokens`` (a list of _FakeCred). Returns the call counter."""
    calls = {"n": 0}

    class _DB:
        def generate_database_credential(self, request_id, instance_names):
            cred = tokens[min(calls["n"], len(tokens) - 1)]
            calls["n"] += 1
            return cred

    class _WC:
        def __init__(self, *a, **k):
            self.database = _DB()

    import databricks.sdk as sdk

    monkeypatch.setattr(sdk, "WorkspaceClient", _WC)
    return calls


# ── BLOCKER 2: SQL identifier injection ─────────────────────────────────────
@pytest.mark.parametrize("good", ["public", "app_serving_", "_x", "Tbl9", "a_b_c"])
def test_safe_identifier_accepts_valid(good):
    assert _safe_identifier(good, "schema") == good


@pytest.mark.parametrize(
    "bad",
    [
        '"; DROP TABLE x; --',
        "public; DROP",
        "a b",
        "1leading_digit",
        'has"quote',
        "",
        "with-dash",
        "sch.ema",
    ],
)
def test_safe_identifier_rejects_injection(bad):
    with pytest.raises(ValueError):
        _safe_identifier(bad, "schema")


def test_table_quotes_validated_identifiers():
    be = LakebaseBackend(_oauth_config())
    assert be._table("fleet_summary") == '"public"."app_serving_fleet_summary"'


def test_table_rejects_malicious_schema_env():
    be = LakebaseBackend(_oauth_config(lakebase_schema='public"; DROP TABLE x; --'))
    with pytest.raises(ValueError):
        be._table("fleet_summary")


def test_table_rejects_malicious_prefix_env():
    be = LakebaseBackend(_oauth_config(lakebase_table_prefix="x; DELETE FROM y; "))
    with pytest.raises(ValueError):
        be._table("fleet_summary")


# ── BLOCKER 1: token lifetime coupled to connection lifetime ─────────────────
def test_oauth_token_returns_token_and_expiry(monkeypatch):
    _patch_sdk(monkeypatch, [_FakeCred("tok-1")])
    be = LakebaseBackend(_oauth_config())
    token, expiry = be._oauth_token()
    assert token == "tok-1"
    # Fallback ~1h lifetime when the SDK reports no explicit expiration.
    assert expiry > 0


def test_oauth_token_memoized_until_near_expiry(monkeypatch):
    clock = {"t": 1000.0}
    monkeypatch.setattr(lb.time, "monotonic", lambda: clock["t"])
    calls = _patch_sdk(monkeypatch, [_FakeCred("tok-1"), _FakeCred("tok-2")])
    be = LakebaseBackend(_oauth_config())

    tok, _ = be._oauth_token()
    assert tok == "tok-1" and calls["n"] == 1

    # Still comfortably valid -> reused, no new mint.
    clock["t"] += 10 * 60
    tok, _ = be._oauth_token()
    assert tok == "tok-1" and calls["n"] == 1

    # Past (lifetime - margin) -> fresh mint.
    clock["t"] += lb._TOKEN_LIFETIME_FALLBACK_S
    tok, _ = be._oauth_token()
    assert tok == "tok-2" and calls["n"] == 2


def test_inject_token_stamps_expiry_on_connection(monkeypatch):
    _patch_sdk(monkeypatch, [_FakeCred("tok-1")])
    be = LakebaseBackend(_oauth_config())
    rec = _FakeConnRec()
    cparams: dict = {}
    be._inject_token(None, rec, [], cparams)
    assert cparams["password"] == "tok-1"
    assert rec.info["token_expiry"] == be._token_expiry


def test_checkout_rejects_connection_with_expired_token(monkeypatch):
    from sqlalchemy.exc import DisconnectionError

    clock = {"t": 1000.0}
    monkeypatch.setattr(lb.time, "monotonic", lambda: clock["t"])
    _patch_sdk(monkeypatch, [_FakeCred("tok-1")])
    be = LakebaseBackend(_oauth_config())

    rec = _FakeConnRec()
    be._inject_token(None, rec, [], {})  # stamps expiry at t=1000

    # Fresh connection: reuse allowed.
    be._reject_stale_token(object(), rec, None)

    # Advance past (expiry - margin): the connection's own token is now stale, so
    # checkout must invalidate it rather than hand back a connection whose token
    # is about to fail auth.
    clock["t"] = rec.info["token_expiry"] - lb._TOKEN_REFRESH_MARGIN_S + 1
    with pytest.raises(DisconnectionError):
        be._reject_stale_token(object(), rec, None)


def test_connection_cannot_outlive_its_token(monkeypatch):
    """End-to-end of the fix: a connection opened late in a token's life is
    retired by checkout before that token expires — it cannot be reused past the
    token it was opened with, regardless of the pool's recycle age."""
    clock = {"t": 0.0}
    monkeypatch.setattr(lb.time, "monotonic", lambda: clock["t"])
    _patch_sdk(monkeypatch, [_FakeCred("tok-1"), _FakeCred("tok-2")])
    be = LakebaseBackend(_oauth_config())

    # Open a connection near the end of tok-1's validity (e.g. minute ~50).
    clock["t"] = lb._TOKEN_LIFETIME_FALLBACK_S - lb._TOKEN_REFRESH_MARGIN_S - 60
    rec = _FakeConnRec()
    be._inject_token(None, rec, [], {})
    opened_expiry = rec.info["token_expiry"]

    # Some time later, still before that token expires but within the margin:
    # the old code would have happily reused this pooled connection; the guard
    # now refuses it.
    clock["t"] = opened_expiry - lb._TOKEN_REFRESH_MARGIN_S + 1
    from sqlalchemy.exc import DisconnectionError

    with pytest.raises(DisconnectionError):
        be._reject_stale_token(object(), rec, None)


def test_pool_recycle_within_token_lifetime():
    # Backstop must be strictly shorter than the (fallback) token lifetime.
    assert lb._POOL_RECYCLE_S < lb._TOKEN_LIFETIME_FALLBACK_S


# ── credential-lifetime parsing ──────────────────────────────────────────────
def test_credential_lifetime_uses_sdk_expiration():
    import datetime as dt

    exp = dt.datetime.now(dt.timezone.utc) + dt.timedelta(minutes=30)
    life = _credential_lifetime_s(_FakeCred("t", expiration_time=exp))
    assert 25 * 60 < life <= 30 * 60


def test_credential_lifetime_parses_iso_string():
    import datetime as dt

    exp = (dt.datetime.now(dt.timezone.utc) + dt.timedelta(minutes=45)).isoformat()
    life = _credential_lifetime_s(_FakeCred("t", expiration_time=exp))
    assert 40 * 60 < life <= 45 * 60


def test_credential_lifetime_falls_back_when_absent():
    life = _credential_lifetime_s(_FakeCred("t", expiration_time=None))
    assert life == lb._TOKEN_LIFETIME_FALLBACK_S


def test_credential_lifetime_clamps_past_expiry():
    import datetime as dt

    past = dt.datetime.now(dt.timezone.utc) - dt.timedelta(minutes=5)
    life = _credential_lifetime_s(_FakeCred("t", expiration_time=past))
    # Past expiry is ignored -> falls back rather than producing a negative life.
    assert life == lb._TOKEN_LIFETIME_FALLBACK_S


def test_appconfig_is_frozen():
    # Guard the assumption these tests rely on: config is immutable per run.
    with pytest.raises(dataclasses.FrozenInstanceError):
        _oauth_config().lakebase_schema = "x"  # type: ignore[misc]
