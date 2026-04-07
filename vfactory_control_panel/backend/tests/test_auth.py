"""Tests for HTTP Basic authentication on /api/* routes.

Covers: feat: add HTTP Basic auth and localhost-only bind (Option A+B)

The four specified cases:
  1. GET /api/characters without credentials -> 401
  2. GET /api/characters with correct credentials -> 200
  3. GET /api/characters with wrong credentials -> 401
  4. GET /health without credentials -> 200

The fixture creates a single TestClient for the whole module (the
FastAPI `app` is a module-level singleton — creating one TestClient per
test would re-run lifespan startup and accumulate static file mounts).
Per-test monkeypatching of `settings.panel_username` / `panel_password`
still works because the `get_current_user` dependency reads them at
request time, not at import time.
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

# conftest.py takes care of sys.path so `app` imports work.
from app import db as app_db
from app.config import settings


# ── Module-scoped TestClient ──────────────────────────────────────────


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    """One TestClient per module, backed by isolated tmp dirs.

    Uses `pytest.MonkeyPatch` manually (rather than the function-scoped
    `monkeypatch` fixture) because this fixture is module-scoped.
    """
    tmp = tmp_path_factory.mktemp("auth_test")
    chars_dir = tmp / "characters"
    chars_dir.mkdir()
    logs_dir = tmp / "logs"
    logs_dir.mkdir()
    db_file = tmp / "panel.db"

    mp = pytest.MonkeyPatch()
    mp.setattr(settings, "db_path", str(db_file))
    mp.setattr(settings, "characters_dir", str(chars_dir))
    mp.setattr(settings, "panel_logs_dir", str(logs_dir))
    # Make sure init_db rebinds to the tmpfile on lifespan startup.
    mp.setattr(app_db, "engine", None)
    mp.setattr(app_db, "SessionLocal", None)

    # Import `app` AFTER settings are patched so the static mount
    # in the lifespan points at the tmp characters dir.
    from app.main import app

    with TestClient(app) as c:
        yield c

    mp.undo()


# ── The four required cases ───────────────────────────────────────────


def test_characters_without_credentials_returns_401(client, monkeypatch):
    """With auth enabled, an unauthenticated request is rejected."""
    monkeypatch.setattr(settings, "panel_username", "admin")
    monkeypatch.setattr(settings, "panel_password", "s3cret")

    response = client.get("/api/characters")

    assert response.status_code == 401
    # Browser needs this header to prompt for credentials.
    assert "Basic" in response.headers.get("www-authenticate", "")


def test_characters_with_correct_credentials_returns_200(client, monkeypatch):
    """Correct credentials pass the auth check."""
    monkeypatch.setattr(settings, "panel_username", "admin")
    monkeypatch.setattr(settings, "panel_password", "s3cret")

    response = client.get("/api/characters", auth=("admin", "s3cret"))

    assert response.status_code == 200
    # list_characters() returns [] against an empty tmp characters dir.
    assert response.json() == []


def test_characters_with_wrong_credentials_returns_401(client, monkeypatch):
    """Wrong password is rejected with a fresh 401 + WWW-Authenticate."""
    monkeypatch.setattr(settings, "panel_username", "admin")
    monkeypatch.setattr(settings, "panel_password", "s3cret")

    response = client.get("/api/characters", auth=("admin", "wrong-password"))

    assert response.status_code == 401
    assert "Basic" in response.headers.get("www-authenticate", "")


def test_health_without_credentials_returns_200(client, monkeypatch):
    """Health endpoint is intentionally open — external monitors need it."""
    monkeypatch.setattr(settings, "panel_username", "admin")
    monkeypatch.setattr(settings, "panel_password", "s3cret")

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_dev_mode_allows_all_when_username_unset(client, monkeypatch):
    """Dev-mode off switch: PANEL_USERNAME unset -> auth is skipped.

    Protected /api/* routes must answer without any credentials at all.
    This is the behaviour that keeps local development frictionless.
    """
    monkeypatch.setattr(settings, "panel_username", None)
    monkeypatch.setattr(settings, "panel_password", None)

    response = client.get("/api/characters")

    assert response.status_code == 200
    assert response.json() == []
