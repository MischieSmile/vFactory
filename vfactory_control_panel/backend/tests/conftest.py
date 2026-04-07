"""Shared pytest fixtures for backend tests.

These tests target the three correctness fixes shipped together:
- delete cascade for jobs/reviews when a character is removed
- log truncation that preserves both head and tail
- atomic YAML writes in character_service

Fixtures are deliberately small — there is no global app/client fixture
because each fix can be exercised against a single function or route.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

# Make the `app` package importable regardless of where pytest is invoked from.
# Without this, `from app.models import ...` would fail when running
# `pytest tests/` from the repo root.
_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from app.models import Base  # noqa: E402  (sys.path tweak above)


@pytest.fixture
def db_session():
    """Fresh in-memory SQLite session per test, with the full schema applied."""
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine, expire_on_commit=False)
    session = Session()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


@pytest.fixture
def live_db(tmp_path, monkeypatch):
    """A real file-backed SQLite DB wired into ``app.db`` globals.

    Unlike the in-memory ``db_session`` fixture above, this fixture
    calls ``app.db.init_db()`` so that code paths which open their own
    sessions via ``get_session()`` — the runner's timeout/started
    callbacks, and ``job_service._on_finished`` — hit the same
    database as the test's own queries.

    Yields the ``get_session`` callable for the test to spin up its
    own sessions. At teardown, the engine is disposed so the tmp
    SQLite file can be removed.
    """
    from app import db as app_db
    from app.config import settings

    db_file = tmp_path / "test_panel.db"
    monkeypatch.setattr(settings, "db_path", str(db_file))
    monkeypatch.setattr(app_db, "engine", None)
    monkeypatch.setattr(app_db, "SessionLocal", None)
    app_db.init_db()

    yield app_db.get_session

    if app_db.engine is not None:
        app_db.engine.dispose()


@pytest.fixture
def tmp_chars_dir(tmp_path, monkeypatch):
    """Point `settings.characters_dir` at an empty temp directory.

    Tests that touch character_service or the characters API need an
    isolated filesystem location so they don't read or mutate the real
    runtime characters/ folder.
    """
    chars = tmp_path / "characters"
    chars.mkdir()
    from app.config import settings

    monkeypatch.setattr(settings, "characters_dir", str(chars))
    return chars
