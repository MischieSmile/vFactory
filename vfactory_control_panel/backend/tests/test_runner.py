"""Tests for the bounded-concurrency + timeout-enforcing job runner.

Covers: fix: add job timeout enforcement and concurrency limiting (runner.py)

Two focused tests as specified:
  (a) A job whose subprocess exceeds its timeout ends with status='timeout'
      in the database, and the on_finished callback is NOT invoked.
  (b) With max_workers=2, the third launched job sits in the pending set
      while the first two run, and begins running only after a slot frees.

These tests spawn real `python3` subprocesses (via `time.sleep`) rather
than mocks — mocking subprocess.Popen would skip exactly the interesting
timeout/termination code paths.
"""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import pytest

# conftest.py handles sys.path for `app` imports.
from app import db as app_db
from app.config import settings
from app.jobs.runner import JobRunner
from app.models import Job


# ── Shared fixtures for this module ───────────────────────────────────


@pytest.fixture
def live_db(tmp_path, monkeypatch):
    """A real file-backed SQLite DB wired into `app.db` globals.

    Unlike the in-memory `db_session` fixture in conftest.py, this
    fixture uses `app.db.init_db()` so that the runner's internal
    `get_session()` calls (inside `_resolve_timeout` and
    `_mark_job_timed_out`) hit the same database. Required for any
    test that exercises the runner's DB-write paths.
    """
    db_file = tmp_path / "test_panel.db"
    monkeypatch.setattr(settings, "db_path", str(db_file))
    monkeypatch.setattr(app_db, "engine", None)
    monkeypatch.setattr(app_db, "SessionLocal", None)
    app_db.init_db()

    yield app_db.get_session

    # Teardown: dispose the engine so the tmpfile can be removed.
    if app_db.engine is not None:
        app_db.engine.dispose()


@pytest.fixture
def tmp_log_dir(tmp_path):
    d = tmp_path / "logs"
    d.mkdir()
    return d


# ── Test (a): timeout enforcement ─────────────────────────────────────


def test_timed_out_job_gets_timeout_status(live_db, tmp_log_dir, monkeypatch):
    """A long-running subprocess must be terminated at the timeout and
    its job row must land with status='timeout' (not 'failed') in the DB.

    Also verifies that `on_finished` is NOT called for timed-out jobs —
    the runner bypasses it so `job_service._on_finished`'s hard-coded
    "finished or failed" branch can't overwrite the timeout status.
    """
    # Tighten timing so the test runs in a couple of seconds, not minutes.
    monkeypatch.setattr(settings, "job_timeout_default", 1)  # 1s fallback
    monkeypatch.setattr(settings, "job_terminate_grace_seconds", 2)

    # Insert a Job row with a job_type that has no specific override,
    # so the runner falls through to the monkeypatched default (1s).
    session = live_db()
    job = Job(
        job_type="__test_unknown_type__",
        status="queued",
        command="python3 -c 'import time; time.sleep(60)'",
    )
    session.add(job)
    session.commit()
    session.refresh(job)
    job_id = job.id
    session.close()

    on_finished_called = threading.Event()

    def on_finished(jid, exit_code):
        on_finished_called.set()

    runner = JobRunner(max_workers=1)
    try:
        runner.launch(
            job_id=job_id,
            command=[sys.executable, "-c", "import time; time.sleep(60)"],
            log_path=str(tmp_log_dir / f"job_{job_id}.log"),
            on_finished=on_finished,
        )

        # Wait for the DB row to reach a terminal status. Budget: 1s
        # timeout + 2s grace + 2s slack ≈ 5s; use 10s for CI headroom.
        deadline = time.monotonic() + 10.0
        final_status = None
        while time.monotonic() < deadline:
            s = live_db()
            try:
                row = s.query(Job).filter(Job.id == job_id).first()
                if row and row.status not in ("queued", "running"):
                    final_status = row.status
                    break
            finally:
                s.close()
            time.sleep(0.05)

        assert final_status == "timeout", (
            f"expected status='timeout', got {final_status!r}"
        )

        # Verify the other terminal fields were written too.
        s = live_db()
        try:
            row = s.query(Job).filter(Job.id == job_id).first()
            assert row is not None
            assert row.finished_at is not None
            assert row.exit_code is not None
        finally:
            s.close()

        # on_finished must NOT have been invoked — otherwise the status
        # would have been overwritten to "failed" by job_service's
        # real callback. Give it a moment to catch a late call.
        time.sleep(0.2)
        assert not on_finished_called.is_set(), (
            "on_finished was invoked for a timed-out job — runner should bypass it"
        )

        # Log should contain the panel's TIMEOUT banner.
        log_contents = (tmp_log_dir / f"job_{job_id}.log").read_text()
        assert "TIMEOUT" in log_contents
    finally:
        runner.shutdown(timeout=5)


# ── Test (b): concurrency limiting ────────────────────────────────────


def test_third_job_queues_when_two_already_running(tmp_log_dir, monkeypatch):
    """With max_workers=2, the third launch must sit in the pending set
    until one of the first two exits. After cancelling the first job,
    the third must transition to active.
    """
    # Keep the sleeping subprocesses well away from the timeout path.
    monkeypatch.setattr(settings, "job_timeout_default", 120)
    monkeypatch.setattr(settings, "job_terminate_grace_seconds", 2)

    runner = JobRunner(max_workers=2)
    sleep_cmd = [sys.executable, "-c", "import time; time.sleep(30)"]

    try:
        runner.launch(job_id=1, command=sleep_cmd, log_path=str(tmp_log_dir / "1.log"))
        runner.launch(job_id=2, command=sleep_cmd, log_path=str(tmp_log_dir / "2.log"))
        runner.launch(job_id=3, command=sleep_cmd, log_path=str(tmp_log_dir / "3.log"))

        # Wait for jobs 1 and 2 to actually start running (not just be
        # pending). Budget: 5s — subprocess startup is sub-second.
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if {1, 2}.issubset(set(runner.active_job_ids())):
                break
            time.sleep(0.02)

        active = set(runner.active_job_ids())
        pending = set(runner.pending_job_ids())
        assert active == {1, 2}, f"expected {{1, 2}} active, got {active}"
        assert pending == {3}, f"expected {{3}} pending, got {pending}"
        assert not runner.is_running(3)
        assert runner.is_pending(3)

        # Free up a slot — cancel job 1. Job 3 should then pick up the
        # freed worker and transition pending -> active.
        assert runner.cancel(1) is True

        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            if 3 in set(runner.active_job_ids()):
                break
            time.sleep(0.02)

        active_after = set(runner.active_job_ids())
        pending_after = set(runner.pending_job_ids())
        assert 3 in active_after, (
            f"job 3 never started after cancel; active={active_after}"
        )
        assert pending_after == set(), (
            f"pending should be empty after job 3 promoted; got {pending_after}"
        )
    finally:
        runner.shutdown(timeout=5)
