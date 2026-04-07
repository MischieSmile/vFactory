"""Tests for job_service — log truncation and the cancelled/failed race fix.

Covers commits:
- "fix: preserve early log output with truncation marker"
- "fix: replace utcnow deprecations and fix cancelled/failed race"
"""
from __future__ import annotations

import datetime

from app.models import Job
from app.services import job_service


def test_small_log_returned_verbatim(tmp_path):
    log = tmp_path / "small.log"
    log.write_text("hello\nworld\n")

    assert job_service.get_job_logs(str(log)) == "hello\nworld\n"


def test_large_log_preserves_both_head_and_tail(tmp_path):
    """The whole point of the fix: early output must NOT be silently dropped."""
    log = tmp_path / "big.log"
    head_marker = "STARTUP_ERROR: failed to load model checkpoint\n"
    tail_marker = "FINAL_STATUS: done\n"
    middle = "x" * 200_000  # forces truncation well past the 48 KB window
    log.write_text(head_marker + middle + tail_marker)

    out = job_service.get_job_logs(str(log))

    # Both ends visible
    assert head_marker.strip() in out, "early output (head) was lost"
    assert tail_marker.strip() in out, "recent output (tail) was lost"

    # Truncation is explicit, not silent
    assert "truncated" in out
    assert "bytes from middle" in out

    # Response stays bounded so it doesn't blow up the API payload
    assert len(out) < 60_000, f"truncated response too large: {len(out)} bytes"


def test_log_just_under_window_returned_whole(tmp_path):
    """A log near but under the truncation threshold should not be windowed."""
    log = tmp_path / "medium.log"
    body = "L\n" * 20_000  # 40 KB, below the 48 KB window
    log.write_text(body)

    out = job_service.get_job_logs(str(log))
    assert out == body
    assert "truncated" not in out


def test_missing_log_path_returns_friendly_message():
    out = job_service.get_job_logs("/nonexistent/no.log")
    assert "Log file not found" in out


def test_none_log_path_returns_friendly_message():
    out = job_service.get_job_logs(None)
    assert "No log path recorded" in out


# ── Cancelled/failed race ─────────────────────────────────────────────


def test_on_finished_does_not_overwrite_cancelled_status(live_db):
    """A cancelled job must not get clobbered by _on_finished.

    Scenario: user cancels a running job. `cancel_job()` synchronously
    sets `status="cancelled"` and sends SIGTERM. Moments later the
    runner's `proc.wait()` returns with a non-zero exit code and fires
    `_on_finished(jid, exit_code=1)`. Before the fix, that callback
    unconditionally wrote `status="failed"`, clobbering the cancel.
    """
    session = live_db()
    job = Job(
        job_type="stage1_discovery",
        character_id="alice",
        status="cancelled",
        command="python3 -c sleep",
        finished_at=datetime.datetime.now(datetime.UTC),
    )
    session.add(job)
    session.commit()
    session.refresh(job)
    job_id = job.id
    session.close()

    # Simulate the runner firing on_finished AFTER the user cancelled.
    job_service._on_finished(job_id, exit_code=1)

    # Status must still be 'cancelled', not 'failed'.
    session = live_db()
    try:
        row = session.query(Job).filter(Job.id == job_id).first()
        assert row is not None
        assert row.status == "cancelled", (
            f"expected 'cancelled', got {row.status!r} — the race fix regressed"
        )
        # exit_code and finished_at are still updated — only status is
        # preserved from the cancellation.
        assert row.exit_code == 1
    finally:
        session.close()
