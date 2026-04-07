"""Tests for the log truncation fix in job_service.get_job_logs.

Covers commit: "fix: preserve early log output with truncation marker"
"""
from __future__ import annotations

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
