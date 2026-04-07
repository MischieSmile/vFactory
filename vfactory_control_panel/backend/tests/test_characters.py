"""Tests for the cascade-delete fix in DELETE /api/characters/{id}.

Covers commit: "fix: cascade-delete orphan job/review rows on character delete"
"""
from __future__ import annotations

import pytest
import yaml
from fastapi import HTTPException

from app.api.characters import delete_character
from app.models import Job, Review


def _make_character(chars_dir, char_id: str) -> None:
    """Create a minimal valid character directory."""
    char_path = chars_dir / char_id
    char_path.mkdir()
    (char_path / "character.yaml").write_text(
        yaml.safe_dump({"description": f"test {char_id}", "pipeline_state": "init"})
    )


def test_delete_character_cascades_finished_jobs_and_reviews(db_session, tmp_chars_dir):
    """Finished/failed/cancelled jobs + their reviews must be removed."""
    char_id = "alice"
    _make_character(tmp_chars_dir, char_id)

    # Two completed jobs of different types, each with a review
    j1 = Job(
        job_type="stage1", character_id=char_id, status="finished",
        command="vfactory stage1 alice",
    )
    j2 = Job(
        job_type="stage2", character_id=char_id, status="failed",
        command="vfactory stage2 alice",
    )
    db_session.add_all([j1, j2])
    db_session.commit()

    db_session.add_all([
        Review(job_id=j1.id, verdict="promote"),
        Review(job_id=j2.id, verdict="reject"),
    ])
    db_session.commit()

    # Sanity: setup is what we expect
    assert db_session.query(Job).filter_by(character_id=char_id).count() == 2
    assert db_session.query(Review).count() == 2
    assert (tmp_chars_dir / char_id).exists()

    # Act
    result = delete_character(char_id, db=db_session)

    # Assert: API result reports correct counts
    assert result["deleted"] is True
    assert result["character_id"] == char_id
    assert result["deleted_jobs"] == 2
    assert result["deleted_reviews"] == 2

    # Assert: rows actually gone, no orphans
    assert db_session.query(Job).filter_by(character_id=char_id).count() == 0
    assert db_session.query(Review).count() == 0

    # Assert: filesystem cleaned up
    assert not (tmp_chars_dir / char_id).exists()


def test_delete_character_does_not_touch_other_characters(db_session, tmp_chars_dir):
    """Cascade must be scoped to the deleted character only."""
    _make_character(tmp_chars_dir, "alice")
    _make_character(tmp_chars_dir, "bob")

    alice_job = Job(
        job_type="stage1", character_id="alice", status="finished",
        command="x",
    )
    bob_job = Job(
        job_type="stage1", character_id="bob", status="finished",
        command="x",
    )
    db_session.add_all([alice_job, bob_job])
    db_session.commit()
    db_session.add(Review(job_id=bob_job.id, verdict="promote"))
    db_session.commit()

    delete_character("alice", db=db_session)

    # Bob is untouched
    assert db_session.query(Job).filter_by(character_id="bob").count() == 1
    assert db_session.query(Review).count() == 1
    assert (tmp_chars_dir / "bob").exists()
    assert not (tmp_chars_dir / "alice").exists()


def test_delete_character_blocked_when_job_running(db_session, tmp_chars_dir):
    """A running job must block deletion with 409 — nothing should change."""
    char_id = "busy"
    _make_character(tmp_chars_dir, char_id)
    db_session.add(Job(
        job_type="stage1", character_id=char_id, status="running",
        command="vfactory stage1 busy",
    ))
    db_session.commit()

    with pytest.raises(HTTPException) as excinfo:
        delete_character(char_id, db=db_session)

    assert excinfo.value.status_code == 409
    # Verify nothing was deleted
    assert db_session.query(Job).filter_by(character_id=char_id).count() == 1
    assert (tmp_chars_dir / char_id).exists()
