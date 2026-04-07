import re
import subprocess

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session
from typing import Optional

from ..db import get_db
from ..config import settings
from ..schemas import CharacterCreate, CharacterUpdate
from ..services import character_service
from ..utils import build_job_env

router = APIRouter(prefix="/api/characters", tags=["characters"])

# Valid character ID: lowercase alphanumeric, underscores, hyphens
_CHAR_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")


@router.post("")
def create_character(body: CharacterCreate):
    """Create a new character via vfactory init-character."""
    char_id = body.char_id.strip()
    if not _CHAR_ID_RE.match(char_id):
        raise HTTPException(
            status_code=400,
            detail="Invalid character ID. Use alphanumeric, hyphens, underscores (1-64 chars, must start with a letter or digit).",
        )

    # Check if already exists
    chars_path = settings.chars_path / char_id
    if chars_path.exists():
        raise HTTPException(status_code=409, detail=f"Character '{char_id}' already exists.")

    # Build command
    cmd = [settings.vfactory_cmd, "init-character", char_id]
    if body.description:
        cmd += ["--description", body.description]
    if body.trigger_token:
        cmd += ["--trigger", body.trigger_token]

    # Build env with venv on PATH (same as operations)
    env = build_job_env()

    # Run synchronously (init-character is fast, < 2s)
    try:
        result = subprocess.run(
            cmd,
            cwd=str(settings.runtime_path),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except subprocess.TimeoutExpired:
        raise HTTPException(status_code=504, detail="Character init timed out.")
    except FileNotFoundError:
        raise HTTPException(status_code=500, detail=f"vfactory command not found: {settings.vfactory_cmd}")

    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip() or "Unknown error"
        raise HTTPException(status_code=500, detail=f"init-character failed: {detail}")

    # Return the newly created character
    char = character_service.get_character(char_id)
    if not char:
        # Fallback if config parsing fails
        return {"id": char_id, "status": "created", "output": result.stdout.strip()}
    return char


@router.get("")
def list_characters():
    return character_service.list_characters()


@router.get("/{char_id}")
def get_character(char_id: str):
    char = character_service.get_character(char_id)
    if not char:
        raise HTTPException(status_code=404, detail=f"Character '{char_id}' not found")
    return char


@router.patch("/{char_id}")
def update_character(char_id: str, body: CharacterUpdate):
    updates = body.model_dump(exclude_none=True)
    char = character_service.update_character(char_id, updates)
    if not char:
        raise HTTPException(status_code=404, detail=f"Character '{char_id}' not found")
    return char


@router.delete("/{char_id}")
def delete_character(char_id: str, db: Session = Depends(get_db)):
    """Delete a character, cascade-delete its job history, and remove its directory."""
    # Block if any jobs are still running for this character.
    from ..models import Job, Review
    running = (
        db.query(Job)
        .filter(Job.character_id == char_id, Job.status.in_(["queued", "running"]))
        .count()
    )
    if running > 0:
        raise HTTPException(
            status_code=409,
            detail=f"Cannot delete '{char_id}': {running} job(s) still running. Cancel them first.",
        )

    # Cascade-delete historical jobs + their reviews so no orphan rows remain.
    # Matches the pattern used by job_service.clean_old_jobs (reviews → jobs).
    # Log files are left on disk; job_service.clean_logs() can sweep them later.
    old_jobs = db.query(Job).filter(Job.character_id == char_id).all()
    deleted_jobs = 0
    deleted_reviews = 0
    for job in old_jobs:
        deleted_reviews += (
            db.query(Review).filter(Review.job_id == job.id).delete(synchronize_session=False)
        )
        db.delete(job)
        deleted_jobs += 1
    db.commit()

    ok, err = character_service.delete_character(char_id)
    if not ok:
        # DB rows already removed; surface the filesystem error but don't roll back
        # the cascade — the character is gone from the operator's perspective.
        raise HTTPException(status_code=400, detail=err)
    return {
        "deleted": True,
        "character_id": char_id,
        "deleted_jobs": deleted_jobs,
        "deleted_reviews": deleted_reviews,
    }


@router.get("/{char_id}/master-face")
def get_master_face(char_id: str):
    master = character_service.get_master_face(char_id)
    if not master:
        return {"character_id": char_id, "master_face": None}
    return {"character_id": char_id, "master_face": master}


@router.get("/{char_id}/artifacts/{stage}")
def get_artifacts(char_id: str, stage: str):
    artifacts = character_service.list_artifacts_enriched(char_id, stage)
    return {"stage": stage, "character_id": char_id, "count": len(artifacts), "artifacts": artifacts}


@router.get("/{char_id}/config/raw")
def get_char_config_raw(char_id: str):
    content = character_service.read_char_config_raw(char_id)
    if content is None:
        raise HTTPException(status_code=404, detail=f"Character '{char_id}' config not found")
    return {"character_id": char_id, "content": content}


class CharConfigRawUpdate(BaseModel):
    content: str


@router.put("/{char_id}/config/raw")
def put_char_config_raw(char_id: str, body: CharConfigRawUpdate):
    ok, err = character_service.write_char_config_raw(char_id, body.content)
    if not ok:
        raise HTTPException(status_code=400, detail=err)
    return {"success": True, "character_id": char_id}
