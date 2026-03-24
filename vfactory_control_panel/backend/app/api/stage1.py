from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

from ..db import get_db
from ..schemas import Stage1RunRequest
from ..services import job_service, character_service
from ..config import settings

router = APIRouter(prefix="/api/stage1", tags=["stage1"])


class SelectMasterRequest(BaseModel):
    character_id: str
    filename: str  # basename of the candidate image file


@router.post("/run")
def run_stage1(body: Stage1RunRequest, db: Session = Depends(get_db)):
    cmd = [settings.vfactory_cmd, "run-master-discovery", body.character_id]
    if body.count:
        cmd += ["--count", str(body.count)]
    if body.shortlist_count:
        cmd += ["--shortlist-count", str(body.shortlist_count)]
    if body.backend:
        cmd += ["--backend", body.backend]
    if body.mode:
        cmd += ["--mode", body.mode]
    if body.checkpoint:
        cmd += ["--checkpoint", body.checkpoint]
    if body.seed:
        cmd += ["--seed", str(body.seed)]
    if body.mini:
        cmd += ["--mini"]
    if body.with_preview:
        cmd += ["--with-preview"]

    output_path = str(
        settings.chars_path / body.character_id / "generated" / "master_face_candidates"
    )
    job = job_service.create_and_launch_job(
        db=db,
        job_type="stage1_discovery",
        character_id=body.character_id,
        command=cmd,
        output_path=output_path,
    )
    return {"job_id": job.id, "status": job.status, "command": job.command}


@router.post("/select-master")
def select_master(body: SelectMasterRequest):
    """Select the master face directly (supports both mini and full candidate dirs)."""
    ok, err = character_service.select_master_face(body.character_id, body.filename)
    if not ok:
        raise HTTPException(status_code=400, detail=err)
    return {"success": True, "character_id": body.character_id, "filename": body.filename}


@router.get("/candidates/{character_id}")
def get_candidates(character_id: str):
    """Return Stage 1 candidates enriched with manifest metadata."""
    candidates = character_service.list_stage1_candidates(character_id)
    # Try full manifest first, fall back to mini
    manifest = character_service.get_stage1_manifest(character_id, mini=False)
    if not manifest:
        manifest = character_service.get_stage1_manifest(character_id, mini=True)
    master = character_service.get_master_face(character_id)
    return {
        "character_id": character_id,
        "count": len(candidates),
        "candidates": candidates,
        "master_face": master,
        "manifest_summary": {
            "discovery_mode": manifest.get("discovery_mode") if manifest else None,
            "effective_checkpoint": manifest.get("effective_checkpoint") if manifest else None,
            "discovery_backend": manifest.get("discovery_backend") if manifest else None,
            "generated_at": manifest.get("generated_at") if manifest else None,
        } if manifest else None,
    }


@router.get("/results/{character_id}")
def get_results(character_id: str):
    """Legacy endpoint — returns enriched artifact list."""
    candidates = character_service.list_artifacts_enriched(character_id, "stage1")
    master = character_service.get_master_face(character_id)
    return {
        "character_id": character_id,
        "count": len(candidates),
        "artifacts": candidates,
        "master_face": master,
    }
