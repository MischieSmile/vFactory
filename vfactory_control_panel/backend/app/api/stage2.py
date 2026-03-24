from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from ..db import get_db
from ..schemas import Stage2RunRequest, Stage2CompareRequest
from ..services import job_service, character_service
from ..config import settings

router = APIRouter(prefix="/api/stage2", tags=["stage2"])


@router.post("/run")
def run_stage2(body: Stage2RunRequest, db: Session = Depends(get_db)):
    cmd = [settings.vfactory_cmd, "build-identity-pack", body.character_id]
    output_path = str(
        settings.chars_path / body.character_id / "generated" / "identity_pack"
    )
    job = job_service.create_and_launch_job(
        db=db,
        job_type="stage2_identity",
        character_id=body.character_id,
        command=cmd,
        output_path=output_path,
    )
    return {"job_id": job.id, "status": job.status, "command": job.command}


@router.post("/compare")
def compare_stage2(body: Stage2CompareRequest, db: Session = Depends(get_db)):
    cmd = [settings.vfactory_cmd, "compare-identity-backends", body.character_id]
    if body.backends:
        cmd += ["--backends", body.backends]
    if body.angles:
        cmd += ["--angles", body.angles]
    output_path = str(
        settings.chars_path / body.character_id / "generated" / "identity_pack_compare"
    )
    job = job_service.create_and_launch_job(
        db=db,
        job_type="stage2_compare",
        character_id=body.character_id,
        command=cmd,
        output_path=output_path,
    )
    return {"job_id": job.id, "status": job.status, "command": job.command}


@router.get("/results/{character_id}")
def get_results(character_id: str):
    canonical = character_service.list_artifacts(character_id, "stage2")
    compare = character_service.list_artifacts(character_id, "stage2_compare")
    return {
        "character_id": character_id,
        "canonical": {"count": len(canonical), "paths": canonical},
        "compare": {"count": len(compare), "paths": compare},
    }
