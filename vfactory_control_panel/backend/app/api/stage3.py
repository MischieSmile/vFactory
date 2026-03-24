from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from ..db import get_db
from ..schemas import Stage3RunRequest, Stage3ScoreRequest, Stage3ExportRequest
from ..services import job_service, character_service
from ..config import settings

router = APIRouter(prefix="/api/stage3", tags=["stage3"])


@router.post("/run")
def run_stage3(body: Stage3RunRequest, db: Session = Depends(get_db)):
    cmd = [settings.vfactory_cmd, "run-dataset-expansion", body.character_id]
    if body.mini:
        cmd += ["--mini"]
    if body.max_samples:
        cmd += ["--max-samples", str(body.max_samples)]
    if body.profiles:
        cmd += ["--profiles", body.profiles]
    if body.preset:
        cmd += ["--preset", body.preset]
    if body.checkpoint:
        cmd += ["--checkpoint", body.checkpoint]

    output_path = str(
        settings.chars_path / body.character_id / "generated" / "dataset_expansion"
    )
    job = job_service.create_and_launch_job(
        db=db,
        job_type="stage3_expansion",
        character_id=body.character_id,
        command=cmd,
        output_path=output_path,
    )
    return {"job_id": job.id, "status": job.status, "command": job.command}


@router.post("/score")
def score_stage3(body: Stage3ScoreRequest, db: Session = Depends(get_db)):
    cmd = [settings.vfactory_cmd, "score", body.character_id]
    job = job_service.create_and_launch_job(
        db=db,
        job_type="stage3_score",
        character_id=body.character_id,
        command=cmd,
    )
    return {"job_id": job.id, "status": job.status, "command": job.command}


@router.post("/export")
def export_stage3(body: Stage3ExportRequest, db: Session = Depends(get_db)):
    cmd = [settings.vfactory_cmd, "export-dataset", body.character_id]
    output_path = str(settings.chars_path / body.character_id / "exported")
    job = job_service.create_and_launch_job(
        db=db,
        job_type="stage3_export",
        character_id=body.character_id,
        command=cmd,
        output_path=output_path,
    )
    return {"job_id": job.id, "status": job.status, "command": job.command}


@router.get("/results/{character_id}")
def get_results(character_id: str):
    expansion = character_service.list_artifacts(character_id, "stage3")
    exported = character_service.list_artifacts(character_id, "exported")
    return {
        "character_id": character_id,
        "expansion": {"count": len(expansion), "paths": expansion},
        "exported": {"count": len(exported), "paths": exported},
    }
