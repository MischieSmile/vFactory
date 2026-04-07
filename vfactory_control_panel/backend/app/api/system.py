import logging
from pathlib import Path

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from ..db import get_db
from ..services import system_service, job_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/system", tags=["system"])


@router.get("/status")
def get_status():
    return system_service.get_system_status(
        active_job_count=job_service.active_job_count()
    )


@router.get("/models")
def get_models():
    return {"checkpoints": system_service.get_checkpoint_inventory()}


@router.get("/generation-config")
def get_generation_config():
    return system_service.get_generation_config()


@router.post("/doctor/run")
def run_doctor(db: Session = Depends(get_db)):
    from ..config import settings as _s
    job = job_service.create_and_launch_job(
        db=db,
        job_type="doctor",
        character_id=None,
        command=[_s.vfactory_cmd, "doctor"],
    )
    return {"job_id": job.id, "status": job.status}


@router.get("/doctor/latest")
def get_doctor_latest(db: Session = Depends(get_db)):
    """Return latest doctor job with its parsed and raw log output."""
    from ..models import Job
    job = db.query(Job).filter(Job.job_type == "doctor").order_by(Job.id.desc()).first()
    if not job:
        return {"found": False, "job": None, "raw_output": None, "sections": []}

    raw_output = None
    if job.log_path:
        try:
            raw_output = Path(job.log_path).read_text(encoding="utf-8", errors="replace")
        except FileNotFoundError:
            # Log file was cleaned up or never written; fall through with raw_output=None.
            logger.warning("Doctor job %d log file missing: %s", job.id, job.log_path)
        except OSError as exc:
            # Permission/disk errors — log with traceback so operators can diagnose,
            # but still return a useful response (found=True, raw_output=None).
            logger.exception("Failed to read doctor log for job %d at %s: %s", job.id, job.log_path, exc)

    sections = system_service.parse_doctor_output(raw_output) if raw_output else []
    return {
        "found": True,
        "job": {
            "id": job.id,
            "status": job.status,
            "exit_code": job.exit_code,
            "started_at": str(job.started_at) if job.started_at else None,
            "finished_at": str(job.finished_at) if job.finished_at else None,
        },
        "raw_output": raw_output,
        "sections": sections,
    }
