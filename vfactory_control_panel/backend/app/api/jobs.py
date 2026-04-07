from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from typing import Optional

from ..db import get_db
from ..services import job_service, character_service
from ..utils import serialize_job

router = APIRouter(prefix="/api/jobs", tags=["jobs"])


@router.get("")
def list_jobs(
    limit: int = 50,
    offset: int = 0,
    character_id: Optional[str] = None,
    job_type: Optional[str] = None,
    status: Optional[str] = None,
    db: Session = Depends(get_db),
):
    jobs = job_service.list_jobs(
        db, limit=limit, offset=offset, character_id=character_id, job_type=job_type, status=status
    )
    return [serialize_job(j) for j in jobs]


@router.get("/active")
def list_active_jobs(db: Session = Depends(get_db)):
    """Return all currently running/queued jobs, plus recently finished ones (last 5 min)."""
    import datetime
    from ..models import Job

    cutoff = datetime.datetime.now(datetime.UTC) - datetime.timedelta(minutes=5)
    jobs = (
        db.query(Job)
        .filter(
            (Job.status.in_(["queued", "running"])) |
            ((Job.status.in_(["finished", "failed"])) & (Job.finished_at >= cutoff))
        )
        .order_by(Job.created_at.desc())
        .limit(20)
        .all()
    )
    return [serialize_job(j) for j in jobs]


@router.get("/{job_id}")
def get_job(job_id: int, db: Session = Depends(get_db)):
    job = job_service.get_job(db, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return serialize_job(job)


@router.get("/{job_id}/logs")
def get_logs(job_id: int, db: Session = Depends(get_db)):
    job = job_service.get_job(db, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return {"job_id": job_id, "logs": job_service.get_job_logs(job.log_path)}


@router.post("/{job_id}/cancel")
def cancel_job(job_id: int, db: Session = Depends(get_db)):
    ok = job_service.cancel_job(db, job_id)
    return {"cancelled": ok}


@router.post("/clean-logs")
def clean_logs(db: Session = Depends(get_db)):
    """Delete log files for finished/failed/cancelled jobs."""
    result = job_service.clean_logs(db)
    return result


@router.post("/clean-old")
def clean_old_jobs(keep: int = 50, db: Session = Depends(get_db)):
    """Delete old completed job records, keeping the most recent `keep` jobs."""
    if keep < 0 or keep > 10000:
        raise HTTPException(status_code=400, detail="keep must be between 0 and 10000")
    result = job_service.clean_old_jobs(db, keep_last=keep)
    return result


@router.get("/{job_id}/artifacts")
def get_job_artifacts(job_id: int, db: Session = Depends(get_db)):
    """Scan the job's output_path for images, grouped by subdirectory."""
    job = job_service.get_job(db, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if not job.output_path:
        return {"job_id": job_id, "artifacts": [], "groups": {}, "count": 0}
    result = character_service.scan_dir_for_artifacts(job.output_path)
    result["job_id"] = job_id
    result["output_path"] = job.output_path
    return result
