"""Job service — creates, launches, and tracks pipeline jobs."""
import datetime
import logging
from pathlib import Path
from typing import List, Optional

from sqlalchemy.orm import Session

from ..models import Job
from ..config import settings
from ..jobs.runner import job_runner

logger = logging.getLogger(__name__)


def get_job(db: Session, job_id: int) -> Optional[Job]:
    return db.query(Job).filter(Job.id == job_id).first()


def list_jobs(
    db: Session,
    limit: int = 50,
    offset: int = 0,
    character_id: Optional[str] = None,
    job_type: Optional[str] = None,
    status: Optional[str] = None,
) -> List[Job]:
    q = db.query(Job).order_by(Job.created_at.desc())
    if character_id:
        q = q.filter(Job.character_id == character_id)
    if job_type:
        q = q.filter(Job.job_type == job_type)
    if status:
        q = q.filter(Job.status == status)
    return q.offset(offset).limit(limit).all()


def _on_started(jid: int, pid: int) -> None:
    """Runner callback — stamp a job as 'running' with start time + pid.

    Extracted to module scope (from a closure inside create_and_launch_job)
    so tests can call it directly. The callback uses no closure state.
    """
    try:
        from ..db import get_session
        s = get_session()
        try:
            j = s.query(Job).filter(Job.id == jid).first()
            if j:
                j.status = "running"
                j.started_at = datetime.datetime.now(datetime.UTC)
                j.pid = pid
                s.commit()
        except Exception:
            logger.error("Failed to update job %d to running", jid, exc_info=True)
            s.rollback()
        finally:
            s.close()
    except Exception:
        logger.error("Failed to get DB session for job %d start callback", jid, exc_info=True)


def _on_finished(jid: int, exit_code: int) -> None:
    """Runner callback — stamp a job as finished/failed with its exit code.

    Does NOT overwrite a manual cancellation: if cancel_job() has already
    set status='cancelled' before the subprocess actually exited (the
    common case — cancel updates the DB synchronously, then the runner's
    proc.wait() returns with a non-zero exit code a moment later), we
    preserve the 'cancelled' status and only write finished_at/exit_code.
    """
    try:
        from ..db import get_session
        s = get_session()
        try:
            j = s.query(Job).filter(Job.id == jid).first()
            if j:
                # Preserve manual cancellation — see docstring.
                if j.status != "cancelled":
                    j.status = "finished" if exit_code == 0 else "failed"
                j.finished_at = datetime.datetime.now(datetime.UTC)
                j.exit_code = exit_code
                s.commit()
        except Exception:
            logger.error("Failed to update job %d to finished (exit=%d)", jid, exit_code, exc_info=True)
            s.rollback()
        finally:
            s.close()
    except Exception:
        logger.error("Failed to get DB session for job %d finish callback", jid, exc_info=True)


def create_and_launch_job(
    db: Session,
    job_type: str,
    character_id: Optional[str],
    command: List[str],
    output_path: Optional[str] = None,
    cwd: Optional[str] = None,
    env: Optional[dict] = None,
) -> Job:
    job = Job(
        job_type=job_type,
        character_id=character_id,
        status="queued",
        command=" ".join(command),
        output_path=output_path,
    )
    db.add(job)
    db.commit()
    db.refresh(job)

    logs_dir = settings.logs_path
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = str(logs_dir / f"job_{job.id}.log")

    job.log_path = log_path
    db.commit()

    job_runner.launch(
        job_id=job.id,
        command=command,
        log_path=log_path,
        cwd=cwd or str(settings.runtime_path),
        env=env,
        on_started=_on_started,
        on_finished=_on_finished,
    )

    return job


_LOG_HEAD_BYTES = 20_000
_LOG_TAIL_BYTES = 28_000
_LOG_MAX_BYTES = _LOG_HEAD_BYTES + _LOG_TAIL_BYTES  # 48 KB window


def get_job_logs(log_path: Optional[str]) -> str:
    if not log_path:
        return "No log path recorded for this job."
    p = Path(log_path)
    if not p.exists():
        return "Log file not found (job may be queued or log was cleaned up)."
    try:
        text = p.read_text(errors="replace")
        # Preserve BOTH early output (first _LOG_HEAD_BYTES) and recent output
        # (last _LOG_TAIL_BYTES) so initial startup errors aren't silently
        # dropped on long-running jobs. An explicit marker shows how much was omitted.
        if len(text) > _LOG_MAX_BYTES:
            omitted = len(text) - _LOG_HEAD_BYTES - _LOG_TAIL_BYTES
            return (
                text[:_LOG_HEAD_BYTES]
                + f"\n\n... [truncated {omitted:,} bytes from middle] ...\n\n"
                + text[-_LOG_TAIL_BYTES:]
            )
        return text
    except Exception as exc:
        return f"Could not read log: {exc}"


def cancel_job(db: Session, job_id: int) -> bool:
    job_runner.cancel(job_id)
    rows = db.query(Job).filter(
        Job.id == job_id,
        Job.status.in_(["queued", "running"]),
    ).update(
        {"status": "cancelled", "finished_at": datetime.datetime.now(datetime.UTC)},
        synchronize_session="fetch",
    )
    db.commit()
    return rows > 0


def active_job_count() -> int:
    return len(job_runner.active_job_ids())


def clean_logs(db: Session, finished_only: bool = True) -> dict:
    """Delete log files for completed/failed/cancelled jobs + orphaned log files."""
    statuses = ["finished", "failed", "cancelled"] if finished_only else ["finished", "failed", "cancelled", "queued"]
    deleted = 0
    skipped = 0

    # 1. Clean logs referenced in DB records
    jobs_with_logs = db.query(Job).filter(Job.status.in_(statuses), Job.log_path.isnot(None)).all()
    for job in jobs_with_logs:
        p = Path(job.log_path)
        if p.exists():
            try:
                p.unlink()
                deleted += 1
            except Exception:
                skipped += 1
        job.log_path = None
    db.commit()

    # 2. Scan logs directory for orphaned files (log files whose jobs are done or missing)
    logs_dir = settings.logs_path
    if logs_dir.exists():
        # Collect IDs of active jobs (queued/running) so we don't delete their logs
        active_ids = set()
        for job in db.query(Job).filter(Job.status.in_(["queued", "running"])).all():
            active_ids.add(job.id)
            if job.log_path:
                active_ids.add(job.id)

        for log_file in logs_dir.glob("job_*.log"):
            # Extract job ID from filename like job_42.log
            try:
                job_id = int(log_file.stem.split("_", 1)[1])
            except (ValueError, IndexError):
                continue
            if job_id in active_ids:
                continue
            try:
                log_file.unlink()
                deleted += 1
            except Exception:
                skipped += 1

    return {"deleted": deleted, "skipped": skipped}


def clean_old_jobs(db: Session, keep_last: int = 0) -> dict:
    """Delete old finished/failed/cancelled job records (and their logs + reviews)."""
    from ..models import Review
    statuses = ["finished", "failed", "cancelled"]
    # Keep the most recent `keep_last` completed jobs
    q = db.query(Job).filter(Job.status.in_(statuses))
    if keep_last > 0:
        recent_ids = [
            j.id for j in
            db.query(Job.id)
            .filter(Job.status.in_(statuses))
            .order_by(Job.created_at.desc())
            .limit(keep_last)
            .all()
        ]
        if recent_ids:
            q = q.filter(~Job.id.in_(recent_ids))
    old_jobs = q.all()
    deleted_jobs = 0
    deleted_logs = 0
    deleted_reviews = 0
    for job in old_jobs:
        # Delete log file
        if job.log_path:
            p = Path(job.log_path)
            if p.exists():
                try:
                    p.unlink()
                    deleted_logs += 1
                except Exception:
                    pass
        # Delete associated reviews
        revs = db.query(Review).filter(Review.job_id == job.id).delete()
        deleted_reviews += revs
        db.delete(job)
        deleted_jobs += 1
    db.commit()
    return {"deleted_jobs": deleted_jobs, "deleted_logs": deleted_logs, "deleted_reviews": deleted_reviews}
