"""Review service — stores and retrieves human verdict decisions."""
import datetime
from typing import List, Optional

from sqlalchemy.orm import Session

from ..models import Review, Job


def create_review(
    db: Session,
    job_id: int,
    verdict: str,
    reviewer: str = "operator",
    notes: Optional[str] = None,
    summary: Optional[str] = None,
) -> Review:
    review = Review(
        job_id=job_id,
        reviewer=reviewer,
        verdict=verdict,
        notes=notes,
        summary=summary,
    )
    db.add(review)

    # Stamp the job's review_status
    job = db.query(Job).filter(Job.id == job_id).first()
    if job:
        job.review_status = verdict

    db.commit()
    db.refresh(review)
    return review


def get_review_for_job(db: Session, job_id: int) -> Optional[Review]:
    return (
        db.query(Review)
        .filter(Review.job_id == job_id)
        .order_by(Review.created_at.desc())
        .first()
    )


def list_reviews(db: Session, limit: int = 50) -> List[Review]:
    return (
        db.query(Review)
        .order_by(Review.created_at.desc())
        .limit(limit)
        .all()
    )


def list_pending_review_jobs(db: Session, limit: int = 50) -> List[Job]:
    """Jobs that are finished but have no human review yet."""
    return (
        db.query(Job)
        .filter(Job.status == "finished", Job.review_status == "pending")
        .order_by(Job.finished_at.desc())
        .limit(limit)
        .all()
    )
