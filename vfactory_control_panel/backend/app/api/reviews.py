from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from ..db import get_db
from ..schemas import ReviewCreate, ReviewOut
from ..services import review_service
from ..utils import serialize_review

router = APIRouter(prefix="/api/reviews", tags=["reviews"])


@router.get("")
def list_reviews(limit: int = 50, db: Session = Depends(get_db)):
    reviews = review_service.list_reviews(db, limit=limit)
    return [serialize_review(r) for r in reviews]


@router.get("/pending-jobs")
def pending_review_jobs(db: Session = Depends(get_db)):
    jobs = review_service.list_pending_review_jobs(db)
    return [
        {
            "id": j.id,
            "job_type": j.job_type,
            "character_id": j.character_id,
            "status": j.status,
            "command": j.command,
            "finished_at": j.finished_at.isoformat() if j.finished_at else None,
            "review_status": j.review_status,
            "output_path": j.output_path,
            "log_path": j.log_path,
        }
        for j in jobs
    ]


@router.get("/{job_id}")
def get_review(job_id: int, db: Session = Depends(get_db)):
    review = review_service.get_review_for_job(db, job_id)
    if not review:
        raise HTTPException(status_code=404, detail="No review found for this job")
    return serialize_review(review)


@router.post("")
def submit_review(body: ReviewCreate, db: Session = Depends(get_db)):
    review = review_service.create_review(
        db=db,
        job_id=body.job_id,
        verdict=body.verdict,
        reviewer=body.reviewer,
        notes=body.notes,
        summary=body.summary,
    )
    return serialize_review(review)


@router.post("/{job_id}/decision")
def submit_decision(job_id: int, body: ReviewCreate, db: Session = Depends(get_db)):
    body.job_id = job_id
    review = review_service.create_review(
        db=db,
        job_id=job_id,
        verdict=body.verdict,
        reviewer=body.reviewer,
        notes=body.notes,
        summary=body.summary,
    )
    return serialize_review(review)
