from sqlalchemy import Column, ForeignKey, Index, Integer, String, DateTime, Text
from sqlalchemy.orm import DeclarativeBase
import datetime


class Base(DeclarativeBase):
    pass


class Job(Base):
    __tablename__ = "jobs"
    __table_args__ = (
        Index("idx_job_type", "job_type"),
        Index("idx_job_character_id", "character_id"),
        Index("idx_job_status", "status"),
        Index("idx_job_status_review", "status", "review_status"),
    )

    id = Column(Integer, primary_key=True, index=True)
    job_type = Column(String(64), nullable=False)
    character_id = Column(String(128), nullable=True)
    status = Column(String(32), default="queued")
    command = Column(Text, nullable=False)
    created_at = Column(DateTime, default=lambda: datetime.datetime.now(datetime.UTC))
    started_at = Column(DateTime, nullable=True)
    finished_at = Column(DateTime, nullable=True)
    log_path = Column(String(512), nullable=True)
    output_path = Column(String(512), nullable=True)
    review_status = Column(String(32), default="pending")
    pid = Column(Integer, nullable=True)
    exit_code = Column(Integer, nullable=True)


class Review(Base):
    __tablename__ = "reviews"
    __table_args__ = (
        Index("idx_review_job_id", "job_id"),
    )

    id = Column(Integer, primary_key=True, index=True)
    job_id = Column(Integer, ForeignKey("jobs.id"), nullable=False)
    reviewer = Column(String(64), default="operator")
    verdict = Column(String(32), nullable=False)
    notes = Column(Text, nullable=True)
    summary = Column(Text, nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.datetime.now(datetime.UTC))


class SavedPreset(Base):
    __tablename__ = "saved_presets"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(128), nullable=False)
    stage = Column(String(32), nullable=False)
    payload_json = Column(Text, nullable=False)
    created_at = Column(DateTime, default=lambda: datetime.datetime.now(datetime.UTC))


class SystemSetting(Base):
    __tablename__ = "system_settings"

    key = Column(String(128), primary_key=True)
    value = Column(Text, nullable=True)
    updated_at = Column(
        DateTime,
        default=lambda: datetime.datetime.now(datetime.UTC),
        onupdate=lambda: datetime.datetime.now(datetime.UTC),
    )
