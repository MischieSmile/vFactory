from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker, Session
from typing import Generator
from .models import Base
from .config import settings
import pathlib
import logging

logger = logging.getLogger(__name__)

engine = None
SessionLocal = None


def init_db() -> None:
    global engine, SessionLocal
    db_path = pathlib.Path(settings.db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(
        f"sqlite:///{db_path}",
        connect_args={"check_same_thread": False, "timeout": 30},
        pool_pre_ping=True,
    )

    # Enable WAL mode for safe concurrent reads/writes from multiple threads
    @event.listens_for(engine, "connect")
    def _set_sqlite_pragma(dbapi_conn, connection_record):
        cursor = dbapi_conn.cursor()
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    logger.info("Database initialized at %s (WAL mode)", db_path)


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency — yields a DB session."""
    if SessionLocal is None:
        raise RuntimeError("DB not initialized — call init_db() at startup")
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def get_session() -> Session:
    """Return a new session for use outside request context (background threads)."""
    if SessionLocal is None:
        raise RuntimeError("DB not initialized")
    return SessionLocal()
