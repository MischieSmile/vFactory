"""vFactory Control Panel — FastAPI backend."""
import logging
import time
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .config import settings
from .db import init_db
from .auth import get_current_user
from .api import system, characters, jobs, stage1, stage2, stage3, reviews, runtime, operations
from .jobs.runner import job_runner

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    init_db()
    settings.logs_path.mkdir(parents=True, exist_ok=True)

    # Ensure characters dir exists so the static mount always works
    chars_path = settings.chars_path
    chars_path.mkdir(parents=True, exist_ok=True)
    app.mount(
        "/static/characters",
        StaticFiles(directory=str(chars_path)),
        name="characters",
    )

    yield
    # Shutdown — wait for active jobs then force-kill stragglers
    logger.info("Shutdown: waiting up to 30s for active jobs to finish...")
    job_runner.wait_all(timeout=30.0)
    job_runner.shutdown(timeout=5.0)
    logger.info("Shutdown complete.")


app = FastAPI(
    title="vFactory Control Panel",
    version="0.1.0",
    lifespan=lifespan,
)

# CORS origins are loaded from settings (CORS_ORIGINS env var, comma-separated).
# Defaults to localhost-only — set CORS_ORIGINS explicitly for remote deployments.
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization", "X-API-Key"],
)

@app.middleware("http")
async def request_logging_middleware(request: Request, call_next):
    start = time.monotonic()
    response = await call_next(request)
    duration = time.monotonic() - start
    logger.info(
        "%s %s %d %.3fs",
        request.method,
        request.url.path,
        response.status_code,
        duration,
    )
    return response


@app.get("/health")
def health():
    return {"status": "ok"}


# Every /api/* router is gated by HTTP Basic auth via get_current_user.
# When PANEL_USERNAME is unset the dependency returns "dev" without
# checking credentials (dev-mode off switch). See app/auth.py.
#
# /health, /, /docs, /redoc, /openapi.json and /static/characters/*
# are intentionally NOT gated — they stay open in all modes.
_auth_required = [Depends(get_current_user)]

app.include_router(system.router, dependencies=_auth_required)
app.include_router(runtime.router, dependencies=_auth_required)
app.include_router(operations.router, dependencies=_auth_required)
app.include_router(characters.router, dependencies=_auth_required)
app.include_router(jobs.router, dependencies=_auth_required)
app.include_router(stage1.router, dependencies=_auth_required)
app.include_router(stage2.router, dependencies=_auth_required)
app.include_router(stage3.router, dependencies=_auth_required)
app.include_router(reviews.router, dependencies=_auth_required)


@app.get("/")
def root():
    return {"service": "vFactory Control Panel", "version": "0.1.0", "docs": "/docs"}
