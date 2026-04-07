"""Runtime root inspection and config read/write API."""
import sys

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, field_validator
from sqlalchemy.orm import Session

from ..config import settings
from ..db import get_db
from ..models import Job
from ..services import config_service, job_service, model_service

router = APIRouter(prefix="/api/runtime", tags=["runtime"])


# ── Runtime info ──────────────────────────────────────────────────────────────

@router.get("/info")
def get_runtime_info():
    rt = settings.runtime_path
    return {
        "runtime_root": str(rt),
        "runtime_root_exists": rt.exists(),
        "configs_path": str(settings.configs_path),
        "configs_path_exists": settings.configs_path.exists(),
        "characters_path": str(settings.chars_path),
        "characters_path_exists": settings.chars_path.exists(),
        "vfactory_cmd": settings.vfactory_cmd,
        "configs": config_service.list_configs(),
    }


# ── Config list ───────────────────────────────────────────────────────────────

@router.get("/configs")
def list_configs():
    return config_service.list_configs()


# ── Config read ───────────────────────────────────────────────────────────────

@router.get("/configs/{name}")
def get_config(name: str):
    """Return a config file as raw YAML text."""
    if name not in config_service.ALLOWED_CONFIGS:
        raise HTTPException(status_code=404, detail=f"Config '{name}' not in allowed list")
    content = config_service.read_raw(name)
    if content is None:
        raise HTTPException(status_code=404, detail=f"Config file not found on disk")
    return {"name": name, "filename": config_service.ALLOWED_CONFIGS[name], "content": content}


# ── Config write ──────────────────────────────────────────────────────────────

@router.get("/models/status")
def get_models_status():
    """Return configured + installed model status for the runtime."""
    return model_service.get_model_status()


class ConfigWriteRequest(BaseModel):
    content: str  # raw YAML

    @field_validator("content")
    @classmethod
    def content_not_too_large(cls, v: str) -> str:
        max_bytes = 500 * 1024  # 500 KB
        if len(v.encode("utf-8")) > max_bytes:
            raise ValueError("Content exceeds maximum allowed size of 500 KB")
        return v


@router.put("/configs/{name}")
def write_config(name: str, body: ConfigWriteRequest):
    """Write raw YAML content to a whitelisted config file."""
    if name not in config_service.ALLOWED_CONFIGS:
        raise HTTPException(status_code=404, detail=f"Config '{name}' not in allowed list")
    ok, err = config_service.write_raw(name, body.content)
    if not ok:
        raise HTTPException(status_code=400, detail=err)
    return {"success": True, "name": name}


# ── Single-model install endpoint ────────────────────────────────────


INSTALL_JOB_TYPES = {"install_models", "install_stylegan3", "install_single_model"}


class ModelInstallRequest(BaseModel):
    rel_path: str


@router.post("/models/install")
def install_model(body: ModelInstallRequest, db: Session = Depends(get_db)):
    """Download a single configured model via its source_url.

    Looks up the target in `model_service.get_model_status()`, rejects
    on missing/already-installed/no-url/research priority, rejects 409
    if another install job is already in flight, and finally launches
    `model_install_service` as a tracked subprocess via the job runner.
    """
    rel_path = (body.rel_path or "").strip()

    # 1. Must correspond to a configured entry.
    status = model_service.get_model_status()
    entries = status.get("entries", [])
    entry = next((e for e in entries if e.get("rel_path") == rel_path), None)
    if entry is None:
        raise HTTPException(
            status_code=404,
            detail=f"Model {rel_path!r} is not in the configured model list",
        )

    # 2. Reject if already installed.
    if entry.get("installed"):
        raise HTTPException(
            status_code=409,
            detail=f"Model {rel_path!r} is already installed",
        )

    # 3. Reject if no source_url configured.
    source_url = (entry.get("source_url") or "").strip()
    if not source_url:
        raise HTTPException(
            status_code=400,
            detail=f"Model {rel_path!r} has no source_url — install manually",
        )

    # 4. Reject research priority (StyleGAN3, etc.) — use bulk button instead.
    if entry.get("priority") == "research":
        raise HTTPException(
            status_code=400,
            detail="Research models must be installed via the StyleGAN3 bulk button",
        )

    # 5. Concurrency guard: reject if any install-class job is already in flight.
    running_install = (
        db.query(Job)
        .filter(Job.job_type.in_(INSTALL_JOB_TYPES), Job.status.in_(["queued", "running"]))
        .first()
    )
    if running_install is not None:
        raise HTTPException(
            status_code=409,
            detail=f"Another install job is already running (job #{running_install.id})",
        )

    # 6. Build the subprocess command and launch via the job runner.
    #
    # Using sys.executable ensures the subprocess uses the same Python
    # interpreter as the backend (i.e. the runtime venv), so the `app.`
    # imports resolve correctly.
    command = [
        sys.executable,
        "-m",
        "app.services.model_install_service",
        "--rel-path",
        rel_path,
        "--source-url",
        source_url,
    ]

    job = job_service.create_and_launch_job(
        db=db,
        job_type="install_single_model",
        character_id=None,
        command=command,
    )
    return {"job_id": job.id, "status": job.status}
