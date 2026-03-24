"""Operations / bootstrap API.

Exposes bootstrap readiness and a whitelist of safe runtime actions.
Each action creates a tracked Job and runs via the existing job runner.
"""
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from ..db import get_db
from ..config import settings
from ..services import bootstrap_service, job_service
from ..utils import build_job_env

router = APIRouter(prefix="/api/operations", tags=["operations"])

# ── Allowed actions whitelist ────────────────────────────────────────────────
# Each action maps to either a vfactory CLI command or a shell script in
# runtime_root/install/.  The path is validated at request time.

_ACTIONS = {
    "doctor": {
        "job_type": "doctor",
        "label": "Run doctor",
        "description": "Full environment health check (vfactory doctor)",
        "kind": "vfactory",
        "cmd_args": ["doctor"],
        "group": "diagnostics",
        "warning": None,
    },
    "healthcheck": {
        "job_type": "healthcheck",
        "label": "Healthcheck",
        "description": "Verify ComfyUI + vfactory CLI are reachable",
        "kind": "script",
        "script": "install/healthcheck.sh",
        "group": "diagnostics",
        "warning": None,
    },
    "start-comfyui": {
        "job_type": "start_comfyui",
        "label": "Start ComfyUI",
        "description": "Launch ComfyUI server and verify startup (port 8188)",
        "kind": "script",
        "script": "install/start.sh",
        "group": "comfyui",
        "warning": None,
    },
    "stop-comfyui": {
        "job_type": "stop_comfyui",
        "label": "Stop ComfyUI",
        "description": "Stop the running ComfyUI process",
        "kind": "script",
        "script": "install/stop.sh",
        "group": "comfyui",
        "warning": "This will stop ComfyUI. Running pipeline jobs that depend on it will fail.",
    },
    "verify-comfy-assets": {
        "job_type": "verify_comfy_assets",
        "label": "Verify ComfyUI assets",
        "description": "Check ComfyUI model visibility and required nodes",
        "kind": "script",
        "script": "install/verify_comfy_assets.sh",
        "group": "comfyui",
        "warning": None,
    },
    "install-models": {
        "job_type": "install_models",
        "label": "Install models",
        "description": "Download required checkpoints and supporting assets (~10+ GB)",
        "kind": "script",
        "script": "install/install_models.sh",
        "group": "install",
        "warning": "Downloads large files. Ensure sufficient disk space.",
    },
    "install-python": {
        "job_type": "install_python",
        "label": "Install Python deps",
        "description": "Install/repair Python runtime requirements",
        "kind": "script",
        "script": "install/install_python.sh",
        "group": "install",
        "warning": None,
    },
    "install-comfyui": {
        "job_type": "install_comfyui",
        "label": "Install ComfyUI",
        "description": "Install/update ComfyUI and required custom nodes",
        "kind": "script",
        "script": "install/install_comfyui.sh",
        "group": "install",
        "warning": "Modifies ComfyUI installation. Ensure ComfyUI is stopped first.",
    },
    "install-stylegan3": {
        "job_type": "install_stylegan3",
        "label": "Install StyleGAN3",
        "description": "Download StyleGAN3 weights and inference script (research backend)",
        "kind": "script",
        "script": "install/install_stylegan3.sh",
        "group": "install",
        "warning": None,
    },
    "setup-server": {
        "job_type": "setup_server",
        "label": "Full server setup",
        "description": "Install system packages, ComfyUI, Python deps, models. Use on fresh servers.",
        "kind": "script",
        "script": "install/setup_server.sh",
        "group": "install",
        "warning": "Long-running and touches many system components. Use on fresh installs only.",
    },
}


# ── Bootstrap status ──────────────────────────────────────────────────────────

@router.get("/bootstrap/status")
def get_bootstrap_status():
    return bootstrap_service.get_bootstrap_status()


# ── Action list ───────────────────────────────────────────────────────────────

@router.get("/actions")
def list_actions():
    return [
        {
            "id": k,
            "label": v["label"],
            "description": v["description"],
            "warning": v.get("warning"),
            "group": v.get("group", "other"),
        }
        for k, v in _ACTIONS.items()
    ]


# ── Run action ────────────────────────────────────────────────────────────────

@router.post("/actions/{action_id}")
def run_action(action_id: str, db: Session = Depends(get_db)):
    if action_id not in _ACTIONS:
        raise HTTPException(status_code=404, detail=f"Unknown action '{action_id}'")

    spec = _ACTIONS[action_id]
    rt = settings.runtime_path

    if not rt.exists():
        raise HTTPException(status_code=400, detail="Runtime root not found")

    # Build an environment that puts the runtime venv on PATH so shell scripts
    # use the correct python3 and can find the vfactory entrypoint.
    job_env = build_job_env()

    if spec["kind"] == "vfactory":
        cmd = [settings.vfactory_cmd] + spec["cmd_args"]
        cwd = str(rt)
    else:
        script_rel = spec["script"]
        script_path = (rt / script_rel).resolve()
        # Safety: confirm script is within runtime root
        try:
            script_path.relative_to(rt.resolve())
        except ValueError:
            raise HTTPException(status_code=400, detail="Script path outside runtime root")
        if not script_path.exists():
            raise HTTPException(
                status_code=404,
                detail=f"Script not found: {script_rel}",
            )
        cmd = ["bash", str(script_path)]
        cwd = str(rt)

    job = job_service.create_and_launch_job(
        db=db,
        job_type=spec["job_type"],
        character_id=None,
        command=cmd,
        cwd=cwd,
        env=job_env,
    )
    return {
        "job_id": job.id,
        "status": job.status,
        "action": action_id,
        "label": spec["label"],
        "command": job.command,
    }


# ── Recent operation jobs ─────────────────────────────────────────────────────

@router.get("/jobs/recent")
def get_recent_ops_jobs(db: Session = Depends(get_db)):
    """Return recent jobs for operation types (last 30)."""
    from ..models import Job
    op_types = [v["job_type"] for v in _ACTIONS.values()]
    jobs = (
        db.query(Job)
        .filter(Job.job_type.in_(op_types))
        .order_by(Job.id.desc())
        .limit(30)
        .all()
    )
    return [
        {
            "id": j.id,
            "job_type": j.job_type,
            "status": j.status,
            "exit_code": j.exit_code,
            "created_at": str(j.created_at) if j.created_at else None,
            "started_at": str(j.started_at) if j.started_at else None,
            "finished_at": str(j.finished_at) if j.finished_at else None,
            "log_path": j.log_path,
        }
        for j in jobs
    ]
