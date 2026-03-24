"""Runtime root inspection and config read/write API."""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, field_validator

from ..config import settings
from ..services import config_service, model_service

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
