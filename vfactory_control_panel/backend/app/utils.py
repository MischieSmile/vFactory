"""Shared utilities for the vFactory control panel backend."""
import logging
import os
import time
from functools import wraps
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from .config import settings

logger = logging.getLogger(__name__)


# ── Job environment builder ──────────────────────────────────────────────────

def build_job_env(extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """Build a subprocess environment with venv on PATH and project root set.

    Used by all route handlers that launch vfactory CLI or install scripts.
    """
    env = os.environ.copy()
    rt = settings.runtime_path
    venv_bin = (
        Path(settings.vfactory_cmd).parent
        if settings.vfactory_cmd != "vfactory"
        else None
    )
    if venv_bin and venv_bin.is_dir():
        env["PATH"] = str(venv_bin) + os.pathsep + env.get("PATH", "")
        env["VIRTUAL_ENV"] = str(venv_bin.parent)
    env["PROJECT_ROOT"] = str(rt)
    env["COMFYUI_HOST"] = settings.comfyui_host
    env["COMFYUI_PORT"] = str(settings.comfyui_port)
    if "COMFYUI_DIR" not in env:
        env["COMFYUI_DIR"] = str(rt / "ComfyUI")
    if extra:
        env.update(extra)
    return env


# ── Job serialization ────────────────────────────────────────────────────────

def serialize_job(job) -> Dict[str, Any]:
    """Serialize a Job ORM object to a JSON-safe dict."""
    return {
        "id": job.id,
        "job_type": job.job_type,
        "character_id": job.character_id,
        "status": job.status,
        "command": job.command,
        "created_at": job.created_at.isoformat() if job.created_at else None,
        "started_at": job.started_at.isoformat() if job.started_at else None,
        "finished_at": job.finished_at.isoformat() if job.finished_at else None,
        "log_path": job.log_path,
        "output_path": job.output_path,
        "review_status": job.review_status,
        "exit_code": job.exit_code,
    }


def serialize_review(r) -> Dict[str, Any]:
    """Serialize a Review ORM object to a JSON-safe dict."""
    return {
        "id": r.id,
        "job_id": r.job_id,
        "reviewer": r.reviewer,
        "verdict": r.verdict,
        "notes": r.notes,
        "summary": r.summary,
        "created_at": r.created_at.isoformat() if r.created_at else None,
    }


# ── Simple TTL cache ─────────────────────────────────────────────────────────

def ttl_cache(seconds: float = 30.0):
    """Decorator that caches the return value of a no-arg function for `seconds`."""
    def decorator(fn: Callable):
        _cache: Dict[str, Any] = {"value": None, "expires": 0.0}

        @wraps(fn)
        def wrapper():
            now = time.monotonic()
            if now < _cache["expires"] and _cache["value"] is not None:
                return _cache["value"]
            result = fn()
            _cache["value"] = result
            _cache["expires"] = now + seconds
            return result

        wrapper.cache_clear = lambda: _cache.update(value=None, expires=0.0)
        return wrapper
    return decorator


# ── Image counting (fast, non-recursive for dir_info) ────────────────────────

_IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp"})


def count_images_fast(directory: Path) -> int:
    """Count image files in a directory (non-recursive, fast)."""
    if not directory.exists():
        return 0
    count = 0
    try:
        for entry in os.scandir(directory):
            if entry.is_file() and Path(entry.name).suffix.lower() in _IMAGE_EXTS:
                count += 1
    except OSError:
        return 0
    return count


def count_images_recursive(directory: Path, limit: int = 1000) -> int:
    """Count image files recursively using os.walk (faster than rglob)."""
    if not directory.exists():
        return 0
    count = 0
    for root, _dirs, files in os.walk(directory):
        for f in files:
            if Path(f).suffix.lower() in _IMAGE_EXTS:
                count += 1
                if count >= limit:
                    return count
    return count
