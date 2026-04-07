"""Single-file HTTPS downloader for ML model weights.

Invoked as a subprocess by the job runner via:
    python -m app.services.model_install_service --rel-path <rel> --source-url <url>

This module is deliberately isolated from FastAPI and the DB so it
can be pytest-tested without request/session plumbing. The public
surface is one function plus four exception classes:

    download_one(rel_path, source_url) -> Path
    ModelInstallError   (base)
    InvalidPath
    InvalidUrl
    DownloadFailed
    AlreadyInstalled

Validation rules:
- rel_path must be relative, non-empty, and resolve to a location
  inside the configured models directory (no `..` traversal, no
  absolute paths, no symlink escape).
- source_url must use the `https://` scheme.
- HF_TOKEN env var is attached as an `Authorization: Bearer` header
  if present. Gated HuggingFace models require it.

Every failure path cleans up the `.part` scratch file and leaves the
real destination path untouched (same invariant as
character_service._atomic_write_yaml).
"""
from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import urlparse

import yaml

from ..config import settings


# ── Exceptions ───────────────────────────────────────────────────────


class ModelInstallError(Exception):
    """Base class for all install errors raised by download_one."""


class InvalidPath(ModelInstallError):
    """rel_path is absolute, empty, or escapes the models directory."""


class InvalidUrl(ModelInstallError):
    """source_url is not a well-formed https:// URL."""


class DownloadFailed(ModelInstallError):
    """HTTP request failed, stream truncated, or disk write failed."""


class AlreadyInstalled(ModelInstallError):
    """Destination path already exists on disk (treated as success in main)."""


# ── Internal helpers ─────────────────────────────────────────────────


def _models_root() -> Path:
    """Return the absolute path to the configured models directory.

    Reads `global.yaml` via the same code path that `model_service.py`
    uses so the two stay in sync. Falls back to `<runtime>/models` if
    the config is missing or unreadable.
    """
    try:
        config_file = settings.configs_path / "global.yaml"
        if config_file.exists():
            with open(config_file) as f:
                gcfg = yaml.safe_load(f) or {}
            models_rel = (gcfg.get("paths") or {}).get("models_dir", "models")
        else:
            models_rel = "models"
    except Exception:
        models_rel = "models"
    return (settings.runtime_path / models_rel).resolve()


def _resolve_dest(rel_path: str) -> Path:
    """Validate rel_path and return the absolute destination inside models_root.

    Raises InvalidPath for:
    - empty / whitespace-only input
    - absolute paths
    - paths that escape the models directory after resolution
      (either via `..` traversal or via symlink)
    """
    if not rel_path or not rel_path.strip():
        raise InvalidPath("rel_path must not be empty")

    raw = Path(rel_path)
    if raw.is_absolute():
        raise InvalidPath(f"rel_path must be relative, got absolute path {rel_path!r}")

    root = _models_root()
    candidate = (root / raw).resolve()

    # Verify candidate is inside root. relative_to raises ValueError if not.
    try:
        candidate.relative_to(root)
    except ValueError:
        raise InvalidPath(
            f"rel_path {rel_path!r} resolves outside models directory {root}"
        )

    return candidate


def _validate_url(url: str) -> None:
    """Raise InvalidUrl unless `url` is a well-formed https:// URL."""
    if not url:
        raise InvalidUrl("source_url must not be empty")
    try:
        parsed = urlparse(url)
    except ValueError as exc:
        raise InvalidUrl(f"source_url is not a valid URL: {exc}")
    if parsed.scheme != "https":
        raise InvalidUrl(
            f"source_url must use https:// scheme, got {parsed.scheme!r}"
        )
    if not parsed.netloc:
        raise InvalidUrl(f"source_url has no hostname: {url!r}")


def _build_headers() -> dict:
    """Return the HTTP headers dict for download requests.

    Attaches an `Authorization: Bearer <HF_TOKEN>` header when the
    `HF_TOKEN` env var is set (standard HuggingFace auth convention).
    Returns an empty dict otherwise so downloads of public assets work
    without any credential setup.
    """
    headers: dict[str, str] = {}
    token = os.environ.get("HF_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


# ── Public API ───────────────────────────────────────────────────────


def download_one(rel_path: str, source_url: str) -> Path:
    """Validate, download, atomically place the file. Return absolute dest path.

    Implementation added in subsequent tasks. For now this is a stub so
    the module imports cleanly and the exception hierarchy test passes.
    """
    raise NotImplementedError("download_one is implemented in later tasks")
