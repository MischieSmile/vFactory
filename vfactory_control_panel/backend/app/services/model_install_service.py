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

from pathlib import Path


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


# ── Public API ───────────────────────────────────────────────────────


def download_one(rel_path: str, source_url: str) -> Path:
    """Validate, download, atomically place the file. Return absolute dest path.

    Implementation added in subsequent tasks. For now this is a stub so
    the module imports cleanly and the exception hierarchy test passes.
    """
    raise NotImplementedError("download_one is implemented in later tasks")
