"""General utility helpers for VFactory."""

from __future__ import annotations

import shutil
from datetime import datetime, timezone
from pathlib import Path


def utc_now() -> datetime:
    """Return timezone-aware UTC datetime."""
    return datetime.now(timezone.utc)


def utc_iso() -> str:
    """Return current UTC time as ISO-8601 string."""
    return utc_now().strftime("%Y-%m-%dT%H:%M:%SZ")


def timestamp_slug() -> str:
    """Return a filesystem-safe timestamp slug like 2026_03_14_151033."""
    return utc_now().strftime("%Y_%m_%d_%H%M%S")


def ensure_dir(path: Path) -> Path:
    """Create directory (and parents) if it doesn't exist, return the path."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def disk_free_gb(path: Path = Path("/")) -> float:
    """Return free disk space in GB for the filesystem containing *path*."""
    usage = shutil.disk_usage(str(path))
    return usage.free / (1024 ** 3)


def human_bytes(n: int | float) -> str:
    """Format bytes as a human-readable string."""
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} PB"
