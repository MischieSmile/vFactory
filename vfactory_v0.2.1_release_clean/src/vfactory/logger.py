"""Structured logging for VFactory — console via Rich, file via standard logging."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path

from rich.console import Console
from rich.logging import RichHandler

_console = Console(stderr=True)

_LOGGER_NAME = "vfactory"
_logger: logging.Logger | None = None
_current_file_handler: logging.FileHandler | None = None


def get_logger() -> logging.Logger:
    """Return the singleton VFactory logger."""
    global _logger
    if _logger is not None:
        return _logger
    _logger = logging.getLogger(_LOGGER_NAME)
    _logger.setLevel(logging.DEBUG)
    if not _logger.handlers:
        rich_handler = RichHandler(
            console=_console,
            show_time=True,
            show_path=False,
            markup=True,
            rich_tracebacks=True,
        )
        rich_handler.setLevel(logging.INFO)
        _logger.addHandler(rich_handler)
    return _logger


def add_file_handler(log_dir: Path, prefix: str = "generation") -> Path:
    """Add a timestamped file handler and return the log file path.

    Removes any previously added file handler first to prevent handler
    accumulation across repeated generation runs in the same process.
    """
    global _current_file_handler

    logger = get_logger()

    # Remove previous file handler if one exists
    if _current_file_handler is not None:
        logger.removeHandler(_current_file_handler)
        _current_file_handler.close()
        _current_file_handler = None

    log_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y_%m_%d_%H%M%S")
    log_file = log_dir / f"{prefix}_{ts}.log"
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fmt = logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    _current_file_handler = fh

    # Also write a latest.log symlink / copy
    latest = log_dir / "latest.log"
    try:
        if latest.is_symlink() or latest.exists():
            latest.unlink()
        latest.symlink_to(log_file.name)
    except OSError as exc:
        logger.debug("Could not create latest.log symlink: %s", exc)

    return log_file


def console() -> Console:
    """Return the shared Rich console."""
    return _console
