"""Centralized path resolution for the VFactory project."""

from __future__ import annotations

import os
from pathlib import Path


def project_root() -> Path:
    """Return the project root directory (where pyproject.toml lives)."""
    # Walk up from this file: src/vfactory/paths.py -> src/vfactory -> src -> root
    return Path(__file__).resolve().parent.parent.parent


def _env_or(env_var: str, default: str) -> Path:
    val = os.environ.get(env_var, "").strip()
    if val:
        return Path(val) if Path(val).is_absolute() else project_root() / val
    return project_root() / default


def configs_dir() -> Path:
    return project_root() / "configs"


def app_yaml() -> Path:
    return configs_dir() / "app.yaml"


def checkpoints_yaml() -> Path:
    return configs_dir() / "checkpoints.yaml"


def defaults_yaml() -> Path:
    return configs_dir() / "defaults.yaml"


def presets_dir() -> Path:
    return configs_dir() / "presets"


def attribute_pools_yaml() -> Path:
    return configs_dir() / "attribute_pools.yaml"


def model_root() -> Path:
    return _env_or("VFACTORY_MODEL_ROOT", "models")


def checkpoint_dir() -> Path:
    return model_root() / "checkpoints"


def cache_dir() -> Path:
    return _env_or("VFACTORY_CACHE_ROOT", "models/cache")


def character_root() -> Path:
    return _env_or("VFACTORY_CHARACTER_ROOT", "characters")


def log_root() -> Path:
    return _env_or("VFACTORY_LOG_ROOT", "logs")


def character_dir(name: str) -> Path:
    return character_root() / name


def character_yaml_path(name: str) -> Path:
    return character_dir(name) / "character.yaml"


def character_outputs_dir(name: str) -> Path:
    return character_dir(name) / "outputs"


def character_metadata_dir(name: str) -> Path:
    return character_dir(name) / "metadata"


def character_logs_dir(name: str) -> Path:
    return character_dir(name) / "logs"


def character_manifests_dir(name: str) -> Path:
    return character_dir(name) / "manifests"


def smoke_test_dir() -> Path:
    return project_root() / "_smoke_test"
