"""Phase 2 ownership: Category C — permanent integration boundary.

This module is the external integration layer for ComfyUI / workflow execution.
It must NOT be moved to ``src/vfactory/``.
All callers access this via ``automation.character_factory.`` — do not re-path.
"""
from __future__ import annotations

import shutil
from pathlib import Path

from .config import models_dir

OFFICIAL_SDXL_VAE_FILENAME = "sdxl.vae.safetensors"
LEGACY_SDXL_VAE_ALIAS = "sdxl_vae.safetensors"
OFFICIAL_INSTANTID_ADAPTER_FILENAME = "ip-adapter.bin"
LEGACY_INSTANTID_ADAPTER_ALIAS = "ip-adapter_instant_id.bin"
INSTANTID_CONTROLNET_FILENAME = "instant_id_controlnet.safetensors"


def sdxl_vae_paths(models_root: Path | None = None) -> dict[str, Path]:
    root = models_root or models_dir()
    official = root / "vae" / OFFICIAL_SDXL_VAE_FILENAME
    return {
        "official": official,
        "alias": official.parent / LEGACY_SDXL_VAE_ALIAS,
    }


def instantid_paths(models_root: Path | None = None) -> dict[str, Path]:
    root = models_root or models_dir()
    adapter_dir = root / "instantid"
    controlnet_dir = adapter_dir / "ControlNetModel"
    return {
        "adapter_official": adapter_dir / OFFICIAL_INSTANTID_ADAPTER_FILENAME,
        "adapter_alias": adapter_dir / LEGACY_INSTANTID_ADAPTER_ALIAS,
        "adapter_legacy_insightface_alias": root / "insightface" / LEGACY_INSTANTID_ADAPTER_ALIAS,
        "controlnet_dir": controlnet_dir,
        "controlnet_config": controlnet_dir / "config.json",
        "controlnet_weights": controlnet_dir / "diffusion_pytorch_model.safetensors",
        "controlnet_alias": root / "controlnet" / INSTANTID_CONTROLNET_FILENAME,
    }


def ensure_alias_path(alias_path: Path, source_path: Path) -> Path:
    alias_path.parent.mkdir(parents=True, exist_ok=True)
    if alias_path.is_symlink() or alias_path.exists():
        if alias_path.is_symlink() and alias_path.resolve() == source_path.resolve():
            return alias_path
        if alias_path.is_symlink() or alias_path.is_file():
            alias_path.unlink()
        else:
            shutil.rmtree(alias_path)
    try:
        alias_path.symlink_to(source_path)
    except OSError:
        shutil.copy2(source_path, alias_path)
    return alias_path
