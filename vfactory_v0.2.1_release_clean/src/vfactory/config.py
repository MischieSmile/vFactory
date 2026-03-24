"""Configuration loading for the vFactory pipeline.

Phase 2 status: Category A module — authoritative source.
``automation/character_factory/config.py`` is now a re-export shim pointing here.

All production config reads (project_root, checkpoint_inventory, generation_config, etc.)
are defined in this module.
"""
from __future__ import annotations
import os
from pathlib import Path
import yaml

REALVISXL_FILENAME = "RealVisXL_V5.0_fp16.safetensors"
REALVISXL_LEGACY_ALIAS = "realvisxl_v50.safetensors"
STAGE_CHECKPOINT_KEYS = {
    "master_discovery": "master_discovery_checkpoint",
    "identity_pack": "identity_pack_checkpoint",
    "dataset_expansion": "dataset_expansion_checkpoint",
}
STAGE_CONFIG_KEYS = {
    "master_discovery": "master_face_discovery",
    "identity_pack": "identity_pack",
    "dataset_expansion": "dataset_expansion",
}
STAGE_BACKEND_DEFAULTS = {
    "master_discovery": {"backend": "stylegan_ffhq", "preview_backend": "flux_discovery"},
    "identity_pack": {"backend": "instantid_sdxl"},
    "dataset_expansion": {"backend": "comfy_sdxl_realvis"},
}


def _looks_like_project_root(path: Path) -> bool:
    return (
        (path / "pyproject.toml").exists()
        and (path / "configs" / "global.yaml").exists()
        and (path / "workflows").is_dir()
    )


def project_root() -> Path:
    env_root = os.environ.get("CHARACTER_FACTORY_ROOT")
    if env_root:
        root = Path(env_root).expanduser().resolve()
        if _looks_like_project_root(root):
            return root

    cwd_root = Path.cwd().resolve()
    if _looks_like_project_root(cwd_root):
        return cwd_root

    return Path(__file__).parent.parent.parent


def load_config(name: str) -> dict:
    path = project_root() / "configs" / f"{name}.yaml"
    if not path.exists():
        return {}
    with open(path) as f:
        return yaml.safe_load(f) or {}


def global_config() -> dict:
    return load_config("global")


def generation_config() -> dict:
    return load_config("generation")


def dataset_expansion_config() -> dict:
    cfg = load_config("dataset_expansion")
    if cfg:
        return cfg
    return generation_config().get("dataset_expansion", {})


def dataset_config() -> dict:
    return load_config("dataset")


def scoring_config() -> dict:
    return load_config("scoring")


def validation_config() -> dict:
    return load_config("validation")


def characters_dir() -> Path:
    cfg = global_config()
    rel = cfg.get("paths", {}).get("characters_dir", "characters")
    return project_root() / rel


def global_identity_refs_dir() -> Path:
    cfg = global_config()
    rel = cfg.get("paths", {}).get("global_identity_refs_dir", "identity_ref")
    return project_root() / rel


def models_dir() -> Path:
    cfg = global_config()
    rel = cfg.get("paths", {}).get("models_dir", "models")
    return project_root() / rel


def workflows_dir() -> Path:
    cfg = global_config()
    rel = cfg.get("paths", {}).get("workflows_dir", "workflows")
    return project_root() / rel


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def checkpoint_aliases() -> dict[str, str]:
    recommended = checkpoint_settings().get("recommended_checkpoint", REALVISXL_FILENAME)
    return {
        REALVISXL_LEGACY_ALIAS: recommended,
    }


def resolve_checkpoint_name(name: str) -> str:
    path = models_dir() / "checkpoints" / name
    if path.exists():
        return name

    alias_target = checkpoint_aliases().get(name)
    if not alias_target:
        return name

    target_path = models_dir() / "checkpoints" / alias_target
    if target_path.exists():
        return alias_target
    return name


def checkpoint_settings() -> dict:
    cfg = global_config()
    checkpoint_cfg = cfg.get("checkpoints", {})
    defaults = cfg.get("defaults", {})
    compatibility = (
        checkpoint_cfg.get("compatibility_checkpoint")
        or checkpoint_cfg.get("compatibility_default")
        or defaults.get("base_checkpoint", "sd_xl_base_1.0.safetensors")
    )
    recommended = (
        checkpoint_cfg.get("recommended_checkpoint")
        or checkpoint_cfg.get("recommended_production")
        or compatibility
    )
    recommended_identity = (
        checkpoint_cfg.get("recommended_identity_checkpoint")
        or checkpoint_cfg.get("recommended_identity_pack")
        or recommended
    )
    master_discovery = (
        checkpoint_cfg.get("master_discovery_checkpoint")
        or checkpoint_cfg.get("discovery_checkpoint")
        or compatibility
    )
    identity_pack = (
        checkpoint_cfg.get("identity_pack_checkpoint")
        or checkpoint_cfg.get("stage2_checkpoint")
        or recommended_identity
    )
    dataset_expansion = (
        checkpoint_cfg.get("dataset_expansion_checkpoint")
        or checkpoint_cfg.get("stage3_checkpoint")
        or recommended
    )
    optional_refiner = (
        checkpoint_cfg.get("optional_refiner_checkpoint")
        or checkpoint_cfg.get("optional_refiner")
        or "sd_xl_refiner_1.0.safetensors"
    )
    return {
        "compatibility_checkpoint": compatibility,
        "recommended_checkpoint": recommended,
        "recommended_identity_checkpoint": recommended_identity,
        "master_discovery_checkpoint": master_discovery,
        "identity_pack_checkpoint": identity_pack,
        "dataset_expansion_checkpoint": dataset_expansion,
        "optional_refiner_checkpoint": optional_refiner,
    }


def checkpoint_inventory() -> dict:
    settings = checkpoint_settings()
    ckpt_dir = models_dir() / "checkpoints"

    def _entry(name: str) -> dict:
        path = ckpt_dir / name
        return {
            "name": name,
            "path": path,
            "exists": path.exists(),
        }

    recommended = _entry(settings["recommended_checkpoint"])
    compatibility = _entry(settings["compatibility_checkpoint"])
    identity = _entry(settings["recommended_identity_checkpoint"])
    master_discovery = _entry(settings["master_discovery_checkpoint"])
    identity_pack = _entry(settings["identity_pack_checkpoint"])
    dataset_expansion = _entry(settings["dataset_expansion_checkpoint"])
    refiner = _entry(settings["optional_refiner_checkpoint"])
    alias_name = REALVISXL_LEGACY_ALIAS
    alias_path = ckpt_dir / alias_name
    recommended_alias = {
        "name": alias_name,
        "target": settings["recommended_checkpoint"],
        "path": alias_path,
        "exists": alias_path.exists(),
        "is_symlink": alias_path.is_symlink(),
    }

    mode = "production-ready" if recommended["exists"] else "compatibility-fallback"
    effective = recommended if recommended["exists"] else compatibility
    return {
        "recommended": recommended,
        "compatibility": compatibility,
        "identity": identity,
        "master_discovery": master_discovery,
        "identity_pack": identity_pack,
        "dataset_expansion": dataset_expansion,
        "refiner": refiner,
        "recommended_alias": recommended_alias,
        "mode": mode,
        "effective_default": effective,
    }


def resolve_stage_checkpoint(stage: str, explicit_checkpoint: str | None = None) -> dict:
    settings = checkpoint_settings()
    compatibility = settings["compatibility_checkpoint"]
    checkpoint_key = STAGE_CHECKPOINT_KEYS.get(stage)
    if checkpoint_key is None:
        raise ValueError(f"Unknown checkpoint stage: {stage}")
    requested = str(explicit_checkpoint or "").strip()
    if requested:
        return {
            "checkpoint": resolve_checkpoint_name(requested),
            "source": "cli_override",
            "requested_checkpoint": requested,
            "stage": stage,
            "checkpoint_role": stage,
        }
    configured = str(settings.get(checkpoint_key) or compatibility).strip()
    resolved = resolve_checkpoint_name(configured)
    source = checkpoint_key
    if configured != resolved:
        source = f"{source}_alias"
    return {
        "checkpoint": resolved,
        "source": source,
        "requested_checkpoint": configured,
        "stage": stage,
        "checkpoint_role": stage,
    }


def stage_backend_settings() -> dict[str, dict[str, str]]:
    gen_cfg = generation_config()
    settings: dict[str, dict[str, str]] = {}
    for stage, config_key in STAGE_CONFIG_KEYS.items():
        defaults = dict(STAGE_BACKEND_DEFAULTS.get(stage, {}))
        stage_cfg = gen_cfg.get(config_key, {}) or {}
        entry = dict(defaults)
        if "backend" in stage_cfg:
            entry["backend"] = str(stage_cfg.get("backend") or entry.get("backend") or "").strip()
        if stage == "master_discovery":
            entry["preview_backend"] = str(
                stage_cfg.get("preview_backend") or entry.get("preview_backend") or ""
            ).strip()
        settings[stage] = entry
    return settings


def resolve_stage_backend(stage: str, *, preview: bool = False) -> dict[str, str]:
    settings = stage_backend_settings()
    config_key = STAGE_CONFIG_KEYS.get(stage)
    if config_key is None:
        raise ValueError(f"Unknown backend stage: {stage}")
    stage_cfg = generation_config().get(config_key, {}) or {}
    defaults = STAGE_BACKEND_DEFAULTS.get(stage, {})
    backend_key = "preview_backend" if preview and stage == "master_discovery" else "backend"
    configured = str(stage_cfg.get(backend_key) or defaults.get(backend_key) or "").strip()
    source = f"{config_key}.{backend_key}" if stage_cfg.get(backend_key) else "default"
    return {
        "backend": configured,
        "source": source,
        "stage": stage,
        "backend_role": backend_key,
    }


def sdxl_runtime_settings() -> dict:
    cfg = global_config()
    sdxl_cfg = cfg.get("sdxl", {})
    return {
        "fp16_safe_vae": str(sdxl_cfg.get("fp16_safe_vae") or "sdxl.vae.safetensors").strip(),
        "require_explicit_vae_for_fp16": bool(sdxl_cfg.get("require_explicit_vae_for_fp16", False)),
    }


def instantid_settings() -> dict:
    cfg = global_config()
    instantid_cfg = cfg.get("instantid", {})
    return {
        "model_name": str(instantid_cfg.get("model_name") or "ip-adapter.bin").strip(),
        "controlnet_name": str(instantid_cfg.get("controlnet_name") or "instant_id_controlnet.safetensors").strip(),
        "provider": str(instantid_cfg.get("provider") or "CUDA").strip(),
        "weight": float(instantid_cfg.get("weight", 0.82)),
        "start_at": float(instantid_cfg.get("start_at", 0.0)),
        "end_at": float(instantid_cfg.get("end_at", 1.0)),
    }


def stylegan3_source_settings() -> dict:
    cfg = global_config()
    source_cfg = cfg.get("model_sources", {}).get("stylegan3_ffhq", {})
    discovery_cfg = generation_config().get("master_face_discovery", {}) or {}
    return {
        "repo": str(source_cfg.get("repo") or "https://github.com/NVlabs/stylegan3").strip(),
        "commit": str(source_cfg.get("commit") or "c233a919a6faee6e36a316ddd4eddababad1adf9").strip(),
        "filename": str(
            os.environ.get("STYLEGAN3_MODEL_FILENAME")
            or source_cfg.get("filename")
            or "stylegan3-r-ffhq-1024x1024.pkl"
        ).strip(),
        "url": str(
            os.environ.get("STYLEGAN3_MODEL_URL")
            or source_cfg.get("url")
            or "https://api.ngc.nvidia.com/v2/models/nvidia/research/stylegan3/versions/1/files/stylegan3-r-ffhq-1024x1024.pkl"
        ).strip(),
        "repo_dir": str(
            os.environ.get("STYLEGAN3_REPO_DIR")
            or discovery_cfg.get("stylegan_repo_dir")
            or source_cfg.get("repo_dir")
            or "external/stylegan3"
        ).strip(),
        "model_path": str(
            os.environ.get("STYLEGAN3_MODEL_PATH")
            or discovery_cfg.get("stylegan_model_path")
            or discovery_cfg.get("stylegan_network_pickle")
            or source_cfg.get("model_path")
            or "models/stylegan3/stylegan3-r-ffhq-1024x1024.pkl"
        ).strip(),
    }


def stylegan3_runtime_settings() -> dict:
    discovery_cfg = generation_config().get("master_face_discovery", {}) or {}
    source = stylegan3_source_settings()
    repo_dir = Path(str(source["repo_dir"])).expanduser()
    model_path = Path(str(source["model_path"])).expanduser()
    script_path = Path(
        str(discovery_cfg.get("stylegan_script_path") or repo_dir / "gen_images.py")
    ).expanduser()
    return {
        "repo_dir": str(repo_dir),
        "script_path": str(script_path),
        "model_path": str(model_path),
        "device": str(discovery_cfg.get("stylegan_device") or "cuda").strip(),
        "noise_mode": str(discovery_cfg.get("stylegan_noise_mode") or "const").strip(),
        "truncation_psi": float(discovery_cfg.get("stylegan_truncation_psi", discovery_cfg.get("truncation_psi", 0.75))),
    }


def resolve_sdxl_vae_override(checkpoint_name: str, explicit_vae: str | None = None) -> dict:
    settings = sdxl_runtime_settings()
    fp16_checkpoint = "fp16" in str(checkpoint_name or "").lower()
    configured_vae = str(explicit_vae or settings["fp16_safe_vae"] or "").strip()
    warning = ""
    exists = False
    if configured_vae:
        vae_path = models_dir() / "vae" / configured_vae
        exists = vae_path.exists()
        if fp16_checkpoint and not exists:
            warning = f"configured SDXL VAE override not found in models/vae: {configured_vae}"
    elif fp16_checkpoint:
        warning = "fp16 checkpoint without explicit SDXL VAE override"
    return {
        "vae_name": configured_vae or None,
        "configured": bool(configured_vae),
        "exists": exists,
        "fp16_checkpoint": fp16_checkpoint,
        "require_explicit": bool(settings["require_explicit_vae_for_fp16"]),
        "warning": warning,
    }


def realvisxl_source_settings() -> dict:
    cfg = global_config()
    source_cfg = cfg.get("model_sources", {}).get("realvisxl", {})
    checkpoint_cfg = checkpoint_settings()
    default_allow_fallback = bool(source_cfg.get("allow_fallback", True))
    return {
        "filename": os.environ.get("REALVISXL_FILENAME")
        or source_cfg.get("filename")
        or checkpoint_cfg["recommended_checkpoint"],
        "url": os.environ.get("REALVISXL_URL") or source_cfg.get("url") or "",
        "repo": source_cfg.get("repo") or "",
        "sha256": os.environ.get("REALVISXL_SHA256") or source_cfg.get("sha256") or "",
        "allow_fallback": _env_bool("ALLOW_CHECKPOINT_FALLBACK", default_allow_fallback),
    }
