"""Phase 2 ownership: Category B.

Orchestration ownership declared in ``src/vfactory/``.
Physical move to ``src/vfactory/`` deferred to Phase 3.
Do NOT add new public API here; extend via ``src/vfactory/core/`` modules.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Protocol

from pydantic import BaseModel, ConfigDict, Field


def _dedupe_list(values: list[str]) -> list[str]:
    seen: set[str] = set()
    deduped: list[str] = []
    for raw in values:
        value = str(raw).strip()
        if not value:
            continue
        key = value.lower()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(value)
    return deduped


def _join_prompt_parts(parts: list[str]) -> str:
    return ", ".join(_dedupe_list(parts))


def _split_prompt_tags(value: str) -> list[str]:
    return _dedupe_list([part.strip() for part in str(value or "").split(",")])


_IDENTITY_PROMPT_BLOCKLIST = (
    "dslr",
    "smartphone",
    "phone camera",
    "phone selfie",
    "mirror selfie",
    "selfie",
    "85mm",
    "50mm",
    "35mm",
    "lens",
    "top-down handheld",
    "documentary",
    "candid photo",
    "portrait photo",
)

_IDENTITY_STYLE_BLOCKLIST = (
    "photoreal",
    "realistic",
    "high detail",
    "highly detailed",
    "cinematic",
    "film still",
    "micro contrast",
    "skin texture",
    "pores",
    "lens rendering",
    "grounded physical realism",
)

_BUILTIN_RECIPE_PRESETS: dict[str, dict[str, Any]] = {
    "baseline_current": {
        "name": "baseline_current",
        "robustness_enabled": True,
        "render_overrides": {},
        "prompt_overrides": {"max_identity_parts": 5, "max_realism_tags": 2},
    },
    "baseline_clean": {
        "name": "baseline_clean",
        "robustness_enabled": False,
        "render_overrides": {
            "steps": 30,
            "cfg_scale": 4.9,
            "denoise_strength": 1.0,
            "identity_weight": 0.46,
            "ipadapter_lora_strength": 0.54,
        },
        "prompt_overrides": {"max_identity_parts": 4, "max_realism_tags": 1},
    },
    "lower_adapter": {
        "name": "lower_adapter",
        "robustness_enabled": False,
        "render_overrides": {
            "steps": 30,
            "cfg_scale": 4.85,
            "denoise_strength": 1.0,
            "identity_weight": 0.40,
            "ipadapter_lora_strength": 0.35,
        },
        "prompt_overrides": {"max_identity_parts": 4, "max_realism_tags": 1},
    },
    "alternate_checkpoint": {
        "name": "alternate_checkpoint",
        "robustness_enabled": False,
        "render_overrides": {
            "steps": 30,
            "cfg_scale": 4.9,
            "denoise_strength": 1.0,
            "identity_weight": 0.46,
            "ipadapter_lora_strength": 0.54,
        },
        "prompt_overrides": {"max_identity_parts": 4, "max_realism_tags": 1},
        "notes": ["alternate checkpoint preset: use with --checkpoint for A/B recipe checks"],
    },
}


class VariationOption(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str
    prompt: str
    caption_tags: list[str] = Field(default_factory=list)
    weight: float = 1.0
    enabled: bool = True
    tags: list[str] = Field(default_factory=list)
    requires_any_tags: list[str] = Field(default_factory=list)
    excludes_tags: list[str] = Field(default_factory=list)
    requires: dict[str, list[str]] = Field(default_factory=dict)
    excludes: dict[str, list[str]] = Field(default_factory=dict)
    generation_overrides: dict[str, Any] = Field(default_factory=dict)
    robustness_only: bool = False


class VariationAxis(BaseModel):
    model_config = ConfigDict(extra="ignore")

    options: list[VariationOption] = Field(default_factory=list)
    enabled: bool = True


class ProfileConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str
    directory: Optional[str] = None
    weight: float = 1.0
    axes: dict[str, list[str]] = Field(default_factory=dict)
    reference_pool: str = "mixed"
    generation_overrides: dict[str, Any] = Field(default_factory=dict)
    tags: list[str] = Field(default_factory=list)
    clean_portrait: bool = False
    selfie: bool = False
    low_light: bool = False
    full_body: bool = False
    enabled: bool = True

    @property
    def output_dir_name(self) -> str:
        return self.directory or self.name


class ImperfectionConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str
    prompt: str
    caption_tags: list[str] = Field(default_factory=list)
    probability: float = 0.1
    weight: float = 1.0
    enabled: bool = True
    requires_any_tags: list[str] = Field(default_factory=list)
    excludes_tags: list[str] = Field(default_factory=list)
    robustness_only: bool = False


class IdentitySettings(BaseModel):
    model_config = ConfigDict(extra="ignore")

    reference_pool_default: str = "mixed"
    master_reference_weight: int = 3
    identity_pack_reference_weight: int = 2
    identity_pack_anchor_identity_score_min: float = 0.48
    identity_pack_anchor_photographic_score_min: float = 0.24
    identity_pack_anchor_face_visibility_min: float = 0.16
    lock_prompt_phrases: list[str] = Field(default_factory=list)
    core_prompt_tags: list[str] = Field(default_factory=list)
    core_caption_tags: list[str] = Field(default_factory=list)


class PromptBlockSettings(BaseModel):
    model_config = ConfigDict(extra="ignore")

    realism_texture: list[str] = Field(default_factory=list)
    artifact_suppression: list[str] = Field(default_factory=list)
    max_identity_parts: int = 4
    max_realism_tags: int = 1


class BackendSettings(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str = "comfy_sdxl"
    workflow_name: str = "03"
    vae_override: Optional[str] = None
    decode_mode: str = "safe_default"
    identity_adapter: str = "ipadapter_faceid"


class RecipePresetConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    robustness_enabled: bool = False
    render_overrides: dict[str, Any] = Field(default_factory=dict)
    prompt_overrides: dict[str, Any] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)


class QualityModeSpec(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str
    allowed_cameras: list[str] = Field(default_factory=list)
    allowed_quality_regimes: list[str] = Field(default_factory=list)
    blocked_imperfections: list[str] = Field(default_factory=list)
    composition_strictness: str = "normal"
    visibility_strictness: str = "normal"


class PreconditionsSettings(BaseModel):
    model_config = ConfigDict(extra="ignore")

    require_identity_pack_complete: bool = True
    required_identity_angles: list[str] = Field(default_factory=list)


class RenderDefaults(BaseModel):
    model_config = ConfigDict(extra="ignore")

    width: int = 1024
    height: int = 1024
    steps: int = 28
    cfg_scale: float = 5.0
    denoise_strength: float = 0.52
    sampler: str = "dpmpp_2m"
    scheduler: str = "karras"
    identity_weight: float = 0.54
    ipadapter_provider: str = "CUDA"
    ipadapter_lora_strength: float = 0.68
    generation_mode: str = "txt2img"


class PlanningQuota(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str
    min_count: int = 0
    min_ratio: Optional[float] = None
    max_count: Optional[int] = None
    max_ratio: Optional[float] = None
    profiles: list[str] = Field(default_factory=list)
    axes: dict[str, list[str]] = Field(default_factory=dict)
    flags: list[str] = Field(default_factory=list)
    imperfection_names: list[str] = Field(default_factory=list)


class PlanningSettings(BaseModel):
    model_config = ConfigDict(extra="ignore")

    per_axis_value_minimum: int = 1
    max_same_combo: int = 1
    regime_targets: dict[str, float] = Field(default_factory=dict)
    cross_axis_quotas: list[PlanningQuota] = Field(default_factory=list)
    scarcity_boost: float = 1.5
    cluster_novelty_boost: float = 0.5
    axis_priority: list[str] = Field(default_factory=list)


class SoftPenaltyRule(BaseModel):
    model_config = ConfigDict(extra="ignore")

    min: Optional[float] = None
    max: Optional[float] = None
    weight: float = 0.0


class CalibrationSettings(BaseModel):
    model_config = ConfigDict(extra="ignore")

    enabled: bool = True
    borderline_margin: float = 0.04
    export_examples_per_bucket: int = 24
    false_reject_reasons: list[str] = Field(default_factory=lambda: [
        "duplicate_similarity_soft",
        "background_similarity_soft",
        "pose_crop_similarity_soft",
        "balance_excluded",
        "cluster_overflow",
        "ai_look_soft",
    ])


class HeuristicSettings(BaseModel):
    model_config = ConfigDict(extra="ignore")

    low_light_contrast_relaxation: float = 0.05
    low_light_texture_relaxation: float = 0.03
    phone_contrast_relaxation: float = 0.03
    phone_texture_relaxation: float = 0.04
    ai_look_soft_penalty_weight: float = 0.06
    hand_quality_soft_penalty_weight: float = 0.04
    hand_quality_ai_artifact_min: float = 0.58
    hand_quality_geometry_max: float = 0.46
    suspicious_accept_composite_max: float = 0.56
    suspicious_accept_soft_penalty_min: float = 0.06


class ThresholdBand(BaseModel):
    model_config = ConfigDict(extra="ignore")

    identity_score_min: Optional[float] = None
    face_visibility_min: Optional[float] = None
    photographic_score_min: Optional[float] = None
    blur_score_min: Optional[float] = None
    contrast_score_min: Optional[float] = None
    skin_texture_score_min: Optional[float] = None
    glasses_consistency_min: Optional[float] = None
    face_geometry_score_min: Optional[float] = None
    ai_artifact_score_max: Optional[float] = None


class ValidationSettings(BaseModel):
    model_config = ConfigDict(extra="ignore")

    base_profile: str = "expansion"
    hard_reject: ThresholdBand = Field(default_factory=ThresholdBand)
    review_minimum: ThresholdBand = Field(default_factory=ThresholdBand)
    soft_penalties: dict[str, SoftPenaltyRule] = Field(default_factory=dict)
    calibration: CalibrationSettings = Field(default_factory=CalibrationSettings)
    heuristics: HeuristicSettings = Field(default_factory=HeuristicSettings)
    duplicate_similarity_soft: float = 0.9
    duplicate_similarity_reject: float = 0.95
    background_similarity_soft: float = 0.9
    background_similarity_reject: float = 0.95
    pose_similarity_soft: float = 0.86
    pose_similarity_reject: float = 0.93


class BalancingSettings(BaseModel):
    model_config = ConfigDict(extra="ignore")

    max_per_cluster: int = 2
    min_per_profile: int = 0
    axis_value_mins: dict[str, float] = Field(default_factory=dict)
    axis_value_caps: dict[str, float] = Field(default_factory=dict)
    special_mins: dict[str, float] = Field(default_factory=dict)
    special_caps: dict[str, float] = Field(default_factory=dict)
    split_axes: list[str] = Field(default_factory=lambda: [
        "profile",
        "framing",
        "lighting",
        "environment",
        "wardrobe",
        "camera",
        "quality_regime",
    ])


class CaptionSettings(BaseModel):
    model_config = ConfigDict(extra="ignore")

    mode: str = "sidecar"
    include_trigger: bool = True
    max_tags: int = 10
    core_identity_tags: list[str] = Field(default_factory=list)
    variable_axes: list[str] = Field(default_factory=list)


class DatasetExpansionSettings(BaseModel):
    model_config = ConfigDict(extra="ignore")

    engine_version: int = 2
    backend: str = "comfy_sdxl"
    target_dataset_size: int = 72
    oversample_factor: float = 2.0
    random_seed: int = 1337
    default_recipe_preset: str = "baseline_clean"
    mini_target_count: int = 10
    recipe_presets: dict[str, RecipePresetConfig] = Field(default_factory=dict)
    workflow_name: str = "03"
    backend_config: BackendSettings = Field(default_factory=BackendSettings)
    preconditions: PreconditionsSettings = Field(default_factory=PreconditionsSettings)
    quality_modes: list[QualityModeSpec] = Field(default_factory=lambda: [
        QualityModeSpec(
            name="clean_train",
            allowed_cameras=["portrait_85mm", "natural_50mm"],
            allowed_quality_regimes=["clean_dslr", "mild_grain"],
            blocked_imperfections=["framing_miss", "hand_near_face"],
            composition_strictness="high",
            visibility_strictness="high",
        ),
        QualityModeSpec(
            name="candid_train",
            allowed_cameras=["natural_50mm", "documentary_35mm"],
            allowed_quality_regimes=["clean_dslr", "mild_grain", "motion_softness", "slight_jpeg"],
            blocked_imperfections=[],
            composition_strictness="medium",
            visibility_strictness="medium",
        ),
        QualityModeSpec(
            name="phone_train",
            allowed_cameras=["phone_selfie", "mirror_selfie", "top_down_handheld"],
            allowed_quality_regimes=["phone_camera", "slight_jpeg", "slight_exposure_miss"],
            blocked_imperfections=["framing_miss"],
            composition_strictness="medium",
            visibility_strictness="medium",
        ),
        QualityModeSpec(
            name="low_light_train",
            allowed_cameras=["documentary_35mm", "phone_selfie", "natural_50mm"],
            allowed_quality_regimes=["phone_camera", "slight_jpeg", "motion_softness", "slight_exposure_miss", "mild_grain"],
            blocked_imperfections=["framing_miss"],
            composition_strictness="medium",
            visibility_strictness="medium",
        ),
    ])
    render_defaults: RenderDefaults = Field(default_factory=RenderDefaults)
    planning: PlanningSettings = Field(default_factory=PlanningSettings)
    identity: IdentitySettings = Field(default_factory=IdentitySettings)
    prompt_blocks: PromptBlockSettings = Field(default_factory=PromptBlockSettings)
    profiles: list[ProfileConfig] = Field(default_factory=list)
    axes: dict[str, VariationAxis] = Field(default_factory=dict)
    imperfections: list[ImperfectionConfig] = Field(default_factory=list)
    validation: ValidationSettings = Field(default_factory=ValidationSettings)
    balancing: BalancingSettings = Field(default_factory=BalancingSettings)
    captions: CaptionSettings = Field(default_factory=CaptionSettings)

    def axis_order(self) -> list[str]:
        preferred = [
            "framing",
            "camera",
            "lighting",
            "expression",
            "wardrobe",
            "environment",
            "quality_regime",
        ]
        ordered = [name for name in preferred if name in self.axes]
        ordered.extend(name for name in self.axes if name not in ordered)
        return ordered

    def planned_sample_count(self) -> int:
        return max(self.target_dataset_size, int(round(self.target_dataset_size * self.oversample_factor)))

    def resolved_backend(self) -> BackendSettings:
        backend = self.backend_config.model_copy(deep=True)
        if not backend.name:
            backend.name = self.backend
        if not backend.workflow_name:
            backend.workflow_name = self.workflow_name
        return backend


class PromptBundle(BaseModel):
    identity_core: list[str] = Field(default_factory=list)
    framing_block: list[str] = Field(default_factory=list)
    camera_block: list[str] = Field(default_factory=list)
    lighting_block: list[str] = Field(default_factory=list)
    environment_block: list[str] = Field(default_factory=list)
    expression_block: list[str] = Field(default_factory=list)
    wardrobe_block: list[str] = Field(default_factory=list)
    quality_block: list[str] = Field(default_factory=list)
    realism_block: list[str] = Field(default_factory=list)
    imperfection_block: list[str] = Field(default_factory=list)
    composition_block: list[str] = Field(default_factory=list)
    artifact_suppression_block: list[str] = Field(default_factory=list)
    positive_prompt: str = ""
    negative_prompt: str = ""


class PlannedSample(BaseModel):
    model_config = ConfigDict(extra="ignore")

    sample_id: str
    plan_index: int
    profile: str
    output_dir: str
    cluster_key: str
    job_index_within_profile: int
    reference_pool: str
    axes: dict[str, str]
    axis_tags: list[str] = Field(default_factory=list)
    imperfection_names: list[str] = Field(default_factory=list)
    prompt_blocks: dict[str, list[str]] = Field(default_factory=dict)
    positive_prompt: str
    negative_prompt: str
    generation_params: dict[str, Any] = Field(default_factory=dict)
    caption_blueprint: dict[str, Any] = Field(default_factory=dict)
    flags: dict[str, bool] = Field(default_factory=dict)
    quality_mode: str = "candid_train"
    risk_flags: list[str] = Field(default_factory=list)
    quota_matches: list[str] = Field(default_factory=list)
    planning_scores: dict[str, float] = Field(default_factory=dict)
    policy_notes: list[str] = Field(default_factory=list)
    backend_config: dict[str, Any] = Field(default_factory=dict)


class ExpansionManifest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    character_id: str
    engine_version: int
    backend: str
    workflow_name: str
    created_at: str
    config_fingerprint: str
    target_dataset_size: int
    planned_sample_count: int
    planned_samples: list[dict] = Field(default_factory=list)
    generated_samples: list[dict] = Field(default_factory=list)
    distributions: dict[str, dict[str, int]] = Field(default_factory=dict)
    planning_report: dict[str, Any] = Field(default_factory=dict)


class GenerationBackend(Protocol):
    name: str

    def generate_sample(
        self,
        *,
        char_id: str,
        sample: PlannedSample,
        checkpoint: str,
        output_dir: Path,
        ref_image_path: Path,
    ) -> list[Path]:
        ...


class UnsupportedBackend:
    name = "unsupported"

    def __init__(self, backend: BackendSettings, *_args: Any):
        self.backend = backend

    def generate_sample(
        self,
        *,
        char_id: str,
        sample: PlannedSample,
        checkpoint: str,
        output_dir: Path,
        ref_image_path: Path,
    ) -> list[Path]:
        raise NotImplementedError(
            f"Backend '{self.backend.name}' is declared but not implemented in this checkout"
        )


def load_dataset_expansion_settings() -> DatasetExpansionSettings:
    from .config import dataset_expansion_config, sdxl_runtime_settings

    raw = dataset_expansion_config()
    settings = DatasetExpansionSettings.model_validate(raw or {})
    backend = settings.resolved_backend()
    sdxl_settings = sdxl_runtime_settings()
    if not backend.vae_override and sdxl_settings["fp16_safe_vae"]:
        backend.vae_override = str(sdxl_settings["fp16_safe_vae"])
    if backend.decode_mode == "safe_default" and sdxl_settings["require_explicit_vae_for_fp16"]:
        backend.decode_mode = "require_explicit_vae"
    settings.backend_config = backend
    settings.backend = backend.name
    settings.workflow_name = backend.workflow_name
    return settings


def settings_fingerprint(settings: DatasetExpansionSettings) -> str:
    payload = json.dumps(settings.model_dump(mode="json"), sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:12]


def _fp16_checkpoint(checkpoint_name: str) -> bool:
    return "fp16" in str(checkpoint_name or "").lower()


def _workflow_uses_empty_latent(workflow_name: str) -> bool:
    from .runner import load_workflow

    try:
        workflow = load_workflow(workflow_name)
    except Exception:
        return False
    for node in workflow.values():
        if isinstance(node, dict) and node.get("class_type") == "EmptyLatentImage":
            return True
    return False


def _merged_recipe_presets(settings: DatasetExpansionSettings) -> dict[str, dict[str, Any]]:
    merged = {name: dict(value) for name, value in _BUILTIN_RECIPE_PRESETS.items()}
    for name, preset in settings.recipe_presets.items():
        base = dict(merged.get(name) or {})
        override = preset.model_dump(mode="json")
        base.setdefault("name", name)
        base["name"] = name
        base["robustness_enabled"] = bool(override.get("robustness_enabled", base.get("robustness_enabled", False)))
        base["render_overrides"] = {
            **dict(base.get("render_overrides") or {}),
            **dict(override.get("render_overrides") or {}),
        }
        base["prompt_overrides"] = {
            **dict(base.get("prompt_overrides") or {}),
            **dict(override.get("prompt_overrides") or {}),
        }
        base["notes"] = _dedupe_list(list(base.get("notes") or []) + list(override.get("notes") or []))
        merged[name] = base
    return merged


def resolve_recipe_preset(settings: DatasetExpansionSettings, preset_name: Optional[str] = None) -> dict[str, Any]:
    presets = _merged_recipe_presets(settings)
    fallback_name = str(settings.default_recipe_preset or "baseline_clean").strip() or "baseline_clean"
    if fallback_name not in presets:
        fallback_name = "baseline_clean"
    requested = str(preset_name or fallback_name).strip() or fallback_name
    resolved_name = requested if requested in presets else fallback_name
    preset = dict(presets[resolved_name])
    preset.setdefault("name", requested)
    preset.setdefault("robustness_enabled", False)
    preset.setdefault("render_overrides", {})
    preset.setdefault("prompt_overrides", {})
    preset.setdefault("notes", [])
    preset["name"] = resolved_name
    preset["requested_name"] = requested
    preset["fallback_used"] = requested != resolved_name
    preset["warning"] = (
        f"unknown recipe preset '{requested}', falling back to '{resolved_name}'"
        if requested != resolved_name
        else ""
    )
    return preset


def apply_expansion_runtime_overrides(
    settings: DatasetExpansionSettings,
    *,
    preset_name: Optional[str] = None,
    mini: bool = False,
    max_samples: Optional[int] = None,
    profile_names: Optional[list[str]] = None,
    seed_set: Optional[str] = None,
) -> tuple[DatasetExpansionSettings, dict[str, Any]]:
    runtime = settings.model_copy(deep=True)
    selected_profiles = [name for name in (profile_names or []) if str(name).strip()]
    if selected_profiles:
        allowed = set(selected_profiles)
        runtime.profiles = [profile for profile in runtime.profiles if profile.name in allowed]
    limit = max_samples if max_samples is not None else None
    if mini:
        runtime.target_dataset_size = min(int(runtime.target_dataset_size), int(limit or runtime.mini_target_count))
        runtime.oversample_factor = 1.0
    elif limit is not None:
        runtime.target_dataset_size = min(int(runtime.target_dataset_size), int(limit))
        runtime.oversample_factor = 1.0
    if seed_set == "smoke":
        runtime.random_seed = 101
    resolved_preset = resolve_recipe_preset(runtime, preset_name)
    runtime_report = {
        "preset": resolved_preset["name"],
        "requested_preset": resolved_preset["requested_name"],
        "preset_fallback_used": bool(resolved_preset["fallback_used"]),
        "preset_warning": resolved_preset["warning"],
        "mini_mode": bool(mini),
        "max_samples": int(limit) if limit is not None else None,
        "profiles": [profile.name for profile in runtime.profiles],
        "seed_set": seed_set or "default",
        "target_dataset_size": int(runtime.target_dataset_size),
        "planned_sample_count": int(runtime.planned_sample_count()),
    }
    return runtime, runtime_report


def backend_runtime_report(settings: DatasetExpansionSettings, checkpoint: str) -> dict[str, Any]:
    backend = settings.resolved_backend()
    explicit_vae = bool(backend.vae_override)
    fp16_checkpoint = _fp16_checkpoint(checkpoint)
    workflow_uses_empty_latent = _workflow_uses_empty_latent(backend.workflow_name)
    warning = ""
    if fp16_checkpoint and not explicit_vae:
        warning = "fp16 checkpoint using checkpoint-embedded VAE; explicit SDXL VAE override recommended"
    if backend.decode_mode == "require_explicit_vae" and not explicit_vae:
        raise ValueError("backend decode_mode=require_explicit_vae but no vae_override is configured")
    return {
        "backend_name": backend.name,
        "workflow_name": backend.workflow_name,
        "identity_adapter": backend.identity_adapter,
        "decode_mode": backend.decode_mode,
        "checkpoint": checkpoint,
        "vae_name": backend.vae_override or "checkpoint_embedded",
        "explicit_vae": explicit_vae,
        "fp16_checkpoint": fp16_checkpoint,
        "latent_source": "empty_latent" if workflow_uses_empty_latent else "unknown",
        "warning": warning,
    }


def identity_pack_preflight(character_dir: Path, settings: DatasetExpansionSettings) -> dict[str, Any]:
    from .character import identity_pack_completion_report
    from .config import generation_config

    required_views = list(settings.preconditions.required_identity_angles)
    if not required_views:
        required_views = [
            str(item.get("name")).strip()
            for item in generation_config().get("identity_pack", {}).get("angles", [])
            if str(item.get("name", "")).strip()
        ]
    report = identity_pack_completion_report(cdir=character_dir, required_views=required_views)
    report["strict"] = bool(settings.preconditions.require_identity_pack_complete)
    return report


class VariationPlanner:
    def __init__(
        self,
        settings: DatasetExpansionSettings,
        char: dict,
        *,
        recipe_preset_name: Optional[str] = None,
        existing_records: Optional[list[dict]] = None,
        existing_coverage_records: Optional[list[dict]] = None,
        existing_planned: Optional[list[dict]] = None,
    ):
        self.settings = settings
        self.char = char
        self.recipe_preset = resolve_recipe_preset(settings, recipe_preset_name)
        self.workflow_uses_empty_latent = _workflow_uses_empty_latent(settings.resolved_backend().workflow_name)
        self.rng = random.Random(int(settings.random_seed))
        self.existing_records = list(existing_records or [])
        self.existing_coverage_records = list(existing_coverage_records or self.existing_records)
        self.existing_planned = list(existing_planned or [])
        self.profile_counts: Counter[str] = Counter()
        self.axis_counts: dict[str, Counter[str]] = defaultdict(Counter)
        self.flag_counts: Counter[str] = Counter()
        self.cluster_counts: Counter[str] = Counter()
        self.combo_counts: Counter[tuple[Any, ...]] = Counter()
        self.quota_counts: Counter[str] = Counter()
        self.prevented_contradictions: Counter[str] = Counter()
        self.profile_job_indices: Counter[str] = Counter()
        self.next_plan_index = 0
        self.profile_targets = self._build_profile_targets()
        self.axis_minimums = self._build_axis_minimums()
        self.requested_axis_minimums = {
            axis_name: dict(option_targets)
            for axis_name, option_targets in self.axis_minimums.items()
        }
        self.quota_definitions = self._build_quota_definitions()
        self.catalog = self._build_catalog()
        self._apply_feasibility_caps()
        self._register_existing_state()

    def _quality_mode_spec(self, name: str) -> QualityModeSpec:
        for mode in self.settings.quality_modes:
            if mode.name == name:
                return mode
        return self.settings.quality_modes[0]

    def _quality_mode_for_selection(
        self,
        *,
        profile: ProfileConfig,
        selected: dict[str, VariationOption],
    ) -> str:
        camera_name = selected.get("camera").name if selected.get("camera") else ""
        lighting_name = selected.get("lighting").name if selected.get("lighting") else ""
        if profile.clean_portrait:
            return "clean_train"
        if profile.low_light or lighting_name in {"low_light_evening", "mixed_screen_light"}:
            return "low_light_train"
        if profile.selfie or camera_name in {"phone_selfie", "mirror_selfie", "top_down_handheld"}:
            return "phone_train"
        return "candid_train"

    def _selection_contradictions(
        self,
        *,
        quality_mode: str,
        selected: dict[str, VariationOption],
    ) -> list[str]:
        spec = self._quality_mode_spec(quality_mode)
        camera_name = selected.get("camera").name if selected.get("camera") else ""
        quality_name = selected.get("quality_regime").name if selected.get("quality_regime") else ""
        contradictions: list[str] = []
        if spec.allowed_cameras and camera_name not in spec.allowed_cameras:
            contradictions.append(f"camera_not_allowed_for_{quality_mode}")
        if spec.allowed_quality_regimes and quality_name not in spec.allowed_quality_regimes:
            contradictions.append(f"quality_regime_not_allowed_for_{quality_mode}")
        return contradictions

    def _build_profile_targets(self) -> dict[str, float]:
        enabled_profiles = [profile for profile in self.settings.profiles if profile.enabled]
        total_weight = sum(max(profile.weight, 0.01) for profile in enabled_profiles) or 1.0
        planned = self.settings.planned_sample_count()
        return {
            profile.name: (max(profile.weight, 0.01) / total_weight) * planned
            for profile in enabled_profiles
        }

    def _allowed_options_for_profile(self, profile: ProfileConfig, axis_name: str) -> list[VariationOption]:
        axis_cfg = self.settings.axes.get(axis_name)
        if axis_cfg is None or not axis_cfg.enabled:
            return []
        allowed_names = set(profile.axes.get(axis_name, []))
        options = []
        for option in axis_cfg.options:
            if not option.enabled:
                continue
            if allowed_names and option.name not in allowed_names:
                continue
            if axis_name == "quality_regime" and option.robustness_only and not self.recipe_preset["robustness_enabled"]:
                continue
            options.append(option)
        return options

    def _build_axis_minimums(self) -> dict[str, dict[str, int]]:
        minimums: dict[str, dict[str, int]] = defaultdict(dict)
        per_value_minimum = max(0, int(self.settings.planning.per_axis_value_minimum))
        for profile in self.settings.profiles:
            if not profile.enabled:
                continue
            for axis_name in self.settings.axis_order():
                for option in self._allowed_options_for_profile(profile, axis_name):
                    minimums[axis_name].setdefault(option.name, per_value_minimum)
        return dict(minimums)

    def _quota_target_count(self, quota: PlanningQuota) -> dict[str, Optional[int]]:
        total = self.settings.planned_sample_count()
        min_count = quota.min_count
        max_count = quota.max_count
        if quota.min_ratio is not None:
            min_count = max(min_count, int(round(float(quota.min_ratio) * total)))
        if quota.max_ratio is not None:
            ratio_cap = int(round(float(quota.max_ratio) * total))
            max_count = ratio_cap if max_count is None else min(max_count, ratio_cap)
        return {"min_count": min_count, "max_count": max_count}

    def _build_quota_definitions(self) -> dict[str, dict[str, Any]]:
        definitions: dict[str, dict[str, Any]] = {}
        flag_quota_map = {
            "selfie_ratio": "selfie",
            "low_light_ratio": "low_light",
            "full_body_ratio": "full_body",
            "mirror_ratio": "mirror",
            "visible_hands_ratio": "visible_hands",
            "hard_daylight_ratio": "hard_daylight",
            "close_portrait_ratio": "close_portrait",
        }
        regime_targets = dict(self.settings.planning.regime_targets)
        if not regime_targets:
            regime_targets.update(self.settings.balancing.special_mins)
        for quota_name, ratio in regime_targets.items():
            flag_name = flag_quota_map.get(quota_name)
            if not flag_name:
                continue
            definitions[quota_name] = {
                "quota": PlanningQuota(name=quota_name, min_ratio=float(ratio), flags=[flag_name]),
                **self._quota_target_count(PlanningQuota(name=quota_name, min_ratio=float(ratio), flags=[flag_name])),
            }
        for quota in self.settings.planning.cross_axis_quotas:
            definitions[quota.name] = {
                "quota": quota,
                **self._quota_target_count(quota),
            }
        return definitions

    def _record_combo_key(self, profile: str, axes: dict[str, str], imperfection_names: list[str]) -> tuple[Any, ...]:
        return (
            profile,
            tuple(sorted((axis_name, option_name) for axis_name, option_name in axes.items())),
            tuple(sorted(imperfection_names)),
        )

    def _candidate_matches_quota(self, candidate: dict[str, Any], quota: PlanningQuota) -> bool:
        return self._matches_quota(
            profile=candidate["profile"].name,
            axes={axis_name: option.name for axis_name, option in candidate["selected"].items()},
            flags=candidate["potential_flags"],
            imperfection_names=[item.name for item in candidate["compatible_imperfections"]],
            quota=quota,
        )

    def _apply_feasibility_caps(self) -> None:
        planned = self.settings.planned_sample_count()
        for axis_name, option_targets in self.axis_minimums.items():
            option_count = max(1, len(option_targets))
            feasible_per_value = max(0, planned // option_count)
            if feasible_per_value <= 0:
                feasible_per_value = 1 if planned > 0 else 0
            for option_name, target_min in list(option_targets.items()):
                option_targets[option_name] = min(int(target_min), int(feasible_per_value))
        max_same_combo = max(1, int(self.settings.planning.max_same_combo))
        for quota_name, quota_meta in self.quota_definitions.items():
            quota = quota_meta["quota"]
            candidate_capacity = sum(
                1 for candidate in self.catalog if self._candidate_matches_quota(candidate, quota)
            ) * max_same_combo
            requested_min = int(quota_meta.get("min_count") or 0)
            quota_meta["requested_min_count"] = requested_min
            quota_meta["candidate_capacity"] = candidate_capacity
            quota_meta["min_count"] = min(requested_min, candidate_capacity, planned)

    def _parse_existing_job_index(self, profile: str, record: dict) -> int:
        if "job_index_within_profile" in record:
            try:
                return int(record["job_index_within_profile"])
            except Exception:
                return 0
        sample_id = str(record.get("sample_id", ""))
        if sample_id.startswith(f"{profile}_"):
            suffix = sample_id.rsplit("_", 1)[-1]
            if suffix.isdigit():
                return int(suffix)
        return 0

    def _register_seen_record(self, record: dict) -> None:
        profile = str(record.get("profile") or "unknown")
        axes = dict(record.get("axes") or {})
        imperfection_names = list(record.get("imperfection_names") or [])
        combo_key = self._record_combo_key(profile, axes, imperfection_names)
        self.combo_counts[combo_key] += 1
        self.cluster_counts[str(record.get("cluster_key") or profile)] += 1

    def _register_coverage_record(self, record: dict) -> None:
        profile = str(record.get("profile") or "unknown")
        axes = dict(record.get("axes") or {})
        flags = dict(record.get("flags") or {})
        imperfection_names = list(record.get("imperfection_names") or [])
        self.profile_counts[profile] += 1
        for axis_name, option_name in axes.items():
            self.axis_counts[axis_name][option_name] += 1
        for flag_name, enabled in flags.items():
            if enabled:
                self.flag_counts[flag_name] += 1
        for quota_name, quota_meta in self.quota_definitions.items():
            quota = quota_meta["quota"]
            if self._matches_quota(profile=profile, axes=axes, flags=flags, imperfection_names=imperfection_names, quota=quota):
                self.quota_counts[quota_name] += 1

    def _register_existing_state(self) -> None:
        for planned in self.existing_planned:
            profile = str(planned.get("profile") or "unknown")
            self.profile_job_indices[profile] = max(
                self.profile_job_indices[profile],
                self._parse_existing_job_index(profile, planned) + 1,
            )
            self.next_plan_index = max(self.next_plan_index, int(planned.get("plan_index", 0)) + 1)
        for record in self.existing_records:
            profile = str(record.get("profile") or "unknown")
            self.profile_job_indices[profile] = max(
                self.profile_job_indices[profile],
                self._parse_existing_job_index(profile, record) + 1,
            )
            self.next_plan_index = max(self.next_plan_index, int(record.get("plan_index", 0)) + 1)
            self._register_seen_record(record)
        for record in self.existing_coverage_records:
            self._register_coverage_record(record)

    def _build_catalog(self) -> list[dict[str, Any]]:
        catalog: list[dict[str, Any]] = []
        for profile in self.settings.profiles:
            if not profile.enabled:
                continue
            axis_options = {
                axis_name: self._allowed_options_for_profile(profile, axis_name)
                for axis_name in self.settings.axis_order()
            }
            if any(not axis_options[axis_name] for axis_name in self.settings.axis_order()):
                continue
            option_products = itertools.product(*(axis_options[axis_name] for axis_name in self.settings.axis_order()))
            for option_tuple in option_products:
                selected = {
                    axis_name: option_tuple[index]
                    for index, axis_name in enumerate(self.settings.axis_order())
                }
                quality_mode = self._quality_mode_for_selection(profile=profile, selected=selected)
                contradictions = self._selection_contradictions(quality_mode=quality_mode, selected=selected)
                if contradictions:
                    for reason in contradictions:
                        self.prevented_contradictions[reason] += 1
                    continue
                flags = self._flags_for_profile(profile=profile, selected=selected, imperfection_names=[])
                compatible_imperfections = self._compatible_imperfections(profile=profile, selected=selected)
                cluster_key = self._cluster_key(profile, selected)
                base_tags = self._selection_tags(profile=profile, selected=selected, imperfection_names=[])
                combo_key = self._record_combo_key(
                    profile.name,
                    {axis_name: option.name for axis_name, option in selected.items()},
                    [],
                )
                catalog.append({
                    "profile": profile,
                    "selected": selected,
                    "base_flags": flags,
                    "potential_flags": self._potential_flags(profile=profile, selected=selected),
                    "base_tags": base_tags,
                    "cluster_key": cluster_key,
                    "combo_key": combo_key,
                    "quality_mode": quality_mode,
                    "prevented_contradictions": contradictions,
                    "compatible_imperfections": compatible_imperfections,
                    "base_weight": float(profile.weight) + sum(float(option.weight) for option in selected.values()) * 0.05,
                })
        return catalog

    def _selection_tags(
        self,
        *,
        profile: ProfileConfig,
        selected: dict[str, VariationOption],
        imperfection_names: list[str],
    ) -> set[str]:
        tags: set[str] = set(profile.tags)
        tags.add(profile.name)
        for axis_name, option in selected.items():
            tags.add(axis_name)
            tags.add(option.name)
            tags.update(option.tags)
        tags.update(imperfection_names)
        return tags

    def _flags_for_profile(
        self,
        *,
        profile: ProfileConfig,
        selected: dict[str, VariationOption],
        imperfection_names: list[str],
    ) -> dict[str, bool]:
        all_tags = self._selection_tags(profile=profile, selected=selected, imperfection_names=imperfection_names)
        environment_name = selected.get("environment").name if selected.get("environment") else ""
        camera_name = selected.get("camera").name if selected.get("camera") else ""
        lighting_name = selected.get("lighting").name if selected.get("lighting") else ""
        framing_name = selected.get("framing").name if selected.get("framing") else ""
        return {
            "selfie": bool(profile.selfie or "selfie" in all_tags),
            "low_light": bool(profile.low_light or "low_light" in all_tags),
            "full_body": bool(profile.full_body or framing_name == "full_body"),
            "clean_portrait": bool(profile.clean_portrait),
            "close_portrait": framing_name in {"extreme_closeup", "head_shoulders"},
            "mirror": camera_name == "mirror_selfie" or environment_name == "mirror_bathroom",
            "visible_hands": "hand_near_face" in imperfection_names,
            "hard_daylight": lighting_name == "harsh_sunlight",
        }

    def _filtered_identity_parts(self) -> list[str]:
        char_description = str(self.char.get("description", "")).strip()
        raw_parts = _split_prompt_tags(str(self.char.get("positive_prompt_base", "")).strip())
        cleaned: list[str] = []
        for part in raw_parts:
            lowered = part.lower()
            if any(token in lowered for token in _IDENTITY_PROMPT_BLOCKLIST):
                continue
            if any(token in lowered for token in _IDENTITY_STYLE_BLOCKLIST):
                continue
            cleaned.append(part)
        return _dedupe_list(([char_description] if char_description else []) + cleaned)

    def _compact_identity_lock_phrases(self) -> list[str]:
        phrases = _dedupe_list(list(self.settings.identity.lock_prompt_phrases))
        if len(phrases) <= 2:
            return phrases
        anchors = [phrases[0]]
        tail = next((phrase for phrase in reversed(phrases) if phrase != anchors[0]), "")
        if tail:
            anchors.append(tail)
        return _dedupe_list(anchors)

    def _compact_identity_core(self) -> list[str]:
        filtered = list(self._filtered_identity_parts())
        max_identity_parts = max(2, int(self.recipe_preset.get("prompt_overrides", {}).get(
            "max_identity_parts",
            self.settings.prompt_blocks.max_identity_parts,
        )))
        compacted: list[str] = []
        if filtered:
            compacted.append(filtered[0])
        for part in filtered[1:]:
            if len(compacted) >= max_identity_parts - 2:
                break
            compacted.append(part)
        lock_phrases = self._compact_identity_lock_phrases()
        if lock_phrases and len(compacted) < max_identity_parts:
            compacted.append(lock_phrases[0])
        core_prompt_tags = _dedupe_list(list(self.settings.identity.core_prompt_tags))
        if core_prompt_tags and len(compacted) < max_identity_parts:
            compacted.append(core_prompt_tags[0])
        return _dedupe_list(compacted)[:max_identity_parts]

    def _policy_for_selection(
        self,
        *,
        profile: ProfileConfig,
        selected: dict[str, VariationOption],
    ) -> dict[str, Any]:
        camera_name = selected.get("camera").name if selected.get("camera") else ""
        framing_name = selected.get("framing").name if selected.get("framing") else ""
        quality_name = selected.get("quality_regime").name if selected.get("quality_regime") else ""
        quality_mode = self._quality_mode_for_selection(profile=profile, selected=selected)
        quality_spec = self._quality_mode_spec(quality_mode)
        contradictions = self._selection_contradictions(quality_mode=quality_mode, selected=selected)

        policy = {
            "blocked_imperfections": set(quality_spec.blocked_imperfections),
            "probability_scale": 1.0,
            "max_imperfections": 2,
            "positive_hints": [],
            "negative_hints": [],
            "notes": [],
            "strict_face_visibility": False,
            "require_full_subject": False,
            "quality_mode": quality_mode,
            "composition_strictness": quality_spec.composition_strictness,
            "visibility_strictness": quality_spec.visibility_strictness,
            "contradictions": contradictions,
        }
        policy["notes"].append(f"recipe_preset: {self.recipe_preset['name']}")
        if not self.recipe_preset["robustness_enabled"]:
            policy["notes"].append("robustness augmentation disabled")
        if self.recipe_preset["name"] == "robustness_aug":
            policy["max_imperfections"] = min(int(policy["max_imperfections"]), 1)
            policy["notes"].append("robustness_aug preset: limit to one augmentation imperfection")

        if profile.clean_portrait:
            policy["blocked_imperfections"].update({"framing_miss", "hand_near_face"})
            policy["probability_scale"] = 0.35
            policy["max_imperfections"] = 1
            policy["notes"].append("clean_portrait policy: disruptive imperfections reduced")
        if framing_name == "extreme_closeup":
            policy["blocked_imperfections"].update({"framing_miss", "hand_near_face", "hair_crossing_face"})
            policy["probability_scale"] = min(float(policy["probability_scale"]), 0.2)
            policy["max_imperfections"] = 0
            policy["strict_face_visibility"] = True
            policy["positive_hints"].extend(["full face visible", "face centered in frame"])
            policy["negative_hints"].extend(["cropped out face", "face mostly out of frame", "hand covering face"])
            policy["notes"].append("extreme_closeup guard: keep face fully visible")
        if profile.full_body or framing_name == "full_body":
            policy["blocked_imperfections"].add("framing_miss")
            policy["probability_scale"] = min(float(policy["probability_scale"]), 0.5)
            policy["require_full_subject"] = True
            policy["positive_hints"].extend(["full body fully visible", "entire subject in frame"])
            policy["negative_hints"].extend(["cropped feet", "cropped legs", "subject cut off"])
            policy["notes"].append("full_body guard: keep full subject present")
        if camera_name in {"phone_selfie", "mirror_selfie", "top_down_handheld"}:
            policy["notes"].append(f"camera consistency: {camera_name}")
        if quality_mode == "phone_train":
            policy["probability_scale"] = min(float(policy["probability_scale"]), 0.7)
            policy["max_imperfections"] = min(int(policy["max_imperfections"]), 1)
            policy["notes"].append("phone_train mode: keep camera and quality regime aligned")
        if quality_mode == "low_light_train":
            policy["notes"].append("low_light_train mode: visible subject required, contrast relaxed in curation")
        if contradictions:
            policy["notes"].append("contradiction prevented: " + ", ".join(contradictions))
        return policy

    def _compatible_imperfections(
        self,
        *,
        profile: ProfileConfig,
        selected: dict[str, VariationOption],
    ) -> list[ImperfectionConfig]:
        policy = self._policy_for_selection(profile=profile, selected=selected)
        selected_tags = self._selection_tags(profile=profile, selected=selected, imperfection_names=[])
        compatible: list[ImperfectionConfig] = []
        for imperfection in self.settings.imperfections:
            if not imperfection.enabled:
                continue
            if imperfection.robustness_only and not self.recipe_preset["robustness_enabled"]:
                continue
            if imperfection.name in policy["blocked_imperfections"]:
                continue
            if imperfection.requires_any_tags and not any(tag in selected_tags for tag in imperfection.requires_any_tags):
                continue
            if imperfection.excludes_tags and any(tag in selected_tags for tag in imperfection.excludes_tags):
                continue
            compatible.append(imperfection)
        return compatible

    def _planned_risk_flags(
        self,
        *,
        profile: ProfileConfig,
        selected: dict[str, VariationOption],
        policy: dict[str, Any],
    ) -> list[str]:
        framing_name = selected.get("framing").name if selected.get("framing") else ""
        risk_flags: list[str] = []
        if framing_name == "extreme_closeup":
            risk_flags.append("face_partially_out_of_frame")
        if framing_name == "full_body":
            risk_flags.append("body_truncated")
            risk_flags.append("face_too_small")
        if policy.get("contradictions"):
            risk_flags.append("contradiction_risk")
        if policy.get("strict_face_visibility"):
            risk_flags.append("strict_face_visibility")
        if profile.full_body:
            risk_flags.append("full_subject_required")
        return _dedupe_list(risk_flags)

    def _potential_flags(
        self,
        *,
        profile: ProfileConfig,
        selected: dict[str, VariationOption],
    ) -> dict[str, bool]:
        flags = self._flags_for_profile(profile=profile, selected=selected, imperfection_names=[])
        imperfection_names = [item.name for item in self._compatible_imperfections(profile=profile, selected=selected)]
        potential_flags = self._flags_for_profile(profile=profile, selected=selected, imperfection_names=imperfection_names)
        for flag_name, enabled in potential_flags.items():
            if enabled:
                flags[flag_name] = True
        return flags

    def _matches_quota(
        self,
        *,
        profile: str,
        axes: dict[str, str],
        flags: dict[str, bool],
        imperfection_names: list[str],
        quota: PlanningQuota,
    ) -> bool:
        if quota.profiles and profile not in quota.profiles:
            return False
        for axis_name, values in quota.axes.items():
            if axes.get(axis_name) not in values:
                return False
        for flag_name in quota.flags:
            if not flags.get(flag_name, False):
                return False
        for imperfection_name in quota.imperfection_names:
            if imperfection_name not in imperfection_names:
                return False
        return True

    def _candidate_quota_matches(
        self,
        *,
        profile: ProfileConfig,
        selected: dict[str, VariationOption],
        flags: dict[str, bool],
        imperfection_names: list[str],
    ) -> list[str]:
        axes = {axis_name: option.name for axis_name, option in selected.items()}
        matches: list[str] = []
        for quota_name, quota_meta in self.quota_definitions.items():
            quota = quota_meta["quota"]
            if self._matches_quota(
                profile=profile.name,
                axes=axes,
                flags=flags,
                imperfection_names=imperfection_names,
                quota=quota,
            ):
                matches.append(quota_name)
        return matches

    def _build_prompt_bundle(
        self,
        *,
        profile: ProfileConfig,
        selected: dict[str, VariationOption],
        imperfections: list[ImperfectionConfig],
    ) -> PromptBundle:
        policy = self._policy_for_selection(profile=profile, selected=selected)
        identity_core = self._compact_identity_core()
        framing_block = [selected.get("framing").prompt if selected.get("framing") else ""]
        camera_block = [selected.get("camera").prompt if selected.get("camera") else ""]
        lighting_block = [selected.get("lighting").prompt if selected.get("lighting") else ""]
        environment_block = [selected.get("environment").prompt if selected.get("environment") else ""]
        expression_block = [selected.get("expression").prompt if selected.get("expression") else ""]
        wardrobe_block = [selected.get("wardrobe").prompt if selected.get("wardrobe") else ""]
        quality_block = [selected.get("quality_regime").prompt if selected.get("quality_regime") else ""]
        realism_limit = max(0, int(self.recipe_preset.get("prompt_overrides", {}).get(
            "max_realism_tags",
            self.settings.prompt_blocks.max_realism_tags,
        )))
        realism_block = list(self.settings.prompt_blocks.realism_texture)[:realism_limit]
        imperfection_block = [item.prompt for item in imperfections]
        composition_block = list(policy["positive_hints"])
        artifact_suppression_block = list(self.settings.prompt_blocks.artifact_suppression) + list(policy["negative_hints"])
        negative_base = str(
            self.char.get("negative_prompt", "ugly, deformed, bad anatomy, blurry")
        ).strip()
        identity_clause = _join_prompt_parts(identity_core)
        framing_camera_clause = _join_prompt_parts(framing_block + camera_block + composition_block[:1])
        lighting_clause = _join_prompt_parts(lighting_block)
        environment_clause = _join_prompt_parts(environment_block)
        wardrobe_expression_clause = _join_prompt_parts(wardrobe_block + expression_block)
        quality_clause = _join_prompt_parts(quality_block + realism_block + imperfection_block)
        positive_prompt = _join_prompt_parts(
            [
                identity_clause,
                framing_camera_clause,
                lighting_clause,
                environment_clause,
                wardrobe_expression_clause,
                quality_clause,
            ]
        )
        negative_prompt = _join_prompt_parts([negative_base] + artifact_suppression_block)
        return PromptBundle(
            identity_core=identity_core,
            framing_block=_dedupe_list(framing_block),
            camera_block=_dedupe_list(camera_block),
            lighting_block=_dedupe_list(lighting_block),
            environment_block=_dedupe_list(environment_block),
            expression_block=_dedupe_list(expression_block),
            wardrobe_block=_dedupe_list(wardrobe_block),
            quality_block=_dedupe_list(quality_block),
            realism_block=_dedupe_list(realism_block),
            imperfection_block=_dedupe_list(imperfection_block),
            composition_block=_dedupe_list(composition_block),
            artifact_suppression_block=_dedupe_list(artifact_suppression_block),
            positive_prompt=positive_prompt,
            negative_prompt=negative_prompt,
        )

    def _build_generation_params(
        self,
        *,
        profile: ProfileConfig,
        selected: dict[str, VariationOption],
        prompt_bundle: PromptBundle,
    ) -> dict[str, Any]:
        params = dict(self.settings.render_defaults.model_dump(mode="python"))
        backend = self.settings.resolved_backend()
        params.update(profile.generation_overrides)
        for option in selected.values():
            params.update(option.generation_overrides)
        params.update(dict(self.recipe_preset.get("render_overrides") or {}))
        params["recipe_preset"] = str(self.recipe_preset["name"])
        params["preset_name"] = str(self.recipe_preset["name"])
        params["preset_warning"] = str(self.recipe_preset.get("warning") or "")
        params["generation_mode"] = str(params.get("generation_mode") or self.settings.render_defaults.generation_mode)
        params["latent_source"] = "empty_latent" if self.workflow_uses_empty_latent else "unknown"
        requested_denoise = float(params.get("denoise_strength", 1.0))
        params["requested_denoise_strength"] = requested_denoise
        if params["generation_mode"] == "txt2img" and params["latent_source"] == "empty_latent":
            params["denoise_strength"] = 1.0
            params["denoise_reason"] = "empty_latent_txt2img_forced_full_denoise"
        else:
            params["denoise_reason"] = "configured"
        params["effective_denoise_strength"] = float(params.get("denoise_strength", requested_denoise))
        params["positive_prompt"] = prompt_bundle.positive_prompt
        params["negative_prompt"] = prompt_bundle.negative_prompt
        if backend.vae_override:
            params["vae_name"] = backend.vae_override
        params["backend_name"] = backend.name
        params["backend_decode_mode"] = backend.decode_mode
        params["identity_adapter"] = backend.identity_adapter
        return params

    def _build_caption_blueprint(
        self,
        *,
        profile: ProfileConfig,
        selected: dict[str, VariationOption],
        imperfections: list[ImperfectionConfig],
        flags: dict[str, bool],
    ) -> dict[str, Any]:
        core_tags = _dedupe_list(
            list(self.settings.identity.core_caption_tags)
            + list(self.settings.captions.core_identity_tags)
        )
        variable_tags: list[str] = []
        variable_axis_values: dict[str, str] = {}
        for axis_name in self.settings.captions.variable_axes or self.settings.axis_order():
            option = selected.get(axis_name)
            if option is None:
                continue
            variable_axis_values[axis_name] = option.name
            variable_tags.extend(option.caption_tags or [option.name.replace("_", " ")])
        variable_tags.extend(tag for item in imperfections for tag in item.caption_tags)
        return {
            "core_identity_tags": core_tags,
            "variable_tags": _dedupe_list(variable_tags),
            "variable_axis_values": variable_axis_values,
            "profile": profile.name,
            "flags": flags,
        }

    def _cluster_key(self, profile: ProfileConfig, selected: dict[str, VariationOption]) -> str:
        parts = [
            profile.name,
            selected.get("framing").name if selected.get("framing") else "none",
            selected.get("lighting").name if selected.get("lighting") else "none",
            selected.get("environment").name if selected.get("environment") else "none",
            selected.get("quality_regime").name if selected.get("quality_regime") else "none",
        ]
        return "|".join(parts)

    def _score_candidate(self, candidate: dict[str, Any]) -> tuple[float, list[str], dict[str, float]]:
        profile: ProfileConfig = candidate["profile"]
        selected: dict[str, VariationOption] = candidate["selected"]
        potential_flags = candidate["potential_flags"]
        coverage_score = 0.0
        quota_matches: list[str] = []
        scarcity_score = 0.0
        axis_priority_map = {
            axis_name: float(len(self.settings.planning.axis_priority) - index)
            for index, axis_name in enumerate(self.settings.planning.axis_priority)
        }
        profile_deficit = max(0.0, self.profile_targets.get(profile.name, 0.0) - float(self.profile_counts[profile.name]))
        coverage_score += profile_deficit * 2.0
        if profile_deficit > 0:
            quota_matches.append(f"profile:{profile.name}")
        for axis_name, option in selected.items():
            axis_minimum = self.axis_minimums.get(axis_name, {}).get(option.name, 0)
            deficit = axis_minimum - self.axis_counts[axis_name][option.name]
            axis_priority_weight = max(1.0, axis_priority_map.get(axis_name, 1.0))
            if deficit > 0:
                coverage_score += (30.0 + (deficit * 3.0)) * axis_priority_weight
                quota_matches.append(f"{axis_name}:{option.name}")
            scarcity_score += (
                float(option.weight) / float(self.axis_counts[axis_name][option.name] + 1)
            ) * float(self.settings.planning.scarcity_boost) * min(1.5, axis_priority_weight)
        for quota_name, quota_meta in self.quota_definitions.items():
            deficit = int(quota_meta.get("min_count") or 0) - self.quota_counts[quota_name]
            if deficit <= 0:
                continue
            quota = quota_meta["quota"]
            if self._matches_quota(
                profile=profile.name,
                axes={axis_name: option.name for axis_name, option in selected.items()},
                flags=potential_flags,
                imperfection_names=[item.name for item in candidate["compatible_imperfections"]],
                quota=quota,
            ):
                coverage_score += 60.0 + float(deficit * 4.0)
                quota_matches.append(quota_name)
        cluster_bonus = float(self.settings.planning.cluster_novelty_boost) / float(
            self.cluster_counts[candidate["cluster_key"]] + 1
        )
        combo_penalty = float(self.combo_counts[candidate["combo_key"]]) * 1000.0
        score = coverage_score + scarcity_score + cluster_bonus + float(candidate["base_weight"]) - combo_penalty
        score += self.rng.random() * 0.01
        return score, _dedupe_list(quota_matches), {
            "coverage_score": round(coverage_score, 4),
            "scarcity_score": round(scarcity_score, 4),
            "cluster_bonus": round(cluster_bonus, 4),
            "base_weight": round(float(candidate["base_weight"]), 4),
        }

    def _choose_imperfections(
        self,
        *,
        profile: ProfileConfig,
        selected: dict[str, VariationOption],
        quota_matches: list[str],
    ) -> list[ImperfectionConfig]:
        policy = self._policy_for_selection(profile=profile, selected=selected)
        compatible = self._compatible_imperfections(profile=profile, selected=selected)
        chosen: list[ImperfectionConfig] = []
        required_by_quota = False
        if any("visible_hands_ratio" == quota_name for quota_name in quota_matches):
            hand_option = next((item for item in compatible if item.name == "hand_near_face"), None)
            if hand_option is not None:
                chosen.append(hand_option)
                required_by_quota = True
        for imperfection in compatible:
            if imperfection in chosen:
                continue
            probability = float(imperfection.probability) * float(policy["probability_scale"])
            if required_by_quota and imperfection.name == "hand_near_face":
                probability = 1.0
            if self.rng.random() <= probability:
                chosen.append(imperfection)
        chosen.sort(key=lambda item: item.weight, reverse=True)
        return chosen[: max(0, int(policy["max_imperfections"]))]

    def _apply_selected_sample(self, sample: PlannedSample) -> None:
        self.profile_counts[sample.profile] += 1
        self.cluster_counts[sample.cluster_key] += 1
        combo_key = self._record_combo_key(sample.profile, sample.axes, sample.imperfection_names)
        self.combo_counts[combo_key] += 1
        for axis_name, option_name in sample.axes.items():
            self.axis_counts[axis_name][option_name] += 1
        for flag_name, enabled in sample.flags.items():
            if enabled:
                self.flag_counts[flag_name] += 1
        for quota_name in sample.quota_matches:
            if quota_name in self.quota_definitions:
                self.quota_counts[quota_name] += 1

    def _materialize_candidate(self, candidate: dict[str, Any]) -> PlannedSample:
        profile: ProfileConfig = candidate["profile"]
        selected: dict[str, VariationOption] = candidate["selected"]
        policy = self._policy_for_selection(profile=profile, selected=selected)
        quota_matches = list(candidate["quota_matches"])
        imperfections = self._choose_imperfections(
            profile=profile,
            selected=selected,
            quota_matches=quota_matches,
        )
        imperfection_names = [item.name for item in imperfections]
        flags = self._flags_for_profile(profile=profile, selected=selected, imperfection_names=imperfection_names)
        quota_matches = self._candidate_quota_matches(
            profile=profile,
            selected=selected,
            flags=flags,
            imperfection_names=imperfection_names,
        ) + [match for match in quota_matches if match.startswith("profile:") or ":" in match]
        prompt_bundle = self._build_prompt_bundle(
            profile=profile,
            selected=selected,
            imperfections=imperfections,
        )
        generation_params = self._build_generation_params(
            profile=profile,
            selected=selected,
            prompt_bundle=prompt_bundle,
        )
        caption_blueprint = self._build_caption_blueprint(
            profile=profile,
            selected=selected,
            imperfections=imperfections,
            flags=flags,
        )
        risk_flags = self._planned_risk_flags(
            profile=profile,
            selected=selected,
            policy=policy,
        )
        sample = PlannedSample(
            sample_id=f"{profile.name}_{self.profile_job_indices[profile.name]:04d}",
            plan_index=self.next_plan_index,
            profile=profile.name,
            output_dir=profile.output_dir_name,
            cluster_key=candidate["cluster_key"],
            job_index_within_profile=self.profile_job_indices[profile.name],
            reference_pool=profile.reference_pool or self.settings.identity.reference_pool_default,
            axes={axis_name: option.name for axis_name, option in selected.items()},
            axis_tags=sorted(self._selection_tags(profile=profile, selected=selected, imperfection_names=imperfection_names)),
            imperfection_names=imperfection_names,
            prompt_blocks=prompt_bundle.model_dump(
                mode="json",
                exclude={"positive_prompt", "negative_prompt"},
            ),
            positive_prompt=prompt_bundle.positive_prompt,
            negative_prompt=prompt_bundle.negative_prompt,
            generation_params=generation_params,
            caption_blueprint=caption_blueprint,
            flags=flags,
            quality_mode=str(policy["quality_mode"]),
            risk_flags=risk_flags,
            quota_matches=_dedupe_list(quota_matches),
            planning_scores=dict(candidate["planning_scores"]),
            policy_notes=list(policy["notes"]),
            backend_config={
                **self.settings.resolved_backend().model_dump(mode="json"),
                "recipe_preset": self.recipe_preset["name"],
                "robustness_enabled": bool(self.recipe_preset["robustness_enabled"]),
            },
        )
        self.profile_job_indices[profile.name] += 1
        self.next_plan_index += 1
        self._apply_selected_sample(sample)
        return sample

    def coverage_report(self) -> dict[str, Any]:
        quota_status = {}
        for quota_name, quota_meta in self.quota_definitions.items():
            quota_status[quota_name] = {
                "observed": int(self.quota_counts[quota_name]),
                "target_min": int(quota_meta.get("min_count") or 0),
                "requested_min": int(quota_meta.get("requested_min_count") or int(quota_meta.get("min_count") or 0)),
                "candidate_capacity": int(quota_meta.get("candidate_capacity") or 0),
                "target_max": quota_meta.get("max_count"),
                "unfillable": int(quota_meta.get("requested_min_count") or 0) > int(quota_meta.get("min_count") or 0),
            }
        axis_status = {
            axis_name: {
                option_name: {
                    "observed": int(self.axis_counts[axis_name][option_name]),
                    "target_min": int(target_min),
                    "requested_target_min": int(self.requested_axis_minimums.get(axis_name, {}).get(option_name, target_min)),
                    "adapted": int(self.requested_axis_minimums.get(axis_name, {}).get(option_name, target_min)) != int(target_min),
                }
                for option_name, target_min in option_targets.items()
            }
            for axis_name, option_targets in self.axis_minimums.items()
        }
        return {
            "profile_counts": dict(self.profile_counts),
            "profile_targets": {name: round(value, 2) for name, value in self.profile_targets.items()},
            "axis_status": axis_status,
            "quota_status": quota_status,
            "prevented_contradictions": dict(self.prevented_contradictions),
            "coverage_basis_count": len(self.existing_coverage_records),
            "seen_generation_count": len(self.existing_records),
        }

    def required_backfill_count(self) -> int:
        axis_deficits: dict[str, int] = {}
        for axis_name, option_targets in self.axis_minimums.items():
            axis_deficit = 0
            for option_name, target_min in option_targets.items():
                axis_deficit += max(0, int(target_min) - int(self.axis_counts[axis_name][option_name]))
            axis_deficits[axis_name] = axis_deficit
        quota_deficits: list[int] = []
        for quota_name, quota_meta in self.quota_definitions.items():
            quota_deficits.append(max(0, int(quota_meta.get("min_count") or 0) - int(self.quota_counts[quota_name])))
        profile_deficit = max(
            0,
            int(round(sum(max(0.0, self.profile_targets.get(profile.name, 0.0) - float(self.profile_counts[profile.name])) for profile in self.settings.profiles if profile.enabled))),
        )
        return max(
            profile_deficit,
            max(axis_deficits.values(), default=0),
            max(quota_deficits, default=0),
        )

    def plan(self, additional_count: Optional[int] = None) -> list[PlannedSample]:
        plans: list[PlannedSample] = []
        count = max(0, int(additional_count if additional_count is not None else self.settings.planned_sample_count()))
        for _ in range(count):
            available = []
            for candidate in self.catalog:
                if self.combo_counts[candidate["combo_key"]] >= max(1, int(self.settings.planning.max_same_combo)):
                    continue
                score, quota_matches, planning_scores = self._score_candidate(candidate)
                enriched = {**candidate, "score": score, "quota_matches": quota_matches, "planning_scores": planning_scores}
                available.append(enriched)
            if not available:
                break
            available.sort(key=lambda item: item["score"], reverse=True)
            best = available[0]
            plans.append(self._materialize_candidate(best))
        return plans


def choose_reference_image(
    *,
    sample: PlannedSample,
    master_images: list[Path],
    identity_pack_images: list[Path],
    seed: int,
) -> Path:
    rng = random.Random(seed)
    strategy = sample.reference_pool
    mixed = list(identity_pack_images) + list(master_images)
    if strategy == "master_only" and master_images:
        return rng.choice(master_images)
    if strategy == "identity_pack_only" and identity_pack_images:
        return rng.choice(identity_pack_images)
    if strategy == "master_priority" and master_images:
        if not identity_pack_images or rng.random() < 0.72:
            return rng.choice(master_images)
    if strategy == "identity_pack_priority" and identity_pack_images:
        if not master_images or rng.random() < 0.72:
            return rng.choice(identity_pack_images)
    if mixed:
        return rng.choice(mixed)
    raise ValueError("No identity references available for dataset expansion")


def _load_generation_debug(output_dir: Path, job_index: int) -> dict[str, Any]:
    progress_path = output_dir / "_progress.json"
    if not progress_path.exists():
        return {}
    try:
        progress = json.loads(progress_path.read_text())
    except Exception:
        return {}
    return dict((progress.get("job_debug") or {}).get(str(job_index)) or {})


def _quick_output_frame_metrics(image_path: Path, face_bbox: Optional[dict[str, Any]]) -> dict[str, float]:
    try:
        import cv2
    except Exception:
        return {}
    img_bgr = cv2.imread(str(image_path))
    if img_bgr is None:
        return {}
    height, width = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    metrics = {
        "image_width": float(width),
        "image_height": float(height),
        "gray_std": float(gray.std()),
        "saturation_mean": float(hsv[:, :, 1].mean()),
        "brightness_mean": float(gray.mean()),
    }
    if face_bbox:
        fx = int(face_bbox.get("x", 0))
        fy = int(face_bbox.get("y", 0))
        fw = max(1, int(face_bbox.get("w", 1)))
        fh = max(1, int(face_bbox.get("h", 1)))
        image_area = max(1, width * height)
        metrics["face_area_ratio"] = float((fw * fh) / image_area)
        metrics["face_center_offset_x"] = float(((fx + (fw * 0.5)) - (width * 0.5)) / max(1, width))
        metrics["face_center_offset_y"] = float(((fy + (fh * 0.5)) - (height * 0.5)) / max(1, height))
    return metrics


def evaluate_expansion_output(image_path: Path, sample: PlannedSample) -> dict[str, Any]:
    from .scoring import score_image

    risk_flags = list(sample.risk_flags)
    metrics = score_image(image_path)
    face_visibility = float(metrics.get("face_visibility_score") or 0.0)
    photographic_score = float(metrics.get("photographic_score") or 0.0)
    bbox = metrics.get("face_bbox")
    frame_metrics = _quick_output_frame_metrics(image_path, bbox if isinstance(bbox, dict) else None)
    saturation_mean = float(frame_metrics.get("saturation_mean", 0.0))
    gray_std = float(frame_metrics.get("gray_std", 0.0))
    brightness_mean = float(frame_metrics.get("brightness_mean", 0.0))
    face_area_ratio = float(frame_metrics.get("face_area_ratio", 0.0))
    face_center_offset_x = abs(float(frame_metrics.get("face_center_offset_x", 0.0)))
    face_center_offset_y = abs(float(frame_metrics.get("face_center_offset_y", 0.0)))

    quality_guard_reasons: list[str] = []
    retry_params: dict[str, Any] = {}

    washed_out = (
        photographic_score < 0.18
        or (saturation_mean < 24.0 and gray_std < 24.0)
        or (brightness_mean > 188.0 and saturation_mean < 22.0)
    )
    if washed_out:
        quality_guard_reasons.append("washout")
        risk_flags.append("decode_artifact_risk")

    strict_face_min = 0.18 if "strict_face_visibility" in risk_flags else 0.08
    if sample.flags.get("full_body"):
        strict_face_min = 0.035
    if face_visibility < strict_face_min:
        reason = "face_too_small" if bbox else "face_not_detected"
        quality_guard_reasons.append(reason)
        retry_params.update({
            "cfg_scale": float(sample.generation_params.get("cfg_scale", 5.0)) + 0.2,
            "steps": int(sample.generation_params.get("steps", 28)) + 2,
            "positive_prompt": _join_prompt_parts([sample.positive_prompt, "subject centered", "face clearly visible"]),
            "negative_prompt": _join_prompt_parts([sample.negative_prompt, "off frame subject", "tiny face"]),
        })

    if bbox and not sample.flags.get("full_body"):
        if face_area_ratio and face_area_ratio < 0.05:
            quality_guard_reasons.append("face_too_small")
        if sample.flags.get("close_portrait") and face_area_ratio and face_area_ratio < 0.1:
            quality_guard_reasons.append("broken_crop")
        if face_center_offset_x > 0.23 or face_center_offset_y > 0.2:
            quality_guard_reasons.append("off_frame")

    if sample.flags.get("full_body"):
        if face_area_ratio and face_area_ratio < 0.012:
            quality_guard_reasons.append("empty_subject")
        elif face_area_ratio and face_area_ratio > 0.09:
            risk_flags.append("body_truncated")

    accepted = not quality_guard_reasons
    reason = "generated" if accepted else ",".join(_dedupe_list(quality_guard_reasons))
    return {
        "accepted": accepted,
        "reason": reason,
        "reject_reason": "" if accepted else reason,
        "quality_guard_reasons": _dedupe_list(quality_guard_reasons),
        "risk_flags": _dedupe_list(risk_flags),
        "quality_guard_metrics": {
            "face_visibility_score": round(face_visibility, 4),
            "photographic_score": round(photographic_score, 4),
            "saturation_mean": round(saturation_mean, 2),
            "brightness_mean": round(brightness_mean, 2),
            "gray_std": round(gray_std, 2),
            "face_area_ratio": round(face_area_ratio, 4),
            "face_center_offset_x": round(face_center_offset_x, 4),
            "face_center_offset_y": round(face_center_offset_y, 4),
        },
        "retry_params": retry_params or None,
    }


class ComfyWorkflowBackend:
    name = "comfy_sdxl"

    def __init__(self, client, backend: BackendSettings, base_seed: int):
        self.client = client
        self.backend = backend
        self.workflow_name = backend.workflow_name
        self.base_seed = int(base_seed)

    def generate_sample(
        self,
        *,
        char_id: str,
        sample: PlannedSample,
        checkpoint: str,
        output_dir: Path,
        ref_image_path: Path,
    ) -> list[Path]:
        from .runner import run_workflow

        def _output_validator(image_path: Path, _job_number: int, _image_index: int) -> dict[str, Any]:
            try:
                return evaluate_expansion_output(image_path, sample)
            except Exception:
                return {
                    "accepted": True,
                    "reason": "generated",
                    "risk_flags": list(sample.risk_flags),
                }

        params = dict(sample.generation_params)
        params.update({
            "checkpoint": checkpoint,
            "output_prefix": f"{char_id}_{sample.profile}",
            "seed": self.base_seed + int(sample.plan_index),
        })
        return run_workflow(
            self.client,
            self.workflow_name,
            params=params,
            output_dir=output_dir,
            ref_image_path=str(ref_image_path),
            identity_weight=float(params.get("identity_weight", 0.54)),
            ipadapter_provider=str(params.get("ipadapter_provider", "CUDA")),
            ipadapter_lora_strength=float(params.get("ipadapter_lora_strength", 0.68)),
            count=1,
            job_offset=sample.job_index_within_profile,
            output_validator=_output_validator,
            job_metadata={
                "sample_id": sample.sample_id,
                "profile": sample.profile,
                "cluster_key": sample.cluster_key,
                "axes": sample.axes,
                "imperfection_names": sample.imperfection_names,
                "caption_blueprint": sample.caption_blueprint,
                "positive_prompt": sample.positive_prompt,
                "negative_prompt": sample.negative_prompt,
                "flags": sample.flags,
                "policy_notes": sample.policy_notes,
                "backend_config": sample.backend_config,
                "quality_mode": sample.quality_mode,
                "recipe_preset": sample.generation_params.get("recipe_preset"),
            },
        )


def build_generation_backend(client, settings: DatasetExpansionSettings) -> GenerationBackend:
    backend = settings.resolved_backend()
    registry = {
        "comfy_sdxl": ComfyWorkflowBackend,
        "instantid_sdxl": UnsupportedBackend,
        "photomaker_sdxl": UnsupportedBackend,
        "ipadapter_faceid_sdxl": UnsupportedBackend,
    }
    backend_cls = registry.get(backend.name, UnsupportedBackend)
    return backend_cls(client, backend, settings.random_seed)


def build_planned_distributions(plans: list[PlannedSample]) -> dict[str, dict[str, int]]:
    distributions: dict[str, Counter[str]] = defaultdict(Counter)
    for sample in plans:
        distributions["profile"][sample.profile] += 1
        distributions["quality_mode"][sample.quality_mode] += 1
        for axis_name, option_name in sample.axes.items():
            distributions[axis_name][option_name] += 1
        for flag_name, enabled in sample.flags.items():
            if enabled:
                distributions["flags"][flag_name] += 1
    return {name: dict(counter) for name, counter in distributions.items()}


def build_expansion_manifest(
    *,
    char_id: str,
    settings: DatasetExpansionSettings,
    plans: list[PlannedSample],
    planning_report: Optional[dict[str, Any]] = None,
) -> ExpansionManifest:
    return ExpansionManifest(
        character_id=char_id,
        engine_version=settings.engine_version,
        backend=settings.backend,
        workflow_name=settings.workflow_name,
        created_at=datetime.now(timezone.utc).isoformat(),
        config_fingerprint=settings_fingerprint(settings),
        target_dataset_size=settings.target_dataset_size,
        planned_sample_count=len(plans),
        planned_samples=[sample.model_dump(mode="json") for sample in plans],
        generated_samples=[],
        distributions=build_planned_distributions(plans),
        planning_report=dict(planning_report or {}),
    )


def write_expansion_manifest(manifest_path: Path, manifest: ExpansionManifest) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest.model_dump(mode="json"), indent=2))


def write_mini_expansion_summary(output_root: Path, manifest: dict[str, Any]) -> Optional[Path]:
    generated = list(manifest.get("generated_samples") or [])
    if not generated:
        return None
    lines = [
        "# Mini Expansion Summary",
        "",
        f"- Planned samples: {manifest.get('planned_sample_count', 0)}",
        f"- Generated records: {len(generated)}",
        f"- Recipe preset: {((manifest.get('planning_report') or {}).get('runtime_options') or {}).get('preset', 'unknown')}",
        "",
    ]
    for item in generated[:12]:
        outputs = list(item.get("outputs") or [])
        lines.append(
            f"- `{item.get('sample_id')}` | profile `{item.get('profile')}` | quality `{item.get('quality_mode')}` | "
            f"status `{item.get('status')}` | outputs: {len(outputs)}"
        )
    report_path = output_root / "mini_report.md"
    report_path.write_text("\n".join(lines) + "\n")
    return report_path


def load_expansion_manifest(manifest_path: Path) -> Optional[dict]:
    if not manifest_path.exists():
        return None
    try:
        return json.loads(manifest_path.read_text())
    except Exception:
        return None


def _successful_generated_records(manifest: Optional[dict]) -> list[dict]:
    if not manifest:
        return []
    successful: list[dict] = []
    for record in manifest.get("generated_samples", []):
        outputs = [output for output in record.get("outputs", []) if Path(output).exists()]
        if not outputs:
            continue
        successful.append({**record, "outputs": outputs})
    return successful


def _selected_curation_records(character_dir: Path) -> list[dict]:
    curation_manifest_path = character_dir / "review" / "curation_manifest.json"
    if not curation_manifest_path.exists():
        return []
    try:
        manifest = json.loads(curation_manifest_path.read_text())
    except Exception:
        return []
    selected: list[dict] = []
    for item in manifest.get("items", []):
        if not item.get("selected_for_dataset"):
            continue
        selected.append({
            "sample_id": item.get("sample_id"),
            "profile": item.get("profile"),
            "cluster_key": item.get("cluster_key"),
            "axes": dict(item.get("axes") or {}),
            "imperfection_names": list(item.get("imperfection_names") or []),
            "flags": dict(item.get("flags") or {}),
            "plan_index": item.get("plan_index", 0),
            "job_index_within_profile": item.get("job_index_within_profile", 0),
        })
    return selected


def _merge_generated_records(existing_records: list[dict], new_records: list[dict]) -> list[dict]:
    by_sample_id: dict[str, dict] = {}
    for record in existing_records + new_records:
        sample_id = str(record.get("sample_id") or "")
        if not sample_id:
            continue
        by_sample_id[sample_id] = record
    return list(by_sample_id.values())


def run_dataset_expansion(
    *,
    char_id: str,
    char: dict,
    checkpoint: str,
    client,
    output_root: Path,
    master_images: list[Path],
    identity_pack_images: list[Path],
    recipe_preset: Optional[str] = None,
    mini: bool = False,
    max_samples: Optional[int] = None,
    profile_names: Optional[list[str]] = None,
    seed_set: Optional[str] = None,
) -> dict:
    settings = load_dataset_expansion_settings()
    settings, runtime_options = apply_expansion_runtime_overrides(
        settings,
        preset_name=recipe_preset,
        mini=mini,
        max_samples=max_samples,
        profile_names=profile_names,
        seed_set=seed_set,
    )
    if not settings.profiles:
        raise ValueError("dataset expansion has no enabled profiles after runtime filtering")
    backend_report = backend_runtime_report(settings, checkpoint)
    manifest_path = output_root / "expansion_manifest.json"
    existing_manifest = load_expansion_manifest(manifest_path) or {}
    existing_planned = list(existing_manifest.get("planned_samples", []))
    existing_generated_records = _successful_generated_records(existing_manifest)
    character_dir = output_root.parent.parent
    preflight = identity_pack_preflight(character_dir, settings)
    if preflight["strict"] and not preflight["complete"]:
        missing = ", ".join(preflight["missing_views"]) or "unknown"
        raise ValueError(f"identity pack incomplete; missing required views: {missing}")
    existing_selected_records = _selected_curation_records(character_dir)
    planner = VariationPlanner(
        settings,
        char,
        recipe_preset_name=runtime_options["preset"],
        existing_records=existing_generated_records,
        existing_coverage_records=existing_selected_records or existing_generated_records,
        existing_planned=existing_planned,
    )
    remaining_to_target = max(0, settings.planned_sample_count() - len(existing_generated_records))
    coverage_backfill = planner.required_backfill_count()
    additional_count = max(remaining_to_target, coverage_backfill)
    new_plans = planner.plan(additional_count=additional_count)
    all_plans = existing_planned + [sample.model_dump(mode="json") for sample in new_plans]
    planning_report = planner.coverage_report()
    planning_report.update({
        "existing_generated_count": len(existing_generated_records),
        "existing_selected_count": len(existing_selected_records),
        "existing_planned_count": len(existing_planned),
        "remaining_to_target": remaining_to_target,
        "coverage_backfill_required": coverage_backfill,
        "additional_planned_count": len(new_plans),
        "planned_sample_goal": settings.planned_sample_count(),
        "preflight": preflight,
        "backend_config": settings.resolved_backend().model_dump(mode="json"),
        "backend_runtime": backend_report,
        "runtime_options": runtime_options,
    })
    manifest = build_expansion_manifest(
        char_id=char_id,
        settings=settings,
        plans=[PlannedSample.model_validate(sample) for sample in all_plans],
        planning_report=planning_report,
    )
    manifest.generated_samples = list(existing_manifest.get("generated_samples", []))
    backend = build_generation_backend(client, settings)
    generated_records: list[dict] = []

    for sample in new_plans:
        profile_output_dir = output_root / sample.output_dir
        ref_path = choose_reference_image(
            sample=sample,
            master_images=master_images,
            identity_pack_images=identity_pack_images,
            seed=settings.random_seed + sample.plan_index,
        )
        outputs = backend.generate_sample(
            char_id=char_id,
            sample=sample,
            checkpoint=checkpoint,
            output_dir=profile_output_dir,
            ref_image_path=ref_path,
        )
        generation_debug = _load_generation_debug(profile_output_dir, sample.job_index_within_profile)
        generated_records.append({
            "sample_id": sample.sample_id,
            "profile": sample.profile,
            "output_dir": sample.output_dir,
            "cluster_key": sample.cluster_key,
            "reference_pool": sample.reference_pool,
            "reference_image": str(ref_path),
            "axes": sample.axes,
            "imperfection_names": sample.imperfection_names,
            "flags": sample.flags,
            "quota_matches": sample.quota_matches,
            "planning_scores": sample.planning_scores,
            "positive_prompt": sample.positive_prompt,
            "negative_prompt": sample.negative_prompt,
            "prompt_blocks": sample.prompt_blocks,
            "generation_params": sample.generation_params,
            "caption_blueprint": sample.caption_blueprint,
            "policy_notes": sample.policy_notes,
            "backend_config": sample.backend_config,
            "quality_mode": sample.quality_mode,
            "risk_flags": sample.risk_flags,
            "preset_name": runtime_options["preset"],
            "preset_warning": runtime_options.get("preset_warning") or "",
            "requested_denoise_strength": sample.generation_params.get("requested_denoise_strength"),
            "effective_denoise_strength": sample.generation_params.get("effective_denoise_strength"),
            "denoise_reason": sample.generation_params.get("denoise_reason"),
            "latent_source": sample.generation_params.get("latent_source"),
            "generation_mode": sample.generation_params.get("generation_mode"),
            "plan_index": sample.plan_index,
            "job_index_within_profile": sample.job_index_within_profile,
            "outputs": [str(path) for path in outputs],
            "status": (
                "generated"
                if outputs
                else ("rejected" if generation_debug.get("accepted") is False else "failed")
            ),
            "reject_reason": generation_debug.get("reject_reason", ""),
            "quality_guard_reasons": list(generation_debug.get("quality_guard_reasons") or []),
            "quality_guard_metrics": dict(generation_debug.get("quality_guard_metrics") or {}),
            "generation_debug": generation_debug,
        })
        manifest.generated_samples = _merge_generated_records(
            list(existing_manifest.get("generated_samples", [])),
            generated_records,
        )
        write_expansion_manifest(manifest_path, manifest)

    if not new_plans:
        write_expansion_manifest(manifest_path, manifest)

    manifest_dict = manifest.model_dump(mode="json")
    if mini:
        mini_report = write_mini_expansion_summary(output_root, manifest_dict)
        if mini_report:
            manifest_dict.setdefault("planning_report", {})["mini_report"] = str(mini_report)
            write_expansion_manifest(manifest_path, ExpansionManifest.model_validate(manifest_dict))

    return manifest_dict
