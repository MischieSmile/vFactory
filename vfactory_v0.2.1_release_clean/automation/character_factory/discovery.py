"""Phase 2 ownership: Category B.

Orchestration ownership declared in ``src/vfactory/``.
Physical move to ``src/vfactory/`` deferred to Phase 3.
Do NOT add new public API here; extend via ``src/vfactory/core/`` modules.

PROTECTED FEATURE — Stage 1 Controlled Attribute Randomization
---------------------------------------------------------------
Stage 1 discovery uses **controlled attribute randomization** to widen the
candidate face search space without losing directional control.  This is
intentional design, not dead code, and must NOT be removed during cleanup,
release prep, or consolidation.

Lock / rotate / bias model:
  - **Lock**   — if a dimension is explicitly specified in config/policy,
                 it is respected and not freely randomized.
  - **Rotate** — if a bucketed attribute is not specified, Stage 1 rotates
                 across allowed bucket values (``DiscoveryStageConfig.discovery_buckets``)
                 to increase discovery breadth.  Rotation is deterministic:
                 each job slot gets a fixed value from
                 ``seed + job_index + per-dimension salt`` via ``_rotated_choice``.
  - **Bias**   — ``_favor_bucket_options`` applies directional preference
                 toward config-favored entries; user-specified values always
                 take precedence over broader sampling.

Stage isolation rule — STRICTLY STAGE 1 ONLY:
  Sampled or rotated bucket values are discovery-time exploration aids, not
  identity truth.  They must NOT automatically propagate into Stage 2 identity
  pack generation or Stage 3 dataset expansion generation.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping
import json
import random


def _as_prompt_list(value: object) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    text = str(value).strip()
    return [text] if text else []


def _join_prompt_parts(parts: list[str]) -> str:
    return ", ".join(part.strip() for part in parts if part and part.strip())


def _coerce_bool(value: object, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() not in {"0", "false", "no", "off", ""}


def _coerce_int(value: object, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _coerce_float(value: object, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _mapping(value: object) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _legacy_soft_vibes(raw_cfg: Mapping[str, Any]) -> list[str]:
    vibes: list[str] = []
    for tag in _as_prompt_list(raw_cfg.get("archetype_tags")):
        normalized = tag.lower()
        if any(token in normalized for token in ("photo", "real", "skin", "portrait", "young", "woman", "man")):
            continue
        vibes.append(tag)
    return vibes


def _bucket_options(raw_cfg: Mapping[str, Any], bucket_name: str, legacy_key: str, fallback: list[str]) -> list[str]:
    discovery_buckets = _mapping(raw_cfg.get("discovery_buckets"))
    values = _as_prompt_list(discovery_buckets.get(bucket_name))
    if not values and bucket_name == "background":
        values = _as_prompt_list(discovery_buckets.get("environment"))
    if not values:
        values = _as_prompt_list(raw_cfg.get(legacy_key))
    return values or list(fallback)


@dataclass(frozen=True)
class DiscoveryPromptPolicy:
    realism_tags: list[str] = field(default_factory=list)
    age_band: str = "early 20s"
    gender_presentation: str = "woman"
    soft_vibe_tags: list[str] = field(default_factory=list)
    anti_collapse_instructions: list[str] = field(default_factory=list)
    overlay_tags: list[str] = field(default_factory=list)
    include_character_description: bool = False
    character_overlay_field: str = "discovery_concept_overlay"

    @classmethod
    def from_mapping(cls, raw_cfg: Mapping[str, Any]) -> "DiscoveryPromptPolicy":
        identity_cfg = _mapping(raw_cfg.get("identity_search_prompt"))
        overlay_cfg = _mapping(raw_cfg.get("concept_overlay_prompt"))
        realism_tags = _as_prompt_list(identity_cfg.get("realism_tags")) or [
            "candid portrait photo",
            "natural skin texture",
            "DSLR photo",
        ]
        soft_vibes = _as_prompt_list(identity_cfg.get("soft_vibe_tags")) or _legacy_soft_vibes(raw_cfg) or [
            "quiet confidence",
            "subtle alt energy",
            "understated presence",
        ]
        anti_collapse = _as_prompt_list(identity_cfg.get("anti_collapse_instructions")) or _as_prompt_list(
            raw_cfg.get("diversity_instructions")
        ) or [
            "different person in each image",
            "distinct facial structure between samples",
            "avoid near-duplicate faces",
            "do not preserve the same identity across outputs",
        ]
        return cls(
            realism_tags=realism_tags,
            age_band=str(identity_cfg.get("age_band") or raw_cfg.get("age_band") or "early 20s").strip(),
            gender_presentation=str(
                identity_cfg.get("gender_presentation") or raw_cfg.get("gender_presentation") or "woman"
            ).strip(),
            soft_vibe_tags=soft_vibes,
            anti_collapse_instructions=anti_collapse,
            overlay_tags=_as_prompt_list(overlay_cfg.get("prompt_tags") or raw_cfg.get("concept_overlay_tags")),
            include_character_description=_coerce_bool(overlay_cfg.get("include_character_description"), False),
            character_overlay_field=str(overlay_cfg.get("character_field") or "discovery_concept_overlay").strip(),
        )


@dataclass(frozen=True)
class DiscoveryStageConfig:
    discovery_mode: str
    backend: str
    description_backend: str
    fallback_backend: str
    strict_discovery: bool
    sample_count: int
    shortlist_count: int
    enable_preview_render: bool
    preview_backend: str
    preview_count_per_candidate: int
    preview_denoise_strength: float
    preview_steps: int
    preview_cfg_scale: float
    preview_sampler: str
    preview_scheduler: str
    preview_prompt_tags: list[str]
    sdxl_checkpoint: str
    flux_checkpoint: str
    flux_clip_l: str
    flux_t5xxl: str
    flux_vae: str
    stylegan_model_path: str
    stylegan_repo_dir: str
    stylegan_script_path: str
    stylegan_device: str
    stylegan_noise_mode: str
    stylegan_network_pickle: str
    stylegan_python_executable: str
    stylegan_truncation_psi: float
    face_crop_fallback_enabled: bool
    min_face_area_ratio: float
    num_candidates: int
    mini_candidate_count: int
    width: int
    height: int
    steps: int
    cfg_scale: float
    sdxl_cfg_scale: float
    flux_guidance: float
    flux_cfg_scale: float
    flux_sampler: str
    flux_scheduler: str
    flux_steps: int
    sampler: str
    scheduler: str
    prompt_style: str
    concept_model_id: str
    min_age: int
    max_age: int
    enforce_age_gate: bool
    age_gate_hard_reject: bool
    identity_backend: str
    discovery_generation_backend: str
    flux_discovery_backend: str
    use_identity_modules: bool
    hard_reject_only: bool
    diversity_clustering: bool
    diversity_distance_threshold: float
    min_shortlist: int
    max_shortlist: int
    contact_sheet_cols: int
    negative_prompt_additions: list[str]
    discovery_negative_prompts: list[str]
    shortlist_filter: dict[str, Any]
    portrait_contract: dict[str, Any]
    hybrid_allocation: dict[str, float]
    prompt_templates: dict[str, dict[str, Any]]
    prompt_policy: DiscoveryPromptPolicy
    discovery_buckets: dict[str, list[str]]

    @classmethod
    def from_mapping(cls, raw_cfg: Mapping[str, Any]) -> "DiscoveryStageConfig":
        shortlist_filter = dict(_mapping(raw_cfg.get("shortlist_filter")))
        shortlist_filter.setdefault("min_blur_score", 0.16)
        shortlist_filter.setdefault("min_face_visibility_score", 0.06)
        shortlist_filter.setdefault("min_photographic_score", 0.12)
        shortlist_filter.setdefault("preferred_blur_score", 0.22)
        shortlist_filter.setdefault("preferred_face_visibility_score", 0.12)
        shortlist_filter.setdefault("preferred_photographic_score", 0.22)
        shortlist_filter.setdefault("reject_multiple_faces", True)
        shortlist_filter.setdefault("reject_hand_occlusion", True)
        prompt_policy = DiscoveryPromptPolicy.from_mapping(raw_cfg)
        discovery_buckets = {
            "hair_shape": _bucket_options(
                raw_cfg,
                "hair_shape",
                "hair_modes",
                [
                    "short textured hair",
                    "soft bob haircut",
                    "shoulder-length waves",
                    "long straight hair",
                    "hair tied back",
                ],
            ),
            "hair_color": _bucket_options(
                raw_cfg,
                "hair_color",
                "hair_color_buckets",
                [
                    "black hair",
                    "dark brown hair",
                    "medium brown hair",
                    "soft auburn hair",
                    "dark blonde hair",
                ],
            ),
            "glasses": _bucket_options(
                raw_cfg,
                "glasses",
                "glasses_buckets",
                [
                    "no glasses",
                    "thin metal-frame glasses",
                    "clear-frame glasses",
                ],
            ),
            "expression": _bucket_options(
                raw_cfg,
                "expression",
                "expression_buckets",
                [
                    "neutral expression",
                    "subtle smile",
                    "serious expression",
                    "thoughtful candid expression",
                ],
            ),
            "focal_length": _bucket_options(
                raw_cfg,
                "focal_length",
                "focal_length_buckets",
                [
                    "35mm documentary lens",
                    "50mm lens",
                    "85mm portrait lens",
                ],
            ),
            "lighting": _bucket_options(
                raw_cfg,
                "lighting",
                "lighting_buckets",
                [
                    "soft window light",
                    "overcast daylight",
                    "gentle studio daylight",
                    "warm indoor ambient light",
                ],
            ),
            "styling": _bucket_options(
                raw_cfg,
                "styling",
                "styling_makeup_buckets",
                [
                    "minimal makeup",
                    "soft natural makeup",
                    "light alt styling",
                    "clean bare-face styling",
                ],
            ),
            "wardrobe": _bucket_options(
                raw_cfg,
                "wardrobe",
                "wardrobe_buckets",
                [
                    "casual neutral wardrobe",
                    "simple dark knit top",
                    "clean monochrome streetwear",
                    "minimal editorial basics",
                ],
            ),
            "background": _bucket_options(
                raw_cfg,
                "background",
                "environment_buckets",
                [
                    "plain interior background",
                    "window-side interior",
                    "cafe interior background",
                    "outdoor urban background",
                ],
            ),
        }
        sample_count = max(1, _coerce_int(raw_cfg.get("sample_count") or raw_cfg.get("num_candidates"), 64))
        shortlist_count = max(1, _coerce_int(raw_cfg.get("shortlist_count") or raw_cfg.get("max_shortlist"), 12))
        min_shortlist = max(1, _coerce_int(raw_cfg.get("min_shortlist") or shortlist_count, shortlist_count))
        max_shortlist = max(min_shortlist, _coerce_int(raw_cfg.get("max_shortlist") or shortlist_count, shortlist_count))
        return cls(
            discovery_mode=str(raw_cfg.get("discovery_mode") or "hybrid").strip().lower(),
            backend=str(raw_cfg.get("backend") or "stylegan_ffhq").strip(),
            description_backend=str(raw_cfg.get("description_backend") or "flux_discovery").strip(),
            fallback_backend=str(raw_cfg.get("fallback_backend") or "sdxl_discovery").strip(),
            strict_discovery=_coerce_bool(raw_cfg.get("strict_discovery"), False),
            sample_count=sample_count,
            shortlist_count=shortlist_count,
            enable_preview_render=_coerce_bool(raw_cfg.get("enable_preview_render"), True),
            preview_backend=str(raw_cfg.get("preview_backend") or "flux_discovery").strip(),
            preview_count_per_candidate=max(1, _coerce_int(raw_cfg.get("preview_count_per_candidate"), 2)),
            preview_denoise_strength=_coerce_float(raw_cfg.get("preview_denoise_strength"), 0.42),
            preview_steps=max(1, _coerce_int(raw_cfg.get("preview_steps"), 24)),
            preview_cfg_scale=_coerce_float(raw_cfg.get("preview_cfg_scale"), 4.8),
            preview_sampler=str(raw_cfg.get("preview_sampler") or raw_cfg.get("sampler") or "dpmpp_2m").strip(),
            preview_scheduler=str(raw_cfg.get("preview_scheduler") or raw_cfg.get("scheduler") or "karras").strip(),
            preview_prompt_tags=_as_prompt_list(raw_cfg.get("preview_prompt_tags")),
            sdxl_checkpoint=str(raw_cfg.get("sdxl_checkpoint") or "sd_xl_base_1.0.safetensors").strip(),
            flux_checkpoint=str(raw_cfg.get("flux_checkpoint") or "").strip(),
            flux_clip_l=str(raw_cfg.get("flux_clip_l") or "clip_l.safetensors").strip(),
            flux_t5xxl=str(raw_cfg.get("flux_t5xxl") or "t5xxl_fp8_e4m3fn.safetensors").strip(),
            flux_vae=str(raw_cfg.get("flux_vae") or "ae.safetensors").strip(),
            stylegan_model_path=str(
                raw_cfg.get("stylegan_model_path")
                or raw_cfg.get("stylegan_network_pickle")
                or "models/stylegan3/stylegan3-r-ffhq-1024x1024.pkl"
            ).strip(),
            stylegan_repo_dir=str(raw_cfg.get("stylegan_repo_dir") or "").strip(),
            stylegan_script_path=str(raw_cfg.get("stylegan_script_path") or "").strip(),
            stylegan_device=str(raw_cfg.get("stylegan_device") or "cuda").strip(),
            stylegan_noise_mode=str(raw_cfg.get("stylegan_noise_mode") or "const").strip(),
            stylegan_network_pickle=str(raw_cfg.get("stylegan_network_pickle") or "").strip(),
            stylegan_python_executable=str(raw_cfg.get("stylegan_python_executable") or "python3").strip(),
            stylegan_truncation_psi=_coerce_float(raw_cfg.get("stylegan_truncation_psi") or raw_cfg.get("truncation_psi"), 0.75),
            face_crop_fallback_enabled=_coerce_bool(raw_cfg.get("face_crop_fallback_enabled"), True),
            min_face_area_ratio=_coerce_float(raw_cfg.get("min_face_area_ratio"), 0.10),
            num_candidates=sample_count,
            mini_candidate_count=max(1, _coerce_int(raw_cfg.get("mini_candidate_count") or raw_cfg.get("mini_count"), 4)),
            width=max(256, _coerce_int(raw_cfg.get("width"), 1024)),
            height=max(256, _coerce_int(raw_cfg.get("height"), 1024)),
            steps=max(1, _coerce_int(raw_cfg.get("steps"), 28)),
            cfg_scale=_coerce_float(raw_cfg.get("cfg_scale"), 5.2),
            sdxl_cfg_scale=_coerce_float(raw_cfg.get("sdxl_cfg_scale") or raw_cfg.get("cfg_scale"), 5.2),
            flux_guidance=_coerce_float(
                raw_cfg.get("flux_guidance")
                or _mapping(_mapping(raw_cfg.get("prompt_templates")).get("flux")).get("guidance"),
                3.5,
            ),
            flux_cfg_scale=_coerce_float(raw_cfg.get("flux_cfg_scale"), 1.0),
            flux_sampler=str(raw_cfg.get("flux_sampler") or "euler").strip(),
            flux_scheduler=str(raw_cfg.get("flux_scheduler") or "simple").strip(),
            flux_steps=max(1, _coerce_int(raw_cfg.get("flux_steps"), 20)),
            sampler=str(raw_cfg.get("sampler") or "dpmpp_2m").strip(),
            scheduler=str(raw_cfg.get("scheduler") or "karras").strip(),
            prompt_style=str(raw_cfg.get("prompt_style") or "casting_discovery").strip(),
            concept_model_id=str(raw_cfg.get("concept_model_id") or "openai/clip-vit-large-patch14").strip(),
            min_age=max(0, _coerce_int(raw_cfg.get("min_age"), 18)),
            max_age=max(0, _coerce_int(raw_cfg.get("max_age"), 30)),
            enforce_age_gate=_coerce_bool(raw_cfg.get("enforce_age_gate"), True),
            age_gate_hard_reject=_coerce_bool(raw_cfg.get("age_gate_hard_reject"), False),
            identity_backend=str(raw_cfg.get("identity_backend") or "none").strip(),
            discovery_generation_backend=str(
                raw_cfg.get("discovery_generation_backend") or raw_cfg.get("backend") or "stylegan_ffhq"
            ).strip(),
            flux_discovery_backend=str(raw_cfg.get("flux_discovery_backend") or "").strip(),
            use_identity_modules=_coerce_bool(raw_cfg.get("use_identity_modules"), False),
            hard_reject_only=_coerce_bool(raw_cfg.get("hard_reject_only"), True),
            diversity_clustering=_coerce_bool(raw_cfg.get("diversity_clustering"), True),
            diversity_distance_threshold=_coerce_float(raw_cfg.get("diversity_distance_threshold"), 0.18),
            min_shortlist=min_shortlist,
            max_shortlist=max_shortlist,
            contact_sheet_cols=max(1, _coerce_int(raw_cfg.get("contact_sheet_cols"), 4)),
            negative_prompt_additions=_as_prompt_list(raw_cfg.get("negative_prompt_additions")),
            discovery_negative_prompts=_as_prompt_list(raw_cfg.get("negative_prompts")),
            shortlist_filter=shortlist_filter,
            portrait_contract=dict(_mapping(raw_cfg.get("portrait_contract"))),
            hybrid_allocation={
                normalize_discovery_backend_name(name): _coerce_float(value, 0.0)
                for name, value in _mapping(raw_cfg.get("hybrid_allocation")).items()
                if _coerce_float(value, 0.0) > 0.0
            },
            prompt_templates={
                str(name).strip().lower(): dict(_mapping(value))
                for name, value in _mapping(raw_cfg.get("prompt_templates")).items()
            },
            prompt_policy=prompt_policy,
            discovery_buckets=discovery_buckets,
        )


@dataclass(frozen=True)
class DiscoveryCandidateMetadata:
    prompt: str
    prompt_blocks: dict[str, str]
    prompt_style: str
    discovery_mode: str
    identity_search_prompt: str
    concept_overlay_prompt: str
    discovery_prompt_variant: str
    discovery_buckets: dict[str, str]
    effective_checkpoint: str
    checkpoint_role: str
    discovery_generation_backend: str
    identity_backend: str
    sampled_accessories: list[str]
    sampled_hair_bucket: str
    sampled_expression: str
    sampled_styling_bucket: str
    sampled_glasses_bucket: str
    sampled_focal_length: str
    sampled_lighting_bucket: str
    sampled_wardrobe_bucket: str
    sampled_background_bucket: str
    sampled_soft_vibes: list[str]

    def to_record(self) -> dict[str, Any]:
        return {
            "discovery_prompt": self.prompt,
            "discovery_prompt_blocks": dict(self.prompt_blocks),
            "discovery_prompt_style": self.prompt_style,
            "discovery_mode": self.discovery_mode,
            "identity_search_prompt": self.identity_search_prompt,
            "concept_overlay_prompt": self.concept_overlay_prompt,
            "discovery_prompt_variant": self.discovery_prompt_variant,
            "discovery_buckets": dict(self.discovery_buckets),
            "effective_checkpoint": self.effective_checkpoint,
            "checkpoint_role": self.checkpoint_role,
            "discovery_generation_backend": self.discovery_generation_backend,
            "identity_backend": self.identity_backend,
            "sampled_accessories": list(self.sampled_accessories),
            "sampled_hair_bucket": self.sampled_hair_bucket,
            "sampled_expression": self.sampled_expression,
            "sampled_styling_bucket": self.sampled_styling_bucket,
            "sampled_glasses_bucket": self.sampled_glasses_bucket,
            "sampled_focal_length": self.sampled_focal_length,
            "sampled_lighting_bucket": self.sampled_lighting_bucket,
            "sampled_wardrobe_bucket": self.sampled_wardrobe_bucket,
            "sampled_background_bucket": self.sampled_background_bucket,
            "sampled_soft_vibes": list(self.sampled_soft_vibes),
            # Legacy aliases used by older tests/reporting.
            "hair_mode": self.sampled_hair_bucket,
            "focal_length": self.sampled_focal_length,
            "expression": self.sampled_expression,
            "lighting": self.sampled_lighting_bucket,
            "styling_makeup": self.sampled_styling_bucket,
            "environment": self.sampled_background_bucket,
        }


def load_discovery_stage_config(raw_cfg: Mapping[str, Any] | DiscoveryStageConfig) -> DiscoveryStageConfig:
    if isinstance(raw_cfg, DiscoveryStageConfig):
        return raw_cfg
    return DiscoveryStageConfig.from_mapping(raw_cfg)


def normalize_discovery_backend_name(name: str) -> str:
    raw = str(name or "").strip().lower()
    aliases = {
        "flux": "flux_discovery",
        "sdxl": "sdxl_discovery",
    }
    return aliases.get(raw, raw)


def discovery_identity_backend(raw_cfg: Mapping[str, Any] | DiscoveryStageConfig) -> str:
    return load_discovery_stage_config(raw_cfg).identity_backend or "none"


def discovery_generation_backend(raw_cfg: Mapping[str, Any] | DiscoveryStageConfig) -> str:
    cfg = load_discovery_stage_config(raw_cfg)
    return normalize_discovery_backend_name(str(cfg.backend or "stylegan_ffhq"))


def resolve_discovery_backend(
    raw_cfg: Mapping[str, Any] | DiscoveryStageConfig,
    *,
    backend_override: str = "",
    preview: bool = False,
) -> tuple[Any, str, str]:
    from .discovery_backends import get_discovery_backend

    cfg = load_discovery_stage_config(raw_cfg)
    requested = normalize_discovery_backend_name(str(backend_override or (cfg.preview_backend if preview else cfg.backend) or "").strip().lower())
    backend = get_discovery_backend(requested)
    availability = backend.availability(cfg)
    if availability.available:
        return backend, requested, ""
    if preview:
        raise RuntimeError(f"Preview backend '{requested}' unavailable: {availability.reason}")
    fallback_name = normalize_discovery_backend_name(str(cfg.fallback_backend or "").strip().lower())
    if fallback_name and fallback_name != requested:
        fallback = get_discovery_backend(fallback_name)
        fallback_availability = fallback.availability(cfg)
        if fallback_availability.available:
            return fallback, fallback_name, f"{requested} unavailable: {availability.reason}"
        raise RuntimeError(
            f"Discovery backend '{requested}' unavailable ({availability.reason}); "
            f"fallback '{fallback_name}' unavailable ({fallback_availability.reason})"
        )
    raise RuntimeError(f"Discovery backend '{requested}' unavailable: {availability.reason}")


def discovery_mode(raw_cfg: Mapping[str, Any] | DiscoveryStageConfig) -> str:
    cfg = load_discovery_stage_config(raw_cfg)
    mode = str(cfg.discovery_mode or "hybrid").strip().lower()
    if mode not in {"diversity_first", "description_first", "hybrid", "single"}:
        return "hybrid"
    return mode


def resolve_discovery_generation_plan(
    raw_cfg: Mapping[str, Any] | DiscoveryStageConfig,
    *,
    mode_override: str = "",
    backend_override: str = "",
) -> tuple[str, list[dict[str, Any]], list[str]]:
    from .discovery_backends import get_discovery_backend

    cfg = load_discovery_stage_config(raw_cfg)
    mode = str(mode_override or discovery_mode(cfg)).strip().lower()
    if backend_override:
        names = [normalize_discovery_backend_name(backend_override)]
    elif mode == "single":
        names = [normalize_discovery_backend_name(cfg.description_backend or cfg.backend)]
    elif mode == "diversity_first":
        names = [normalize_discovery_backend_name(cfg.backend)]
    elif mode == "description_first":
        names = [normalize_discovery_backend_name(cfg.description_backend)]
    else:
        # In hybrid mode, build the backend list from hybrid_allocation keys when present.
        # This allows more than two backends (e.g. sdxl + flux + epicrealism) to participate.
        # hybrid_allocation keys are already normalized by DiscoveryStageConfig.from_mapping().
        # Falls back to [backend, description_backend] for configs without hybrid_allocation.
        if cfg.hybrid_allocation:
            names = list(cfg.hybrid_allocation)
        else:
            names = [
                normalize_discovery_backend_name(cfg.backend),
                normalize_discovery_backend_name(cfg.description_backend),
            ]

    resolved: list[dict[str, Any]] = []
    notes: list[str] = []
    for requested_name in names:
        backend = get_discovery_backend(requested_name)
        availability = backend.availability(cfg)
        if availability.available:
            resolved.append(
                {
                    "requested_backend": requested_name,
                    "effective_backend": requested_name,
                    "backend": backend,
                    "fallback_used": False,
                    "fallback_reason": "",
                    "availability_reason": str(availability.reason or requested_name),
                }
            )
            continue
        if requested_name == normalize_discovery_backend_name(cfg.description_backend):
            fallback_name = normalize_discovery_backend_name(cfg.fallback_backend)
            fallback_backend = get_discovery_backend(fallback_name)
            fallback_availability = fallback_backend.availability(cfg)
            if fallback_availability.available:
                reason = f"{requested_name} unavailable: {availability.reason}"
                notes.append(reason)
                resolved.append(
                    {
                        "requested_backend": requested_name,
                        "effective_backend": fallback_name,
                        "backend": fallback_backend,
                        "fallback_used": True,
                        "fallback_reason": reason,
                        "availability_reason": str(fallback_availability.reason or fallback_name),
                    }
                )
                continue
            raise RuntimeError(
                f"Discovery backend '{requested_name}' unavailable ({availability.reason}); "
                f"fallback '{fallback_name}' unavailable ({fallback_availability.reason})"
            )
        notes.append(f"{requested_name} unavailable: {availability.reason}")

    if not resolved:
        requested_label = "+".join(names)
        raise RuntimeError(f"No discovery backends are available for mode '{mode}' ({requested_label})")
    return mode, resolved, notes


def write_discovery_progress(output_dir: Path, candidates: list[Any]) -> Path:
    progress = {
        "job_debug": {},
    }
    for index, candidate in enumerate(candidates):
        metadata = dict(getattr(candidate, "metadata", {}) or {})
        progress["job_debug"][str(index)] = {
            **metadata,
            "output_image": str(candidate.image_path),
            "accepted": True,
            "reason": "generated",
            "reject_reason": "",
            "candidate_id": str(getattr(candidate, "candidate_id", f"candidate_{index:04d}")),
            "discovery_backend": str(getattr(candidate, "discovery_backend", metadata.get("discovery_backend", ""))),
            "effective_checkpoint_or_backend": str(
                getattr(candidate, "effective_checkpoint_or_backend", metadata.get("effective_checkpoint_or_backend", ""))
            ),
            "effective_checkpoint": str(
                metadata.get("effective_checkpoint")
                or getattr(candidate, "effective_checkpoint_or_backend", metadata.get("effective_checkpoint_or_backend", ""))
            ),
            "latent_id": str(getattr(candidate, "latent_id", metadata.get("latent_id", ""))),
            "seed": getattr(candidate, "seed", metadata.get("seed")),
        }
    progress_path = output_dir / "_progress.json"
    progress_path.write_text(json.dumps(progress, indent=2))
    return progress_path


def write_preview_manifest(
    *,
    output_dir: Path,
    backend_name: str,
    previews: list[Any],
    requested_backend: str = "",
    fallback_reason: str = "",
) -> Path:
    preview_payload = {
        "requested_preview_backend": requested_backend,
        "preview_backend": backend_name,
        "preview_fallback_used": bool(fallback_reason),
        "preview_fallback_reason": fallback_reason,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "count": len(previews),
        "previews": [
            {
                "candidate_id": preview.candidate_id,
                "preview_index": preview.preview_index,
                "path": str(preview.image_path),
                "preview_backend": preview.preview_backend,
                "metadata": dict(preview.metadata),
            }
            for preview in previews
        ],
    }
    manifest_path = output_dir / "preview_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(preview_payload, indent=2))
    return manifest_path


def _rotated_choice(options: list[str], *, job_index: int, base_seed: int, salt: int, fallback: str) -> str:
    values = [item for item in options if item]
    if not values:
        return fallback
    shuffled = list(values)
    random.Random(int(base_seed) + salt).shuffle(shuffled)
    return shuffled[job_index % len(shuffled)]


def _sample_unique(values: list[str], *, count: int, base_seed: int, salt: int) -> list[str]:
    items = [item for item in values if item]
    if not items or count <= 0:
        return []
    shuffled = list(items)
    random.Random(int(base_seed) + salt).shuffle(shuffled)
    return shuffled[: min(count, len(shuffled))]


def _compact_text(value: str, limit: int = 18) -> str:
    words = [part.strip(" ,.;:()[]{}") for part in str(value or "").split()]
    words = [word for word in words if word]
    if not words:
        return ""
    compact = " ".join(words[:limit]).strip()
    return compact


def _derive_identity_from_description(char: Mapping[str, Any]) -> tuple[str | None, str | None, bool]:
    """Parse explicit age_band + gender_presentation + glasses from the character description.

    Returns (age_band, gender_presentation, has_glasses). The first two are
    None when not confidently derivable; has_glasses is False unless the
    description mentions eyewear explicitly. Used by _discovery_archetype_tags
    and the glasses bucket override to make Stage 1 honor the character brief
    instead of silently defaulting to policy fallbacks. See P3.O4 (2026-04-07
    gender) and P3.O9 (2026-04-08 glasses) for the failure modes this fixes.
    """
    import re
    source = " ".join(
        part for part in [str(char.get("description") or ""), str(char.get("positive_prompt_base") or "")] if part
    ).lower()

    # Gender detection — check nonbinary/androgynous first so they don't
    # get shadowed by word-boundary matches on "man" inside "woman".
    gender: str | None = None
    if any(tok in source for tok in ("nonbinary", "non-binary", "androgynous", "ambiguous gender")):
        gender = "nonbinary person"
    elif re.search(r"\bwoman\b|\bfemale\b|\bfeminine\b|\blady\b|\bgirl\b", source):
        gender = "woman"
    elif re.search(r"\bman\b|\bmale\b|\bmasculine\b|\bguy\b|\bgentleman\b|\bboy\b", source):
        gender = "man"

    # Age detection — "45-year-old", "45 year old", "45yo"
    age: str | None = None
    age_match = re.search(r"(\d{1,2})[- ]?year[- ]?old|(\d{1,2})\s*yo\b", source)
    if age_match:
        try:
            years = int(age_match.group(1) or age_match.group(2))
        except (TypeError, ValueError):
            years = None
        if years is not None:
            if years < 25:
                age = "young adult"
            elif years < 40:
                age = "30s"
            elif years < 55:
                age = "middle-aged"
            elif years < 70:
                age = "60s"
            else:
                age = "elderly"

    # Glasses detection — explicit eyewear mention in description. Without
    # this, discovery's glasses bucket rotates randomly and may miss
    # characters whose briefs explicitly call for glasses (P3.O9 — 2026-04-08).
    has_glasses = any(tok in source for tok in ("glasses", "spectacles", "eyeglasses", "eyewear"))

    return age, gender, has_glasses


def _discovery_archetype_tags(char: Mapping[str, Any], cfg: DiscoveryStageConfig, sampled_vibes: list[str]) -> list[str]:
    source = " ".join(
        part for part in [str(char.get("description") or ""), str(char.get("positive_prompt_base") or "")] if part
    ).lower()
    # Derive age + gender from the description when the operator wrote them
    # explicitly. Policy defaults ("early 20s"/"woman") are the fallback when
    # the description is silent. Without this, every character whose
    # description disagreed with the policy defaults silently reverted to
    # the defaults (see P3.O4 — 2026-04-07 eval_middle_man).
    derived_age, derived_gender, _ = _derive_identity_from_description(char)
    age_band = derived_age or cfg.prompt_policy.age_band
    raw_gender = derived_gender or cfg.prompt_policy.gender_presentation
    # SDXL emphasis weighting ONLY on derived gender, to force the sampler
    # to honor the description over the model's heavy female-portrait bias.
    weighted_gender = f"({raw_gender}:1.4)" if derived_gender else raw_gender
    tags = [age_band, weighted_gender]
    if "goth" in source or "dark aesthetic" in source:
        tags.append("goth-leaning")
    if any(token in source for token in ("nerd", "coding", "programming", "book", "gaming", "philosophy")):
        tags.append("nerdy")
    if "influencer" in source or "creator" in source:
        tags.append("influencer archetype")
    tags.extend(sampled_vibes[:1])
    return [tag for tag in tags if tag]


def _concept_source_text(char: Mapping[str, Any]) -> str:
    return " ".join(
        part for part in [str(char.get("description") or ""), str(char.get("positive_prompt_base") or "")] if part
    ).lower()


def _concept_prefers_dark_minimal(char: Mapping[str, Any]) -> bool:
    source = _concept_source_text(char)
    return (
        ("dark hair" in source or "black hair" in source or "dark straight hair" in source)
        and any(token in source for token in ("minimal makeup", "bare-face", "minimalist", "dark eyeliner"))
    )


def _favor_bucket_options(options: list[str], preferred_tokens: list[str]) -> list[str]:
    values = [item for item in options if item]
    if not values:
        return []
    preferred = [item for item in values if any(token in item.lower() for token in preferred_tokens)]
    others = [item for item in values if item not in preferred]
    return preferred + others if preferred else values


def _apply_char_stage1_overrides(
    char: Mapping[str, Any],
    cfg: "DiscoveryStageConfig",
) -> "DiscoveryStageConfig":
    """Merge character-level stage1_discovery.prompt_controls onto cfg.

    STAGE 1 ONLY — called exclusively from build_discovery_prompt.
    Stage 2 and Stage 3 must never call this function.

    Returns cfg unchanged when:
    - stage1_discovery is absent from the character YAML
    - prompt_controls is absent
    - prompt_controls.enabled is false

    Merge semantics (lock / rotate / bias):
    - locks.age_band / locks.gender_presentation
        Non-null value overrides DiscoveryPromptPolicy for that dimension.
    - buckets.<dim>.allowed
        Non-empty list restricts that dimension's bucket pool to these values.
    - buckets.<dim>.favored
        Non-empty list biases toward these values (prepended, others kept).
    - vibes.allowed
        Non-empty list restricts the soft_vibe_tags pool.
        (vibes.sample_count is handled separately in build_discovery_prompt.)

    Missing or empty fields always fall back to existing defaults.
    """
    raw = _mapping(char.get("stage1_discovery"))
    if not raw:
        return cfg
    controls = _mapping(raw.get("prompt_controls"))
    if not controls:
        return cfg
    if not _coerce_bool(controls.get("enabled"), True):
        return cfg

    # --- Locks ---
    locks = _mapping(controls.get("locks"))
    new_age_band = cfg.prompt_policy.age_band
    new_gender = cfg.prompt_policy.gender_presentation
    lock_age = locks.get("age_band")
    lock_gender = locks.get("gender_presentation")
    if lock_age is not None and str(lock_age).strip():
        new_age_band = str(lock_age).strip()
    if lock_gender is not None and str(lock_gender).strip():
        new_gender = str(lock_gender).strip()

    new_policy = cfg.prompt_policy
    if new_age_band != cfg.prompt_policy.age_band or new_gender != cfg.prompt_policy.gender_presentation:
        new_policy = cfg.prompt_policy.__class__(**{
            **cfg.prompt_policy.__dict__,
            "age_band": new_age_band,
            "gender_presentation": new_gender,
        })

    # --- Vibe pool override ---
    vibes_cfg = _mapping(controls.get("vibes"))
    vibe_allowed = _as_prompt_list(vibes_cfg.get("allowed"))
    if vibe_allowed:
        new_policy = new_policy.__class__(**{
            **new_policy.__dict__,
            "soft_vibe_tags": vibe_allowed,
        })

    # --- Bucket overrides ---
    buckets_cfg = _mapping(controls.get("buckets"))
    new_buckets = dict(cfg.discovery_buckets)
    for dim in ("hair_color", "hair_shape", "expression", "lighting", "wardrobe"):
        if dim not in new_buckets:
            continue
        dim_cfg = _mapping(buckets_cfg.get(dim))
        allowed = _as_prompt_list(dim_cfg.get("allowed"))
        favored = _as_prompt_list(dim_cfg.get("favored"))
        if allowed:
            new_buckets[dim] = allowed
        elif favored:
            new_buckets[dim] = _favor_bucket_options(new_buckets[dim], [t.lower() for t in favored])

    if new_policy is cfg.prompt_policy and new_buckets == cfg.discovery_buckets:
        return cfg
    return cfg.__class__(**{**cfg.__dict__, "prompt_policy": new_policy, "discovery_buckets": new_buckets})


def _char_stage1_vibe_count(char: Mapping[str, Any]) -> int:
    """Read vibes.sample_count from character stage1_discovery.prompt_controls.

    Defaults to 2 if the section is absent, disabled, or the value is invalid.
    STAGE 1 ONLY.
    """
    controls = _mapping(_mapping(char.get("stage1_discovery")).get("prompt_controls"))
    if not controls or not _coerce_bool(controls.get("enabled"), True):
        return 2
    sc = _mapping(controls.get("vibes")).get("sample_count")
    if sc is None:
        return 2
    return max(0, _coerce_int(sc, 2))


def _description_environment_hint(char: Mapping[str, Any]) -> str:
    source = " ".join(
        part for part in [str(char.get("description") or ""), str(char.get("positive_prompt_base") or "")] if part
    ).lower()
    if any(token in source for token in ("monitor", "computer", "desk", "coding", "glow")):
        return "cozy desk atmosphere with monitor glow"
    if any(token in source for token in ("rain", "window", "candle", "moody", "low-light")):
        return "moody low-light interior"
    if any(token in source for token in ("book", "philosophy", "literature")):
        return "bookish indoor setting"
    return "same archetype, different individuals"


def _build_description_first_prompt(
    char: Mapping[str, Any],
    cfg: DiscoveryStageConfig,
    *,
    discovery_buckets: dict[str, str],
    sampled_vibes: list[str],
    backend_name: str,
) -> tuple[str, str, str, dict[str, str]]:
    concept_source = _concept_source_text(char)
    archetype_traits = _join_prompt_parts(
        [
            "gothic nerd archetype" if "goth" in concept_source or "nerd" in concept_source else "",
            "pale skin" if "pale skin" in concept_source else "",
            "dark straight hair" if "dark hair" in concept_source or "dark straight hair" in concept_source else "",
            "minimal makeup" if "minimal makeup" in concept_source or "dark eyeliner" in concept_source else "",
        ]
    )
    identity_block = _join_prompt_parts(
        [
            "close-up head and shoulders portrait of a single person, face centered",
            "candid portrait photo",
            _compact_text(_join_prompt_parts(_discovery_archetype_tags(char, cfg, sampled_vibes)), limit=8),
            archetype_traits,
        ]
    )
    hair_styling_block = _join_prompt_parts(
        [
            discovery_buckets["hair_color"],
            discovery_buckets["hair_shape"],
            discovery_buckets["styling"],
        ]
    )
    accessory_block = _join_prompt_parts([discovery_buckets["glasses"], "no hands or objects covering the face"])
    mood_block = _join_prompt_parts(
        [
            _description_environment_hint(char),
            discovery_buckets["lighting"],
            discovery_buckets["background"],
        ]
    )
    photo_block = _join_prompt_parts(
        [
            discovery_buckets["focal_length"],
            "single person only",
            "different person in each image",
            "do not preserve the same identity across outputs",
            "same archetype, different individuals",
        ]
    )
    prompt_blocks = {
        "identity_archetype": identity_block,
        "hair_styling": hair_styling_block,
        "accessories": accessory_block,
        "mood_environment": mood_block,
        "photographic_quality": photo_block,
    }
    identity_search_prompt = identity_block
    concept_overlay_prompt = _join_prompt_parts(
        [part for part in [_compact_text(str(char.get("description") or ""), limit=24), _compact_text(str(char.get("positive_prompt_base") or ""), limit=18)] if part]
    )
    prompt = _join_prompt_parts(list(prompt_blocks.values()))
    _ = backend_name
    return prompt, identity_search_prompt, concept_overlay_prompt, prompt_blocks


def build_discovery_prompt(
    char: Mapping[str, Any],
    raw_cfg: Mapping[str, Any] | DiscoveryStageConfig,
    *,
    job_index: int,
    base_seed: int,
    effective_checkpoint: str = "",
    checkpoint_role: str = "master_discovery",
    backend_name: str = "",
) -> tuple[str, dict[str, Any]]:
    """Build a single Stage 1 discovery prompt with controlled attribute randomization.

    PROTECTED BEHAVIOR — do not remove or bypass the bucket rotation logic.

    Applies the lock / rotate / bias model per attribute dimension:

    - ``age_band``, ``gender_presentation``
        Locked if specified in the discovery policy; fall back to policy
        default if unspecified.  Never freely randomized.

    - ``hair_color``, ``hair_shape``, ``expression``, ``lighting``,
      ``wardrobe``, ``focal_length``, ``background``, ``glasses``
        If the bucket list is narrowed by config, sampled from that subset.
        If unspecified, rotated across the full allowed bucket list via
        ``_rotated_choice`` (deterministic: seed + job_index + per-dimension
        salt).  ``_favor_bucket_options`` biases toward config-preferred
        entries without fully pinning the value.

    - soft vibes / flavor descriptors
        Seeded sampling from the configured pool via ``_sample_unique``.
        User-specified values always take precedence.

    Stage isolation: sampled bucket values are discovery-time exploration
    aids only.  They must NOT propagate automatically into Stage 2 identity
    pack generation or Stage 3 dataset expansion generation.
    """
    cfg = load_discovery_stage_config(raw_cfg)
    cfg = _apply_char_stage1_overrides(char, cfg)  # character YAML stage1_discovery overrides
    policy = cfg.prompt_policy
    vibe_count = _char_stage1_vibe_count(char)
    sampled_vibes = _sample_unique(policy.soft_vibe_tags, count=vibe_count, base_seed=base_seed + (job_index * 13), salt=17)
    favor_dark_minimal = _concept_prefers_dark_minimal(char)
    discovery_buckets = {
        "hair_shape": _rotated_choice(
            _favor_bucket_options(
                cfg.discovery_buckets["hair_shape"],
                ["straight", "bang", "shoulder", "long straight"] if favor_dark_minimal else [],
            ),
            job_index=job_index,
            base_seed=base_seed,
            salt=101,
            fallback="shoulder-length hair",
        ),
        "hair_color": _rotated_choice(
            _favor_bucket_options(
                cfg.discovery_buckets["hair_color"],
                ["black", "dark brown", "brown"] if favor_dark_minimal else [],
            ),
            job_index=job_index,
            base_seed=base_seed,
            salt=103,
            fallback="dark brown hair",
        ),
        "glasses": _rotated_choice(
            cfg.discovery_buckets["glasses"],
            job_index=job_index,
            base_seed=base_seed,
            salt=107,
            fallback="no glasses",
        ),
        "expression": _rotated_choice(
            _favor_bucket_options(
                cfg.discovery_buckets["expression"],
                ["neutral", "thoughtful", "serious"] if favor_dark_minimal else [],
            ),
            job_index=job_index,
            base_seed=base_seed,
            salt=109,
            fallback="neutral expression",
        ),
        "focal_length": _rotated_choice(
            cfg.discovery_buckets["focal_length"],
            job_index=job_index,
            base_seed=base_seed,
            salt=113,
            fallback="50mm lens",
        ),
        "lighting": _rotated_choice(
            cfg.discovery_buckets["lighting"],
            job_index=job_index,
            base_seed=base_seed,
            salt=127,
            fallback="soft window light",
        ),
        "styling": _rotated_choice(
            _favor_bucket_options(
                cfg.discovery_buckets["styling"],
                ["minimal", "bare-face", "light alt"] if favor_dark_minimal else [],
            ),
            job_index=job_index,
            base_seed=base_seed,
            salt=131,
            fallback="minimal makeup",
        ),
        "wardrobe": _rotated_choice(
            cfg.discovery_buckets["wardrobe"],
            job_index=job_index,
            base_seed=base_seed,
            salt=137,
            fallback="casual neutral wardrobe",
        ),
        "background": _rotated_choice(
            cfg.discovery_buckets["background"],
            job_index=job_index,
            base_seed=base_seed,
            salt=139,
            fallback="plain interior background",
        ),
    }
    # If the description explicitly mentions glasses, lock the glasses bucket
    # ON with SDXL emphasis weighting instead of using the randomized rotation.
    # Without this, the "glasses" token in the description never reaches the
    # prompt and the random bucket may produce "no glasses" for all candidates.
    # Same class of bug as the gender drift fix (P3.O4 — 2026-04-07).
    # See P3.O9 (2026-04-08) for the failure mode.
    _, _, _has_glasses_from_desc = _derive_identity_from_description(char)
    if _has_glasses_from_desc:
        discovery_buckets["glasses"] = "(wearing glasses:1.2), eyeglasses"
    sampled_hair_bucket = _join_prompt_parts([discovery_buckets["hair_color"], discovery_buckets["hair_shape"]])
    normalized_backend = normalize_discovery_backend_name(backend_name)
    if normalized_backend in {"flux_discovery", "sdxl_discovery"}:
        prompt, identity_search_prompt, concept_overlay_prompt, prompt_blocks = _build_description_first_prompt(
            char,
            cfg,
            discovery_buckets=discovery_buckets,
            sampled_vibes=sampled_vibes,
            backend_name=normalized_backend,
        )
    else:
        identity_search_prompt = _join_prompt_parts(
            policy.realism_tags + [policy.age_band, policy.gender_presentation] + sampled_vibes
        )
        overlay_parts = list(policy.overlay_tags)
        if policy.include_character_description:
            overlay_value = str(char.get(policy.character_overlay_field) or char.get("discovery_concept_overlay") or "").strip()
            if overlay_value:
                overlay_parts.append(overlay_value)
        concept_overlay_prompt = _join_prompt_parts(overlay_parts)
        prompt_blocks = {
            "identity_archetype": _join_prompt_parts(
                [
                    "close-up head and shoulders portrait of a single person, face centered",
                    identity_search_prompt,
                ]
            ),
            "hair_styling": _join_prompt_parts([sampled_hair_bucket, discovery_buckets["styling"]]),
            "accessories": _join_prompt_parts([discovery_buckets["glasses"], "no hands or objects covering the face"]),
            "mood_environment": _join_prompt_parts([discovery_buckets["lighting"], discovery_buckets["background"]]),
            "photographic_quality": _join_prompt_parts(
                [
                    discovery_buckets["focal_length"],
                    "single person only",
                    _join_prompt_parts(policy.anti_collapse_instructions),
                ]
            ),
        }
        prompt = _join_prompt_parts(
            [
                "close-up head and shoulders portrait of a single person, face centered",
                identity_search_prompt,
                concept_overlay_prompt,
                sampled_hair_bucket,
                discovery_buckets["glasses"],
                discovery_buckets["expression"],
                discovery_buckets["focal_length"],
                discovery_buckets["lighting"],
                discovery_buckets["styling"],
                discovery_buckets["wardrobe"],
                discovery_buckets["background"],
                _join_prompt_parts(policy.anti_collapse_instructions),
            ]
        )
    glasses_bucket = discovery_buckets["glasses"]
    sampled_accessories = [
        "glasses_off" if "no glasses" in glasses_bucket.lower() else f"glasses_on:{glasses_bucket}"
    ]
    metadata = DiscoveryCandidateMetadata(
        prompt=prompt,
        prompt_blocks=prompt_blocks,
        prompt_style=cfg.prompt_style,
        discovery_mode=str(cfg.discovery_mode or "hybrid"),
        identity_search_prompt=identity_search_prompt,
        concept_overlay_prompt=concept_overlay_prompt,
        discovery_prompt_variant=_join_prompt_parts(
            [
                sampled_hair_bucket,
                glasses_bucket,
                discovery_buckets["expression"],
                discovery_buckets["focal_length"],
                discovery_buckets["lighting"],
            ]
        ),
        discovery_buckets=discovery_buckets,
        effective_checkpoint=effective_checkpoint,
        checkpoint_role=checkpoint_role,
        discovery_generation_backend=backend_name or discovery_generation_backend(cfg),
        identity_backend=discovery_identity_backend(cfg),
        sampled_accessories=sampled_accessories,
        sampled_hair_bucket=sampled_hair_bucket,
        sampled_expression=discovery_buckets["expression"],
        sampled_styling_bucket=discovery_buckets["styling"],
        sampled_glasses_bucket=glasses_bucket,
        sampled_focal_length=discovery_buckets["focal_length"],
        sampled_lighting_bucket=discovery_buckets["lighting"],
        sampled_wardrobe_bucket=discovery_buckets["wardrobe"],
        sampled_background_bucket=discovery_buckets["background"],
        sampled_soft_vibes=sampled_vibes,
    )
    return prompt, metadata.to_record()


def build_discovery_negative_prompt(char: Mapping[str, Any], raw_cfg: Mapping[str, Any] | DiscoveryStageConfig) -> str:
    cfg = load_discovery_stage_config(raw_cfg)
    source = _concept_source_text(char)
    dynamic_negatives = [
        "no hands or objects covering the face",
        "no multiple people",
        "no group shot",
        "no motion blur",
    ]
    if any(token in source for token in ("dark hair", "black hair", "dark straight hair")):
        dynamic_negatives.extend(["blonde hair", "red hair", "ginger hair"])
    if any(token in source for token in ("minimal makeup", "minimalist", "bare-face", "dark eyeliner")):
        dynamic_negatives.extend(["heavy makeup", "glam makeup", "bold colorful makeup"])
    # Gender anti-drift: push away from the opposite gender when the
    # description is explicit. Counters SDXL's strong female-portrait prior
    # that beat the positive prompt in eval_middle_man (P3.O4 2026-04-07).
    # Nonbinary descriptions intentionally get no push — preserving ambiguity.
    _, _derived_gender_for_neg, _ = _derive_identity_from_description(char)
    if _derived_gender_for_neg == "man":
        dynamic_negatives.extend(["woman", "female", "feminine", "feminine features"])
    elif _derived_gender_for_neg == "woman":
        dynamic_negatives.extend(["man", "male", "masculine", "masculine features", "beard", "mustache"])
    parts = [
        str(char.get("negative_prompt") or "ugly, deformed").strip(),
        _join_prompt_parts(dynamic_negatives),
        _join_prompt_parts(cfg.discovery_negative_prompts),
        _join_prompt_parts(cfg.negative_prompt_additions),
    ]
    return _join_prompt_parts(parts)


def _safe_format_template(template: str, context: Mapping[str, Any]) -> str:
    class _SafeDict(dict):
        def __missing__(self, key: str) -> str:
            return ""

    rendered = str(template or "").format_map(_SafeDict({key: str(value or "") for key, value in context.items()}))
    return _join_prompt_parts([part.strip() for part in rendered.replace("\n", " ").split(",") if part.strip()])


def _portrait_contract_text(cfg: DiscoveryStageConfig) -> str:
    contract = dict(cfg.portrait_contract or {})
    clauses = [
        "photorealistic adult head-and-shoulders portrait",
        "single subject only" if contract.get("require_single_subject", True) else "",
        "face centered and fully visible" if contract.get("require_face_centered", True) else "",
        "visible eyes and unobstructed face",
        "natural skin texture, visible pores",
        "real person, not illustration or render",
    ]
    return _join_prompt_parts(clauses)


def build_discovery_prompt_intent(
    char: Mapping[str, Any],
    raw_cfg: Mapping[str, Any] | DiscoveryStageConfig,
    *,
    prompt: str,
    negative_prompt: str,
    prompt_metadata: Mapping[str, Any],
    backend_name: str,
    cfg_scale_override: float | None = None,
    guidance_override: float | None = None,
) -> dict[str, Any]:
    cfg = load_discovery_stage_config(raw_cfg)
    normalized_backend = normalize_discovery_backend_name(backend_name)
    prompt_blocks = dict(prompt_metadata.get("discovery_prompt_blocks") or {})
    character_description = _compact_text(str(char.get("description") or ""), limit=42)
    positive_prompt_base = _compact_text(str(char.get("positive_prompt_base") or ""), limit=32)
    anti_collapse = _compact_text(
        _join_prompt_parts(list(cfg.prompt_policy.anti_collapse_instructions)),
        limit=32,
    )
    context = {
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "character_description": character_description,
        "positive_prompt_base": positive_prompt_base,
        "identity_archetype": prompt_blocks.get("identity_archetype", prompt_metadata.get("identity_search_prompt", "")),
        "hair_styling": prompt_blocks.get("hair_styling", ""),
        "accessories": prompt_blocks.get("accessories", ""),
        "mood_environment": prompt_blocks.get("mood_environment", ""),
        "photographic_quality": prompt_blocks.get("photographic_quality", ""),
        "wardrobe": str(prompt_metadata.get("sampled_wardrobe_bucket") or ""),
        "expression": str(prompt_metadata.get("sampled_expression") or ""),
        "gender_age": _join_prompt_parts([cfg.prompt_policy.gender_presentation, cfg.prompt_policy.age_band]),
        "portrait_contract": _portrait_contract_text(cfg),
        "anti_collapse": anti_collapse,
    }

    if normalized_backend == "sdxl_discovery":
        template = dict(cfg.prompt_templates.get("sdxl") or {})
        text_g = _safe_format_template(
            str(template.get("text_g_template") or "{portrait_contract}, {identity_archetype}, {accessories}, {mood_environment}"),
            context,
        ) or prompt
        text_l = _safe_format_template(
            str(template.get("text_l_template") or "{character_description}, {hair_styling}, {expression}, {wardrobe}, {photographic_quality}"),
            context,
        ) or prompt
        negative_text = _safe_format_template(
            str(template.get("negative_template") or "{negative_prompt}"),
            context,
        ) or negative_prompt
        cfg_scale = float(cfg_scale_override if cfg_scale_override is not None else cfg.sdxl_cfg_scale)
        return {
            "backend": normalized_backend,
            "encoder": str(template.get("encoder") or "ClipTextEncodeSdxl"),
            "positive": {"text_g": text_g, "text_l": text_l},
            "negative": {"text_g": negative_text, "text_l": negative_text},
            "cfg_scale": cfg_scale,
            "negative_prompt": negative_text,
        }

    if normalized_backend == "flux_discovery":
        template = dict(cfg.prompt_templates.get("flux") or {})
        clip_l = _safe_format_template(
            str(template.get("clip_l_template") or "{gender_age}, {character_description}, {hair_styling}, {accessories}, {expression}"),
            context,
        ) or prompt
        t5xxl = _safe_format_template(
            str(template.get("t5xxl_template") or "{portrait_contract}. {identity_archetype}. {hair_styling}. {accessories}. {mood_environment}. {photographic_quality}. {character_description}. {anti_collapse}"),
            context,
        ) or prompt
        negative_text = _safe_format_template(
            str(template.get("negative_template") or "{negative_prompt}"),
            context,
        ) or negative_prompt
        guidance = float(
            guidance_override
            if guidance_override is not None
            else _coerce_float(template.get("guidance"), cfg.flux_guidance)
        )
        return {
            "backend": normalized_backend,
            "encoder": str(template.get("encoder") or "ClipTextEncodeFlux"),
            "positive": {"clip_l": clip_l, "t5xxl": t5xxl},
            "negative": {"clip_l": negative_text, "t5xxl": negative_text},
            "guidance": guidance,
            "negative_prompt": negative_text,
        }

    return {
        "backend": normalized_backend or "sdxl_discovery",
        "encoder": "CLIPTextEncode",
        "positive": {"text": prompt},
        "negative": {"text": negative_prompt},
        "cfg_scale": float(cfg.cfg_scale),
        "negative_prompt": negative_prompt,
    }


def _discovery_face_count(image_path: Path) -> int:
    try:
        import cv2
    except Exception:
        return 0
    img = cv2.imread(str(image_path))
    if img is None:
        return 0
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    if len(faces) == 0:
        return 0
    height, width = img.shape[:2]
    image_area = max(1, width * height)
    dominant = [face for face in faces if (int(face[2]) * int(face[3])) / image_area >= 0.03]
    return len(dominant) if dominant else len(faces)


def _discovery_quality_score(item: dict[str, Any]) -> float:
    return round(
        (0.45 * float(item.get("face_visibility_score", 0.0)))
        + (0.30 * float(item.get("photographic_score", 0.0)))
        + (0.25 * float(item.get("blur_score", 0.0))),
        4,
    )


def _face_quality_score(item: dict[str, Any]) -> float:
    return round(
        (0.6 * float(item.get("face_visibility_score", 0.0)))
        + (0.4 * float(item.get("blur_score", 0.0))),
        4,
    )


def _realism_score(item: dict[str, Any]) -> float:
    return round(float(item.get("photographic_score", 0.0)), 4)


def _usable_realism_pass(item: dict[str, Any], cfg: DiscoveryStageConfig) -> bool:
    filter_cfg = cfg.shortlist_filter
    portrait_contract = cfg.portrait_contract or {}
    return (
        float(item.get("photographic_score", 0.0))
        >= max(
            float(filter_cfg.get("preferred_photographic_score", 0.22)),
            float(portrait_contract.get("min_photographic_score", 0.0)),
        )
        and float(item.get("blur_score", 0.0)) >= float(filter_cfg.get("preferred_blur_score", 0.22))
        and float(item.get("face_visibility_score", 0.0))
        >= max(
            float(filter_cfg.get("preferred_face_visibility_score", 0.12)),
            float(portrait_contract.get("min_face_visibility", 0.0)),
        )
    )


def _discovery_rank_key(item: dict[str, Any]) -> tuple[float, float, float, float]:
    return (
        float(item.get("final_discovery_score", 0.0)),
        float(item.get("concept_match_score", 0.0)),
        float(item.get("diversity_bonus", 0.0)),
        float(item.get("realism_score", 0.0)),
    )


def _final_discovery_score(item: Mapping[str, Any], cfg: DiscoveryStageConfig) -> float:
    if cfg.strict_discovery:
        concept_weight = 0.62
        diversity_weight = 0.16
        face_weight = 0.14
        realism_weight = 0.08
    else:
        concept_weight = 0.45
        diversity_weight = 0.30
        face_weight = 0.15
        realism_weight = 0.10
    base_score = (
        (concept_weight * float(item.get("concept_match_score", 0.0)))
        + (diversity_weight * float(item.get("diversity_bonus", 0.0)))
        + (face_weight * float(item.get("face_quality_score", 0.0)))
        + (realism_weight * float(item.get("realism_score", 0.0)))
    )
    min_prompt_match = float((cfg.portrait_contract or {}).get("min_prompt_match", 0.0))
    backend_name = str(item.get("discovery_backend") or "")
    if cfg.strict_discovery and min_prompt_match > 0.0:
        prompt_match = float(item.get("prompt_match_score", 0.0))
        if prompt_match >= min_prompt_match:
            base_score += 0.05
        elif backend_name == "stylegan_ffhq":
            base_score -= min(0.14, (min_prompt_match - prompt_match) * 0.45)
    penalty = float(item.get("age_gate_penalty", 0.0))
    return round(max(0.0, base_score - penalty), 4)


def _embedding_distance(left: Any, right: Any) -> float:
    similarity = sum(float(a) * float(b) for a, b in zip(left, right))
    return max(0.0, 1.0 - float(similarity))


def cluster_discovery_candidates(
    candidates: list[dict[str, Any]],
    raw_cfg: Mapping[str, Any] | DiscoveryStageConfig,
) -> list[dict[str, Any]]:
    cfg = load_discovery_stage_config(raw_cfg)
    if not candidates:
        return []
    valid = [dict(item) for item in candidates if not item.get("hard_rejected")]
    valid.sort(
        key=lambda item: (
            float(item.get("concept_match_score", 0.0)) if cfg.strict_discovery else 0.0,
            float(item.get("prompt_match_score", 0.0)) if cfg.strict_discovery else 0.0,
            _usable_realism_pass(item, cfg),
            _face_quality_score(item),
            _realism_score(item),
        ),
        reverse=True,
    )
    if not valid:
        return [dict(item, cluster_id=None, diversity_shortlist=False, quality_score=_discovery_quality_score(item)) for item in candidates]

    if cfg.diversity_clustering:
        from .scoring import get_face_embedding

        clusters: list[dict[str, Any]] = []
        for item in valid:
            embedding = get_face_embedding(Path(item["path"]))
            item["quality_score"] = _discovery_quality_score(item)
            item["face_quality_score"] = _face_quality_score(item)
            item["realism_score"] = _realism_score(item)
            item["usable_realism_pass"] = _usable_realism_pass(item, cfg)
            item["_embedding"] = embedding
            assigned_cluster = None
            best_distance = 1.0
            if embedding is not None:
                for cluster in clusters:
                    representative = cluster.get("representative_embedding")
                    if representative is None:
                        continue
                    distance = _embedding_distance(embedding, representative)
                    if distance <= cfg.diversity_distance_threshold and distance < best_distance:
                        best_distance = distance
                        assigned_cluster = cluster
            if assigned_cluster is None:
                cluster_id = len(clusters)
                clusters.append(
                    {
                        "cluster_id": cluster_id,
                        "representative_embedding": embedding,
                        "items": [item],
                    }
                )
                item["cluster_id"] = cluster_id
                item["diversity_score"] = 1.0
            else:
                assigned_cluster["items"].append(item)
                item["cluster_id"] = assigned_cluster["cluster_id"]
                item["diversity_score"] = round(best_distance, 4)
    else:
        clusters = []
        for cluster_id, item in enumerate(valid):
            item["quality_score"] = _discovery_quality_score(item)
            item["face_quality_score"] = _face_quality_score(item)
            item["realism_score"] = _realism_score(item)
            item["usable_realism_pass"] = _usable_realism_pass(item, cfg)
            item["cluster_id"] = cluster_id
            item["diversity_score"] = 1.0
            item["_embedding"] = None
            clusters.append({"cluster_id": cluster_id, "items": [item], "representative_embedding": None})

    for cluster in clusters:
        embeddings = [item.get("_embedding") for item in cluster["items"] if item.get("_embedding") is not None]
        center = None
        if embeddings:
            center = [
                sum(float(embedding[index]) for embedding in embeddings) / len(embeddings)
                for index in range(len(embeddings[0]))
            ]
            norm = sum(value * value for value in center) ** 0.5
            if norm > 0.0:
                center = [value / norm for value in center]
        cluster["center_embedding"] = center
        for item in cluster["items"]:
            embedding = item.get("_embedding")
            if embedding is None or center is None:
                item["diversity_distance_to_cluster_center"] = 0.0
            else:
                item["diversity_distance_to_cluster_center"] = round(_embedding_distance(embedding, center), 4)
            cluster_size = max(1, len(cluster["items"]))
            if cluster_size == 1:
                item["diversity_bonus"] = 1.0
            else:
                normalized_distance = min(
                    1.0,
                    float(item.get("diversity_distance_to_cluster_center", 0.0)) / max(0.001, cfg.diversity_distance_threshold),
                )
                item["diversity_bonus"] = round(0.35 + (0.45 * normalized_distance), 4)
            item["final_discovery_score"] = _final_discovery_score(item, cfg)

    representatives: list[dict[str, Any]] = []
    for cluster in clusters:
        cluster_items = sorted(cluster["items"], key=_discovery_rank_key, reverse=True)
        cluster_items[0]["diversity_bonus"] = max(float(cluster_items[0].get("diversity_bonus", 0.0)), 1.0)
        cluster_items[0]["final_discovery_score"] = _final_discovery_score(cluster_items[0], cfg)
        representatives.append(cluster_items[0])

    representatives.sort(key=_discovery_rank_key, reverse=True)
    shortlisted = representatives[: cfg.shortlist_count]
    if len(shortlisted) < cfg.shortlist_count:
        selected_paths = {item["path"] for item in shortlisted}
        remaining = [
            item for item in valid if item["path"] not in selected_paths
        ]
        remaining.sort(
            key=lambda item: (
                float(item.get("final_discovery_score", 0.0)),
                float(item.get("concept_match_score", 0.0)),
                float(item.get("diversity_bonus", 0.0)),
            ),
            reverse=True,
        )
        for item in remaining:
            shortlisted.append(item)
            selected_paths.add(item["path"])
            if len(shortlisted) >= min(cfg.shortlist_count, len(valid)):
                break

    shortlist_paths = {item["path"] for item in shortlisted}
    enriched: list[dict[str, Any]] = []
    for item in candidates:
        matched = next((entry for entry in valid if entry["path"] == item["path"]), None)
        enriched.append(
            {
                **item,
                "quality_score": float((matched or {}).get("quality_score", _discovery_quality_score(item))),
                "face_quality_score": float((matched or {}).get("face_quality_score", _face_quality_score(item))),
                "realism_score": float((matched or {}).get("realism_score", _realism_score(item))),
                "usable_realism_pass": bool((matched or {}).get("usable_realism_pass", False)),
                "cluster_id": (matched or {}).get("cluster_id"),
                "diversity_cluster_id": (matched or {}).get("cluster_id"),
                "diversity_score": float((matched or {}).get("diversity_score", 0.0)),
                "diversity_bonus": float((matched or {}).get("diversity_bonus", 0.0)),
                "diversity_distance_to_cluster_center": float(
                    (matched or {}).get("diversity_distance_to_cluster_center", 0.0)
                ),
                "description_match_score": float((matched or {}).get("description_match_score", 0.0)),
                "prompt_match_score": float((matched or {}).get("prompt_match_score", 0.0)),
                "concept_match_score": float((matched or {}).get("concept_match_score", 0.0)),
                "attribute_match_score": float((matched or {}).get("attribute_match_score", 0.0)),
                "final_discovery_score": float((matched or {}).get("final_discovery_score", 0.0)),
                "diversity_shortlist": item["path"] in shortlist_paths,
                "shortlisted": item["path"] in shortlist_paths,
            }
        )
    return enriched


def discovery_candidate_paths(candidates_dir: Path) -> tuple[list[Path], dict[str, dict[str, Any]]]:
    candidates = [
        path for path in (sorted(candidates_dir.glob("*.png")) + sorted(candidates_dir.glob("*.jpg")))
        if path.stem != "contact_sheet"
    ]
    score_path = candidates_dir / "discovery_scores.json"
    score_by_name: dict[str, dict[str, Any]] = {}
    if score_path.exists():
        score_by_name = {Path(item["path"]).name: item for item in json.loads(score_path.read_text())}
        candidates = [path for path in candidates if not score_by_name.get(path.name, {}).get("hard_rejected", False)]
    return candidates, score_by_name


def load_discovery_job_debug(output_dir: Path) -> dict[str, dict[str, Any]]:
    progress_path = output_dir / "_progress.json"
    if not progress_path.exists():
        return {}
    try:
        progress = json.loads(progress_path.read_text())
    except Exception:
        return {}
    debug_by_filename: dict[str, dict[str, Any]] = {}
    for payload in (progress.get("job_debug") or {}).values():
        if not isinstance(payload, dict):
            continue
        output_image = payload.get("output_image")
        if output_image:
            debug_by_filename[Path(str(output_image)).name] = payload
    return debug_by_filename


def _write_embedding_vector(output_dir: Path, image_path: Path) -> str:
    from .scoring import get_face_embedding

    embedding = get_face_embedding(image_path)
    if embedding is None:
        return ""
    payload = [float(value) for value in embedding]
    embedding_dir = output_dir / "embeddings"
    embedding_dir.mkdir(parents=True, exist_ok=True)
    embedding_path = embedding_dir / f"{image_path.stem}.json"
    embedding_path.write_text(json.dumps(payload))
    return str(embedding_path)


_CLIP_RUNTIME: dict[str, Any] = {"ready": None, "processor": None, "model": None, "error": "", "model_id": ""}


def _clip_runtime(model_id: str) -> tuple[Any | None, Any | None, str]:
    model_id = str(model_id or "openai/clip-vit-large-patch14").strip()
    if _CLIP_RUNTIME.get("ready") and _CLIP_RUNTIME.get("model_id") == model_id:
        return _CLIP_RUNTIME["processor"], _CLIP_RUNTIME["model"], ""
    try:
        import torch
        from transformers import AutoProcessor, CLIPModel
    except Exception as exc:
        _CLIP_RUNTIME.update({"ready": False, "processor": None, "model": None, "error": str(exc), "model_id": model_id})
        return None, None, str(exc)
    try:
        try:
            processor = AutoProcessor.from_pretrained(model_id, use_fast=False)
        except TypeError:
            processor = AutoProcessor.from_pretrained(model_id)
        model = CLIPModel.from_pretrained(model_id)
        model.eval()
        _CLIP_RUNTIME.update({"ready": True, "processor": processor, "model": model, "error": "", "model_id": model_id})
        return processor, model, ""
    except Exception as exc:
        _CLIP_RUNTIME.update({"ready": False, "processor": None, "model": None, "error": str(exc), "model_id": model_id})
        return None, None, str(exc)


def _clip_similarity(image_path: Path, text: str, model_id: str) -> float:
    text = str(text or "").strip()
    if not text:
        return 0.0
    processor, model, error = _clip_runtime(model_id)
    if processor is None or model is None:
        _ = error
        return 0.0
    try:
        import torch
        from PIL import Image

        with Image.open(image_path) as image:
            image = image.convert("RGB")
            tokenizer = getattr(processor, "tokenizer", None)
            max_length = int(getattr(tokenizer, "model_max_length", 77) or 77)
            try:
                inputs = processor(
                    text=[text],
                    images=image,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                )
            except TypeError:
                inputs = processor(text=[text], images=image, return_tensors="pt", padding=True)
        with torch.no_grad():
            outputs = model(**inputs)
            image_embeds = outputs.image_embeds
            text_embeds = outputs.text_embeds
            image_embeds = image_embeds / image_embeds.norm(dim=-1, keepdim=True)
            text_embeds = text_embeds / text_embeds.norm(dim=-1, keepdim=True)
            score = float((image_embeds @ text_embeds.T).squeeze().item())
        return round((score + 1.0) / 2.0, 4)
    except Exception:
        return 0.0


def _attribute_probe_texts(item: dict[str, Any], description: str, prompt_text: str) -> list[str]:
    source = " ".join([description, prompt_text]).lower()
    probes: list[str] = []
    if "dark hair" in source and "bang" in source:
        probes.append("person with dark hair and bangs")
    elif "dark hair" in source:
        probes.append("person with dark hair")
    if "pale skin" in source:
        probes.append("person with pale skin")
    if any(token in source for token in ("glasses", "metal frame", "spectacles")):
        probes.append("person wearing thin metal glasses")
    if any(token in source for token in ("eyeliner", "minimal makeup", "dark eyeliner")):
        probes.append("minimal makeup with dark eyeliner")
    if any(token in source for token in ("moody", "cozy", "monitor", "desk", "glow", "low-light", "window light")):
        probes.append("moody low-light cozy desk setup with monitor glow")
    if "goth" in source:
        probes.append("goth fashion aesthetic")
    if any(token in source for token in ("nerd", "coding", "programming", "book", "gaming", "computer")):
        probes.append("nerdy bookish coding aesthetic")
    bucket_prompt = _join_prompt_parts(
        [
            str(item.get("sampled_hair_bucket") or ""),
            str(item.get("sampled_glasses_bucket") or ""),
            str(item.get("sampled_styling_bucket") or ""),
            str(item.get("sampled_lighting_bucket") or ""),
            str(item.get("sampled_background_bucket") or ""),
        ]
    )
    if bucket_prompt:
        probes.append(bucket_prompt)
    return probes[:7]


def _clip_text_candidates(char: Mapping[str, Any], item: dict[str, Any]) -> tuple[list[str], list[str], str, str]:
    description = _compact_text(str(char.get("description") or ""), limit=36)
    prompt_text = _compact_text(str(char.get("positive_prompt_base") or ""), limit=28)
    prompt_blocks = dict(item.get("discovery_prompt_blocks") or {})
    archetype_text = _compact_text(
        str(prompt_blocks.get("identity_archetype") or item.get("identity_search_prompt") or ""),
        limit=18,
    )
    overlay_text = _compact_text(str(item.get("concept_overlay_prompt") or ""), limit=18)
    prompt_block_text = _compact_text(
        _join_prompt_parts(
            [
                str(prompt_blocks.get("identity_archetype") or ""),
                str(prompt_blocks.get("hair_styling") or ""),
                str(prompt_blocks.get("accessories") or ""),
                str(prompt_blocks.get("mood_environment") or ""),
            ]
        ),
        limit=42,
    )
    description_candidates = [text for text in [description, archetype_text] if text]
    prompt_candidates = [text for text in [prompt_text, prompt_block_text, overlay_text] if text]
    return description_candidates, prompt_candidates, description, prompt_text


def _concept_scores_for_item(image_path: Path, item: dict[str, Any], cfg: DiscoveryStageConfig, char: Mapping[str, Any]) -> dict[str, float]:
    description_candidates, prompt_candidates, description, prompt_text = _clip_text_candidates(char, item)
    description_scores = [_clip_similarity(image_path, text, cfg.concept_model_id) for text in description_candidates]
    prompt_scores = [_clip_similarity(image_path, text, cfg.concept_model_id) for text in prompt_candidates]
    description_match = round(max(description_scores), 4) if description_scores else 0.0
    prompt_match = round(max(prompt_scores), 4) if prompt_scores else 0.0
    attribute_probes = _attribute_probe_texts(item, description, prompt_text)
    attribute_scores = [_clip_similarity(image_path, probe, cfg.concept_model_id) for probe in attribute_probes]
    attribute_score = round(sum(attribute_scores) / len(attribute_scores), 4) if attribute_scores else 0.0
    concept_match = round((0.6 * description_match) + (0.25 * prompt_match) + (0.15 * attribute_score), 4)
    return {
        "description_match_score": round(description_match, 4),
        "prompt_match_score": round(prompt_match, 4),
        "concept_match_score": concept_match,
        "attribute_match_score": attribute_score,
    }


def _age_gate_for_item(image_path: Path, cfg: DiscoveryStageConfig) -> dict[str, Any]:
    from .scoring import estimate_face_age

    age_estimate = estimate_face_age(image_path)
    if age_estimate is None:
        return {
            "age_estimate": None,
            "age_gate_pass": not cfg.enforce_age_gate,
            "age_gate_reason": "age_unavailable" if cfg.enforce_age_gate else "",
            "age_gate_penalty": 0.0,
        }
    minimum = min(cfg.min_age, cfg.max_age)
    maximum = max(cfg.min_age, cfg.max_age)
    if minimum <= float(age_estimate) <= maximum:
        return {
            "age_estimate": round(float(age_estimate), 2),
            "age_gate_pass": True,
            "age_gate_reason": "",
            "age_gate_penalty": 0.0,
        }
    if float(age_estimate) < minimum:
        distance = minimum - float(age_estimate)
        reason = "below_min_age"
    else:
        distance = float(age_estimate) - maximum
        reason = "above_max_age"
    penalty = min(0.35, round(distance / 20.0, 4))
    return {
        "age_estimate": round(float(age_estimate), 2),
        "age_gate_pass": False,
        "age_gate_reason": reason,
        "age_gate_penalty": penalty,
    }


def score_discovery_candidates(
    output_dir: Path,
    raw_cfg: Mapping[str, Any] | DiscoveryStageConfig,
    *,
    char: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    from .scoring import analyze_identity_stage_composition, score_image

    cfg = load_discovery_stage_config(raw_cfg)
    filter_cfg = cfg.shortlist_filter
    debug_by_filename = load_discovery_job_debug(output_dir)
    images = [
        path for path in (sorted(output_dir.glob("*.png")) + sorted(output_dir.glob("*.jpg")))
        if path.stem != "contact_sheet"
    ]
    scores = [
        score_image(
            path,
            face_crop_fallback_enabled=cfg.face_crop_fallback_enabled,
            min_face_area_ratio=cfg.min_face_area_ratio,
        )
        for path in images
    ]
    portrait_contract = dict(cfg.portrait_contract or {})
    blur_min = float(filter_cfg.get("min_blur_score", 0.16))
    catastrophic_face_min = max(
        float(filter_cfg.get("min_face_visibility_score", 0.06)),
        float(portrait_contract.get("min_face_visibility", 0.0)),
    )
    catastrophic_photo_min = max(
        float(filter_cfg.get("min_photographic_score", 0.12)),
        float(portrait_contract.get("min_photographic_score", 0.0)),
    )
    min_prompt_match = float(portrait_contract.get("min_prompt_match", 0.0))
    reject_hand_occlusion = bool(filter_cfg.get("reject_hand_occlusion", True))
    reject_multiple_faces = bool(filter_cfg.get("reject_multiple_faces", True))

    for path, item in zip(images, scores):
        debug_payload = dict(debug_by_filename.get(path.name) or {})
        reasons: list[str] = []
        soft_quality_notes: list[str] = []
        decision_reason = str(item.get("decision_reason") or "")
        if decision_reason.startswith("invalid_generation:"):
            reasons.append("corrupted_render")
        else:
            if not item.get("face_bbox"):
                reasons.append("face_not_detected")
            if float(item.get("blur_score", 0.0)) < blur_min:
                reasons.append("severe_blur")
            if float(item.get("photographic_score", 0.0)) < catastrophic_photo_min:
                reasons.append("non_photographic")
        evaluation_path = Path(str(item.get("scored_image_path") or path))
        if reject_multiple_faces and _discovery_face_count(evaluation_path) > 1:
            reasons.append("multiple_dominant_faces")
        composition = analyze_identity_stage_composition(evaluation_path, angle_family="front")
        item["discovery_composition"] = composition
        if reject_hand_occlusion and composition.get("hand_detected"):
            reasons.append("severe_occlusion")
        crop_failure_reasons = [str(reason) for reason in composition.get("crop_failure_reasons", []) if str(reason).strip()]
        if composition.get("crop_too_wide"):
            soft_quality_notes.append("wide_crop")
        if composition.get("torso_too_visible"):
            soft_quality_notes.append("torso_visible")
        if composition.get("face_too_small"):
            soft_quality_notes.append("face_slightly_small")
        if any(reason.startswith("face_center_offset") for reason in crop_failure_reasons):
            soft_quality_notes.append("crop_offset")
        for reason in crop_failure_reasons:
            if reason not in {"face_center_offset_x", "face_center_offset_y"}:
                soft_quality_notes.append(reason)
        item["hard_rejected"] = bool(reasons)
        item["hard_reject_reason"] = ",".join(sorted(set(reasons)))
        item["reject_reason"] = item["hard_reject_reason"]
        item["shortlist"] = not reasons
        item["shortlist_reasons"] = sorted(set(reasons))
        item["soft_quality_notes"] = sorted(set(note for note in soft_quality_notes if note))
        item["candidate_id"] = str(debug_payload.get("candidate_id") or path.stem)
        item["discovery_prompt_variant"] = str(debug_payload.get("discovery_prompt_variant") or "")
        item["discovery_prompt"] = str(debug_payload.get("discovery_prompt") or "")
        item["discovery_prompt_blocks"] = dict(debug_payload.get("discovery_prompt_blocks") or {})
        item["backend_prompt_intent"] = dict(debug_payload.get("backend_prompt_intent") or {})
        item["discovery_mode"] = str(debug_payload.get("discovery_mode") or cfg.discovery_mode or "hybrid")
        item["identity_search_prompt"] = str(debug_payload.get("identity_search_prompt") or "")
        item["concept_overlay_prompt"] = str(debug_payload.get("concept_overlay_prompt") or "")
        item["discovery_buckets"] = dict(debug_payload.get("discovery_buckets") or {})
        item["discovery_backend"] = str(debug_payload.get("discovery_backend") or debug_payload.get("discovery_generation_backend") or discovery_generation_backend(cfg))
        item["discovery_generation_backend"] = item["discovery_backend"]
        item["identity_backend"] = str(debug_payload.get("identity_backend") or discovery_identity_backend(cfg))
        item["effective_checkpoint"] = str(debug_payload.get("effective_checkpoint") or "")
        item["effective_checkpoint_or_backend"] = str(
            debug_payload.get("effective_checkpoint_or_backend")
            or item["effective_checkpoint"]
            or item["discovery_backend"]
        )
        item["checkpoint_role"] = str(debug_payload.get("checkpoint_role") or "master_discovery")
        item["stage_checkpoint_source"] = str(debug_payload.get("stage_checkpoint_source") or "")
        item["latent_id"] = str(debug_payload.get("latent_id") or "")
        item["seed"] = debug_payload.get("seed")
        item["sampled_accessories"] = list(debug_payload.get("sampled_accessories") or [])
        item["sampled_hair_bucket"] = str(debug_payload.get("sampled_hair_bucket") or "")
        item["sampled_expression"] = str(debug_payload.get("sampled_expression") or "")
        item["sampled_styling_bucket"] = str(debug_payload.get("sampled_styling_bucket") or "")
        item["sampled_glasses_bucket"] = str(debug_payload.get("sampled_glasses_bucket") or "")
        item["sampled_focal_length"] = str(debug_payload.get("sampled_focal_length") or "")
        item["sampled_lighting_bucket"] = str(debug_payload.get("sampled_lighting_bucket") or "")
        item["sampled_wardrobe_bucket"] = str(debug_payload.get("sampled_wardrobe_bucket") or "")
        item["sampled_background_bucket"] = str(debug_payload.get("sampled_background_bucket") or "")
        item["face_detected"] = bool(item.get("face_bbox"))
        item["scored_image_path"] = str(item.get("scored_image_path") or path)
        item["face_crop_fallback_applied"] = bool(item.get("face_crop_fallback_applied", False))
        item["realism_score"] = float(item.get("photographic_score", 0.0))
        embedding_source = Path(str(item.get("scored_image_path") or path))
        item["embedding_vector_path"] = _write_embedding_vector(output_dir, embedding_source)
        concept_scores = _concept_scores_for_item(path, item, cfg, char or {})
        item.update(concept_scores)
        if min_prompt_match > 0.0 and float(item.get("prompt_match_score", 0.0)) < min_prompt_match:
            item["soft_quality_notes"] = sorted(
                set(item.get("soft_quality_notes", [])) | {"prompt_under_contract"}
            )
            if cfg.strict_discovery:
                item["hard_rejected"] = True
                item["hard_reject_reason"] = ",".join(
                    sorted(
                        set(
                            [reason for reason in str(item.get("hard_reject_reason") or "").split(",") if reason]
                            + ["prompt_mismatch"]
                        )
                    )
                )
                item["reject_reason"] = item["hard_reject_reason"]
        age_gate = _age_gate_for_item(path, cfg)
        item.update(age_gate)
        if cfg.enforce_age_gate and not bool(age_gate.get("age_gate_pass")):
            item["soft_quality_notes"] = sorted(set(item.get("soft_quality_notes", [])) | {str(age_gate.get("age_gate_reason") or "age_out_of_range")})
            if cfg.age_gate_hard_reject:
                item["hard_rejected"] = True
                item["hard_reject_reason"] = ",".join(
                    sorted(
                        set(
                            [reason for reason in str(item.get("hard_reject_reason") or "").split(",") if reason]
                            + ["age_out_of_range"]
                        )
                    )
                )
                item["reject_reason"] = item["hard_reject_reason"]

    return cluster_discovery_candidates(scores, cfg)


def _average_pairwise_embedding_distance(score_items: list[dict[str, Any]]) -> float:
    from .scoring import get_face_embedding

    embeddings: list[Any] = []
    for item in score_items:
        if item.get("hard_rejected"):
            continue
        embedding = get_face_embedding(Path(item["path"]))
        if embedding is not None:
            embeddings.append(embedding)
    if len(embeddings) < 2:
        return 0.0
    distances: list[float] = []
    for left_index in range(len(embeddings)):
        for right_index in range(left_index + 1, len(embeddings)):
            distances.append(_embedding_distance(embeddings[left_index], embeddings[right_index]))
    return round(sum(distances) / len(distances), 4) if distances else 0.0


def _distribution(values: list[str]) -> dict[str, int]:
    return dict(sorted(Counter(value for value in values if value).items()))


def _glasses_distribution(score_items: list[dict[str, Any]]) -> dict[str, int]:
    values: list[str] = []
    for item in score_items:
        if item.get("hard_rejected"):
            continue
        bucket = str(item.get("sampled_glasses_bucket") or "")
        if not bucket:
            continue
        values.append("glasses_off" if "no glasses" in bucket.lower() else "glasses_on")
    return _distribution(values)


def _hair_distribution(score_items: list[dict[str, Any]]) -> dict[str, int]:
    return _distribution([str(item.get("sampled_hair_bucket") or "") for item in score_items if not item.get("hard_rejected")])


def _photographic_reject_reasons(score_items: list[dict[str, Any]]) -> dict[str, int]:
    reasons: list[str] = []
    for item in score_items:
        for reason in str(item.get("hard_reject_reason") or "").split(","):
            reason = reason.strip()
            if not reason:
                continue
            if reason in {"non_photographic", "corrupted_render"}:
                reasons.append(reason)
    return _distribution(reasons)


def discovery_checkpoint_summary(checkpoint_name: str, output_dir: Path) -> dict[str, Any]:
    scores = json.loads((output_dir / "discovery_scores.json").read_text())
    valid_items = [item for item in scores if not item.get("hard_rejected")]
    shortlisted = [item for item in scores if item.get("diversity_shortlist")]
    valid_cluster_ids = {
        item.get("diversity_cluster_id", item.get("cluster_id"))
        for item in valid_items
        if item.get("diversity_cluster_id", item.get("cluster_id")) is not None
    }
    shortlist_cluster_ids = {
        item.get("diversity_cluster_id", item.get("cluster_id"))
        for item in shortlisted
        if item.get("diversity_cluster_id", item.get("cluster_id")) is not None
    }
    avg_quality = round(
        sum(float(item.get("quality_score", _discovery_quality_score(item))) for item in valid_items) / len(valid_items),
        4,
    ) if valid_items else 0.0
    avg_concept = round(
        sum(float(item.get("concept_match_score", 0.0)) for item in valid_items) / len(valid_items),
        4,
    ) if valid_items else 0.0
    avg_final = round(
        sum(float(item.get("final_discovery_score", 0.0)) for item in valid_items) / len(valid_items),
        4,
    ) if valid_items else 0.0
    cluster_coverage_count = len(shortlist_cluster_ids)
    cluster_count = len(valid_cluster_ids)
    cluster_coverage_ratio = round(cluster_coverage_count / cluster_count, 4) if cluster_count else 0.0
    average_pairwise = _average_pairwise_embedding_distance(scores)
    return {
        "checkpoint": checkpoint_name,
        "output_dir": str(output_dir),
        "generated_count": len(scores),
        "hard_reject_count": len(scores) - len(valid_items),
        "hard_rejected_count": len(scores) - len(valid_items),
        "valid_count": len(valid_items),
        "valid_candidate_count": len(valid_items),
        "shortlist_count": len(shortlisted),
        "shortlist_size": len(shortlisted),
        "diversity_cluster_count": cluster_count,
        "average_quality_score": avg_quality,
        "average_concept_match_score": avg_concept,
        "average_final_discovery_score": avg_final,
        "average_pairwise_face_embedding_distance": average_pairwise,
        "average_inter_cluster_embedding_distance": average_pairwise,
        "shortlist_cluster_coverage_count": cluster_coverage_count,
        "shortlist_cluster_coverage_ratio": cluster_coverage_ratio,
        "photographic_reject_reasons": _photographic_reject_reasons(scores),
        "accessory_distribution": _glasses_distribution(scores),
        "hair_variation_distribution": _hair_distribution(scores),
    }


def build_discovery_manifest(
    *,
    char_id: str,
    output_dir: Path,
    checkpoint_resolution: Mapping[str, Any],
    raw_cfg: Mapping[str, Any] | DiscoveryStageConfig,
    scores: list[dict[str, Any]],
    requested_count: int,
    mini_mode: bool,
    requested_backend_name: str = "",
    effective_backend_name: str = "",
    fallback_note: str = "",
    preview_requested: bool = False,
    requested_preview_backend_name: str = "",
    effective_preview_backend_name: str = "",
    preview_fallback_note: str = "",
    preview_manifest_path: str = "",
    preview_count: int = 0,
) -> dict[str, Any]:
    cfg = load_discovery_stage_config(raw_cfg)
    summary = discovery_checkpoint_summary(str(checkpoint_resolution["checkpoint"]), output_dir)
    effective_backend = effective_backend_name or discovery_generation_backend(cfg)
    return {
        "character_id": char_id,
        "stage": "master_discovery",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "discovery_mode": discovery_mode(cfg),
        "mini_mode": mini_mode,
        "requested_count": requested_count,
        "requested_backend": requested_backend_name or discovery_generation_backend(cfg),
        "effective_checkpoint": str(checkpoint_resolution["checkpoint"]),
        "effective_checkpoint_or_backend": str(checkpoint_resolution["checkpoint"]),
        "discovery_backend": effective_backend,
        "strict_discovery": bool(cfg.strict_discovery),
        "portrait_contract": dict(cfg.portrait_contract or {}),
        "hybrid_allocation": dict(cfg.hybrid_allocation or {}),
        "effective_backend": effective_backend,
        "fallback_used": bool(fallback_note),
        "fallback_reason": fallback_note,
        "checkpoint_role": str(checkpoint_resolution.get("checkpoint_role") or checkpoint_resolution.get("stage") or "master_discovery"),
        "stage_checkpoint_source": str(checkpoint_resolution.get("source") or ""),
        "identity_backend": discovery_identity_backend(cfg),
        "discovery_generation_backend": effective_backend,
        "prompt_style": cfg.prompt_style,
        "preview_requested": preview_requested,
        "requested_preview_backend": requested_preview_backend_name or str(cfg.preview_backend or "").strip().lower(),
        "effective_preview_backend": effective_preview_backend_name,
        "preview_fallback_used": bool(preview_fallback_note),
        "preview_fallback_reason": preview_fallback_note,
        "preview_enabled": bool(preview_manifest_path),
        "preview_manifest_path": preview_manifest_path,
        "preview_count": preview_count,
        "summary": summary,
        "candidates": scores,
    }
