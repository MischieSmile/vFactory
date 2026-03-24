from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping


@dataclass(frozen=True)
class BackendAvailability:
    available: bool
    reason: str = ""


@dataclass(frozen=True)
class DiscoveryCandidate:
    candidate_id: str
    image_path: Path
    discovery_backend: str
    effective_checkpoint_or_backend: str
    latent_id: str
    seed: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DiscoveryPreview:
    candidate_id: str
    preview_index: int
    image_path: Path
    preview_backend: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DiscoveryGenerationRequest:
    char_id: str
    char: Mapping[str, Any]
    output_dir: Path
    sample_count: int
    seed_base: int
    stage_cfg: Any
    checkpoint_override: str = ""
    dump_comfy_payload: bool = False
    sdxl_cfg_scale_override: float | None = None
    flux_guidance_override: float | None = None


@dataclass(frozen=True)
class DiscoveryPreviewRequest:
    char_id: str
    char: Mapping[str, Any]
    output_dir: Path
    shortlisted_candidates: list[dict[str, Any]]
    preview_count_per_candidate: int
    seed_base: int
    stage_cfg: Any
    checkpoint_override: str = ""
    dump_comfy_payload: bool = False
    sdxl_cfg_scale_override: float | None = None
    flux_guidance_override: float | None = None


class DiscoveryBackend(ABC):
    backend_name = "base"
    supports_checkpoint_override = False
    supports_preview_render = False

    @abstractmethod
    def availability(self, stage_cfg: Any) -> BackendAvailability:
        raise NotImplementedError

    @abstractmethod
    def generate(self, request: DiscoveryGenerationRequest) -> list[DiscoveryCandidate]:
        raise NotImplementedError

    def generate_candidates(self, request: DiscoveryGenerationRequest) -> list[DiscoveryCandidate]:
        return self.generate(request)

    def render_previews(self, request: DiscoveryPreviewRequest) -> list[DiscoveryPreview]:
        _ = request
        return []

    def render_preview(self, request: DiscoveryPreviewRequest) -> list[DiscoveryPreview]:
        return self.render_previews(request)
