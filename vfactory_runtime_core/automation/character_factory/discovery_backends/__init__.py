from __future__ import annotations

from .base import (
    BackendAvailability,
    DiscoveryBackend,
    DiscoveryCandidate,
    DiscoveryGenerationRequest,
    DiscoveryPreview,
    DiscoveryPreviewRequest,
)
from .flux_discovery import FluxDiscoveryBackend
from .sdxl_discovery import EpicRealismDiscoveryBackend, SDXLDiscoveryBackend
from .stylegan_ffhq import StyleGANFFHQDiscoveryBackend


_BACKENDS: dict[str, type[DiscoveryBackend]] = {
    "stylegan_ffhq": StyleGANFFHQDiscoveryBackend,
    "flux_discovery": FluxDiscoveryBackend,
    "sdxl_discovery": SDXLDiscoveryBackend,
    "epicrealism_discovery": EpicRealismDiscoveryBackend,
    "flux": FluxDiscoveryBackend,
    "sdxl": SDXLDiscoveryBackend,
    "epicrealism": EpicRealismDiscoveryBackend,
}


def discovery_backend_names() -> list[str]:
    return sorted(_BACKENDS.keys())


def get_discovery_backend(name: str) -> DiscoveryBackend:
    backend_cls = _BACKENDS.get(str(name or "").strip().lower())
    if backend_cls is None:
        known = ", ".join(discovery_backend_names())
        raise ValueError(f"Unknown discovery backend '{name}'. Expected one of: {known}")
    return backend_cls()
