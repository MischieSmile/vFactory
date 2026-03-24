from __future__ import annotations

from .base import BackendAvailability
from .sdxl_discovery import SDXLDiscoveryBackend


class FluxDiscoveryBackend(SDXLDiscoveryBackend):
    backend_name = "flux_discovery"
    _workflow_id = "02_flux_face_discovery"

    def _effective_checkpoint(self, stage_cfg: object, checkpoint_override: str = "") -> str:
        from ..config import resolve_checkpoint_name

        if checkpoint_override:
            return str(resolve_checkpoint_name(checkpoint_override))
        configured = str(getattr(stage_cfg, "flux_checkpoint", "") or "").strip()
        if configured:
            return str(resolve_checkpoint_name(configured))
        raise ValueError(
            "flux_discovery requires `master_face_discovery.flux_checkpoint` or an explicit checkpoint override; "
            "it cannot fall back to an SDXL checkpoint because Flux prompt encoding requires a `t5xxl` text encoder"
        )

    def availability(self, stage_cfg: object) -> BackendAvailability:
        from ..comfy import ComfyClient
        from ..config import models_dir

        try:
            checkpoint_name = self._effective_checkpoint(stage_cfg)
        except ValueError as exc:
            return BackendAvailability(False, str(exc))
        if not (models_dir() / "checkpoints" / checkpoint_name).exists():
            return BackendAvailability(False, f"checkpoint missing: {checkpoint_name}")
        client = ComfyClient.from_config()
        if not client.is_running():
            return BackendAvailability(False, "ComfyUI is not running")
        return BackendAvailability(True, checkpoint_name)
