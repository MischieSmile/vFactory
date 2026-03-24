from __future__ import annotations

from pathlib import Path
from typing import Any
import random

from .base import (
    BackendAvailability,
    DiscoveryBackend,
    DiscoveryCandidate,
    DiscoveryGenerationRequest,
    DiscoveryPreview,
    DiscoveryPreviewRequest,
)


class SDXLDiscoveryBackend(DiscoveryBackend):

    backend_name = "sdxl_discovery"
    supports_checkpoint_override = True
    supports_preview_render = True
    _workflow_id = "01"

    def _effective_checkpoint(self, stage_cfg: Any, checkpoint_override: str = "") -> str:
        from ..config import resolve_stage_checkpoint

        if checkpoint_override:
            return str(resolve_stage_checkpoint("master_discovery", checkpoint_override)["checkpoint"])
        configured = str(getattr(stage_cfg, "sdxl_checkpoint", "") or "").strip()
        if configured:
            return str(resolve_stage_checkpoint("master_discovery", configured)["checkpoint"])
        return str(resolve_stage_checkpoint("master_discovery")["checkpoint"])

    def availability(self, stage_cfg: Any) -> BackendAvailability:
        from ..comfy import ComfyClient
        from ..config import models_dir

        checkpoint_name = self._effective_checkpoint(stage_cfg)
        if not (models_dir() / "checkpoints" / checkpoint_name).exists():
            return BackendAvailability(False, f"checkpoint missing: {checkpoint_name}")
        client = ComfyClient.from_config()
        if not client.is_running():
            return BackendAvailability(False, "ComfyUI is not running")
        return BackendAvailability(True, checkpoint_name)

    def generate(self, request: DiscoveryGenerationRequest) -> list[DiscoveryCandidate]:
        from ..comfy import ComfyClient
        from ..discovery import (
            build_discovery_negative_prompt,
            build_discovery_prompt,
            build_discovery_prompt_intent,
        )
        from ..runner import run_workflow

        client = ComfyClient.from_config()
        checkpoint_name = self._effective_checkpoint(request.stage_cfg, request.checkpoint_override)
        base_seed = request.seed_base or random.randint(0, 2**32 - 1)
        negative_prompt = build_discovery_negative_prompt(request.char, request.stage_cfg)
        default_cfg_scale = (
            request.sdxl_cfg_scale_override
            if self.backend_name == "sdxl_discovery" and request.sdxl_cfg_scale_override is not None
            else (
                getattr(request.stage_cfg, "sdxl_cfg_scale", None)
                if self.backend_name == "sdxl_discovery"
                else getattr(request.stage_cfg, "cfg_scale", None)
            )
        )
        params = {
            "checkpoint": checkpoint_name,
            "width": request.stage_cfg.width,
            "height": request.stage_cfg.height,
            "steps": request.stage_cfg.steps,
            "cfg_scale": float(default_cfg_scale or request.stage_cfg.cfg_scale),
            "sampler": request.stage_cfg.sampler,
            "scheduler": request.stage_cfg.scheduler,
            "positive_prompt": "",
            "negative_prompt": negative_prompt,
            "output_prefix": f"{request.char_id}_{self.backend_name}_discovery",
            "seed": base_seed,
        }
        if self.backend_name == "flux_discovery":
            params["cfg_scale"] = float(getattr(request.stage_cfg, "flux_cfg_scale", 1.0))
            params["sampler"] = str(getattr(request.stage_cfg, "flux_sampler", None) or "euler")
            params["scheduler"] = str(getattr(request.stage_cfg, "flux_scheduler", None) or "simple")
            params["steps"] = int(getattr(request.stage_cfg, "flux_steps", None) or 20)
            params["flux_guidance"] = float(getattr(request.stage_cfg, "flux_guidance", 3.5))
            params["clip_l"] = str(getattr(request.stage_cfg, "flux_clip_l", None) or "clip_l.safetensors")
            params["t5xxl"] = str(getattr(request.stage_cfg, "flux_t5xxl", None) or "t5xxl_fp8_e4m3fn.safetensors")
            params["vae"] = str(getattr(request.stage_cfg, "flux_vae", None) or "ae.safetensors")
        per_job_params: dict[int, dict[str, Any]] = {}
        per_job_metadata: dict[int, dict[str, Any]] = {}
        for job_index in range(int(request.sample_count)):
            candidate_id = f"{self.backend_name}_{job_index:04d}"
            prompt, prompt_metadata = build_discovery_prompt(
                request.char,
                request.stage_cfg,
                job_index=job_index,
                base_seed=base_seed,
                effective_checkpoint=checkpoint_name,
                checkpoint_role="master_discovery",
                backend_name=self.backend_name,
            )
            prompt_intent = build_discovery_prompt_intent(
                request.char,
                request.stage_cfg,
                prompt=prompt,
                negative_prompt=negative_prompt,
                prompt_metadata=prompt_metadata,
                backend_name=self.backend_name,
                cfg_scale_override=request.sdxl_cfg_scale_override,
                guidance_override=request.flux_guidance_override,
            )
            seed = base_seed + job_index
            job_params: dict[str, Any] = {
                "positive_prompt": prompt,
                "negative_prompt": str(prompt_intent.get("negative_prompt") or negative_prompt),
                "workflow_backend": self.backend_name,
            }
            if self.backend_name == "sdxl_discovery":
                job_params.update(
                    {
                        "cfg_scale": float(prompt_intent.get("cfg_scale", params["cfg_scale"])),
                        "positive_prompt_text_g": str((prompt_intent.get("positive") or {}).get("text_g") or prompt),
                        "positive_prompt_text_l": str((prompt_intent.get("positive") or {}).get("text_l") or prompt),
                        "negative_prompt_text_g": str((prompt_intent.get("negative") or {}).get("text_g") or negative_prompt),
                        "negative_prompt_text_l": str((prompt_intent.get("negative") or {}).get("text_l") or negative_prompt),
                    }
                )
            elif self.backend_name == "flux_discovery":
                job_params.update(
                    {
                        "positive_prompt_clip_l": str((prompt_intent.get("positive") or {}).get("clip_l") or prompt),
                        "positive_prompt_t5xxl": str((prompt_intent.get("positive") or {}).get("t5xxl") or prompt),
                        "negative_prompt_clip_l": str((prompt_intent.get("negative") or {}).get("clip_l") or negative_prompt),
                        "negative_prompt_t5xxl": str((prompt_intent.get("negative") or {}).get("t5xxl") or negative_prompt),
                        "flux_guidance": float(prompt_intent.get("guidance", getattr(request.stage_cfg, "flux_guidance", 3.5))),
                    }
                )
            per_job_params[job_index] = job_params
            per_job_metadata[job_index] = {
                **prompt_metadata,
                "candidate_id": candidate_id,
                "seed": seed,
                "latent_id": f"{self.backend_name}_seed_{seed}",
                "discovery_backend": self.backend_name,
                "effective_checkpoint_or_backend": checkpoint_name,
                "effective_checkpoint": checkpoint_name,
                "identity_backend": "none",
                "backend_prompt_intent": prompt_intent,
            }

        results = run_workflow(
            client,
            self._workflow_id,
            params=params,
            output_dir=request.output_dir,
            inject_identity=False,
            identity_backend="none",
            count=int(request.sample_count),
            per_job_params=per_job_params,
            per_job_metadata=per_job_metadata,
            dump_comfy_payload=request.dump_comfy_payload,
            progress_filename=f"_{self.backend_name}_progress.json",
        )
        candidates: list[DiscoveryCandidate] = []
        for index, image_path in enumerate(results):
            metadata = dict(per_job_metadata.get(index, {}))
            candidates.append(
                DiscoveryCandidate(
                    candidate_id=str(metadata.get("candidate_id") or f"{self.backend_name}_{index:04d}"),
                    image_path=Path(image_path),
                    discovery_backend=self.backend_name,
                    effective_checkpoint_or_backend=checkpoint_name,
                    latent_id=str(metadata.get("latent_id") or f"{self.backend_name}_{index:04d}"),
                    seed=int(metadata.get("seed")) if metadata.get("seed") is not None else None,
                    metadata=metadata,
                )
            )
        return candidates

    def render_previews(self, request: DiscoveryPreviewRequest) -> list[DiscoveryPreview]:
        from ..comfy import ComfyClient
        from ..discovery import build_discovery_negative_prompt
        from ..runner import run_workflow

        client = ComfyClient.from_config()
        checkpoint_name = self._effective_checkpoint(request.stage_cfg, request.checkpoint_override)
        prompt = ", ".join(
            part
            for part in (
                "photorealistic preview portrait",
                str(request.stage_cfg.prompt_policy.age_band or "").strip(),
                str(request.stage_cfg.prompt_policy.gender_presentation or "").strip(),
                ", ".join(list(getattr(request.stage_cfg, "preview_prompt_tags", []))),
            )
            if part
        )
        negative_prompt = build_discovery_negative_prompt(request.char, request.stage_cfg)
        previews: list[DiscoveryPreview] = []
        for candidate_index, candidate in enumerate(request.shortlisted_candidates):
            candidate_path = Path(str(candidate["path"]))
            candidate_dir = request.output_dir / candidate_path.stem
            preview_job_params: dict[int, dict[str, Any]] = {}
            preview_job_metadata: dict[int, dict[str, Any]] = {}
            for preview_index in range(int(request.preview_count_per_candidate)):
                preview_candidate_id = f"{request.char_id}_{self.backend_name}_preview_{candidate_path.stem}_{preview_index:02d}"
                if self.backend_name == "sdxl_discovery":
                    preview_job_params[preview_index] = {
                        "workflow_backend": self.backend_name,
                        "cfg_scale": float(
                            request.sdxl_cfg_scale_override
                            if request.sdxl_cfg_scale_override is not None
                            else request.stage_cfg.preview_cfg_scale
                        ),
                        "positive_prompt_text_g": prompt,
                        "positive_prompt_text_l": prompt,
                        "negative_prompt_text_g": negative_prompt,
                        "negative_prompt_text_l": negative_prompt,
                    }
                elif self.backend_name == "flux_discovery":
                    preview_job_params[preview_index] = {
                        "workflow_backend": self.backend_name,
                        "positive_prompt_clip_l": prompt,
                        "positive_prompt_t5xxl": prompt,
                        "negative_prompt_clip_l": negative_prompt,
                        "negative_prompt_t5xxl": negative_prompt,
                        "flux_guidance": float(
                            request.flux_guidance_override
                            if request.flux_guidance_override is not None
                            else getattr(request.stage_cfg, "flux_guidance", 3.5)
                        ),
                    }
                preview_job_metadata[preview_index] = {
                    "candidate_id": preview_candidate_id,
                    "backend_prompt_intent": {
                        "backend": self.backend_name,
                        "preview": True,
                        "prompt": prompt,
                        "negative_prompt": negative_prompt,
                    },
                }
            preview_results = run_workflow(
                client,
                "01",
                params={
                    "checkpoint": checkpoint_name,
                    "width": request.stage_cfg.width,
                    "height": request.stage_cfg.height,
                    "steps": request.stage_cfg.preview_steps,
                    "cfg_scale": request.stage_cfg.preview_cfg_scale,
                    "sampler": request.stage_cfg.preview_sampler,
                    "scheduler": request.stage_cfg.preview_scheduler,
                    "positive_prompt": prompt,
                    "negative_prompt": negative_prompt,
                    "output_prefix": f"{request.char_id}_{self.backend_name}_preview_{candidate_path.stem}",
                    "seed": request.seed_base + (candidate_index * 17),
                },
                output_dir=candidate_dir,
                inject_identity=False,
                identity_backend="none",
                count=int(request.preview_count_per_candidate),
                init_image_path=str(candidate_path),
                denoise_strength=request.stage_cfg.preview_denoise_strength,
                per_job_params=preview_job_params,
                per_job_metadata=preview_job_metadata,
                dump_comfy_payload=request.dump_comfy_payload,
            )
            for preview_index, preview_path in enumerate(preview_results):
                previews.append(
                    DiscoveryPreview(
                        candidate_id=str(candidate.get("candidate_id") or candidate_path.stem),
                        preview_index=preview_index,
                        image_path=Path(preview_path),
                        preview_backend=self.backend_name,
                        metadata={
                            "preview_prompt": prompt,
                            "effective_checkpoint_or_backend": checkpoint_name,
                            "preview_init_image": str(candidate_path),
                        },
                    )
                )
        return previews


class EpicRealismDiscoveryBackend(SDXLDiscoveryBackend):
    """SDXL discovery branch using the EpicRealism XL checkpoint.

    Reads ``epicrealism_checkpoint`` from ``global_config()["checkpoints"]`` (or
    ``stage_cfg.epicrealism_checkpoint`` if set on the stage config).  Falls back
    to the standard SDXL path (RealVisXL) if the EpicRealism checkpoint is not
    configured or its file is missing, so the pipeline degrades gracefully on
    installs that haven't downloaded EpicRealism yet.
    """

    backend_name = "epicrealism_discovery"

    def _effective_checkpoint(self, stage_cfg: Any, checkpoint_override: str = "") -> str:
        from ..config import global_config, resolve_stage_checkpoint

        if checkpoint_override:
            return str(resolve_stage_checkpoint("master_discovery", checkpoint_override)["checkpoint"])

        # Stage-level override takes priority over global config
        configured = str(getattr(stage_cfg, "epicrealism_checkpoint", "") or "").strip()
        if not configured:
            configured = str(
                (global_config().get("checkpoints") or {}).get("epicrealism_checkpoint") or ""
            ).strip()

        if configured:
            return str(resolve_stage_checkpoint("master_discovery", configured)["checkpoint"])

        # Graceful degradation: fall back to the SDXL (RealVisXL) path
        return super()._effective_checkpoint(stage_cfg)
