"""Phase 2 ownership: Category C — permanent integration boundary.

This module is the external integration layer for ComfyUI / workflow execution.
It must NOT be moved to ``src/vfactory/``.
All callers access this via ``automation.character_factory.`` — do not re-path.
"""
from __future__ import annotations
import copy
import json
import random
import re
import shutil
import time
from pathlib import Path
from typing import Any, Callable, Optional

from .comfy import ComfyClient
from .config import instantid_settings, project_root, workflows_dir
from .model_assets import ensure_alias_path, instantid_paths
from .scoring import invalid_generation_reason

_UPLOADED_REF_CACHE: dict[tuple[str, str, int, int], str] = {}


def is_blender_ref(image_path: Optional[str | Path]) -> bool:
    """Return True when a path is clearly a Blender/synthetic/render reference."""
    if image_path is None:
        return False
    normalized = str(image_path).replace("\\", "/").lower()
    if "/refs/blender_angles/" in normalized or normalized.endswith("/refs/blender_angles"):
        return True
    return re.search(r"(^|[\\/_-])(blender|synthetic|render)([\\/_-]|$)", normalized) is not None


def _reject_blender_identity_source(image_path: Optional[str | Path]) -> None:
    if is_blender_ref(image_path):
        raise ValueError(
            f"identity_source_image points at a Blender/synthetic/render ref: {image_path}"
        )


def _reject_synthetic_adapter_source(image_path: Optional[str | Path]) -> None:
    if is_blender_ref(image_path):
        raise ValueError(
            f"adapter_source_image points at a Blender/synthetic/render ref without explicit allowlist: {image_path}"
        )


# ── Workflow loading ───────────────────────────────────────────────────────

def load_workflow(name: str) -> dict:
    """Load a workflow JSON. name can be '01', '02', or a full filename stem."""
    wdir = workflows_dir()
    path = wdir / f"{name}.json"
    if not path.exists():
        matches = sorted(wdir.glob(f"{name}*.json"))
        if not matches:
            raise FileNotFoundError(f"No workflow matching '{name}' in {wdir}")
        path = matches[0]
    with open(path) as f:
        return json.load(f)


def _strip_meta(workflow: dict) -> dict:
    """Remove non-node keys (keys starting with '_')."""
    return {k: v for k, v in workflow.items() if not k.startswith("_")}


def _has_unfilled(obj: Any) -> bool:
    """Return True if obj contains any unfilled '{key}' template variables."""
    if isinstance(obj, str) and obj.startswith("{") and obj.endswith("}"):
        return True
    if isinstance(obj, dict):
        return any(_has_unfilled(v) for v in obj.values())
    if isinstance(obj, list):
        return any(_has_unfilled(v) for v in obj)
    return False


def fill_params(workflow: dict, params: dict) -> dict:
    """
    Walk the workflow and replace any string value of the form '{key}'
    with params[key], preserving the original Python type of the param value.

    Nodes whose inputs still contain unfilled template variables after
    substitution are removed — this allows a single workflow template to
    contain both SDXL and Flux nodes without the unused backend crashing
    ComfyUI validation.
    """
    def _replace(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {k: _replace(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_replace(item) for item in obj]
        if isinstance(obj, str) and obj.startswith("{") and obj.endswith("}"):
            key = obj[1:-1]
            if key in params:
                return params[key]
        return obj

    filled = _replace(copy.deepcopy(workflow))

    # Remove nodes that still have unfilled template vars, then purge
    # any input references pointing to removed nodes so the DAG stays valid.
    removed = set()
    for nid, node in list(filled.items()):
        if isinstance(node, dict) and _has_unfilled(node):
            del filled[nid]
            removed.add(nid)

    if removed:
        # Iteratively remove nodes that reference removed nodes
        changed = True
        while changed:
            changed = False
            for nid, node in list(filled.items()):
                if not isinstance(node, dict):
                    continue
                inputs = node.get("inputs", {})
                for k, v in list(inputs.items()):
                    if isinstance(v, list) and len(v) == 2 and str(v[0]) in removed:
                        del filled[nid]
                        removed.add(nid)
                        changed = True
                        break

    return filled


def inject_ipadapter(
    workflow: dict,
    ref_filename: str,
    weight: float = 0.8,
    provider: str = "CUDA",
    lora_strength: float = 0.6,
) -> dict:
    """
    Inject IPAdapter FaceID nodes into the workflow.

    ref_filename must be a filename already uploaded to ComfyUI's input dir
    (use client.upload_image() first — LoadImage only reads from input/).

    Node map after injection:
      10: IPAdapterUnifiedLoaderFaceID — loads FaceID stack and its LoRA
      12: LoadImage                    — reference image (from input/)
      13: IPAdapterFaceID              — identity conditioning
       3: KSampler                     — model input patched to ["13", 0]

    Verified against the pinned ComfyUI_IPAdapter_plus runtime contract.
    """
    if "3" not in workflow:
        return workflow  # can't inject without KSampler

    wf = copy.deepcopy(workflow)
    wf["10"] = {
        "class_type": "IPAdapterUnifiedLoaderFaceID",
        "inputs": {
            "model": ["4", 0],
            "preset": "FACEID PLUS V2",
            "lora_strength": lora_strength,
            "provider": provider,
        },
    }
    wf["12"] = {
        "class_type": "LoadImage",
        "inputs": {"image": ref_filename},
    }
    wf["13"] = {
        "class_type": "IPAdapterFaceID",
        "inputs": {
            "model":           ["10", 0],
            "ipadapter":       ["10", 1],
            "image":           ["12", 0],
            "weight":          weight,
            "weight_faceidv2": 1.0,
            "weight_type":     "linear",
            "combine_embeds":  "concat",
            "start_at":        0.0,
            "end_at":          1.0,
            "embeds_scaling":  "V only",
        },
    }
    wf["3"]["inputs"]["model"] = ["13", 0]
    return wf


def _next_node_id(workflow: dict) -> str:
    numeric_keys = [int(key) for key in workflow if str(key).isdigit()]
    return str(max(numeric_keys, default=0) + 1)


def inject_pulid_flux(
    workflow: dict,
    identity_ref_filename: str,
    pulid_model: str = "pulid_flux_v0.9.1.safetensors",
    weight: float = 0.9,
) -> dict:
    """Inject PuLID-FLUX identity conditioning (balazik/ComfyUI-PuLID-Flux nodes).

    Requires the following ComfyUI custom nodes to be installed:
      PulidFluxInsightFaceLoader, PulidFluxEvaClipLoader,
      PulidFluxModelLoader, ApplyPulidFlux

    Node map after injection (appended after existing nodes):
      N+0: PulidFluxInsightFaceLoader  — face analysis → FACEANALYSIS
      N+1: PulidFluxEvaClipLoader      — EVA CLIP model → EVA_CLIP (auto-downloaded from HF)
      N+2: PulidFluxModelLoader        — loads pulid_model → PULIDFLUX
      N+3: LoadImage                   — identity reference image
      N+4: ApplyPulidFlux              — applies PuLID to FLUX model → MODEL
        3: KSampler                    — model input re-routed through ApplyPulidFlux
    """
    if "3" not in workflow:
        return workflow
    wf = copy.deepcopy(workflow)
    n = int(_next_node_id(wf))
    insightface_id = str(n)
    eva_clip_id = str(n + 1)
    pulid_loader_id = str(n + 2)
    img_id = str(n + 3)
    apply_id = str(n + 4)
    wf[insightface_id] = {
        "class_type": "PulidFluxInsightFaceLoader",
        "inputs": {"provider": "CUDA"},
    }
    wf[eva_clip_id] = {
        "class_type": "PulidFluxEvaClipLoader",
        "inputs": {},
    }
    wf[pulid_loader_id] = {
        "class_type": "PulidFluxModelLoader",
        "inputs": {"pulid_file": pulid_model},
    }
    wf[img_id] = {
        "class_type": "LoadImage",
        "inputs": {"image": identity_ref_filename},
    }
    model_source = wf.get("4") and ["4", 0] or wf["3"]["inputs"].get("model", ["4", 0])
    wf[apply_id] = {
        "class_type": "ApplyPulidFlux",
        "inputs": {
            "model": model_source,
            "pulid_flux": [pulid_loader_id, 0],
            "eva_clip": [eva_clip_id, 0],
            "face_analysis": [insightface_id, 0],
            "image": [img_id, 0],
            "weight": weight,
            "start_at": 0.0,
            "end_at": 1.0,
        },
    }
    # FLUX requires ModelSamplingFlux to configure flow-matching scheduler params.
    # Without it KSampler raises "unexpected keyword argument 'timestep_zero_index'".
    flux_sampling_id = str(n + 5)
    width = wf.get("5", {}).get("inputs", {}).get("width", 1024)
    height = wf.get("5", {}).get("inputs", {}).get("height", 1024)
    wf[flux_sampling_id] = {
        "class_type": "ModelSamplingFlux",
        "inputs": {
            "model": [apply_id, 0],
            "max_shift": 1.15,
            "base_shift": 0.5,
            "width": width,
            "height": height,
        },
    }
    wf["3"]["inputs"]["model"] = [flux_sampling_id, 0]
    return wf


def inject_pulid_flux_dwpose(
    workflow: dict,
    identity_ref_filename: str,
    pose_ref_filename: str,
    pulid_model: str = "pulid_flux_v0.9.1.safetensors",
    pose_controlnet: str = "flux_union_controlnet.safetensors",
    identity_weight: float = 0.9,
    pose_strength: float = 0.6,
    pose_start: float = 0.0,
    pose_end: float = 0.8,
) -> dict:
    """PuLID-FLUX identity conditioning combined with DWPose + FLUX Union ControlNet for pose.

    Builds on inject_pulid_flux() and adds explicit pose guidance via:
      - DWPreprocessor extracts skeleton from Blender/pose ref image
      - SetUnionControlNetType selects 'pose' mode from InstantX FLUX Union ControlNet
      - ControlNetApplySD3 applies pose conditioning to FLUX conditioning channels

    Node map (appended after PuLID nodes N+0..N+5):
      N+6: LoadImage (pose reference = Blender ref)
      N+7: DWPreprocessor → skeleton image
      N+8: ControlNetLoader (flux_union_controlnet.safetensors)
      N+9: SetUnionControlNetType(type='pose')
      N+10: ControlNetApplySD3 → (positive_out, negative_out)
        3: KSampler.positive/negative re-routed through ControlNetApplySD3
    """
    # First apply PuLID identity conditioning (adds nodes N+0..N+5, rewires KSampler model)
    wf = inject_pulid_flux(workflow, identity_ref_filename, pulid_model=pulid_model, weight=identity_weight)
    if "3" not in wf:
        return wf

    n = int(_next_node_id(wf))
    pose_img_id = str(n)
    dwpose_id = str(n + 1)
    cn_loader_id = str(n + 2)
    cn_type_id = str(n + 3)
    cn_apply_id = str(n + 4)

    wf[pose_img_id] = {
        "class_type": "LoadImage",
        "inputs": {"image": pose_ref_filename},
    }
    wf[dwpose_id] = {
        "class_type": "DWPreprocessor",
        "inputs": {
            "image": [pose_img_id, 0],
            "detect_hand": "disable",
            "detect_body": "enable",
            "detect_face": "enable",
            "resolution": 512,
        },
    }
    wf[cn_loader_id] = {
        "class_type": "ControlNetLoader",
        "inputs": {"control_net_name": pose_controlnet},
    }
    wf[cn_type_id] = {
        "class_type": "SetUnionControlNetType",
        "inputs": {
            "control_net": [cn_loader_id, 0],
            "type": "openpose",
        },
    }
    # Read current KSampler conditioning sources (may have been rewired already)
    ksampler_inputs = wf["3"].get("inputs", {})
    pos_source = ksampler_inputs.get("positive", ["6", 0])
    neg_source = ksampler_inputs.get("negative", ["7", 0])
    wf[cn_apply_id] = {
        "class_type": "ControlNetApplySD3",
        "inputs": {
            "positive": pos_source,
            "negative": neg_source,
            "control_net": [cn_type_id, 0],
            "vae": ["4", 2],
            "image": [dwpose_id, 0],
            "strength": pose_strength,
            "start_percent": pose_start,
            "end_percent": pose_end,
        },
    }
    wf["3"]["inputs"]["positive"] = [cn_apply_id, 0]
    wf["3"]["inputs"]["negative"] = [cn_apply_id, 1]
    return wf


def inject_pulid_flux_cannypose(
    workflow: dict,
    identity_ref_filename: str,
    pose_ref_filename: str,
    pulid_model: str = "pulid_flux_v0.9.1.safetensors",
    pose_controlnet: str = "flux_union_controlnet.safetensors",
    identity_weight: float = 0.9,
    pose_strength: float = 0.6,
    pose_start: float = 0.0,
    pose_end: float = 1.0,
    canny_low_threshold: int = 100,
    canny_high_threshold: int = 200,
) -> dict:
    """PuLID-FLUX identity conditioning with canny edge structural control from the Blender ref.

    Like inject_pulid_flux_dwpose() but replaces DWPreprocessor+openpose with
    CannyEdgePreprocessor + 'canny/lineart/anime_lineart/mlsd' Union ControlNet mode.
    The Blender render silhouette carries a cleaner directional signal at profile angles
    (75-90° yaw) where DWPose skeleton keypoints are sparse and ambiguous.

    Node map (appended after PuLID nodes N+0..N+5):
      N+6: LoadImage (pose reference = Blender ref)
      N+7: CannyEdgePreprocessor → edge image
      N+8: ControlNetLoader (flux_union_controlnet.safetensors)
      N+9: SetUnionControlNetType(type='canny/lineart/anime_lineart/mlsd')
      N+10: ControlNetApplySD3 → (positive_out, negative_out)
        3: KSampler.positive/negative re-routed through ControlNetApplySD3
    """
    wf = inject_pulid_flux(workflow, identity_ref_filename, pulid_model=pulid_model, weight=identity_weight)
    if "3" not in wf:
        return wf

    n = int(_next_node_id(wf))
    pose_img_id = str(n)
    canny_id = str(n + 1)
    cn_loader_id = str(n + 2)
    cn_type_id = str(n + 3)
    cn_apply_id = str(n + 4)

    wf[pose_img_id] = {
        "class_type": "LoadImage",
        "inputs": {"image": pose_ref_filename},
    }
    wf[canny_id] = {
        "class_type": "CannyEdgePreprocessor",
        "inputs": {
            "image": [pose_img_id, 0],
            "low_threshold": canny_low_threshold,
            "high_threshold": canny_high_threshold,
            "resolution": 512,
        },
    }
    wf[cn_loader_id] = {
        "class_type": "ControlNetLoader",
        "inputs": {"control_net_name": pose_controlnet},
    }
    wf[cn_type_id] = {
        "class_type": "SetUnionControlNetType",
        "inputs": {
            "control_net": [cn_loader_id, 0],
            "type": "canny/lineart/anime_lineart/mlsd",
        },
    }
    ksampler_inputs = wf["3"].get("inputs", {})
    pos_source = ksampler_inputs.get("positive", ["6", 0])
    neg_source = ksampler_inputs.get("negative", ["7", 0])
    wf[cn_apply_id] = {
        "class_type": "ControlNetApplySD3",
        "inputs": {
            "positive": pos_source,
            "negative": neg_source,
            "control_net": [cn_type_id, 0],
            "vae": ["4", 2],
            "image": [canny_id, 0],
            "strength": pose_strength,
            "start_percent": pose_start,
            "end_percent": pose_end,
        },
    }
    wf["3"]["inputs"]["positive"] = [cn_apply_id, 0]
    wf["3"]["inputs"]["negative"] = [cn_apply_id, 1]
    return wf


def inject_infiniteyou(
    workflow: dict,
    identity_ref_filename: str,
    infiniteyou_model: str = "infiniteyou_controlnet.safetensors",
    image_proj_model: str = "infiniteyou_image_proj.safetensors",
    weight: float = 1.0,
) -> dict:
    """Inject InfiniteYou identity conditioning (ByteDance InfiniteYou ComfyUI nodes).

    Requires the following ComfyUI custom nodes to be installed:
      InfiniteYouModelLoader, ApplyInfiniteYou

    Node map after injection (appended after existing nodes):
      N+0: InfiniteYouModelLoader  — loads face encoder + image_proj
      N+1: LoadImage               — identity reference image
      N+2: ApplyInfiniteYou        — applies InfiniteYou conditioning to model
        3: KSampler                — model input re-routed through ApplyInfiniteYou
    """
    if "3" not in workflow:
        return workflow
    wf = copy.deepcopy(workflow)
    n = int(_next_node_id(wf))
    loader_id = str(n)
    img_id = str(n + 1)
    apply_id = str(n + 2)
    wf[loader_id] = {
        "class_type": "InfiniteYouModelLoader",
        "inputs": {
            "controlnet_model": infiniteyou_model,
            "image_proj_model": image_proj_model,
        },
    }
    wf[img_id] = {
        "class_type": "LoadImage",
        "inputs": {"image": identity_ref_filename},
    }
    model_source = wf.get("4") and ["4", 0] or wf["3"]["inputs"].get("model", ["4", 0])
    wf[apply_id] = {
        "class_type": "ApplyInfiniteYou",
        "inputs": {
            "model": model_source,
            "infiniteyou": [loader_id, 0],
            "image": [img_id, 0],
            "weight": weight,
            "start_at": 0.0,
            "end_at": 1.0,
        },
    }
    wf["3"]["inputs"]["model"] = [apply_id, 0]
    return wf


def inject_vae_override(workflow: dict, vae_name: str) -> dict:
    if not vae_name or "8" not in workflow:
        return workflow

    wf = copy.deepcopy(workflow)
    loader_id = _next_node_id(wf)
    wf[loader_id] = {
        "class_type": "VAELoader",
        "inputs": {
            "vae_name": vae_name,
        },
    }
    decode_inputs = dict(wf["8"].get("inputs", {}))
    decode_inputs["vae"] = [loader_id, 0]
    wf["8"]["inputs"] = decode_inputs
    return wf


def inject_img2img_source(
    workflow: dict,
    *,
    init_image_filename: str,
    denoise_strength: float = 0.42,
) -> dict:
    if not init_image_filename or "3" not in workflow or "4" not in workflow:
        return workflow

    wf = copy.deepcopy(workflow)
    load_image_id = _next_node_id(wf)
    vae_encode_id = _next_node_id({**wf, load_image_id: {}})
    wf[load_image_id] = {
        "class_type": "LoadImage",
        "inputs": {
            "image": init_image_filename,
        },
    }
    wf[vae_encode_id] = {
        "class_type": "VAEEncode",
        "inputs": {
            "pixels": [load_image_id, 0],
            "vae": ["4", 2],
        },
    }
    wf["3"]["inputs"]["latent_image"] = [vae_encode_id, 0]
    wf["3"]["inputs"]["denoise"] = float(denoise_strength)
    return wf


def _ensure_instantid_model_available(model_name: str) -> None:
    paths = instantid_paths()
    official = paths["adapter_official"]
    alias = paths["adapter_alias"]
    legacy_insightface_alias = paths["adapter_legacy_insightface_alias"]
    official.parent.mkdir(parents=True, exist_ok=True)
    legacy_insightface_alias.parent.mkdir(parents=True, exist_ok=True)

    if model_name == official.name and alias.exists() and not official.exists():
        ensure_alias_path(official, alias)
    if model_name == alias.name and official.exists() and not alias.exists():
        ensure_alias_path(alias, official)
    if official.exists() and not alias.exists():
        ensure_alias_path(alias, official)
    if official.exists() and not legacy_insightface_alias.exists():
        ensure_alias_path(legacy_insightface_alias, official)


def inject_instantid(
    workflow: dict,
    *,
    identity_ref_filename: str,
    pose_ref_filename: str,
    provider: str,
    instantid_file: str,
    controlnet_name: str,
    weight: float = 0.82,
    start_at: float = 0.0,
    end_at: float = 1.0,
) -> dict:
    if "3" not in workflow or "4" not in workflow or "6" not in workflow or "7" not in workflow:
        return workflow

    wf = copy.deepcopy(workflow)
    instantid_loader_id = _next_node_id(wf)
    face_analysis_id = _next_node_id({**wf, instantid_loader_id: {}})
    controlnet_loader_id = _next_node_id({**wf, instantid_loader_id: {}, face_analysis_id: {}})
    identity_image_id = _next_node_id({**wf, instantid_loader_id: {}, face_analysis_id: {}, controlnet_loader_id: {}})
    pose_image_id = _next_node_id({**wf, instantid_loader_id: {}, face_analysis_id: {}, controlnet_loader_id: {}, identity_image_id: {}})
    apply_id = _next_node_id({
        **wf,
        instantid_loader_id: {},
        face_analysis_id: {},
        controlnet_loader_id: {},
        identity_image_id: {},
        pose_image_id: {},
    })

    wf[instantid_loader_id] = {
        "class_type": "InstantIDModelLoader",
        "inputs": {
            "instantid_file": instantid_file,
        },
    }
    wf[face_analysis_id] = {
        "class_type": "InstantIDFaceAnalysis",
        "inputs": {
            "provider": provider,
        },
    }
    wf[controlnet_loader_id] = {
        "class_type": "ControlNetLoader",
        "inputs": {
            "control_net_name": controlnet_name,
        },
    }
    wf[identity_image_id] = {
        "class_type": "LoadImage",
        "inputs": {
            "image": identity_ref_filename,
        },
    }
    wf[pose_image_id] = {
        "class_type": "LoadImage",
        "inputs": {
            "image": pose_ref_filename,
        },
    }
    wf[apply_id] = {
        "class_type": "ApplyInstantID",
        "inputs": {
            "instantid": [instantid_loader_id, 0],
            "insightface": [face_analysis_id, 0],
            "control_net": [controlnet_loader_id, 0],
            "image": [identity_image_id, 0],
            "image_kps": [pose_image_id, 0],
            "model": ["4", 0],
            "positive": ["6", 0],
            "negative": ["7", 0],
            "weight": weight,
            "start_at": start_at,
            "end_at": end_at,
        },
    }
    wf["3"]["inputs"]["model"] = [apply_id, 0]
    wf["3"]["inputs"]["positive"] = [apply_id, 1]
    wf["3"]["inputs"]["negative"] = [apply_id, 2]
    return wf


_DISCOVERY_IDENTITY_CLASS_MARKERS = (
    "IPAdapter",
    "InstantID",
    "PhotoMaker",
    "FaceID",
)


def _allowed_input_names(class_info: dict[str, Any]) -> set[str]:
    input_info = dict(class_info.get("input") or {})
    allowed: set[str] = set()
    for section_name in ("required", "optional"):
        section = dict(input_info.get(section_name) or {})
        allowed.update(str(name) for name in section.keys())
    return allowed


def _resolve_available_class(
    object_info: dict[str, Any],
    preferred_names: list[str],
) -> str:
    for class_name in preferred_names:
        if class_name in object_info:
            return class_name
    return preferred_names[0]


def _ksampler_prompt_node_ids(workflow: dict[str, Any]) -> tuple[str | None, str | None]:
    sampler = dict((workflow.get("3") or {}).get("inputs") or {})
    positive_ref = sampler.get("positive")
    negative_ref = sampler.get("negative")
    positive_id = str(positive_ref[0]) if isinstance(positive_ref, list) and positive_ref else None
    negative_id = str(negative_ref[0]) if isinstance(negative_ref, list) and negative_ref else None
    return positive_id, negative_id


def _rewrite_text_encoder_node(
    workflow: dict[str, Any],
    node_id: str | None,
    *,
    class_name: str,
    allowed_inputs: set[str],
    text_values: dict[str, Any],
    width: int = 1024,
    height: int = 1024,
) -> None:
    if not node_id or node_id not in workflow:
        return
    node = dict(workflow[node_id] or {})
    inputs = dict(node.get("inputs") or {})
    clip_ref = inputs.get("clip")
    new_inputs: dict[str, Any] = {}
    if clip_ref is not None and (not allowed_inputs or "clip" in allowed_inputs):
        new_inputs["clip"] = clip_ref
    for input_name, value in text_values.items():
        if not allowed_inputs or input_name in allowed_inputs:
            new_inputs[input_name] = value
    if (not allowed_inputs or "width" in allowed_inputs) and "width" not in new_inputs:
        new_inputs["width"] = int(width)
    if (not allowed_inputs or "height" in allowed_inputs) and "height" not in new_inputs:
        new_inputs["height"] = int(height)
    if (not allowed_inputs or "crop_w" in allowed_inputs) and "crop_w" not in new_inputs:
        new_inputs["crop_w"] = 0
    if (not allowed_inputs or "crop_h" in allowed_inputs) and "crop_h" not in new_inputs:
        new_inputs["crop_h"] = 0
    if (not allowed_inputs or "target_width" in allowed_inputs) and "target_width" not in new_inputs:
        new_inputs["target_width"] = new_inputs.get("width", 1024)
    if (not allowed_inputs or "target_height" in allowed_inputs) and "target_height" not in new_inputs:
        new_inputs["target_height"] = new_inputs.get("height", 1024)
    workflow[node_id] = {
        **node,
        "class_type": class_name,
        "inputs": new_inputs,
    }


def inject_backend_prompt_encoding(
    workflow: dict[str, Any],
    *,
    object_info: dict[str, Any],
    params: dict[str, Any],
) -> dict[str, Any]:
    workflow_backend = str(params.get("workflow_backend") or "").strip().lower()
    if workflow_backend not in {"sdxl_discovery", "flux_discovery"}:
        return workflow

    positive_id, negative_id = _ksampler_prompt_node_ids(workflow)
    if not positive_id or not negative_id:
        return workflow

    wf = copy.deepcopy(workflow)
    if workflow_backend == "sdxl_discovery":
        class_name = _resolve_available_class(
            object_info,
            ["ClipTextEncodeSdxl", "CLIPTextEncodeSDXL", "CLIPTextEncodeSdxl"],
        )
        allowed_inputs = _allowed_input_names(object_info.get(class_name, {}))
        width = int(params.get("width", 1024))
        height = int(params.get("height", 1024))
        _rewrite_text_encoder_node(
            wf,
            positive_id,
            class_name=class_name,
            allowed_inputs=allowed_inputs,
            text_values={
                "text_g": str(params.get("positive_prompt_text_g") or params.get("positive_prompt") or ""),
                "text_l": str(params.get("positive_prompt_text_l") or params.get("positive_prompt") or ""),
            },
            width=width,
            height=height,
        )
        _rewrite_text_encoder_node(
            wf,
            negative_id,
            class_name=class_name,
            allowed_inputs=allowed_inputs,
            text_values={
                "text_g": str(params.get("negative_prompt_text_g") or params.get("negative_prompt") or ""),
                "text_l": str(params.get("negative_prompt_text_l") or params.get("negative_prompt") or ""),
            },
            width=width,
            height=height,
        )
        return wf

    class_name = _resolve_available_class(
        object_info,
        ["ClipTextEncodeFlux", "CLIPTextEncodeFlux"],
    )
    allowed_inputs = _allowed_input_names(object_info.get(class_name, {}))
    guidance = float(params.get("flux_guidance", 3.5))
    _rewrite_text_encoder_node(
        wf,
        positive_id,
        class_name=class_name,
        allowed_inputs=allowed_inputs,
        text_values={
            "clip_l": str(params.get("positive_prompt_clip_l") or params.get("positive_prompt") or ""),
            "t5xxl": str(params.get("positive_prompt_t5xxl") or params.get("positive_prompt") or ""),
            "guidance": guidance,
        },
    )
    _rewrite_text_encoder_node(
        wf,
        negative_id,
        class_name=class_name,
        allowed_inputs=allowed_inputs,
        text_values={
            "clip_l": str(params.get("negative_prompt_clip_l") or params.get("negative_prompt") or ""),
            "t5xxl": str(params.get("negative_prompt_t5xxl") or params.get("negative_prompt") or ""),
            "guidance": guidance,
        },
    )
    return wf


def _validate_workflow_schema(workflow: dict[str, Any], object_info: dict[str, Any]) -> None:
    missing_classes: list[str] = []
    invalid_inputs: list[str] = []
    for node_id, node in workflow.items():
        class_name = str((node or {}).get("class_type") or "").strip()
        if not class_name:
            invalid_inputs.append(f"{node_id}: missing class_type")
            continue
        class_info = object_info.get(class_name)
        if class_info is None:
            missing_classes.append(f"{node_id}:{class_name}")
            continue
        allowed_inputs = _allowed_input_names(class_info)
        for input_name in dict((node or {}).get("inputs") or {}).keys():
            if allowed_inputs and str(input_name) not in allowed_inputs:
                invalid_inputs.append(f"{node_id}:{class_name}.{input_name}")
    if missing_classes or invalid_inputs:
        parts: list[str] = []
        if missing_classes:
            parts.append("missing classes: " + ", ".join(missing_classes))
        if invalid_inputs:
            parts.append("invalid inputs: " + ", ".join(invalid_inputs))
        raise RuntimeError("ComfyUI workflow schema validation failed (" + "; ".join(parts) + ")")


def _assert_discovery_workflow_contract(
    *,
    workflow_name: str,
    workflow: dict[str, Any],
    inject_identity: bool,
    identity_backend: str,
    ref_image_path: Optional[str],
    identity_source_image: Optional[str],
    adapter_source_image: Optional[str],
    pose_source_image: Optional[str],
) -> None:
    if workflow_name != "01":
        return
    if inject_identity:
        raise AssertionError("Stage 1 master discovery must not inject identity adapters")
    if str(identity_backend or "").strip().lower() not in {"", "none"}:
        raise AssertionError("Stage 1 master discovery must use identity_backend='none'")
    if any(value for value in (ref_image_path, identity_source_image, adapter_source_image, pose_source_image)):
        raise AssertionError("Stage 1 master discovery must not use Blender refs or identity source images")
    for node in workflow.values():
        class_name = str((node or {}).get("class_type") or "")
        if any(marker.lower() in class_name.lower() for marker in _DISCOVERY_IDENTITY_CLASS_MARKERS):
            raise AssertionError(f"Stage 1 discovery workflow contains forbidden identity node {class_name}")


def _dump_comfy_payload(
    *,
    candidate_id: str,
    prompt_payload: dict[str, Any],
    intent_payload: dict[str, Any],
) -> None:
    payload_dir = project_root() / "logs" / "comfy_payloads"
    payload_dir.mkdir(parents=True, exist_ok=True)
    safe_candidate_id = re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(candidate_id or "candidate"))
    (payload_dir / f"{safe_candidate_id}.workflow.json").write_text(json.dumps(prompt_payload, indent=2))
    (payload_dir / f"{safe_candidate_id}.intent.json").write_text(json.dumps(intent_payload, indent=2))


# ── Progress tracking ──────────────────────────────────────────────────────

_PROGRESS_FILE = "_progress.json"


def _load_progress(output_dir: Path, filename: str = _PROGRESS_FILE) -> dict:
    p = output_dir / filename
    if p.exists():
        try:
            return json.loads(p.read_text())
        except Exception:
            return {}
    return {}


def _save_progress(output_dir: Path, progress: dict, filename: str = _PROGRESS_FILE) -> None:
    (output_dir / filename).write_text(json.dumps(progress, indent=2))


def _stable_output_name(output_prefix: str, job_index: int, image_index: int, source_name: str) -> str:
    suffix = Path(source_name).suffix or ".png"
    return f"{output_prefix}_{job_index:04d}_{image_index:02d}{suffix}"


def _migrate_progress(progress: dict) -> dict:
    progress.setdefault("done_images", {})
    progress.setdefault("job_outputs", {})
    progress.setdefault("job_ref_sources", {})
    progress.setdefault("job_debug", {})

    legacy_done = progress.get("done", {})
    if isinstance(legacy_done, dict):
        for job_index, filename in legacy_done.items():
            progress["done_images"].setdefault(f"{job_index}:0", filename)
            progress["job_outputs"].setdefault(job_index, 1)
    return progress


def _completed_paths_for_job(output_dir: Path, progress: dict, job_index: str) -> list[Path]:
    completed: list[Path] = []
    for slot, filename in sorted(progress.get("done_images", {}).items()):
        if not slot.startswith(f"{job_index}:"):
            continue
        path = output_dir / filename
        if path.exists():
            completed.append(path)
    return completed


def _is_retryable_generation_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    non_retryable_markers = [
        "rejected prompt",
        "not registered",
        "missing comfyui node classes",
        "400 client error",
        "404 client error",
    ]
    return not any(marker in msg for marker in non_retryable_markers)


def _upload_image_cached(client: ComfyClient, image_path: Path) -> str:
    stat = image_path.stat()
    cache_key = (
        client.base_url,
        str(image_path.resolve()),
        int(stat.st_mtime_ns),
        int(stat.st_size),
    )
    cached = _UPLOADED_REF_CACHE.get(cache_key)
    if cached:
        return cached
    uploaded_name = client.upload_image(image_path)
    _UPLOADED_REF_CACHE[cache_key] = uploaded_name
    return uploaded_name


# ── Main entry point ───────────────────────────────────────────────────────

def run_workflow(
    client: ComfyClient,
    workflow_name: str,
    params: dict,
    output_dir: Path,
    ref_image_path: Optional[str] = None,
    identity_source_image: Optional[str] = None,
    adapter_source_image: Optional[str] = None,
    pose_source_image: Optional[str] = None,
    identity_weight: float = 0.8,
    inject_identity: bool = True,
    allow_synthetic_adapter_source: bool = False,
    ipadapter_provider: str = "CUDA",
    ipadapter_lora_strength: float = 0.6,
    identity_backend: str = "ipadapter_faceid",
    count: int = 1,
    job_offset: int = 0,
    max_retries: int = 3,
    retry_delay: float = 8.0,
    expected_images_per_job: int = 1,
    output_validator: Optional[Callable[[Path, int, int], dict[str, Any]]] = None,
    job_metadata: Optional[dict[str, Any]] = None,
    per_job_params: Optional[dict[int, dict[str, Any]]] = None,
    per_job_metadata: Optional[dict[int, dict[str, Any]]] = None,
    init_image_path: Optional[str] = None,
    denoise_strength: Optional[float] = None,
    dump_comfy_payload: bool = False,
    progress_filename: str = _PROGRESS_FILE,
) -> list[Path]:
    """
    Load a workflow template, fill params, optionally inject IPAdapter identity
    conditioning, submit `count` jobs to ComfyUI, and download results.

    Resumable: completed images are recorded in output_dir/_progress.json.
    On rerun with the same output_dir, already-downloaded images are skipped.

    Retry: each individual job is retried up to max_retries times on transient
    errors. Failed jobs after all retries are skipped (warned, not fatal).

    Returns list of downloaded image paths (completed this run + prior runs).
    """
    effective_identity_source = (identity_source_image or ref_image_path) if inject_identity else identity_source_image
    effective_adapter_source = adapter_source_image or effective_identity_source
    _reject_blender_identity_source(effective_identity_source)
    if not allow_synthetic_adapter_source:
        _reject_synthetic_adapter_source(effective_adapter_source)

    base_workflow = load_workflow(workflow_name)
    clean_workflow = _strip_meta(base_workflow)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Load prior progress ────────────────────────────────────────────────
    progress = _migrate_progress(_load_progress(output_dir, progress_filename))
    object_info = client.get_object_info()

    # Use the same base_seed across reruns for this output_dir.
    # First run: pick a random seed (or use params["seed"]).
    # Subsequent runs: restore from progress so seed+i is consistent.
    if "base_seed" not in progress:
        progress["base_seed"] = params.get("seed", random.randint(0, 2**32 - 1))
    base_seed: int = progress["base_seed"]

    _save_progress(output_dir, progress, progress_filename)

    # ── Generate ───────────────────────────────────────────────────────────
    results: list[Path] = []
    output_prefix = str(params.get("output_prefix", workflow_name))

    for i in range(count):
        job_number = job_offset + i
        idx = str(job_number)
        completed_paths = _completed_paths_for_job(output_dir, progress, idx)
        expected_outputs = int(progress.get("job_outputs", {}).get(idx, expected_images_per_job))
        if expected_outputs > 0 and len(completed_paths) >= expected_outputs:
            results.extend(completed_paths)
            continue

        # Retry loop for this single job
        last_error: Optional[Exception] = None
        attempt_param_overrides: dict[str, Any] = {}
        for attempt in range(max_retries):
            try:
                job_param_overrides = dict((per_job_params or {}).get(job_number, {}))
                job_params = {
                    **params,
                    **job_param_overrides,
                    **attempt_param_overrides,
                    "seed": base_seed + job_number + (attempt * 1000003),
                }
                wf = fill_params(clean_workflow, job_params)
                _assert_discovery_workflow_contract(
                    workflow_name=workflow_name,
                    workflow=wf,
                    inject_identity=inject_identity,
                    identity_backend=identity_backend,
                    ref_image_path=ref_image_path,
                    identity_source_image=identity_source_image,
                    adapter_source_image=adapter_source_image,
                    pose_source_image=pose_source_image,
                )
                wf = inject_backend_prompt_encoding(wf, object_info=object_info, params=job_params)
                uploaded_ref_name: Optional[str] = None
                uploaded_pose_name: Optional[str] = None
                uploaded_init_name: Optional[str] = None
                job_ref_source = progress.get("job_ref_sources", {}).get(idx) or effective_identity_source or effective_adapter_source
                job_debug = {
                    "job_id": idx,
                    "identity_backend": identity_backend,
                    "identity_source_image": str(effective_identity_source) if effective_identity_source else None,
                    "adapter_source_image": str(effective_adapter_source) if effective_adapter_source else None,
                    "pose_source_image": str(pose_source_image) if pose_source_image else None,
                    "init_image_path": str(init_image_path) if init_image_path else None,
                    "denoise_strength": denoise_strength,
                    "face_embedding_source": str(job_ref_source) if job_ref_source else None,
                    "accepted": None,
                    "reason": "queued",
                    "reject_reason": "",
                }
                if job_metadata:
                    job_debug.update(job_metadata)
                if per_job_metadata and per_job_metadata.get(job_number):
                    job_debug.update(per_job_metadata[job_number])
                progress["job_debug"][idx] = job_debug
                if inject_identity and job_ref_source and Path(job_ref_source).exists():
                    progress["job_ref_sources"][idx] = job_ref_source
                    _save_progress(output_dir, progress, progress_filename)
                    if effective_identity_source and Path(effective_identity_source).exists():
                        uploaded_ref_name = _upload_image_cached(client, Path(effective_identity_source))
                    if pose_source_image and Path(pose_source_image).exists():
                        uploaded_pose_name = _upload_image_cached(client, Path(pose_source_image))
                    elif effective_adapter_source and Path(effective_adapter_source).exists():
                        uploaded_pose_name = _upload_image_cached(client, Path(effective_adapter_source))
                if init_image_path and Path(init_image_path).exists():
                    uploaded_init_name = _upload_image_cached(client, Path(init_image_path))
                if inject_identity:
                    if identity_backend == "instantid_sdxl":
                        settings = instantid_settings()
                        _ensure_instantid_model_available(settings["model_name"])
                        if not uploaded_ref_name:
                            raise ValueError("instantid_sdxl requires a real identity_source_image")
                        if not uploaded_pose_name:
                            raise ValueError("instantid_sdxl requires a real pose_source_image")
                        wf = inject_instantid(
                            wf,
                            identity_ref_filename=uploaded_ref_name,
                            pose_ref_filename=uploaded_pose_name,
                            provider=str(settings["provider"]),
                            instantid_file=str(settings["model_name"]),
                            controlnet_name=str(settings["controlnet_name"]),
                            weight=float(identity_weight),
                            start_at=float(settings["start_at"]),
                            end_at=float(settings["end_at"]),
                        )
                    elif identity_backend == "pulid_flux":
                        if not uploaded_ref_name:
                            raise ValueError("pulid_flux requires a real identity_source_image")
                        pulid_cfg = job_metadata.get("pulid_cfg", {}) if job_metadata else {}
                        wf = inject_pulid_flux(
                            wf,
                            identity_ref_filename=uploaded_ref_name,
                            pulid_model=str(pulid_cfg.get("pulid_model") or "pulid_flux_v0.9.1.safetensors"),
                            weight=float(pulid_cfg.get("pulid_weight") or identity_weight),
                        )
                    elif identity_backend == "pulid_flux_dwpose":
                        if not uploaded_ref_name:
                            raise ValueError("pulid_flux_dwpose requires a real identity_source_image")
                        if not uploaded_pose_name:
                            raise ValueError("pulid_flux_dwpose requires a pose_source_image (Blender ref)")
                        pdp_cfg = job_metadata.get("pulid_dwpose_cfg", {}) if job_metadata else {}
                        wf = inject_pulid_flux_dwpose(
                            wf,
                            identity_ref_filename=uploaded_ref_name,
                            pose_ref_filename=uploaded_pose_name,
                            pulid_model=str(pdp_cfg.get("pulid_model") or "pulid_flux_v0.9.1.safetensors"),
                            pose_controlnet=str(pdp_cfg.get("pose_controlnet") or "flux_union_controlnet.safetensors"),
                            identity_weight=float(pdp_cfg.get("pulid_weight") or identity_weight),
                            pose_strength=float(pdp_cfg.get("pose_strength") or 0.6),
                            pose_start=float(pdp_cfg.get("pose_start") or 0.0),
                            pose_end=float(pdp_cfg.get("pose_end") or 0.8),
                        )
                    elif identity_backend == "pulid_flux_cannypose":
                        if not uploaded_ref_name:
                            raise ValueError("pulid_flux_cannypose requires a real identity_source_image")
                        if not uploaded_pose_name:
                            raise ValueError("pulid_flux_cannypose requires a pose_source_image (Blender ref)")
                        pcp_cfg = job_metadata.get("pulid_cannypose_cfg", {}) if job_metadata else {}
                        wf = inject_pulid_flux_cannypose(
                            wf,
                            identity_ref_filename=uploaded_ref_name,
                            pose_ref_filename=uploaded_pose_name,
                            pulid_model=str(pcp_cfg.get("pulid_model") or "pulid_flux_v0.9.1.safetensors"),
                            pose_controlnet=str(pcp_cfg.get("pose_controlnet") or "flux_union_controlnet.safetensors"),
                            identity_weight=float(pcp_cfg.get("pulid_weight") or identity_weight),
                            pose_strength=float(pcp_cfg.get("pose_strength") or 0.6),
                            pose_start=float(pcp_cfg.get("pose_start") or 0.0),
                            pose_end=float(pcp_cfg.get("pose_end") or 1.0),
                            canny_low_threshold=int(pcp_cfg.get("canny_low_threshold") or 100),
                            canny_high_threshold=int(pcp_cfg.get("canny_high_threshold") or 200),
                        )
                    elif identity_backend == "infiniteyou":
                        if not uploaded_ref_name:
                            raise ValueError("infiniteyou requires a real identity_source_image")
                        iy_cfg = job_metadata.get("infiniteyou_cfg", {}) if job_metadata else {}
                        wf = inject_infiniteyou(
                            wf,
                            identity_ref_filename=uploaded_ref_name,
                            infiniteyou_model=str(iy_cfg.get("infiniteyou_model") or "infiniteyou_controlnet.safetensors"),
                            image_proj_model=str(iy_cfg.get("infiniteyou_image_proj") or "infiniteyou_image_proj.safetensors"),
                            weight=float(iy_cfg.get("infiniteyou_weight") or identity_weight),
                        )
                    elif uploaded_ref_name:
                        wf = inject_ipadapter(
                            wf,
                            uploaded_ref_name,
                            weight=identity_weight,
                            provider=ipadapter_provider,
                            lora_strength=ipadapter_lora_strength,
                        )
                if uploaded_init_name:
                    wf = inject_img2img_source(
                        wf,
                        init_image_filename=uploaded_init_name,
                        denoise_strength=float(denoise_strength or 0.42),
                    )
                if params.get("vae_name"):
                    wf = inject_vae_override(wf, str(params["vae_name"]))

                _assert_discovery_workflow_contract(
                    workflow_name=workflow_name,
                    workflow=wf,
                    inject_identity=inject_identity,
                    identity_backend=identity_backend,
                    ref_image_path=ref_image_path,
                    identity_source_image=identity_source_image,
                    adapter_source_image=adapter_source_image,
                    pose_source_image=pose_source_image,
                )
                _validate_workflow_schema(wf, object_info)

                if dump_comfy_payload:
                    candidate_id = str(
                        job_debug.get("candidate_id")
                        or (progress.get("job_debug", {}).get(idx, {}) or {}).get("candidate_id")
                        or f"{output_prefix}_{idx}"
                    )
                    _dump_comfy_payload(
                        candidate_id=candidate_id,
                        prompt_payload={"prompt": wf, "client_id": client.client_id},
                        intent_payload={
                            "candidate_id": candidate_id,
                            "workflow_name": workflow_name,
                            "workflow_backend": str(job_params.get("workflow_backend") or ""),
                            "positive_prompt": str(job_params.get("positive_prompt") or ""),
                            "negative_prompt": str(job_params.get("negative_prompt") or ""),
                            "positive_prompt_text_g": str(job_params.get("positive_prompt_text_g") or ""),
                            "positive_prompt_text_l": str(job_params.get("positive_prompt_text_l") or ""),
                            "negative_prompt_text_g": str(job_params.get("negative_prompt_text_g") or ""),
                            "negative_prompt_text_l": str(job_params.get("negative_prompt_text_l") or ""),
                            "positive_prompt_clip_l": str(job_params.get("positive_prompt_clip_l") or ""),
                            "positive_prompt_t5xxl": str(job_params.get("positive_prompt_t5xxl") or ""),
                            "negative_prompt_clip_l": str(job_params.get("negative_prompt_clip_l") or ""),
                            "negative_prompt_t5xxl": str(job_params.get("negative_prompt_t5xxl") or ""),
                            "cfg_scale": job_params.get("cfg_scale"),
                            "flux_guidance": job_params.get("flux_guidance"),
                            "sampler": job_params.get("sampler"),
                            "scheduler": job_params.get("scheduler"),
                            "steps": job_params.get("steps"),
                            "seed": job_params.get("seed"),
                            "metadata": dict(job_debug),
                        },
                    )

                prompt_id = client.queue_prompt(wf)
                job_result = client.wait_for_completion(prompt_id)
                output_images = client.get_output_images(job_result)
                if not output_images:
                    raise RuntimeError(f"ComfyUI job {prompt_id} completed without output images")

                progress["job_outputs"][idx] = len(output_images)
                progress.setdefault("done", {})

                for image_index, img_info in enumerate(output_images):
                    slot = f"{idx}:{image_index}"
                    filename = progress["done_images"].get(slot) or _stable_output_name(
                        output_prefix=output_prefix,
                        job_index=job_number,
                        image_index=image_index,
                        source_name=img_info["filename"],
                    )
                    dest = output_dir / filename
                    if not dest.exists():
                        client.download_image(img_info, dest)
                    invalid_reason = invalid_generation_reason(dest)
                    if invalid_reason is not None:
                        if dest.exists():
                            dest.unlink()
                        progress["job_debug"][idx] = {
                            **job_debug,
                            "accepted": False,
                            "reason": f"invalid_generation:{invalid_reason}",
                            "reject_reason": f"invalid_generation:{invalid_reason}",
                        }
                        _save_progress(output_dir, progress, progress_filename)
                        raise RuntimeError(f"invalid generation output: {invalid_reason}")
                    if output_validator is not None:
                        validation = output_validator(dest, job_number, image_index)
                        accepted = bool(validation.get("accepted"))
                        progress["job_debug"][idx] = {**job_debug, **validation}
                        _save_progress(output_dir, progress, progress_filename)
                        if not accepted:
                            retry_params = validation.get("retry_params")
                            if isinstance(retry_params, dict):
                                next_retry_params = dict(retry_params)
                                if "cfg_scale" in next_retry_params and "cfg_scale" in attempt_param_overrides:
                                    next_retry_params["cfg_scale"] = round(
                                        max(
                                            float(next_retry_params["cfg_scale"]),
                                            float(attempt_param_overrides["cfg_scale"]),
                                        ) + 0.25,
                                        2,
                                    )
                                if "steps" in next_retry_params and "steps" in attempt_param_overrides:
                                    next_retry_params["steps"] = int(
                                        max(
                                            int(next_retry_params["steps"]),
                                            int(attempt_param_overrides["steps"]),
                                        ) + 2
                                    )
                                if (
                                    "positive_prompt" in next_retry_params
                                    and next_retry_params["positive_prompt"] == attempt_param_overrides.get("positive_prompt")
                                ):
                                    next_retry_params["positive_prompt"] = (
                                        f"{next_retry_params['positive_prompt']}, even tighter headshot, face centered"
                                    )
                                if (
                                    "negative_prompt" in next_retry_params
                                    and next_retry_params["negative_prompt"] == attempt_param_overrides.get("negative_prompt")
                                ):
                                    next_retry_params["negative_prompt"] = (
                                        f"{next_retry_params['negative_prompt']}, off center face, wide crop"
                                    )
                                attempt_param_overrides.update(next_retry_params)
                            if dest.exists():
                                dest.unlink()
                            raise RuntimeError(
                                f"invalid generation output: {validation.get('reason', 'validator_rejected')}"
                            )

                    progress["done_images"][slot] = filename
                    if image_index == 0:
                        progress["done"][idx] = filename
                    progress["job_debug"][idx] = {
                        **progress["job_debug"].get(idx, job_debug),
                        "accepted": True,
                        "reason": progress["job_debug"].get(idx, {}).get("reason", "accepted"),
                        "reject_reason": progress["job_debug"].get(idx, {}).get("reject_reason", ""),
                        "output_image": str(dest),
                    }
                    _save_progress(output_dir, progress, progress_filename)
                    results.append(dest)

                last_error = None
                break  # success — don't retry

            except Exception as e:
                last_error = e
                if attempt < max_retries - 1 and _is_retryable_generation_error(e):
                    print(
                        f"  [retry {attempt+1}/{max_retries}] job {i} failed: {e}. "
                        f"Waiting {retry_delay}s..."
                    )
                    time.sleep(retry_delay)
                    continue
                break

        if last_error is not None:
            print(
                f"  [WARN] Job {job_number} failed after {max_retries} attempts, skipping: {last_error}"
            )

    return results
