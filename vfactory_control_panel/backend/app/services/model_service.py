"""Model/checkpoint availability service with priority classification."""
from pathlib import Path
from typing import Any, Dict, List, Optional
import yaml

from ..config import settings

_MODEL_EXTS = {".safetensors", ".ckpt", ".bin", ".pkl", ".pt", ".onnx"}

# Priority levels (used for readiness classification and UI ordering)
PRIORITY_REQUIRED_STAGE1  = "required_stage1"   # blocks Stage 1 baseline
PRIORITY_REQUIRED_STAGE2  = "required_stage2"   # blocks Stage 2 baseline
PRIORITY_REQUIRED_STAGE3  = "required_stage3"   # blocks Stage 3 baseline
PRIORITY_REQUIRED_SCORING = "required_scoring"  # blocks candidate scoring/shortlist
PRIORITY_OPTIONAL         = "optional"          # useful but not blocking
PRIORITY_RESEARCH         = "research"          # parked / experimental backends


def _size_mb(path: Path) -> Optional[float]:
    try:
        return round(path.stat().st_size / (1024 * 1024), 1)
    except Exception:
        return None


def _load_yaml(rel: str) -> Dict[str, Any]:
    p = settings.configs_path / rel
    if not p.exists():
        return {}
    try:
        with open(p) as f:
            return yaml.safe_load(f) or {}
    except Exception:
        return {}


def _models_dir() -> Path:
    gcfg = _load_yaml("global.yaml")
    models_rel = gcfg.get("paths", {}).get("models_dir", "models")
    return settings.runtime_path / models_rel


def _make_entry(
    name: str,
    category: str,
    rel_path: str,
    roles: List[str],
    tags: List[str],
    priority: str = PRIORITY_OPTIONAL,
    source_url: str = "",
    note: str = "",
) -> Dict[str, Any]:
    abs_path = _models_dir() / rel_path
    installed = abs_path.exists()
    return {
        "name": name,
        "category": category,
        "rel_path": rel_path,
        "installed": installed,
        "size_mb": _size_mb(abs_path) if installed else None,
        "roles": roles,
        "tags": tags,
        "priority": priority,
        "source_url": source_url,
        "note": note,
    }


def get_model_status() -> Dict[str, Any]:
    """Return configured + installed model status for the runtime."""
    gcfg = _load_yaml("global.yaml")
    gencfg = _load_yaml("generation.yaml")
    models_dir = _models_dir()

    entries: List[Dict[str, Any]] = []
    seen: Dict[str, Dict[str, Any]] = {}

    def add(entry: Dict[str, Any]) -> None:
        key = entry["rel_path"]
        if key in seen:
            ex = seen[key]
            for r in entry["roles"]:
                if r not in ex["roles"]: ex["roles"].append(r)
            for t in entry["tags"]:
                if t not in ex["tags"]: ex["tags"].append(t)
            # Escalate priority if new entry is higher severity
            _pri = [PRIORITY_REQUIRED_STAGE1, PRIORITY_REQUIRED_STAGE2,
                    PRIORITY_REQUIRED_STAGE3, PRIORITY_REQUIRED_SCORING,
                    PRIORITY_OPTIONAL, PRIORITY_RESEARCH]
            if _pri.index(entry["priority"]) < _pri.index(ex["priority"]):
                ex["priority"] = entry["priority"]
            return
        seen[key] = entry
        entries.append(entry)

    checkpoints_cfg = gcfg.get("checkpoints", {})
    model_sources = gcfg.get("model_sources", {})

    source_by_filename: Dict[str, str] = {}
    for src in model_sources.values():
        if isinstance(src, dict) and src.get("filename"):
            source_by_filename[src["filename"]] = src.get("url", "")

    def _add_ckpt(filename: str, role: str, tags: List[str], priority: str) -> None:
        if not filename or not isinstance(filename, str):
            return
        add(_make_entry(
            name=filename, category="checkpoint",
            rel_path=f"checkpoints/{filename}",
            roles=[role], tags=tags, priority=priority,
            source_url=source_by_filename.get(filename, ""),
        ))

    # Checkpoints — recommended is required for all stages
    _add_ckpt(checkpoints_cfg.get("recommended_checkpoint", ""),
              "recommended", ["active", "default"], PRIORITY_REQUIRED_STAGE1)
    _add_ckpt(checkpoints_cfg.get("compatibility_checkpoint", ""),
              "compatibility", ["fallback"], PRIORITY_OPTIONAL)
    _add_ckpt(checkpoints_cfg.get("recommended_identity_checkpoint", ""),
              "identity", ["active"], PRIORITY_REQUIRED_STAGE2)
    _add_ckpt(checkpoints_cfg.get("master_discovery_checkpoint", ""),
              "discovery", ["active"], PRIORITY_REQUIRED_STAGE1)
    _add_ckpt(checkpoints_cfg.get("epicrealism_checkpoint", ""),
              "epicrealism_discovery", ["active"], PRIORITY_OPTIONAL)
    _add_ckpt(checkpoints_cfg.get("identity_pack_checkpoint", ""),
              "identity_pack", ["active"], PRIORITY_REQUIRED_STAGE2)
    _add_ckpt(checkpoints_cfg.get("dataset_expansion_checkpoint", ""),
              "dataset_expansion", ["active"], PRIORITY_REQUIRED_STAGE3)
    _add_ckpt(checkpoints_cfg.get("optional_refiner_checkpoint", ""),
              "refiner", ["optional"], PRIORITY_OPTIONAL)

    for ab_name in checkpoints_cfg.get("discovery_ab_test", []):
        _add_ckpt(str(ab_name), "discovery_ab_test", ["ab_test", "optional"], PRIORITY_OPTIONAL)

    # Flux checkpoint — research/parked backend
    disc_cfg = gencfg.get("master_face_discovery", {})
    flux_ckpt = disc_cfg.get("flux_checkpoint")
    if flux_ckpt:
        add(_make_entry(
            name=flux_ckpt, category="checkpoint",
            rel_path=f"checkpoints/{flux_ckpt}",
            roles=["flux_discovery"], tags=["active"], priority=PRIORITY_RESEARCH,
            source_url=source_by_filename.get(flux_ckpt, ""),
        ))

    # Flux components (ComfyUI paths) — research
    for key, subdir, cat in [
        ("flux_clip_l", "clip", "flux_clip"),
        ("flux_t5xxl",  "clip", "flux_t5"),
        ("flux_vae",    "vae",  "flux_vae"),
    ]:
        fname = disc_cfg.get(key)
        if fname:
            add(_make_entry(
                name=fname, category=cat,
                rel_path=f"{subdir}/{fname}",
                roles=["flux_discovery"], tags=["active"], priority=PRIORITY_RESEARCH,
                note="ComfyUI models dir — path relative to ComfyUI installation",
            ))

    # VAE — required for all SDXL stages
    vae_name = gcfg.get("sdxl", {}).get("fp16_safe_vae")
    if vae_name:
        add(_make_entry(
            name=vae_name, category="vae",
            rel_path=f"vae/{vae_name}",
            roles=["sdxl_vae"], tags=["active"],
            priority=PRIORITY_REQUIRED_STAGE1,
        ))

    # InstantID — required for Stage 2+
    iid_cfg = gcfg.get("instantid", {})
    iid_model = iid_cfg.get("model_name", "ip-adapter.bin")
    iid_cn    = iid_cfg.get("controlnet_name", "instant_id_controlnet.safetensors")
    add(_make_entry(name=iid_model, category="instantid",
                    rel_path=f"instantid/{iid_model}",
                    roles=["instantid_adapter"], tags=["active"],
                    priority=PRIORITY_REQUIRED_STAGE2))
    add(_make_entry(name=iid_cn, category="instantid",
                    rel_path=f"controlnet/{iid_cn}",
                    roles=["instantid_controlnet"], tags=["active"],
                    priority=PRIORITY_REQUIRED_STAGE2))
    add(_make_entry(name="ControlNetModel/config.json", category="instantid",
                    rel_path="instantid/ControlNetModel/config.json",
                    roles=["instantid_controlnet_config"], tags=["active"],
                    priority=PRIORITY_REQUIRED_STAGE2))

    # IPAdapter FaceID — required for Stage 2+
    add(_make_entry(name="ip-adapter-faceid-plusv2_sdxl.bin", category="insightface",
                    rel_path="insightface/ip-adapter-faceid-plusv2_sdxl.bin",
                    roles=["ipadapter_faceid"], tags=["active"],
                    priority=PRIORITY_REQUIRED_STAGE2))

    # Antelopev2 ONNX — required for scoring (Stage 1 candidate shortlist)
    for onnx_name in [
        "1k3d68.onnx", "2d106det.onnx", "genderage.onnx",
        "glintr100.onnx", "scrfd_10g_bnkps.onnx",
    ]:
        add(_make_entry(name=onnx_name, category="insightface_onnx",
                        rel_path=f"insightface/models/antelopev2/{onnx_name}",
                        roles=["face_analysis"], tags=["active"],
                        priority=PRIORITY_REQUIRED_SCORING))

    # StyleGAN3 — research/optional discovery backend
    sg_src = model_sources.get("stylegan3_ffhq", {})
    sg_model_path = sg_src.get("model_path")
    if sg_model_path:
        sg_abs = settings.runtime_path / sg_model_path
        add({
            "name": Path(sg_model_path).name,
            "category": "stylegan",
            "rel_path": sg_model_path,
            "installed": sg_abs.exists(),
            "size_mb": _size_mb(sg_abs) if sg_abs.exists() else None,
            "roles": ["stylegan_discovery"],
            "tags": ["active"],
            "priority": PRIORITY_RESEARCH,
            "source_url": sg_src.get("url", ""),
            "note": "Path relative to runtime root",
        })

    # Unconfigured installed checkpoints
    ckpt_dir = models_dir / "checkpoints"
    configured_ckpts = {e["name"] for e in entries if e["category"] == "checkpoint"}
    if ckpt_dir.exists():
        for p in sorted(ckpt_dir.iterdir()):
            if p.suffix.lower() in _MODEL_EXTS and p.name not in configured_ckpts:
                add(_make_entry(
                    name=p.name, category="checkpoint",
                    rel_path=f"checkpoints/{p.name}",
                    roles=[], tags=["installed", "unconfigured"],
                    priority=PRIORITY_OPTIONAL,
                ))

    installed_count = sum(1 for e in entries if e["installed"])
    missing_count   = sum(1 for e in entries if not e["installed"])

    return {
        "models_dir": str(models_dir),
        "models_dir_exists": models_dir.exists(),
        "total": len(entries),
        "installed": installed_count,
        "missing": missing_count,
        "entries": entries,
    }
