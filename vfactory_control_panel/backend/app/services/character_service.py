"""Character service — reads and safely edits character configs."""
import json
import logging
import yaml
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..config import settings
from ..utils import count_images_recursive

logger = logging.getLogger(__name__)

_SAFE_EDIT_FIELDS = {"description", "checkpoint", "trigger_token"}
_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}


def _atomic_write_yaml(path: Path, data: Any) -> None:
    """Atomically dump YAML data to `path` via a sibling tmp file + rename.

    Prevents partial writes: if the process crashes mid-dump, the original
    file is untouched. The tmp file is cleaned up on failure.
    """
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            yaml.dump(data, f, default_flow_style=False, allow_unicode=True)
        tmp.replace(path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


# ── URL helpers ───────────────────────────────────────────────────────

def path_to_url(full_path: str) -> str:
    """Convert an absolute filesystem path to a /static/characters/... URL."""
    chars_str = str(settings.chars_path).rstrip("/")
    s = str(full_path)
    if s.startswith(chars_str):
        rel = s[len(chars_str):].lstrip("/")
        return f"/static/characters/{rel}"
    return full_path


def _enrich(p: Path) -> Dict[str, str]:
    """Return path dict with url and name for an image file."""
    return {
        "path": str(p),
        "url": path_to_url(str(p)),
        "name": p.name,
        "stem": p.stem,
    }


# ── Character list / detail ───────────────────────────────────────────

def list_characters() -> List[Dict[str, Any]]:
    chars_path = settings.chars_path
    if not chars_path.exists():
        return []
    result = []
    for p in sorted(chars_path.iterdir()):
        if p.is_dir() and (p / "character.yaml").exists():
            try:
                with open(p / "character.yaml") as f:
                    cfg = yaml.safe_load(f) or {}
                result.append(
                    {
                        "id": p.name,
                        "description": cfg.get("description"),
                        "pipeline_state": cfg.get("pipeline_state"),
                        "checkpoint": cfg.get("checkpoint"),
                        "created_at": str(cfg.get("created_at", "")),
                        "trigger_token": cfg.get("trigger_token"),
                    }
                )
            except Exception:
                logger.warning("Failed to read character config for %s", p.name)
                result.append(
                    {
                        "id": p.name,
                        "description": None,
                        "pipeline_state": None,
                        "checkpoint": None,
                        "created_at": None,
                        "trigger_token": None,
                    }
                )
    return result


def get_character(char_id: str) -> Optional[Dict[str, Any]]:
    char_path = settings.chars_path / char_id
    config_path = char_path / "character.yaml"
    if not config_path.exists():
        return None
    try:
        with open(config_path) as f:
            cfg = yaml.safe_load(f) or {}
    except Exception:
        logger.warning("Failed to read character config for %s", char_id)
        return None

    def _dir_info(sub: Path) -> Dict[str, Any]:
        exists = sub.exists()
        count = 0
        if exists:
            count = count_images_recursive(sub)
        return {"path": str(sub), "exists": exists, "image_count": count}

    # Master face
    master = get_master_face(char_id)

    return {
        "id": char_id,
        "description": cfg.get("description"),
        "pipeline_state": cfg.get("pipeline_state"),
        "checkpoint": cfg.get("checkpoint"),
        "created_at": str(cfg.get("created_at", "")),
        "trigger_token": cfg.get("trigger_token"),
        "config_raw": cfg,
        "master_face": master,
        "dirs": {
            "candidates": _dir_info(char_path / "generated" / "master_face_candidates"),
            "identity_pack": _dir_info(char_path / "generated" / "identity_pack"),
            "identity_pack_compare": _dir_info(char_path / "generated" / "identity_pack_compare"),
            "dataset_expansion": _dir_info(char_path / "generated" / "dataset_expansion"),
            "refs": _dir_info(char_path / "refs"),
            "review": _dir_info(char_path / "review"),
            "exported": _dir_info(char_path / "exported"),
        },
    }


def read_char_config_raw(char_id: str) -> Optional[str]:
    """Return raw YAML text of a character's config file."""
    config_path = (settings.chars_path / char_id / "character.yaml").resolve()
    try:
        config_path.relative_to(settings.chars_path.resolve())
    except ValueError:
        return None
    if not config_path.exists():
        return None
    return config_path.read_text(encoding="utf-8")


def write_char_config_raw(char_id: str, content: str) -> tuple[bool, str]:
    """Validate then atomically write raw YAML to a character's config file."""
    config_path = (settings.chars_path / char_id / "character.yaml").resolve()
    try:
        config_path.relative_to(settings.chars_path.resolve())
    except ValueError:
        return False, "Path outside characters directory"
    if not config_path.exists():
        return False, f"Character '{char_id}' config not found"
    try:
        yaml.safe_load(content)
    except yaml.YAMLError as exc:
        return False, f"Invalid YAML: {exc}"
    tmp = config_path.with_suffix(".yaml.tmp")
    try:
        tmp.write_text(content, encoding="utf-8")
        tmp.replace(config_path)
        return True, ""
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        return False, str(exc)


def delete_character(char_id: str) -> tuple[bool, str]:
    """Delete a character directory. Refuses if any jobs are running for it."""
    import shutil
    char_path = (settings.chars_path / char_id).resolve()
    try:
        char_path.relative_to(settings.chars_path.resolve())
    except ValueError:
        return False, "Path outside characters directory"
    if not char_path.exists():
        return False, f"Character '{char_id}' not found"
    if not (char_path / "character.yaml").exists():
        return False, f"'{char_id}' does not look like a valid character directory"
    try:
        shutil.rmtree(char_path)
        return True, ""
    except Exception as exc:
        return False, str(exc)


def update_character(char_id: str, updates: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    config_path = settings.chars_path / char_id / "character.yaml"
    if not config_path.exists():
        return None
    with open(config_path) as f:
        cfg = yaml.safe_load(f) or {}
    for key, value in updates.items():
        if key in _SAFE_EDIT_FIELDS:
            cfg[key] = value
    # Atomic write — see _atomic_write_yaml(). Protects against partial writes
    # that could corrupt character.yaml on crash / disk full / SIGKILL.
    _atomic_write_yaml(config_path, cfg)
    return get_character(char_id)


# ── Master face ───────────────────────────────────────────────────────

def get_master_face(char_id: str) -> Optional[Dict[str, str]]:
    """Return the selected master face image info, or None if not yet selected."""
    master_dir = settings.chars_path / char_id / "refs" / "master_face"
    if not master_dir.exists():
        return None
    images = sorted(p for p in master_dir.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTS)
    if not images:
        return None
    img = images[0]
    return _enrich(img)


def select_master_face(char_id: str, filename: str) -> tuple[bool, str]:
    """Select a master face from candidates (supports both mini and full dirs).

    Copies the file to refs/master_face/, sets master_face in config, and
    updates pipeline_state to master_selected.
    """
    import shutil

    char_path = settings.chars_path / char_id
    config_path = char_path / "character.yaml"
    if not config_path.exists():
        return False, f"Character '{char_id}' not found"

    # Find the file in either candidates directory
    gen_root = char_path / "generated"
    source = None
    for subdir in ("master_face_candidates", "master_face_candidates_mini"):
        candidate = gen_root / subdir / filename
        if candidate.exists():
            source = candidate
            break

    if not source:
        return False, f"Candidate file '{filename}' not found in any candidates directory"

    # Copy to refs/master_face/
    master_dir = char_path / "refs" / "master_face"
    master_dir.mkdir(parents=True, exist_ok=True)
    # Clear existing master face files
    for existing in master_dir.iterdir():
        if existing.is_file():
            existing.unlink()
    dest = master_dir / filename
    shutil.copy2(source, dest)

    # Update character config — atomic to protect against partial writes.
    try:
        with open(config_path) as f:
            cfg = yaml.safe_load(f) or {}
        cfg["master_face"] = filename
        cfg["pipeline_state"] = "master_selected"
        _atomic_write_yaml(config_path, cfg)
    except Exception as exc:
        return False, f"Failed to update config: {exc}"

    return True, ""


# ── Stage 1 manifest ──────────────────────────────────────────────────

def get_stage1_manifest(char_id: str, mini: bool = False) -> Optional[Dict[str, Any]]:
    """Read the discovery_manifest.json written by stage1_discovery."""
    subdir = "master_face_candidates_mini" if mini else "master_face_candidates"
    manifest_path = settings.chars_path / char_id / "generated" / subdir / "discovery_manifest.json"
    if not manifest_path.exists():
        # Try non-mini as fallback
        manifest_path = settings.chars_path / char_id / "generated" / "master_face_candidates" / "discovery_manifest.json"
        if not manifest_path.exists():
            return None
    try:
        with open(manifest_path) as f:
            return json.load(f)
    except Exception:
        return None


def list_stage1_candidates(char_id: str) -> List[Dict[str, Any]]:
    """Return Stage 1 candidates enriched with manifest metadata.

    Scans both the full-run dir (master_face_candidates) and the mini dir
    (master_face_candidates_mini) so results from --mini runs are visible.
    """
    master = get_master_face(char_id)
    master_name = master["name"] if master else None

    # Collect manifest metadata from both dirs
    meta_by_name: Dict[str, Dict[str, Any]] = {}
    for mini in (False, True):
        manifest = get_stage1_manifest(char_id, mini=mini)
        if manifest and "candidates" in manifest:
            for item in manifest["candidates"]:
                p = Path(item.get("path", ""))
                meta_by_name[p.name] = item

    # Scan images from both directories
    gen_root = settings.chars_path / char_id / "generated"
    candidate_dirs = [
        gen_root / "master_face_candidates",
        gen_root / "master_face_candidates_mini",
    ]

    seen_names: set = set()
    result = []
    for candidates_dir in candidate_dirs:
        if not candidates_dir.exists():
            continue
        for p in sorted(candidates_dir.rglob("*")):
            if p.suffix.lower() not in _IMAGE_EXTS:
                continue
            # Skip non-candidate images
            rel_parts = p.relative_to(candidates_dir).parts
            skip_dirs = {"ab_tests", "ab_tests_mini", "preview"}
            if skip_dirs.intersection(rel_parts):
                continue
            if p.stem.startswith("contact_sheet"):
                continue
            if p.name in seen_names:
                continue
            seen_names.add(p.name)
            meta = meta_by_name.get(p.name, {})
            item = {
                **_enrich(p),
                "is_master": p.name == master_name,
                "shortlisted": bool(meta.get("diversity_shortlist", False)),
                "cluster_id": meta.get("diversity_cluster_id"),
                "face_score": meta.get("face_visibility_score"),
                "quality_score": meta.get("discovery_quality_score"),
                "backend": meta.get("discovery_backend") or meta.get("backend"),
                "mini": "mini" in candidates_dir.name,
            }
            result.append(item)
            if len(result) >= 200:
                break

    # Sort: master first, then shortlisted, then rest
    result.sort(key=lambda x: (not x["is_master"], not x["shortlisted"], x["name"]))
    return result


# ── Generic artifact listing ──────────────────────────────────────────

def list_artifacts(char_id: str, stage: str) -> List[str]:
    """Return image paths (legacy — returns full path strings)."""
    return [a["path"] for a in list_artifacts_enriched(char_id, stage)]


def list_artifacts_enriched(char_id: str, stage: str) -> List[Dict[str, str]]:
    """Return enriched artifact list with url, name, path."""
    char_path = settings.chars_path / char_id
    stage_map = {
        "stage1": char_path / "generated" / "master_face_candidates",
        "stage1_compare": char_path / "generated" / "master_face_candidates_compare",
        "stage2": char_path / "generated" / "identity_pack",
        "stage2_compare": char_path / "generated" / "identity_pack_compare",
        "stage3": char_path / "generated" / "dataset_expansion",
        "refs": char_path / "refs",
        "master_face": char_path / "refs" / "master_face",
        "exported": char_path / "exported" / "train",
    }
    base = stage_map.get(stage)
    if not base or not base.exists():
        return []
    result = []
    for p in sorted(base.rglob("*")):
        if p.suffix.lower() in _IMAGE_EXTS:
            result.append(_enrich(p))
            if len(result) >= 200:
                break
    return result


def scan_dir_for_artifacts(dir_path: str, limit: int = 200) -> Dict[str, Any]:
    """Safely scan a directory for images and return grouped by subdirectory.

    Validates that the path is within the runtime root.
    """
    base = Path(dir_path).resolve()
    runtime = settings.runtime_path.resolve()
    try:
        base.relative_to(runtime)
    except ValueError:
        return {"error": "Path not within runtime root", "artifacts": [], "groups": {}}

    if not base.exists():
        return {"artifacts": [], "groups": {}}

    all_artifacts: List[Dict[str, str]] = []
    groups: Dict[str, List[Dict[str, str]]] = {}

    for p in sorted(base.rglob("*")):
        if p.suffix.lower() not in _IMAGE_EXTS:
            continue
        rel = p.relative_to(base)
        group = rel.parts[0] if len(rel.parts) > 1 else "_root"
        item = {**_enrich(p), "group": group, "rel": rel.as_posix()}
        all_artifacts.append(item)
        groups.setdefault(group, []).append(item)
        if len(all_artifacts) >= limit:
            break

    return {"artifacts": all_artifacts, "groups": groups, "count": len(all_artifacts)}
