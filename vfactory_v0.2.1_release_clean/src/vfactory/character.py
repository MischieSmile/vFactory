"""Character management for the vFactory pipeline.

Phase 2 status: Category A module — authoritative source.
``automation/character_factory/character.py`` is now a re-export shim pointing here.
"""
from __future__ import annotations
import os
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

import yaml

from vfactory.config import characters_dir, checkpoint_inventory, generation_config, global_identity_refs_dir

_VALID_CHAR_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_\-]{0,63}$")

PIPELINE_STATES = [
    "created",
    "refs_ingested",
    "master_discovery_done",
    "master_selected",
    "identity_pack_partial",
    "identity_pack_complete",
    "dataset_expanded",
    "scored",
    "reviewed",
    "exported",
    "validated",
]
LEGACY_STATE_ALIASES = {
    "identity_pack_built": "identity_pack_complete",
}

# Stages that require human input before continuing
HUMAN_CHECKPOINTS = {"master_selected", "reviewed"}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}
IGNORED_REF_DIR_NAMES = {".ipynb_checkpoints", "__pycache__"}
IGNORED_REF_FILE_PREFIXES = (".", "~")
IGNORED_REF_FILE_SUFFIXES = (".tmp", ".temp", ".part", ".bak")


class CharacterConfigError(ValueError):
    def __init__(self, path: Path, message: str):
        super().__init__(message)
        self.path = path
        self.message = message


def validate_char_id(char_id: str) -> str:
    """Validate character ID to prevent path traversal."""
    char_id = char_id.strip()
    if not _VALID_CHAR_ID_RE.match(char_id):
        raise ValueError(
            f"Invalid character ID '{char_id}': must be 1-64 alphanumeric characters, "
            "hyphens, or underscores, starting with a letter or digit"
        )
    return char_id


def character_dir(char_id: str) -> Path:
    char_id = validate_char_id(char_id)
    return characters_dir() / char_id


def _excluded_ref_reason(path: Path) -> str:
    for part in path.parts:
        if part in IGNORED_REF_DIR_NAMES:
            return f"ignored_dir:{part}"
        if part.startswith(".") and part not in {".", ".."}:
            return f"hidden_dir:{part}"
    name = path.name
    if any(name.startswith(prefix) for prefix in IGNORED_REF_FILE_PREFIXES):
        return "hidden_file"
    lower_name = name.lower()
    if any(lower_name.endswith(suffix) for suffix in IGNORED_REF_FILE_SUFFIXES):
        return "temp_file"
    if path.suffix.lower() not in IMAGE_SUFFIXES:
        return "non_image_file"
    return ""


def collect_image_files(directory: Path, *, recursive: bool = False) -> tuple[list[Path], list[dict[str, str]]]:
    if not directory.exists():
        return [], []

    included: list[Path] = []
    excluded: list[dict[str, str]] = []

    if recursive:
        for root, dirnames, filenames in os.walk(directory):
            root_path = Path(root)
            kept_dirs: list[str] = []
            for dirname in dirnames:
                candidate_dir = root_path / dirname
                reason = _excluded_ref_reason(candidate_dir)
                if reason:
                    excluded.append({"path": str(candidate_dir), "reason": reason})
                    continue
                kept_dirs.append(dirname)
            dirnames[:] = kept_dirs
            for filename in filenames:
                candidate = root_path / filename
                reason = _excluded_ref_reason(candidate)
                if reason:
                    excluded.append({"path": str(candidate), "reason": reason})
                    continue
                included.append(candidate)
    else:
        for candidate in sorted(directory.iterdir()):
            reason = _excluded_ref_reason(candidate)
            if candidate.is_dir():
                if reason:
                    excluded.append({"path": str(candidate), "reason": reason})
                continue
            if reason:
                excluded.append({"path": str(candidate), "reason": reason})
                continue
            included.append(candidate)

    return sorted(included), excluded


def _image_files(directory: Path) -> list[Path]:
    included, _excluded = collect_image_files(directory, recursive=False)
    return included


def identity_pack_completion_report(
    char_id: str | None = None,
    *,
    cdir: Path | None = None,
    required_views: list[str] | None = None,
) -> dict:
    if cdir is None:
        if not char_id:
            raise ValueError("char_id or cdir is required")
        cdir = character_dir(char_id)

    required = [str(view).strip() for view in (required_views or []) if str(view).strip()]
    if not required:
        required = [
            str(item.get("name")).strip()
            for item in generation_config().get("identity_pack", {}).get("angles", [])
            if str(item.get("name", "")).strip()
        ]
    identity_pack_dir = cdir / "generated" / "identity_pack"
    refs_identity_pack_dir = cdir / "refs" / "identity_pack"
    available_views: dict[str, list[str]] = {}
    incomplete_views: dict[str, str] = {}
    excluded_refs: list[dict[str, str]] = []
    synced_refs, excluded_synced_refs = collect_image_files(refs_identity_pack_dir, recursive=False)
    excluded_refs.extend(excluded_synced_refs)

    if identity_pack_dir.exists():
        for view_dir in sorted(path for path in identity_pack_dir.iterdir() if path.is_dir()):
            images, excluded = collect_image_files(view_dir, recursive=False)
            excluded_refs.extend(excluded)
            progress_path = view_dir / "_progress.json"
            debug = {}
            if progress_path.exists():
                try:
                    progress = yaml.safe_load(progress_path.read_text()) or {}
                    debug = dict((progress.get("job_debug") or {}).get("0") or {})
                except Exception:
                    debug = {}
            if images and bool(debug.get("accepted")):
                available_views[view_dir.name] = [str(path) for path in images]
                continue
            if progress_path.exists():
                if images:
                    incomplete_views[view_dir.name] = "generated image exists but latest accepted output not recorded"
                else:
                    incomplete_views[view_dir.name] = "progress metadata exists but no generated image"

    missing_views = [view for view in required if not available_views.get(view)]
    for view in missing_views:
        if view not in incomplete_views:
            incomplete_views[view] = "missing generated image"

    return {
        "required_views": required,
        "available_views": available_views,
        "missing_views": missing_views,
        "incomplete_views": incomplete_views,
        "excluded_refs": excluded_refs,
        "complete": not missing_views,
        "available_count": sum(len(paths) for paths in available_views.values()),
        "accepted_view_count": len(available_views),
        "synced_ref_count": len(synced_refs),
        "synced_refs": [str(path) for path in synced_refs],
    }


def _infer_pipeline_state(char: dict) -> str:
    cdir = character_dir(char["id"])
    state = LEGACY_STATE_ALIASES.get(str(char.get("pipeline_state") or "created"), str(char.get("pipeline_state") or "created"))

    if (cdir / "dataset" / "manifest.json").exists():
        return "exported"
    if (cdir / "review" / "curation_manifest.json").exists():
        return "reviewed"
    if (cdir / "generated" / "dataset_expansion" / "expansion_manifest.json").exists():
        return "dataset_expanded"

    identity_report = identity_pack_completion_report(cdir=cdir)
    if identity_report["available_views"]:
        return "identity_pack_complete" if identity_report["complete"] else "identity_pack_partial"
    if _image_files(cdir / "refs" / "master_face"):
        return "master_selected"
    if _image_files(cdir / "generated" / "master_face_candidates"):
        return "master_discovery_done"
    if _image_files(cdir / "refs" / "blender_angles"):
        return "refs_ingested"
    return state


def _seed_blender_refs_from_global(dest: Path) -> tuple[int, Path | None]:
    source_dir = global_identity_refs_dir()
    if not source_dir.exists() or not source_dir.is_dir():
        return 0, None

    images = _image_files(source_dir)
    if not images:
        return 0, source_dir

    copied = 0
    for img in images:
        dst = dest / img.name
        if dst.exists():
            continue
        shutil.copy2(img, dst)
        copied += 1
    return copied, source_dir


def init_character(char_id: str, description: str = "", trigger_token: str = "") -> dict:
    cdir = character_dir(char_id)
    if cdir.exists():
        raise FileExistsError(f"Character '{char_id}' already exists at {cdir}")

    subdirs = [
        "refs/blender_angles",
        "refs/master_face",
        "refs/identity_pack",
        "refs/poses",
        "generated/master_face_candidates",
        "generated/identity_pack",
        "generated/dataset_expansion",
        "generated/validation",
        "review/scorecards",
        "dataset/train",
        "dataset/val",
        "logs",
        "manifests",
    ]
    for d in subdirs:
        (cdir / d).mkdir(parents=True, exist_ok=True)
    seeded_refs, seeded_from = _seed_blender_refs_from_global(cdir / "refs" / "blender_angles")

    now = datetime.now(timezone.utc).isoformat()
    inventory = checkpoint_inventory()
    initial_checkpoint = inventory["effective_default"]["name"]
    char = {
        "id": char_id,
        "description": description,
        "trigger_token": trigger_token or char_id.replace("-", "_"),
        "pipeline_state": "refs_ingested" if seeded_refs else "created",
        "checkpoint": initial_checkpoint,
        "negative_prompt": (
            "ugly, deformed, bad anatomy, blurry, low quality, watermark, signature, "
            "doll, toy, porcelain skin, plastic skin, CGI, 3d render, illustration, anime, "
            "digital art, perfect symmetry, airbrushed skin, overly smooth skin, waxy skin, "
            "figurine, mannequin"
        ),
        "positive_prompt_base": (
            f"candid photo, DSLR photo, natural skin texture, realistic pores, subtle asymmetry, {description}"
        ).strip(", "),
        "created_at": now,
        "updated_at": now,
        # Stage 1 discovery controls — edit these to override Stage 1 prompt sampling.
        # This section is Stage 1 ONLY. Stage 2 and Stage 3 ignore it entirely.
        # Lock/rotate/bias model:
        #   locks       — pin a dimension; non-null values are used as-is.
        #   buckets     — allowed: restrict pool; favored: bias without pinning.
        #   vibes       — restrict the flavor descriptor pool and sample count.
        #   randomization — metadata flags; keep stage1_only: true.
        # Leave lists empty or values null to keep current defaults.
        "stage1_discovery": {
            "prompt_controls": {
                "enabled": True,
                "locks": {
                    "age_band": None,
                    "gender_presentation": None,
                },
                "buckets": {
                    "hair_color": {"allowed": [], "favored": []},
                    "hair_shape": {"allowed": [], "favored": []},
                    "expression": {"allowed": [], "favored": []},
                    "lighting": {"allowed": [], "favored": []},
                    "wardrobe": {"allowed": [], "favored": []},
                },
                "vibes": {
                    "allowed": [],
                    "sample_count": 2,
                },
                "randomization": {
                    "use_defaults_for_missing": True,
                    "respect_prompt_limit": True,
                    "stage1_only": True,
                },
            }
        },
    }
    if seeded_refs:
        char["blender_ref_count"] = seeded_refs
        char["blender_refs_source"] = str(seeded_from)
    save_character(char)
    return char


def load_character(char_id: str) -> dict:
    path = character_dir(char_id) / "character.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Character '{char_id}' not found at {path}")
    try:
        with open(path) as f:
            char = yaml.safe_load(f)
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        location = ""
        if mark is not None:
            location = f" (line {mark.line + 1}, column {mark.column + 1})"
        raise CharacterConfigError(path, f"Invalid YAML in {path}{location}: {exc}") from exc
    if not isinstance(char, dict):
        raise CharacterConfigError(path, f"Invalid character file {path}: expected a YAML mapping/object at the document root")
    inferred_state = _infer_pipeline_state(char)
    if inferred_state != char.get("pipeline_state"):
        char["pipeline_state"] = inferred_state
        save_character(char)
    return char


def save_character(char: dict) -> None:
    char["updated_at"] = datetime.now(timezone.utc).isoformat()
    path = character_dir(char["id"]) / "character.yaml"
    with open(path, "w") as f:
        yaml.dump(char, f, default_flow_style=False, sort_keys=False)


def set_state(char: dict, state: str) -> dict:
    state = LEGACY_STATE_ALIASES.get(state, state)
    if state not in PIPELINE_STATES:
        raise ValueError(f"Unknown state: {state}")
    char["pipeline_state"] = state
    save_character(char)
    return char


def list_characters() -> list[str]:
    cdir = characters_dir()
    if not cdir.exists():
        return []
    return sorted(
        d.name for d in cdir.iterdir()
        if d.is_dir() and (d / "character.yaml").exists()
    )


def ingest_refs(char_id: str, refs_path: Path) -> int:
    char = load_character(char_id)
    cdir = character_dir(char_id)
    dest = cdir / "refs" / "blender_angles"
    dest.mkdir(parents=True, exist_ok=True)
    refs_path = refs_path.resolve()
    dest = dest.resolve()

    images = _image_files(refs_path)
    if not images:
        raise ValueError(f"No images found in {refs_path}")

    for img in images:
        src = img.resolve()
        dst = dest / img.name
        if dst.exists() and src.samefile(dst):
            continue
        shutil.copy2(src, dst)

    set_state(char, "refs_ingested")
    return len(images)
