"""Stage 2 identity pack logic.

Phase 2 status: Category B module. Orchestration ownership is in
``src/vfactory/core/stage2_identity.py``. Upstream engine modules (config,
character, comfy, runner, scoring) remain in ``automation.character_factory.*``
as integration boundaries pending Phase 3 migration.

Routing/access helpers have been extracted to ``vfactory.core._helpers`` and
are re-exported from this module for backward compatibility.

Public entry-point: ``run_identity_pack(char_id: str) -> None``
"""
from __future__ import annotations

import json
import os
import random
import re
import shutil
from math import ceil
from pathlib import Path
from typing import Any, Optional

import typer
from rich.console import Console

# Routing/access helpers live in _helpers.py and are re-exported here for
# backward compatibility with importers using `from vfactory.core.stage2_identity import ...`.
from vfactory.core._helpers import (  # noqa: F401
    _as_prompt_list,
    _checkpoint_label,
    _checkpoint_policy,
    _comfy,
    _join_prompt_parts,
    _load_char,
    _pick_prompt_value,
    _project_root,
    _require_comfy,
    _require_scoring_runtime,
    _validate_checkpoint_available,
)

console = Console()

# ── Constants ──────────────────────────────────────────────────────────────

DEFAULT_FACE_VIS_THRESHOLD = 0.18
PROFILE_FACE_VIS_THRESHOLD = 0.03
# Non-frontal Blender renders score low on face-detection metrics because the face
# is partially turned.  Use lower thresholds so valid off-axis Blender refs are not
# rejected at the preflight stage.  CV2-bypass path takes priority when available.
THREE_QUARTER_FACE_VIS_THRESHOLD = 0.06
CHIN_FACE_VIS_THRESHOLD = 0.08
# Angles where Blender renders reliably have low face-visibility scores due to head rotation
NONFRONTAL_POSE_ANGLES = {"left_three_quarter", "right_three_quarter", "chin_up", "chin_down"}
PROFILE_ANGLES = {
    "yaw_minus_75",
    "yaw_minus_90",
    "yaw_plus_75",
    "yaw_plus_90",
    "left_profile",
    "right_profile",
}
EXPRESSION_ANGLES = {"neutral", "serious", "slight_smile"}
IDENTITY_PACK_SIMILARITY_THRESHOLD = 0.35
IDENTITY_PACK_PROFILE_SIMILARITY_THRESHOLD = 0.28
REQUIRED_PROFILE_POSE_ANGLES = {"left_profile", "right_profile"}
PROFILE_YAW_MIN_ABS = 60.0


# ── Stage 2 internal helpers ───────────────────────────────────────────────
# Routing helpers (_comfy, _load_char, _project_root, etc.) have moved to
# core/_helpers.py and are re-exported above. The functions below contain
# Stage 2 business logic and must remain in this module.


def _print_checkpoint_fallback(reason: str, checkpoint_name: str) -> None:
    console.print(
        f"[yellow]Checkpoint routing: {reason}. Falling back to compatibility checkpoint {checkpoint_name}[/yellow]"
    )


def _resolve_checkpoint_for_stage(
    char: dict,
    defaults: dict,
    stage_cfg: dict,
    role: str = "recommended_checkpoint",
) -> str:
    from automation.character_factory.config import resolve_stage_checkpoint

    _ = (char, defaults, stage_cfg, role)
    stage_name = "dataset_expansion"
    if role == "recommended_identity_checkpoint":
        stage_name = "identity_pack"
    if role == "master_discovery_checkpoint":
        stage_name = "master_discovery"
    return str(resolve_stage_checkpoint(stage_name)["checkpoint"])


# ── Contact-sheet helper ──────────────────────────────────────────────────

def _write_contact_sheet(images: list[Path], dest: Path, cols: int = 4) -> Path | None:  # shared helper
    if not images:
        return None

    try:
        from PIL import Image, ImageDraw, ImageFont, ImageOps
    except ImportError:
        console.print("[yellow]Pillow not available; skipping contact sheet generation.[/yellow]")
        return None

    cols = max(1, cols)
    thumb_w = 256
    thumb_h = 256
    label_h = 28
    gutter = 16
    rows = ceil(len(images) / cols)
    sheet_w = cols * thumb_w + (cols + 1) * gutter
    sheet_h = rows * (thumb_h + label_h) + (rows + 1) * gutter
    sheet = Image.new("RGB", (sheet_w, sheet_h), color=(248, 248, 248))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()

    for index, img_path in enumerate(images):
        row = index // cols
        col = index % cols
        x = gutter + col * (thumb_w + gutter)
        y = gutter + row * (thumb_h + label_h + gutter)

        with Image.open(img_path) as img:
            thumb = ImageOps.contain(img.convert("RGB"), (thumb_w, thumb_h))
        thumb_x = x + (thumb_w - thumb.width) // 2
        thumb_y = y + (thumb_h - thumb.height) // 2
        sheet.paste(thumb, (thumb_x, thumb_y))

        label = f"[{index}] {img_path.name}"
        draw.text((x, y + thumb_h + 6), label, fill=(32, 32, 32), font=font)

    dest.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(dest, quality=90)
    return dest


# ── Prompt helpers ─────────────────────────────────────────────────────────
# _as_prompt_list, _pick_prompt_value, _join_prompt_parts are re-exported from
# vfactory.core._helpers (imported at the top of this module).

def _compose_stage_prompt(char: dict, stage_cfg: dict) -> str:
    # IMPORTANT: Stage 2 (identity pack) must NOT include identity tokens
    # (char.description, char.positive_prompt_base) in the positive prompt.
    #
    # Identity must come exclusively from the face reference image. Including
    # identity tokens causes InstantID's ApplyInstantID node to rewrite the
    # conditioning with text-derived identity features, which then fight the
    # face reference when the two disagree. Reference: P3.O5 (2026-04-07
    # eval_middle_man) — description's "Black man" token in positive_prompt_base
    # caused InstantID three-quarter angles to produce a Black man while
    # IPAdapter angles produced the (wrong-gender) woman from the master face,
    # yielding a dataset-poisoning identity pack with two visibly different
    # humans.
    #
    # The previous version explicitly repeated char.description AND
    # char.positive_prompt_base "to anchor identity against adapter drift" —
    # that comment was wrong; the repeat is precisely what caused the drift.
    parts = [
        _pick_prompt_value(stage_cfg.get("capture_styles")),
    ]
    parts.extend(_as_prompt_list(stage_cfg.get("prompt_tags")))
    return _join_prompt_parts(parts)


def _compose_stage_negative_prompt(char: dict, stage_cfg: dict) -> str:
    parts = [
        char.get("negative_prompt", "ugly, deformed"),
        _join_prompt_parts(_as_prompt_list(stage_cfg.get("negative_prompt_additions"))),
    ]
    return _join_prompt_parts(parts)


# _checkpoint_label is re-exported from vfactory.core._helpers (imported at top).


# ── Blender reference helpers ─────────────────────────────────────────────

def _blender_ref_images(cdir: Path) -> tuple[list[Path], str]:
    from automation.character_factory.config import global_identity_refs_dir
    from automation.character_factory.character import collect_image_files

    local_refs, _excluded_local = collect_image_files(cdir / "refs" / "blender_angles", recursive=False)
    if local_refs:
        return local_refs, "character"

    global_dir = global_identity_refs_dir()
    if not global_dir.exists():
        return [], "missing"

    global_refs, _excluded_global = collect_image_files(global_dir, recursive=False)
    if global_refs:
        return global_refs, "global"
    return [], "missing"


def _normalize_ref_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()


def _signed_angle_from_name(stem: str, axis: str) -> Optional[int]:
    normalized = stem.lower().replace("-", "_")
    match = re.search(rf"{axis}_(plus|minus)_([0-9]+)", normalized)
    if match:
        sign = 1 if match.group(1) == "plus" else -1
        return sign * int(match.group(2))

    match = re.search(rf"{axis}_([0-9]+)", normalized)
    if match:
        return int(match.group(1))
    return None


def _match_numeric_blender_angle(ref_path: Path) -> tuple[Optional[str], list[str], str]:
    stem = ref_path.stem.lower()
    yaw = _signed_angle_from_name(stem, "yaw")
    pitch = _signed_angle_from_name(stem, "pitch")

    if yaw is not None:
        if yaw <= -75:
            return "left_profile", ["yaw_minus_75", "yaw_minus_90"], ""
        if yaw >= 75:
            return "right_profile", ["yaw_plus_75", "yaw_plus_90"], ""
        if yaw <= -20:
            return "left_three_quarter", ["yaw_minus_15", "yaw_minus_30", "yaw_minus_45", "yaw_minus_60"], ""
        if yaw >= 20:
            return "right_three_quarter", ["yaw_plus_15", "yaw_plus_30", "yaw_plus_45", "yaw_plus_60"], ""
        return "front", ["yaw_0", "yaw_minus_15", "yaw_plus_15"], ""

    if pitch is not None:
        if pitch <= -15:
            return "chin_down", ["pitch_minus_10", "pitch_minus_20"], ""
        if pitch >= 15:
            return "chin_up", ["pitch_plus_10", "pitch_plus_20"], ""
        return "front", ["pitch_0"], ""

    return None, [], "filename did not use supported yaw_/pitch_ naming"


def _pattern_matches_ref(ref_path: Path, pattern: str) -> bool:
    stem = _normalize_ref_name(ref_path.stem)
    candidate = _normalize_ref_name(pattern)
    if not candidate:
        return False
    if candidate in stem:
        return True
    stem_tokens = set(stem.split())
    pattern_tokens = candidate.split()
    return bool(pattern_tokens) and all(token in stem_tokens for token in pattern_tokens)


def _match_blender_ref_angle(ref_path: Path, angles: list[dict]) -> tuple[Optional[str], list[str], str]:
    numeric_angle, numeric_patterns, numeric_reason = _match_numeric_blender_angle(ref_path)
    if numeric_angle:
        return numeric_angle, numeric_patterns, ""

    matches: list[tuple[str, list[str]]] = []
    for angle in angles:
        patterns = [str(item).strip() for item in angle.get("blender_ref_patterns", []) if str(item).strip()]
        if not patterns:
            patterns = [angle.get("name", "")]
        if any(_pattern_matches_ref(ref_path, pattern) for pattern in patterns):
            matches.append((angle.get("name", ""), patterns))

    if not matches:
        return None, [], numeric_reason or "filename did not match any supported angle pattern"
    if len(matches) > 1:
        angle_names = ", ".join(name for name, _ in matches)
        return None, [], f"filename matched multiple angle patterns ({angle_names})"
    angle_name, patterns = matches[0]
    return angle_name, patterns, ""


# ── Reference validation ──────────────────────────────────────────────────

def _validate_reference_image(path: Path, min_face_visibility: float = 0.12) -> dict:
    from automation.character_factory.scoring import invalid_generation_reason, score_image

    report = {
        "path": path,
        "exists": path.exists(),
        "valid": False,
        "reason": "",
        "face_visibility_score": 0.0,
    }
    if not path.exists():
        report["reason"] = "file missing"
        return report

    invalid_reason = invalid_generation_reason(path)
    if invalid_reason is not None:
        report["reason"] = f"invalid_generation:{invalid_reason}"
        return report

    metrics = score_image(path)
    report["face_visibility_score"] = float(metrics.get("face_visibility_score", 0.0))
    if report["face_visibility_score"] < min_face_visibility:
        report["reason"] = f"face_visibility_score<{min_face_visibility:.2f}"
        return report

    report["valid"] = True
    return report


def _is_strong_profile_pose_ref(ref_path: Path, matched_angle: Optional[str]) -> bool:
    stem = ref_path.stem.lower().replace("-", "_")
    if matched_angle == "left_profile":
        return any(token in stem for token in ("yaw_minus_75", "yaw_minus_85", "yaw_minus_90", "left_profile"))
    if matched_angle == "right_profile":
        return any(token in stem for token in ("yaw_plus_75", "yaw_plus_85", "yaw_plus_90", "right_profile"))
    return False


def _validate_blender_reference_image(
    path: Path,
    *,
    matched_angle: Optional[str],
    min_face_visibility: float,
) -> dict:
    from automation.character_factory.runner import is_blender_ref

    # Apply CV2 preflight bypass for any off-axis Blender ref: profile, three-quarter, and chin.
    # Blender renders at these angles produce low face-detection scores (the face is partially
    # turned), but the geometry is correct for pose conditioning.  We accept them if they
    # decode cleanly and meet a minimum pixel size, instead of relying on face-visibility scoring.
    _is_nonfrontal = matched_angle in NONFRONTAL_POSE_ANGLES
    if matched_angle and is_blender_ref(path) and (
        _is_strong_profile_pose_ref(path, matched_angle) or _is_nonfrontal
    ):
        from automation.character_factory.scoring import CV2_AVAILABLE, invalid_generation_reason

        report = {
            "path": path,
            "exists": path.exists(),
            "valid": False,
            "reason": "",
            "face_visibility_score": 0.0,
            "profile_preflight_override_used": False,
        }
        if not path.exists():
            report["reason"] = "file missing"
            return report
        invalid_reason = invalid_generation_reason(path)
        if invalid_reason is not None:
            report["reason"] = f"invalid_generation:{invalid_reason}"
            return report
        if not CV2_AVAILABLE:
            report["reason"] = "cv2_unavailable"
            return report

        import cv2

        img = cv2.imread(str(path))
        if img is None or img.size == 0:
            report["reason"] = "decode_failed"
            return report
        height, width = img.shape[:2]
        if width < 128 or height < 128:
            report["reason"] = "image_too_small"
            return report

        report["valid"] = True
        report["profile_preflight_override_used"] = True
        return report

    report = _validate_reference_image(path, min_face_visibility=min_face_visibility)
    report["profile_preflight_override_used"] = False

    # Second-chance CV2 path for any off-axis Blender ref that failed on face-visibility score.
    # (Normally these refs enter the CV2-bypass branch above; this is a defensive fallback for
    # edge cases where is_blender_ref() returned False for a legitimate off-axis ref.)
    if not matched_angle or not (
        _is_strong_profile_pose_ref(path, matched_angle) or matched_angle in NONFRONTAL_POSE_ANGLES
    ):
        return report

    if report["valid"]:
        return report

    if not str(report.get("reason", "")).startswith("face_visibility_score<"):
        return report

    from automation.character_factory.scoring import CV2_AVAILABLE
    if not CV2_AVAILABLE:
        return report

    import cv2

    img = cv2.imread(str(path))
    if img is None or img.size == 0:
        return report
    height, width = img.shape[:2]
    if width < 128 or height < 128:
        report["reason"] = "image_too_small"
        return report

    report["valid"] = True
    report["reason"] = ""
    report["profile_preflight_override_used"] = True
    return report


# ── Identity pack helpers ─────────────────────────────────────────────────

def _identity_pack_similarity_threshold(angle_name: str) -> float:
    return (
        IDENTITY_PACK_PROFILE_SIMILARITY_THRESHOLD
        if angle_name in PROFILE_ANGLES
        else IDENTITY_PACK_SIMILARITY_THRESHOLD
    )


def _description_mentions_glasses(char: dict) -> bool:
    """Return True if the character description or positive_prompt_base
    mentions eyewear. Used by Stage 2 to conditionally include the
    'same glasses' directive only for characters that actually have them.
    See P3.O8 (2026-04-08) for the spontaneous-glasses-on-older-faces bug.
    """
    source = " ".join(
        str(char.get(field) or "")
        for field in ("description", "positive_prompt_base")
    ).lower()
    return any(tok in source for tok in ("glasses", "spectacles", "eyeglasses", "eyewear"))


def _identity_stage_prompt_constraints(char: dict) -> str:
    parts = [
        "unretouched photograph",
        "documentary portrait",
        "same person as reference",
        "identical hair color and style as reference",
        "same eye color as reference",
        "tight headshot",
        "upper shoulders only",
        "hands out of frame",
        "no gesture",
        "no props",
        "no face touching",
        "no occlusion of glasses or jawline",
        "neutral expression or very slight expression only",
    ]
    # Only assert "same glasses" when the character has glasses. Hardcoding
    # it for every character caused older portraits to gain glasses
    # spontaneously because SDXL's training distribution for older faces
    # heavily features glasses (P3.O8 — 2026-04-08).
    if _description_mentions_glasses(char):
        parts.append("same glasses")
    parts.extend([
        "consistent framing",
        "available light",
        "mixed ambient",
    ])
    return _join_prompt_parts(parts)


def _identity_stage_negative_prompt_constraints() -> str:
    return _join_prompt_parts([
        "different person",
        "changed hair color",
        "blonde hair",
        "dyed hair",
        "hair color change",
        "hands",
        "fingers",
        "gesture",
        "face touching",
        "hand on glasses",
        "props",
        "occluded glasses",
        "occluded jawline",
        "wide crop",
        "torso",
        "half body",
        "waist up",
    ])


def _identity_stage_pose_prompt(angle_name: str) -> str:
    if angle_name == "left_profile":
        return "true left side profile, face turned fully to the left, clear side silhouette, strong left facing profile, approximately 85 to 90 degree head yaw, not frontal, not three quarter view"
    if angle_name == "right_profile":
        return "true right side profile, face turned fully to the right, clear side silhouette, strong right facing profile, approximately 85 to 90 degree head yaw, not frontal, not three quarter view"
    if angle_name == "left_three_quarter":
        return "clear left three quarter view, head turned left around 30 to 45 degrees, not frontal, not profile"
    if angle_name == "right_three_quarter":
        return "clear right three quarter view, head turned right around 30 to 45 degrees, not frontal, not profile"
    if angle_name == "chin_up":
        return "head tilted upward, chin raised, looking slightly upward, face remains mostly forward, no left turn, no right turn, yaw limited, eyes still visible"
    if angle_name == "chin_down":
        return "head tilted downward, looking slightly downward, face remains mostly forward, no left turn, no right turn, yaw limited, eyes still visible"
    if angle_name in EXPRESSION_ANGLES:
        return "looking directly at camera, head straight, no head turn, near frontal orientation, symmetrical face orientation, straight on portrait"
    if angle_name == "front":
        return "true frontal head pose, looking directly at camera, face square to camera, head straight, no head turn, symmetrical frontal face, tight identity headshot"
    return ""


def _identity_stage_pose_negative_prompt(angle_name: str) -> str:
    if angle_name == "left_profile":
        return "three quarter view, partial profile, frontal view, right facing profile, facing camera"
    if angle_name == "right_profile":
        return "three quarter view, partial profile, frontal view, left facing profile, facing camera"
    if angle_name == "left_three_quarter":
        return "frontal view, profile view, right facing view, turned too far to profile"
    if angle_name == "right_three_quarter":
        return "frontal view, profile view, left facing view, turned too far to profile"
    if angle_name == "chin_up":
        return "side turned head, strong yaw, profile view, chin down, left turn, right turn"
    if angle_name == "chin_down":
        return "side turned head, strong yaw, profile view, chin up, left turn, right turn"
    if angle_name in EXPRESSION_ANGLES or angle_name == "front":
        return "three quarter view, partial profile, profile view, turned head, looking away from camera, asymmetric face presentation"
    return ""


def _pose_source_priority(angle_name: str, ref_path: Path) -> tuple[int, str]:
    stem = ref_path.stem.lower().replace("-", "_")

    if angle_name == "front" or angle_name in EXPRESSION_ANGLES:
        if "yaw_0" in stem:
            return 0, "yaw_0"
        if any(token in stem for token in ("front", "frontal", "straight_on")):
            return 1, "explicit_front"
        if "pitch_0" in stem:
            return 2, "pitch_0"
        if any(token in stem for token in ("yaw_minus_15", "yaw_plus_15")):
            return 3, "near_frontal_yaw"
        if any(token in stem for token in ("pitch_minus_10", "pitch_plus_10")):
            return 4, "pitch_fallback"
        return 5, "generic_front"

    if angle_name == "left_three_quarter":
        if "yaw_minus_30" in stem:
            return 0, "yaw_minus_30"
        if "yaw_minus_45" in stem:
            return 1, "yaw_minus_45"
        if "left_three_quarter" in stem:
            return 2, "explicit_left_three_quarter"
        if "yaw_minus_60" in stem:
            return 3, "steep_left_three_quarter"
        return 6, "generic_left_three_quarter"

    if angle_name == "right_three_quarter":
        if "yaw_plus_30" in stem:
            return 0, "yaw_plus_30"
        if "yaw_plus_45" in stem:
            return 1, "yaw_plus_45"
        if "right_three_quarter" in stem:
            return 2, "explicit_right_three_quarter"
        if "yaw_plus_60" in stem:
            return 3, "steep_right_three_quarter"
        return 6, "generic_right_three_quarter"

    if angle_name == "chin_up":
        if "pitch_plus_20" in stem:
            return 0, "pitch_plus_20"
        if "pitch_plus_10" in stem:
            return 1, "pitch_plus_10"
        if "chin_up" in stem:
            return 2, "explicit_chin_up"
        if "pitch_plus_30" in stem:
            return 3, "pitch_plus_30"
        return 6, "generic_chin_up"

    if angle_name == "chin_down":
        if "pitch_minus_20" in stem:
            return 0, "pitch_minus_20"
        if "pitch_minus_10" in stem:
            return 1, "pitch_minus_10"
        if "chin_down" in stem:
            return 2, "explicit_chin_down"
        if "pitch_minus_30" in stem:
            return 3, "pitch_minus_30"
        return 6, "generic_chin_down"

    if angle_name == "left_profile":
        if "yaw_minus_75" in stem:
            return 0, "yaw_minus_75"
        if "yaw_minus_90" in stem:
            return 1, "yaw_minus_90"
        if any(token in stem for token in ("yaw_minus_85", "left_profile")):
            return 2, "true_profile"
        return 4, "weak_profile"

    if angle_name == "right_profile":
        if "yaw_plus_75" in stem:
            return 0, "yaw_plus_75"
        if "yaw_plus_90" in stem:
            return 1, "yaw_plus_90"
        if any(token in stem for token in ("yaw_plus_85", "right_profile")):
            return 2, "true_profile"
        return 4, "weak_profile"

    return 1, "matched_pose"


def _pose_source_angle(ref_path: Path) -> str:
    stem = ref_path.stem.lower().replace("-", "_")
    yaw = _signed_angle_from_name(stem, "yaw")
    if yaw is not None:
        sign = "plus" if yaw >= 0 else "minus"
        return f"yaw_{sign}_{abs(yaw)}"
    pitch = _signed_angle_from_name(stem, "pitch")
    if pitch is not None:
        sign = "plus" if pitch >= 0 else "minus"
        return f"pitch_{sign}_{abs(pitch)}"
    if "left_profile" in stem:
        return "left_profile"
    if "right_profile" in stem:
        return "right_profile"
    return stem


def _profile_min_abs_yaw(stage_cfg: dict) -> float:
    env_value = os.environ.get("CHARACTER_FACTORY_PROFILE_MIN_ABS_YAW", "").strip()
    raw_value = env_value or stage_cfg.get("profile_min_abs_yaw_deg", PROFILE_YAW_MIN_ABS)
    try:
        value = float(raw_value)
    except (TypeError, ValueError):
        value = PROFILE_YAW_MIN_ABS
    return max(50.0, min(80.0, value))


def _profile_angle_is_valid(angle_name: str, yaw_estimate: Optional[float], profile_min_abs_yaw: float = PROFILE_YAW_MIN_ABS) -> bool:
    if angle_name == "left_profile":
        return yaw_estimate is not None and yaw_estimate <= -profile_min_abs_yaw
    if angle_name == "right_profile":
        return yaw_estimate is not None and yaw_estimate >= profile_min_abs_yaw
    return True


def _expected_yaw_sign(angle_name: str) -> str:
    if angle_name in {"left_three_quarter", "left_profile"}:
        return "negative"
    if angle_name in {"right_three_quarter", "right_profile"}:
        return "positive"
    if angle_name == "front" or angle_name in EXPRESSION_ANGLES or angle_name in {"chin_up", "chin_down"}:
        return "center"
    return "any"


def _observed_yaw_sign(yaw_estimate: Optional[float]) -> str:
    if yaw_estimate is None:
        return "unknown"
    if yaw_estimate <= -3.0:
        return "negative"
    if yaw_estimate >= 3.0:
        return "positive"
    return "center"


def _validation_angle_family(angle_name: str) -> str:
    if angle_name == "front":
        return "front"
    if angle_name in EXPRESSION_ANGLES:
        return "expression"
    if angle_name in {"left_three_quarter", "right_three_quarter"}:
        return "three_quarter"
    if angle_name in {"chin_up", "chin_down"}:
        return "chin"
    if angle_name in REQUIRED_PROFILE_POSE_ANGLES:
        return "profile"
    return "front"


def _identity_angle_family(angle_name: str) -> str:
    if angle_name in {"left_three_quarter", "right_three_quarter"}:
        return "three_quarter"
    if angle_name in REQUIRED_PROFILE_POSE_ANGLES:
        return "profile"
    return "frontal_expression"


def _identity_family_prompt_guidance(angle_family: str) -> str:
    if angle_family == "three_quarter":
        return "preserve the exact left or right head turn from the pose reference, maintain clear directional yaw"
    if angle_family == "profile":
        return "preserve the exact side silhouette from the pose reference, maintain strong directional yaw"
    return "preserve the frontal head orientation from the reference"


def _identity_family_negative_guidance(angle_family: str) -> str:
    if angle_family == "three_quarter":
        return "frontal fallback, opposite turn, weak yaw, near frontal head pose"
    if angle_family == "profile":
        return "frontal fallback, weak yaw, partial profile, opposite side profile"
    return "side turned head, strong yaw, profile fallback"


def _identity_pack_backend_label(policy: dict) -> str:
    return str(policy.get("backend") or "current_sdxl")


def _identity_family_policies(stage_cfg: dict) -> dict[str, dict]:
    defaults = {
        "frontal_expression": {
            "backend": "current_sdxl",
            "adapter_source": "master",
            "allow_synthetic_adapter_source": False,
            "identity_weight_scale": 1.0,
            "ipadapter_lora_strength_scale": 1.0,
            "cfg_bonus": 0.35,
            "steps_bonus": 2,
            "retry_cfg_bonus": 0.8,
            "retry_steps_bonus": 4,
            "prompt_variant": "frontal_locked",
            "retry_pose_strength": "frontal_locked",
        },
        "three_quarter": {
            "backend": "instantid_sdxl",
            "adapter_source": "master",
            "allow_synthetic_adapter_source": False,
            "identity_weight_scale": 0.95,
            "ipadapter_lora_strength_scale": 1.10,
            "cfg_bonus": 0.75,
            "steps_bonus": 6,
            "retry_cfg_bonus": 1.2,
            "retry_steps_bonus": 6,
            "prompt_variant": "three_quarter_directional",
            "retry_pose_strength": "three_quarter_strong",
        },
        "profile": {
            "backend": "instantid_sdxl",
            "adapter_source": "master",
            "allow_synthetic_adapter_source": False,
            "identity_weight_scale": 0.92,
            "ipadapter_lora_strength_scale": 1.15,
            "cfg_bonus": 1.2,
            "steps_bonus": 10,
            "retry_cfg_bonus": 1.5,
            "retry_steps_bonus": 8,
            "prompt_variant": "profile_directional",
            "retry_pose_strength": "profile_max",
        },
    }
    configured = dict(stage_cfg.get("angle_family_policies") or {})
    merged: dict[str, dict] = {}
    for family_name, policy in defaults.items():
        merged[family_name] = {**policy, **dict(configured.get(family_name) or {})}
    return merged


def _identity_retry_params(
    angle_name: str,
    *,
    positive_prompt: str,
    negative_prompt: str,
    cfg_scale: float,
) -> dict:
    retry_positive = _join_prompt_parts([
        positive_prompt,
        "very tight headshot",
        "face dominant in frame",
        "minimal shoulders",
        "no torso visible",
        "camera closer to face",
        "passport style composition",
        "centered face",
        "symmetrical head placement",
        "minimal background",
    ])
    retry_negative = _join_prompt_parts([
        negative_prompt,
        "wide crop",
        "loose framing",
        "torso visible",
        "fashion portrait",
        "editorial crop",
        "off center face",
        "extra background",
        "small face in frame",
    ])
    retry_cfg_scale = round(float(cfg_scale) + (0.6 if angle_name in REQUIRED_PROFILE_POSE_ANGLES else 0.4), 2)
    return {
        "positive_prompt": retry_positive,
        "negative_prompt": retry_negative,
        "cfg_scale": retry_cfg_scale,
    }


def _identity_angle_retry_params(
    angle_name: str,
    *,
    positive_prompt: str,
    negative_prompt: str,
    cfg_scale: float,
    steps: int,
    family_policy: Optional[dict] = None,
) -> dict:
    family_policy = dict(family_policy or {})
    if angle_name == "front":
        retry_positive = _join_prompt_parts([
            positive_prompt,
            "looking directly at camera",
            "head perfectly straight",
            "face square to camera",
            "no head turn",
            "symmetrical frontal face",
            "tight identity headshot",
        ])
        retry_negative = _join_prompt_parts([
            negative_prompt,
            "three quarter view",
            "profile view",
            "turned head",
            "looking away from camera",
            "asymmetric face",
        ])
        return {
            "positive_prompt": retry_positive,
            "negative_prompt": retry_negative,
            "cfg_scale": round(float(cfg_scale) + float(family_policy.get("retry_cfg_bonus", 1.0)), 2),
            "steps": int(steps) + int(family_policy.get("retry_steps_bonus", 5)),
        }
    if angle_name in EXPRESSION_ANGLES:
        retry_positive = _join_prompt_parts([
            positive_prompt,
            "looking directly at camera",
            "head perfectly straight",
            "no head turn",
            "near frontal orientation",
            "symmetric face presentation",
            "straight on headshot",
        ])
        retry_negative = _join_prompt_parts([
            negative_prompt,
            "three quarter view",
            "profile view",
            "turned head",
            "looking away from camera",
            "asymmetric face",
        ])
        return {
            "positive_prompt": retry_positive,
            "negative_prompt": retry_negative,
            "cfg_scale": round(float(cfg_scale) + float(family_policy.get("retry_cfg_bonus", 0.8)), 2),
            "steps": int(steps) + int(family_policy.get("retry_steps_bonus", 4)),
        }
    if angle_name == "left_three_quarter":
        return {
            "positive_prompt": _join_prompt_parts([
                positive_prompt,
                "clear left three quarter view",
                "not frontal",
                "not profile",
                "consistent left facing orientation",
            ]),
            "negative_prompt": _join_prompt_parts([
                negative_prompt,
                "frontal view",
                "profile view",
                "right facing view",
            ]),
            "cfg_scale": round(float(cfg_scale) + float(family_policy.get("retry_cfg_bonus", 1.0)), 2),
            "steps": int(steps) + int(family_policy.get("retry_steps_bonus", 5)),
        }
    if angle_name == "right_three_quarter":
        return {
            "positive_prompt": _join_prompt_parts([
                positive_prompt,
                "clear right three quarter view",
                "not frontal",
                "not profile",
                "consistent right facing orientation",
            ]),
            "negative_prompt": _join_prompt_parts([
                negative_prompt,
                "frontal view",
                "profile view",
                "left facing view",
            ]),
            "cfg_scale": round(float(cfg_scale) + float(family_policy.get("retry_cfg_bonus", 1.0)), 2),
            "steps": int(steps) + int(family_policy.get("retry_steps_bonus", 5)),
        }
    if angle_name in REQUIRED_PROFILE_POSE_ANGLES:
        direction_phrase = "left" if angle_name == "left_profile" else "right"
        return {
            "positive_prompt": _join_prompt_parts([
                positive_prompt,
                "true side profile",
                "face turned fully to the side",
                "clear silhouette",
                f"strong {direction_phrase} facing profile",
                "not three quarter",
                "not frontal",
            ]),
            "negative_prompt": _join_prompt_parts([
                negative_prompt,
                "three quarter view",
                "frontal view",
                "partial profile",
                f"{'right' if angle_name == 'left_profile' else 'left'} facing profile",
            ]),
            "cfg_scale": round(float(cfg_scale) + float(family_policy.get("retry_cfg_bonus", 1.25)), 2),
            "steps": int(steps) + int(family_policy.get("retry_steps_bonus", 7)),
        }
    if angle_name == "chin_up":
        return {
            "positive_prompt": _join_prompt_parts([
                positive_prompt,
                "head tilted upward",
                "chin raised",
                "looking slightly upward",
                "face remains mostly forward",
                "no left turn",
                "no right turn",
                "yaw limited",
                "near frontal orientation",
            ]),
            "negative_prompt": _join_prompt_parts([
                negative_prompt,
                "side turned head",
                "strong yaw",
                "chin down",
                "left turn",
                "right turn",
            ]),
            "cfg_scale": round(float(cfg_scale) + float(family_policy.get("retry_cfg_bonus", 0.8)), 2),
            "steps": int(steps) + int(family_policy.get("retry_steps_bonus", 4)),
        }
    if angle_name == "chin_down":
        return {
            "positive_prompt": _join_prompt_parts([
                positive_prompt,
                "head tilted downward",
                "looking slightly downward",
                "face remains mostly forward",
                "no left turn",
                "no right turn",
                "yaw limited",
                "near frontal orientation",
            ]),
            "negative_prompt": _join_prompt_parts([
                negative_prompt,
                "side turned head",
                "strong yaw",
                "chin up",
                "left turn",
                "right turn",
            ]),
            "cfg_scale": round(float(cfg_scale) + float(family_policy.get("retry_cfg_bonus", 0.8)), 2),
            "steps": int(steps) + int(family_policy.get("retry_steps_bonus", 4)),
        }
    return _identity_retry_params(
        angle_name,
        positive_prompt=positive_prompt,
        negative_prompt=negative_prompt,
        cfg_scale=cfg_scale,
    )


def _profile_framing_retry_params(
    angle_name: str,
    *,
    positive_prompt: str,
    negative_prompt: str,
    cfg_scale: float,
    steps: int,
    family_policy: Optional[dict] = None,
) -> dict:
    family_policy = dict(family_policy or {})
    direction_phrase = "left" if angle_name == "left_profile" else "right"
    return {
        "positive_prompt": _join_prompt_parts([
            positive_prompt,
            "extreme close-up profile headshot",
            "face fills most of the frame",
            "profile face fully inside frame",
            "camera very close to face",
            "head and neck only",
            "no shoulders",
            "no torso",
            "minimal background",
            f"clear {direction_phrase} facing side profile",
        ]),
        "negative_prompt": _join_prompt_parts([
            negative_prompt,
            "small face in frame",
            "off center face",
            "cropped out face",
            "extra background",
            "torso visible",
            "shoulders visible",
            "half body",
            "waist up",
            "far away subject",
            "full body",
            "wide shot",
        ]),
        "cfg_scale": round(float(cfg_scale) + max(1.0, float(family_policy.get("retry_cfg_bonus", 1.5))), 2),
        "steps": int(steps) + max(6, int(family_policy.get("retry_steps_bonus", 8))),
    }


def _identity_pack_debug_crop_warnings_enabled(stage_cfg: dict) -> bool:
    env_value = os.environ.get("CHARACTER_FACTORY_DEBUG_CROP_WARNINGS", "").strip().lower()
    if env_value in {"1", "true", "yes", "on"}:
        return True
    return bool(stage_cfg.get("debug_crop_warnings", False))


def _front_yaw_tolerance(stage_cfg: dict) -> float:
    env_value = os.environ.get("CHARACTER_FACTORY_DEBUG_FRONT_YAW_TOLERANCE", "").strip()
    raw_value = env_value or stage_cfg.get("front_yaw_tolerance_deg", 8.0)
    try:
        tolerance = float(raw_value)
    except (TypeError, ValueError):
        tolerance = 8.0
    return max(6.0, min(10.0, tolerance))


def _retry_pose_strength(angle_name: str, family_policy: Optional[dict] = None) -> str:
    if family_policy and family_policy.get("retry_pose_strength"):
        return str(family_policy["retry_pose_strength"])
    if angle_name == "front":
        return "front_strict"
    if angle_name in REQUIRED_PROFILE_POSE_ANGLES:
        return "profile_max"
    if angle_name == "chin_up":
        return "chin_up_locked"
    if angle_name == "chin_down":
        return "chin_down_locked"
    return ""


def _retry_prompt_variant(angle_name: str, family_policy: Optional[dict] = None) -> str:
    if family_policy and family_policy.get("prompt_variant"):
        return str(family_policy["prompt_variant"])
    if angle_name == "front":
        return "front_strict_frontal"
    if angle_name == "left_profile":
        return "left_profile_directional"
    if angle_name == "right_profile":
        return "right_profile_directional"
    if angle_name == "chin_up":
        return "chin_up_frontal"
    if angle_name == "chin_down":
        return "chin_down_frontal"
    return ""


def _expression_yaw_tolerance(stage_cfg: dict) -> float:
    env_value = os.environ.get("CHARACTER_FACTORY_DEBUG_EXPRESSION_YAW_TOLERANCE", "").strip()
    raw_value = env_value or stage_cfg.get("expression_yaw_tolerance_deg", 10.0)
    try:
        tolerance = float(raw_value)
    except (TypeError, ValueError):
        tolerance = 10.0
    return max(8.0, min(12.0, tolerance))


def _angle_is_valid(
    angle_name: str,
    yaw_estimate: Optional[float],
    pitch_estimate: Optional[float],
    expression_yaw_tolerance: float,
    front_yaw_tolerance: float,
    profile_min_abs_yaw: float,
) -> bool:
    if angle_name == "front":
        return yaw_estimate is not None and abs(yaw_estimate) <= front_yaw_tolerance
    if angle_name in EXPRESSION_ANGLES:
        return yaw_estimate is not None and abs(yaw_estimate) <= expression_yaw_tolerance
    if angle_name == "left_three_quarter":
        return yaw_estimate is not None and -45.0 <= yaw_estimate <= -18.0
    if angle_name == "right_three_quarter":
        return yaw_estimate is not None and 18.0 <= yaw_estimate <= 45.0
    if angle_name == "chin_up":
        yaw_ok = yaw_estimate is not None and abs(yaw_estimate) <= 10.0
        if pitch_estimate is None:
            return yaw_ok
        return yaw_ok and pitch_estimate >= 8.0
    if angle_name == "chin_down":
        yaw_ok = yaw_estimate is not None and abs(yaw_estimate) <= 10.0
        if pitch_estimate is None:
            return yaw_ok
        return yaw_ok and pitch_estimate <= -8.0
    if angle_name in REQUIRED_PROFILE_POSE_ANGLES:
        return _profile_angle_is_valid(angle_name, yaw_estimate, profile_min_abs_yaw=profile_min_abs_yaw)
    return True


def _profile_detector_fallback_allowed(
    *,
    angle_name: str,
    reject_reason: str,
    head_yaw_estimate: Optional[float],
    directional_match_valid: bool,
    profile_angle_valid: bool,
    similarity: Optional[float],
    threshold: float,
    hand_detected: bool,
    profile_min_abs_yaw: float,
) -> tuple[bool, str]:
    if angle_name not in REQUIRED_PROFILE_POSE_ANGLES:
        return False, ""
    detector_reasons = {"face_not_detected", "face_too_small"}
    reject_parts = {part for part in str(reject_reason or "").split(",") if part}
    if not reject_parts or not reject_parts.issubset(detector_reasons):
        return False, "non_detector_failure"
    if hand_detected:
        return False, "hand_detected"
    if not directional_match_valid:
        return False, "directional_match_invalid"
    if not profile_angle_valid:
        return False, "profile_angle_invalid"
    if head_yaw_estimate is None or abs(float(head_yaw_estimate)) < float(profile_min_abs_yaw):
        return False, "profile_yaw_below_threshold"
    if similarity is None or float(similarity) < float(threshold):
        return False, "identity_similarity_below_threshold"
    return True, "profile_detector_fallback"


def _directional_match_valid(
    angle_name: str,
    yaw_estimate: Optional[float],
    expression_yaw_tolerance: float,
    front_yaw_tolerance: float,
) -> bool:
    expected_sign = _expected_yaw_sign(angle_name)
    if expected_sign == "negative":
        return yaw_estimate is not None and yaw_estimate < 0.0
    if expected_sign == "positive":
        return yaw_estimate is not None and yaw_estimate > 0.0
    if expected_sign == "center":
        limit = 10.0
        if angle_name == "front":
            limit = front_yaw_tolerance
        if angle_name in EXPRESSION_ANGLES:
            limit = expression_yaw_tolerance
        if angle_name in {"chin_up", "chin_down"}:
            limit = 10.0
        return yaw_estimate is not None and abs(yaw_estimate) <= limit
    return True


def _select_identity_pose_source(
    angle_name: str,
    matched_refs: list[Path],
    selected_master_image: Path,
    angle_reports: list[dict],
    blender_reports: list[dict],
) -> dict:
    ranked_refs = sorted(
        matched_refs,
        key=lambda ref_path: (_pose_source_priority(angle_name, ref_path)[0], ref_path.name.lower()),
    )
    required_pose_match = angle_name in REQUIRED_PROFILE_POSE_ANGLES

    if ranked_refs:
        pose_source_image = ranked_refs[0]
        priority, pose_reason = _pose_source_priority(angle_name, pose_source_image)
        used_pose_fallback = (angle_name == "front" or angle_name in EXPRESSION_ANGLES) and priority >= 2
        pose_match_confident = priority <= 1
        if required_pose_match and priority > 0:
            return {
                "pose_source_image": pose_source_image,
                "pose_source_type": "matched_blender_ref",
                "fallback_reason": f"profile candidate rejected: {pose_reason}",
                "required_pose_match": required_pose_match,
                "used_pose_fallback": False,
                "pose_match_confident": False,
                "reject_before_generation": True,
                "reject_reason": f"missing_required_profile_pose:weak_profile_match:{pose_source_image.name}",
            }
        return {
            "pose_source_image": pose_source_image,
            "pose_source_type": "matched_blender_ref",
            "fallback_reason": "" if not used_pose_fallback else f"front used {pose_reason}",
            "required_pose_match": required_pose_match,
            "used_pose_fallback": used_pose_fallback,
            "pose_match_confident": pose_match_confident,
            "reject_before_generation": False,
            "reject_reason": "",
        }

    if angle_reports:
        details = ", ".join(f"{report['path'].name} ({report['reason']})" for report in angle_reports)
        fallback_reason = f"matched Blender refs failed preflight: {details}"
    elif blender_reports:
        fallback_reason = "no Blender filename matched the expected angle patterns"
    else:
        fallback_reason = "no Blender refs available"

    reject_reason = ""
    if required_pose_match:
        reject_reason = f"missing_required_profile_pose:{fallback_reason}"

    return {
        "pose_source_image": selected_master_image,
        "pose_source_type": "missing_required_pose" if required_pose_match else "master_fallback",
        "fallback_reason": fallback_reason,
        "required_pose_match": required_pose_match,
        "used_pose_fallback": True,
        "pose_match_confident": False,
        "reject_before_generation": required_pose_match,
        "reject_reason": reject_reason,
    }


# ── Identity pack progress I/O ────────────────────────────────────────────

def _write_identity_pack_progress_debug(angle_dir: Path, payload: dict) -> None:
    progress_path = angle_dir / "_progress.json"
    progress = {}
    if progress_path.exists():
        try:
            progress = json.loads(progress_path.read_text())
        except Exception:
            progress = {}
    progress.setdefault("done_images", {})
    progress.setdefault("job_outputs", {})
    progress.setdefault("job_ref_sources", {})
    progress.setdefault("job_debug", {})
    progress["job_debug"]["0"] = payload
    progress_path.write_text(json.dumps(progress, indent=2))


def _read_identity_pack_progress_debug(angle_dir: Path) -> dict:
    progress_path = angle_dir / "_progress.json"
    if not progress_path.exists():
        return {}
    try:
        progress = json.loads(progress_path.read_text())
    except Exception:
        return {}
    return dict(progress.get("job_debug", {}).get("0", {}))


def _sync_identity_pack_ref(cdir: Path, angle_name: str, image_path: Path) -> Path:
    """Copy *image_path* to refs/identity_pack/<angle_name>.png.

    The canonical Stage 2 → Stage 3 handoff contract is a flat directory of
    ``<angle_name>.png`` files.  Always write ``.png`` regardless of the source
    file extension so the filenames are predictable and scannable without recursion.
    """
    dest_dir = cdir / "refs" / "identity_pack"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / f"{angle_name}.png"
    shutil.copy2(image_path, dest_path)
    return dest_path


def _reconcile_identity_pack_refs(cdir: Path, required_views: list[str]) -> dict[str, object]:
    from automation.character_factory.character import collect_image_files

    synced: dict[str, str] = {}
    missing: list[str] = []
    excluded: list[dict[str, str]] = []

    for angle_name in required_views:
        angle_dir = cdir / "generated" / "identity_pack" / angle_name
        images, excluded_reports = collect_image_files(angle_dir, recursive=False)
        excluded.extend(excluded_reports)
        debug = _read_identity_pack_progress_debug(angle_dir)
        if not images or not bool(debug.get("accepted")):
            for suffix in (".png", ".jpg", ".jpeg", ".webp"):
                stale_ref = cdir / "refs" / "identity_pack" / f"{angle_name}{suffix}"
                if stale_ref.exists():
                    stale_ref.unlink()
            missing.append(angle_name)
            continue
        synced_path = _sync_identity_pack_ref(cdir, angle_name, images[0])
        synced[angle_name] = str(synced_path)

    return {
        "synced": synced,
        "missing": missing,
        "excluded": excluded,
    }


# ── Output validator ──────────────────────────────────────────────────────

def _identity_pack_output_validator(
    image_path: Path,
    *,
    angle_name: str,
    job_id: str,
    identity_source_image: Path,
    pose_source_image: Path,
    master_embedding,
    required_pose_match: bool,
    used_pose_fallback: bool,
    pose_match_confident: bool,
    profile_preflight_override_used: bool,
    positive_prompt: str,
    negative_prompt: str,
    cfg_scale: float,
    steps: int,
    allow_crop_warnings: bool,
    expression_yaw_tolerance: float,
    front_yaw_tolerance: float,
    profile_min_abs_yaw: float,
    family_policy: Optional[dict] = None,
) -> dict:
    from automation.character_factory.scoring import (
        analyze_identity_stage_composition,
        estimate_head_pitch,
        estimate_head_yaw,
        score_image,
    )

    validation_angle_family = _validation_angle_family(angle_name)
    metrics = score_image(image_path, master_embedding=master_embedding, profile="expansion")
    composition = analyze_identity_stage_composition(image_path, angle_family=validation_angle_family)
    head_yaw_estimate = estimate_head_yaw(image_path)
    head_pitch_estimate = estimate_head_pitch(image_path)
    expected_yaw_sign = _expected_yaw_sign(angle_name)
    observed_yaw_sign = _observed_yaw_sign(head_yaw_estimate)
    profile_angle_valid = _profile_angle_is_valid(
        angle_name,
        head_yaw_estimate,
        profile_min_abs_yaw=profile_min_abs_yaw,
    )
    angle_valid = _angle_is_valid(
        angle_name,
        head_yaw_estimate,
        head_pitch_estimate,
        expression_yaw_tolerance=expression_yaw_tolerance,
        front_yaw_tolerance=front_yaw_tolerance,
        profile_min_abs_yaw=profile_min_abs_yaw,
    )
    directional_match_valid = _directional_match_valid(
        angle_name,
        head_yaw_estimate,
        expression_yaw_tolerance=expression_yaw_tolerance,
        front_yaw_tolerance=front_yaw_tolerance,
    )
    similarity = metrics.get("identity_score")
    threshold = _identity_pack_similarity_threshold(angle_name)

    base_report = {
        "job_id": job_id,
        "angle": angle_name,
        "intended_angle": angle_name,
        "identity_source_image": str(identity_source_image),
        "pose_source_image": str(pose_source_image),
        "pose_source_angle": _pose_source_angle(pose_source_image),
        "face_embedding_source": str(identity_source_image),
        "pose_required": required_pose_match,
        "required_pose_match": required_pose_match,
        "used_pose_fallback": used_pose_fallback,
        "pose_match_confident": pose_match_confident,
        "head_yaw_estimate": head_yaw_estimate,
        "head_pitch_estimate": head_pitch_estimate,
        "expected_yaw_sign": expected_yaw_sign,
        "observed_yaw_sign": observed_yaw_sign,
        "directional_match_valid": directional_match_valid,
        "profile_angle_valid": profile_angle_valid,
        "angle_valid": angle_valid,
        "profile_min_abs_yaw": float(profile_min_abs_yaw),
        "profile_preflight_override_used": profile_preflight_override_used,
        "profile_detector_fallback_used": False,
        "profile_detector_fallback_reason": "",
        "profile_framing_retry_used": False,
        "profile_framing_retry_reason": "",
        "angle_family": _identity_angle_family(angle_name),
        "retry_pose_strength": "",
        "retry_prompt_variant": "",
        "validation_angle_family": validation_angle_family,
        "validation_warning": False,
        "headshot_valid": bool(composition.get("headshot_valid", False)),
        "crop_consistent": bool(composition.get("crop_consistent", False)),
        "composition_valid": bool(composition.get("composition_valid", False)),
        "hand_detected": bool(composition.get("hand_detected", False)),
        "face_bbox": composition.get("face_bbox"),
        "face_area_ratio": float(composition.get("face_area_ratio", 0.0)),
        "allowed_face_area_min": float(composition.get("allowed_face_area_min", 0.0)),
        "allowed_face_area_max": float(composition.get("allowed_face_area_max", 0.0)),
        "face_center_offset_x": float(composition.get("face_center_offset_x", 0.0)),
        "face_center_offset_y": float(composition.get("face_center_offset_y", 0.0)),
        "allowed_center_offset_x": float(composition.get("allowed_center_offset_x", 0.0)),
        "allowed_center_offset_y": float(composition.get("allowed_center_offset_y", 0.0)),
        "crop_failure_reasons": list(composition.get("crop_failure_reasons", [])),
        "face_visibility_score": float(metrics.get("face_visibility_score", 0.0)),
    }

    if required_pose_match and not profile_angle_valid:
        yaw_text = "unknown" if head_yaw_estimate is None else f"{head_yaw_estimate:.2f}"
        return {
            **base_report,
            "identity_similarity_to_master": similarity,
            "accepted": False,
            "reason": f"profile_angle_invalid:yaw={yaw_text},min_abs={profile_min_abs_yaw:.2f}",
            "reject_reason": f"profile_angle_invalid:yaw={yaw_text},min_abs={profile_min_abs_yaw:.2f}",
            "retry_pose_strength": _retry_pose_strength(angle_name, family_policy),
            "retry_prompt_variant": _retry_prompt_variant(angle_name, family_policy),
            "retry_params": _identity_angle_retry_params(
                angle_name,
                positive_prompt=positive_prompt,
                negative_prompt=negative_prompt,
                cfg_scale=cfg_scale,
                steps=steps,
                family_policy=family_policy,
            ),
        }

    if not angle_valid:
        yaw_text = "unknown" if head_yaw_estimate is None else f"{head_yaw_estimate:.2f}"
        pitch_text = "unknown" if head_pitch_estimate is None else f"{head_pitch_estimate:.2f}"
        reason = (
            f"angle_invalid:yaw={yaw_text},pitch={pitch_text},"
            f"expected_sign={expected_yaw_sign},observed_sign={observed_yaw_sign}"
        )
        return {
            **base_report,
            "identity_similarity_to_master": similarity,
            "accepted": False,
            "reason": reason,
            "reject_reason": reason,
            "retry_pose_strength": _retry_pose_strength(angle_name, family_policy),
            "retry_prompt_variant": _retry_prompt_variant(angle_name, family_policy),
            "retry_params": _identity_angle_retry_params(
                angle_name,
                positive_prompt=positive_prompt,
                negative_prompt=negative_prompt,
                cfg_scale=cfg_scale,
                steps=steps,
                family_policy=family_policy,
            ),
        }

    if not composition.get("composition_valid", False):
        retry_params = None
        reject_reason = str(composition.get("reject_reason", "composition_invalid"))
        profile_fallback_used, profile_fallback_reason = _profile_detector_fallback_allowed(
            angle_name=angle_name,
            reject_reason=reject_reason,
            head_yaw_estimate=head_yaw_estimate,
            directional_match_valid=directional_match_valid,
            profile_angle_valid=profile_angle_valid,
            similarity=similarity,
            threshold=threshold,
            hand_detected=bool(composition.get("hand_detected", False)),
            profile_min_abs_yaw=profile_min_abs_yaw,
        )
        if profile_fallback_used:
            return {
                **base_report,
                "identity_similarity_to_master": float(similarity) if similarity is not None else None,
                "accepted": True,
                "validation_warning": False,
                "profile_detector_fallback_used": True,
                "profile_detector_fallback_reason": profile_fallback_reason,
                "reason": f"accepted:{profile_fallback_reason}",
                "reject_reason": "",
                "retry_params": None,
            }
        reject_reason_parts = {part for part in reject_reason.split(",") if part}
        crop_only_rejection = bool(reject_reason_parts) and reject_reason_parts.issubset({"crop_too_wide", "crop_inconsistent"})
        profile_crop_retry = False
        profile_crop_retry_reason = ""
        severe_crop_failures = {
            "crop_too_wide",
            "face_too_small",
            "torso_too_visible",
            "face_area_ratio",
            "face_center_offset_x",
            "face_center_offset_y",
        }
        crop_failure_reasons = set(composition.get("crop_failure_reasons", []))
        if (
            angle_name in REQUIRED_PROFILE_POSE_ANGLES
            and directional_match_valid
            and profile_angle_valid
            and (reject_reason_parts & severe_crop_failures or crop_failure_reasons & severe_crop_failures)
        ):
            retry_params = _profile_framing_retry_params(
                angle_name,
                positive_prompt=positive_prompt,
                negative_prompt=negative_prompt,
                cfg_scale=cfg_scale,
                steps=steps,
                family_policy=family_policy,
            )
            profile_crop_retry = True
            profile_crop_retry_reason = "strong_profile_bad_framing"
        if (
            retry_params is None and (
                "crop_too_wide" in reject_reason
                or "crop_inconsistent" in reject_reason
                or "face_area_ratio" in composition.get("crop_failure_reasons", [])
            )
        ):
            retry_params = _identity_retry_params(
                angle_name,
                positive_prompt=positive_prompt,
                negative_prompt=negative_prompt,
                cfg_scale=cfg_scale,
            )
        if allow_crop_warnings and crop_only_rejection:
            return {
                **base_report,
                "identity_similarity_to_master": similarity,
                "accepted": True,
                "validation_warning": True,
                "reason": f"validation_warning:{reject_reason}",
                "reject_reason": reject_reason,
                "retry_params": None,
            }
        return {
            **base_report,
            "identity_similarity_to_master": similarity,
            "accepted": False,
            "reason": reject_reason,
            "reject_reason": reject_reason,
            "profile_detector_fallback_reason": profile_fallback_reason,
            "profile_framing_retry_used": profile_crop_retry,
            "profile_framing_retry_reason": profile_crop_retry_reason,
            "retry_params": retry_params,
        }

    if similarity is None:
        return {
            **base_report,
            "identity_similarity_to_master": None,
            "accepted": False,
            "reason": "identity_score_missing",
            "reject_reason": "identity_score_missing",
            "validation_warning": False,
            "retry_params": None,
        }

    accepted = float(similarity) >= threshold
    return {
        **base_report,
        "identity_similarity_to_master": float(similarity),
        "accepted": accepted,
        "validation_warning": False,
        "reason": "accepted" if accepted else f"identity_similarity<{threshold:.2f}",
        "reject_reason": "" if accepted else f"identity_similarity<{threshold:.2f}",
        "retry_params": None,
    }


# ── Blender ref validation helpers ────────────────────────────────────────

def _validated_blender_refs(
    blender_refs: list[Path],
    angles: list[dict],
    min_face_visibility: float,
    announce: bool = True,
) -> tuple[dict[str, list[Path]], list[dict]]:
    valid_by_angle: dict[str, list[Path]] = {}
    reports: list[dict] = []

    for ref_path in blender_refs:
        matched_angle, matched_patterns, match_reason = _match_blender_ref_angle(ref_path, angles)
        effective_min_face_visibility = min_face_visibility
        if matched_angle in PROFILE_ANGLES or any(pattern in PROFILE_ANGLES for pattern in matched_patterns):
            effective_min_face_visibility = PROFILE_FACE_VIS_THRESHOLD
        elif matched_angle in {"left_three_quarter", "right_three_quarter"}:
            # Three-quarter Blender renders at 30-60° yaw typically score 0.04-0.15 on face
            # visibility; use a lower threshold so they are not filtered out at preflight.
            # The CV2 bypass in _validate_blender_reference_image takes priority when available.
            effective_min_face_visibility = min(THREE_QUARTER_FACE_VIS_THRESHOLD, min_face_visibility)
        elif matched_angle in {"chin_up", "chin_down"}:
            effective_min_face_visibility = min(CHIN_FACE_VIS_THRESHOLD, min_face_visibility)
        validation = _validate_blender_reference_image(
            ref_path,
            matched_angle=matched_angle,
            min_face_visibility=effective_min_face_visibility,
        )
        report = {
            "path": ref_path,
            "matched_angle": matched_angle,
            "matched_patterns": matched_patterns,
            "face_visibility_score": validation["face_visibility_score"],
            "profile_preflight_override_used": bool(validation.get("profile_preflight_override_used", False)),
            "valid": False,
            "reason": validation["reason"] or match_reason,
        }

        if matched_angle and validation["valid"]:
            valid_by_angle.setdefault(matched_angle, []).append(ref_path)
            report["valid"] = True

        reports.append(report)

    if announce:
        console.print("[bold]Blender ref preflight[/bold]")
        if not reports:
            console.print("  [yellow]No Blender refs found.[/yellow]")
        for report in reports:
            status = "[green]valid[/green]" if report["valid"] else "[yellow]skip[/yellow]"
            angle_text = report["matched_angle"] or "unmatched"
            reason = report["reason"] or "ok"
            console.print(
                f"  {status} {report['path'].name}  angle={angle_text}  "
                f"face={report['face_visibility_score']:.2f}  override={report['profile_preflight_override_used']}  reason={reason}"
            )

    return valid_by_angle, reports


def _validated_identity_refs(ref_paths: list[Path], min_face_visibility: float = 0.10) -> tuple[list[Path], list[dict]]:
    reports: list[dict] = []
    valid_refs: list[Path] = []
    for ref_path in ref_paths:
        # Per-angle threshold from filename stem. Identity pack refs are saved as
        # refs/identity_pack/{angle_name}.png so the stem encodes the angle. Master
        # face files have no angle name in their stem and fall through to the
        # strict default. Mirrors the per-angle logic in _validated_blender_refs.
        stem = ref_path.stem
        if stem in PROFILE_ANGLES:
            effective_min = PROFILE_FACE_VIS_THRESHOLD
        elif stem in {"left_three_quarter", "right_three_quarter"}:
            effective_min = min(THREE_QUARTER_FACE_VIS_THRESHOLD, min_face_visibility)
        elif stem in {"chin_up", "chin_down"}:
            effective_min = min(CHIN_FACE_VIS_THRESHOLD, min_face_visibility)
        else:
            effective_min = min_face_visibility
        report = _validate_reference_image(ref_path, min_face_visibility=effective_min)
        report["path"] = ref_path
        reports.append(report)
        if report["valid"]:
            valid_refs.append(ref_path)
    return valid_refs, reports


# ── Public API ─────────────────────────────────────────────────────────────

def run_identity_pack(char_id: str) -> None:
    """Build the multi-angle identity reference pack for *char_id*.

    This is the public entry-point that replaces the former
    ``_op_build_identity_pack`` CLI operation.
    """
    from automation.character_factory.character import character_dir, identity_pack_completion_report, set_state
    from automation.character_factory.runner import is_blender_ref, run_workflow
    from automation.character_factory.config import generation_config, global_config, instantid_settings, models_dir, resolve_sdxl_vae_override
    from automation.character_factory.scoring import build_reference_embedding

    char = _load_char(char_id)
    client = _comfy()
    _require_comfy(client)
    _require_scoring_runtime("vfactory build-identity-pack")

    cdir = character_dir(char_id)
    gen_cfg = generation_config().get("identity_pack", {})
    glob_cfg = global_config()
    defaults = glob_cfg.get("defaults", {})
    angles = gen_cfg.get("angles", [])

    master_imgs = (
        list((cdir / "refs" / "master_face").glob("*.png"))
        + list((cdir / "refs" / "master_face").glob("*.jpg"))
    )
    if not master_imgs:
        console.print("[red]No master face found. Run select-master first.[/red]")
        raise typer.Exit(1)
    selected_master_image = master_imgs[0]
    if is_blender_ref(selected_master_image):
        console.print(
            f"[red]Rejected identity source {selected_master_image}: Blender refs cannot become the master identity.[/red]"
        )
        raise typer.Exit(1)
    if is_blender_ref(selected_master_image):
        raise ValueError("Blender ref was assigned to identity source; this is a routing bug")
    master_embedding = build_reference_embedding([selected_master_image])
    if master_embedding is None:
        console.print(
            f"[red]Could not compute a face embedding from selected master image: {selected_master_image}[/red]"
        )
        raise typer.Exit(1)
    blender_refs, blender_ref_source = _blender_ref_images(cdir)
    valid_blender_refs_by_angle, blender_reports = _validated_blender_refs(
        blender_refs,
        angles,
        min_face_visibility=float(gen_cfg.get("blender_ref_min_face_visibility", 0.18)),
        announce=True,
    )
    allow_crop_warnings = _identity_pack_debug_crop_warnings_enabled(gen_cfg)
    expression_yaw_tolerance = _expression_yaw_tolerance(gen_cfg)
    front_yaw_tolerance = _front_yaw_tolerance(gen_cfg)
    profile_min_abs_yaw_val = _profile_min_abs_yaw(gen_cfg)
    family_policies = _identity_family_policies(gen_cfg)
    instantid_cfg = instantid_settings()

    output_dir = cdir / "generated" / "identity_pack"
    console.print(f"Building identity pack ({len(angles)} angles)...")
    if blender_refs:
        console.print(f"  Blender ref source: {blender_ref_source}")
    if allow_crop_warnings:
        console.print("  [yellow]Crop debug mode enabled: crop-only failures will be saved as validation warnings.[/yellow]")

    results = []
    failed_jobs: list[str] = []
    synced_refs: list[Path] = []
    for angle in angles:
        angle_name = angle["name"]
        angle_desc = angle.get("description", angle_name)
        angle_family = _identity_angle_family(angle_name)
        family_policy = dict(family_policies.get(angle_family) or {})
        family_backend = _identity_pack_backend_label(family_policy)
        angle_dir = output_dir / angle_name
        angle_dir.mkdir(parents=True, exist_ok=True)
        patterns = [str(item).strip() for item in angle.get("blender_ref_patterns", []) if str(item).strip()]
        matched_refs = valid_blender_refs_by_angle.get(angle_name, [])
        angle_reports = [report for report in blender_reports if report.get("matched_angle") == angle_name]
        borrowed_front_pose = False
        if not matched_refs and angle_name in EXPRESSION_ANGLES:
            matched_refs = valid_blender_refs_by_angle.get("front", [])
            angle_reports = [report for report in blender_reports if report.get("matched_angle") == "front"]
            borrowed_front_pose = bool(matched_refs)
        pose_selection = _select_identity_pose_source(
            angle_name,
            matched_refs,
            selected_master_image,
            angle_reports,
            blender_reports,
        )
        pose_source_image = pose_selection["pose_source_image"]
        fallback_reason = pose_selection["fallback_reason"]
        pose_source_type = pose_selection["pose_source_type"]
        if borrowed_front_pose and pose_source_type == "matched_blender_ref":
            pose_source_type = "borrowed_front_pose"
            if not fallback_reason:
                fallback_reason = "expression slot reused frontal yaw_0-style pose source"
        selected_pose_report = next(
            (report for report in angle_reports if report.get("path") == pose_source_image),
            None,
        )
        profile_preflight_override_used = bool(
            selected_pose_report and selected_pose_report.get("profile_preflight_override_used")
        )

        identity_source_image = selected_master_image
        if is_blender_ref(identity_source_image):
            console.print(
                f"[red]Rejected identity source {identity_source_image}: Blender refs cannot be used for FaceID conditioning.[/red]"
            )
            raise typer.Exit(1)
        if is_blender_ref(identity_source_image):
            raise ValueError("Blender ref was assigned to identity source; this is a routing bug")
        job_id = f"identity_pack:{angle_name}"
        adapter_source_image = pose_source_image if family_policy.get("adapter_source") == "pose" else identity_source_image
        base_job_debug = {
            "job_id": job_id,
            "angle": angle_name,
            "angle_family": angle_family,
            "intended_angle": angle_name,
            "identity_source_image": str(identity_source_image),
            "adapter_source_image": str(adapter_source_image),
            "pose_source_image": str(pose_source_image),
            "pose_source_angle": _pose_source_angle(pose_source_image),
            "face_embedding_source": str(identity_source_image),
            "pose_source_type": pose_source_type,
            "family_policy": family_policy,
            "generation_backend": family_backend,
            "pose_required": pose_selection["required_pose_match"],
            "required_pose_match": pose_selection["required_pose_match"],
            "used_pose_fallback": pose_selection["used_pose_fallback"],
            "pose_match_confident": pose_selection["pose_match_confident"],
            "profile_preflight_override_used": profile_preflight_override_used,
            "head_yaw_estimate": None,
            "head_pitch_estimate": None,
            "expected_yaw_sign": _expected_yaw_sign(angle_name),
            "observed_yaw_sign": "unknown",
            "directional_match_valid": False,
            "profile_angle_valid": angle_name not in REQUIRED_PROFILE_POSE_ANGLES,
            "profile_min_abs_yaw": float(profile_min_abs_yaw_val),
            "angle_valid": False,
            "profile_detector_fallback_used": False,
            "profile_detector_fallback_reason": "",
            "profile_framing_retry_used": False,
            "profile_framing_retry_reason": "",
            "retry_pose_strength": "",
            "retry_prompt_variant": "",
            "synced_identity_ref": "",
            "validation_angle_family": _validation_angle_family(angle_name),
            "validation_warning": False,
            "headshot_valid": False,
            "crop_consistent": False,
            "composition_valid": False,
            "hand_detected": False,
            "face_bbox": None,
            "face_area_ratio": 0.0,
            "allowed_face_area_min": 0.0,
            "allowed_face_area_max": 0.0,
            "face_center_offset_x": 0.0,
            "face_center_offset_y": 0.0,
            "allowed_center_offset_x": 0.0,
            "allowed_center_offset_y": 0.0,
            "crop_failure_reasons": [],
            "reject_reason": "",
        }

        if pose_selection["reject_before_generation"]:
            reject_reason = str(pose_selection["reject_reason"])
            _write_identity_pack_progress_debug(
                angle_dir,
                {
                    **base_job_debug,
                    "accepted": False,
                    "reason": reject_reason,
                    "reject_reason": reject_reason,
                },
            )
            console.print(f"  angle: {angle_name}")
            console.print(f"    job id: {job_id}")
            console.print(f"    expected match patterns: {patterns or [angle_name]}")
            console.print(f"    generation_backend: {family_backend}")
            if matched_refs:
                console.print(f"    matched Blender ref path: {pose_source_image}")
            else:
                console.print("    matched Blender ref path: none")
            console.print(f"    fallback reason: {fallback_reason}")
            console.print(f"    identity_source_image: {identity_source_image}")
            console.print(f"    adapter_source_image: {adapter_source_image}")
            console.print(f"    pose_source_image: {pose_source_image} ({pose_source_type})")
            console.print(f"    pose_source_angle: {_pose_source_angle(pose_source_image)}")
            console.print(f"    face embedding source: {identity_source_image}")
            console.print("    face_visibility_score: 0.00")
            console.print("    head_yaw_estimate: None")
            console.print("    head_pitch_estimate: None")
            console.print(f"    expected_yaw_sign: {_expected_yaw_sign(angle_name)}")
            console.print("    observed_yaw_sign: unknown")
            console.print("    directional_match_valid: False")
            console.print("    profile_angle_valid: False")
            console.print("    angle_valid: False")
            console.print("    retry_pose_strength: ")
            console.print("    retry_prompt_variant: ")
            console.print("    crop_consistent: False")
            console.print(f"    profile_preflight_override_used: {profile_preflight_override_used}")
            console.print("    identity_similarity_to_master: None")
            console.print("    status: [red]rejected[/red]")
            console.print(f"    reason: {reject_reason}")
            failed_jobs.append(job_id)
            continue

        checkpoint_name = _resolve_checkpoint_for_stage(char, defaults, gen_cfg, role="recommended_identity_checkpoint")
        vae_runtime = resolve_sdxl_vae_override(checkpoint_name, gen_cfg.get("vae_override"))
        if vae_runtime["require_explicit"] and (not vae_runtime["vae_name"] or not vae_runtime["exists"]):
            reject_reason = f"missing_required_sdxl_vae:{vae_runtime['warning'] or 'unresolved'}"
            _write_identity_pack_progress_debug(
                angle_dir,
                {
                    **base_job_debug,
                    "accepted": False,
                    "reason": reject_reason,
                    "reject_reason": reject_reason,
                    "backend_runtime": vae_runtime,
                },
            )
            console.print(f"  angle: {angle_name}")
            console.print(f"    job id: {job_id}")
            console.print(f"    angle_family: {angle_family}")
            console.print(f"    generation_backend: {family_backend}")
            console.print(f"    status: [red]rejected[/red]")
            console.print(f"    reason: {reject_reason}")
            failed_jobs.append(job_id)
            continue
        if vae_runtime["warning"]:
            console.print(f"    [yellow]VAE warning: {vae_runtime['warning']}[/yellow]")

        params = {
            "checkpoint": checkpoint_name,
            "width": defaults.get("image_width", 1024),
            "height": defaults.get("image_height", 1024),
            "steps": int(gen_cfg.get("steps", 35)) + int(family_policy.get("steps_bonus", 0)),
            "cfg_scale": round(float(gen_cfg.get("cfg_scale", 7.0)) + float(family_policy.get("cfg_bonus", 0.0)), 2),
            "sampler": gen_cfg.get("sampler", defaults.get("sampler", "euler")),
            "scheduler": gen_cfg.get("scheduler", defaults.get("scheduler", "normal")),
            "positive_prompt": _join_prompt_parts([
                _identity_stage_prompt_constraints(char),
                char.get("hairstyle_lock_positive", ""),
                _identity_stage_pose_prompt(angle_name),
                _identity_family_prompt_guidance(angle_family),
                _compose_stage_prompt(char, gen_cfg),
                angle_desc,
                gen_cfg.get("structural_guidance_prompt", ""),
            ]),
            "negative_prompt": _join_prompt_parts([
                char.get("hairstyle_lock_negative", ""),
                _compose_stage_negative_prompt(char, gen_cfg),
                _identity_stage_negative_prompt_constraints(),
                _identity_stage_pose_negative_prompt(angle_name),
                _identity_family_negative_guidance(angle_family),
            ]),
            "output_prefix": f"{char_id}_id_{angle_name}",
            "seed": random.randint(0, 2**32 - 1),
        }
        if vae_runtime["vae_name"]:
            params["vae_name"] = vae_runtime["vae_name"]
        positive_prompt = str(params["positive_prompt"])
        negative_prompt = str(params["negative_prompt"])
        cfg_scale = float(params["cfg_scale"])
        steps = int(params["steps"])
        effective_identity_backend = "instantid_sdxl" if family_backend == "instantid_sdxl" else "ipadapter_faceid"
        effective_identity_weight = round(
            (
                float(instantid_cfg["weight"]) if family_backend == "instantid_sdxl" else float(gen_cfg.get("identity_weight", 0.85))
            ) * float(family_policy.get("identity_weight_scale", 1.0)),
            3,
        )
        instantid_model_available = (
            (models_dir() / "instantid" / instantid_cfg["model_name"]).exists()
            or (models_dir() / "insightface" / instantid_cfg["model_name"]).exists()
        )
        instantid_controlnet_available = (models_dir() / "controlnet" / instantid_cfg["controlnet_name"]).exists()
        if family_backend not in {"current_sdxl", "instantid_sdxl"}:
            reject_reason = f"unsupported_identity_pack_backend:{family_backend}"
            _write_identity_pack_progress_debug(
                angle_dir,
                {
                    **base_job_debug,
                    "accepted": False,
                    "reason": reject_reason,
                    "reject_reason": reject_reason,
                    "backend_runtime": vae_runtime,
                },
            )
            console.print(f"  angle: {angle_name}")
            console.print(f"    job id: {job_id}")
            console.print(f"    angle_family: {angle_family}")
            console.print(f"    generation_backend: {family_backend}")
            console.print(f"    status: [red]rejected[/red]")
            console.print(f"    reason: {reject_reason}")
            failed_jobs.append(job_id)
            continue
        if family_backend == "instantid_sdxl" and (not instantid_model_available or not instantid_controlnet_available):
            missing_parts: list[str] = []
            if not instantid_model_available:
                missing_parts.append(f"instantid_model:{instantid_cfg['model_name']}")
            if not instantid_controlnet_available:
                missing_parts.append(f"instantid_controlnet:{instantid_cfg['controlnet_name']}")
            reject_reason = "missing_instantid_assets:" + ",".join(missing_parts)
            _write_identity_pack_progress_debug(
                angle_dir,
                {
                    **base_job_debug,
                    "accepted": False,
                    "reason": reject_reason,
                    "reject_reason": reject_reason,
                    "backend_runtime": vae_runtime,
                },
            )
            console.print(f"  angle: {angle_name}")
            console.print(f"    job id: {job_id}")
            console.print(f"    angle_family: {angle_family}")
            console.print(f"    generation_backend: {family_backend}")
            console.print(f"    status: [red]rejected[/red]")
            console.print(f"    reason: {reject_reason}")
            failed_jobs.append(job_id)
            continue

        imgs = run_workflow(
            client, "02_identity_pack",
            params=params,
            output_dir=angle_dir,
            ref_image_path=str(pose_source_image),
            identity_source_image=str(identity_source_image),
            adapter_source_image=str(adapter_source_image),
            pose_source_image=str(pose_source_image),
            identity_weight=effective_identity_weight,
            allow_synthetic_adapter_source=bool(family_policy.get("allow_synthetic_adapter_source", False)),
            ipadapter_provider=gen_cfg.get("ipadapter_provider", "CUDA"),
            ipadapter_lora_strength=round(
                float(gen_cfg.get("ipadapter_lora_strength", 0.6)) * float(family_policy.get("ipadapter_lora_strength_scale", 1.0)),
                2,
            ),
            identity_backend=effective_identity_backend,
            count=1,
            output_validator=lambda image_path, _job_number, _image_index, angle_name=angle_name, job_id=job_id,
            identity_source_image=identity_source_image, pose_source_image=pose_source_image, master_embedding=master_embedding,
            positive_prompt=positive_prompt, negative_prompt=negative_prompt, cfg_scale=cfg_scale, steps=steps, family_policy=family_policy:
                _identity_pack_output_validator(
                    image_path,
                    angle_name=angle_name,
                    job_id=job_id,
                    identity_source_image=identity_source_image,
                    pose_source_image=pose_source_image,
                    master_embedding=master_embedding,
                    required_pose_match=pose_selection["required_pose_match"],
                    used_pose_fallback=pose_selection["used_pose_fallback"],
                    pose_match_confident=pose_selection["pose_match_confident"],
                    profile_preflight_override_used=profile_preflight_override_used,
                    positive_prompt=positive_prompt,
                    negative_prompt=negative_prompt,
                    cfg_scale=cfg_scale,
                    steps=steps,
                    allow_crop_warnings=allow_crop_warnings,
                    expression_yaw_tolerance=expression_yaw_tolerance,
                    front_yaw_tolerance=front_yaw_tolerance,
                    profile_min_abs_yaw=profile_min_abs_yaw_val,
                    family_policy=family_policy,
                ),
            job_metadata={
                **base_job_debug,
                "backend_runtime": {
                    **vae_runtime,
                    "backend": family_backend,
                    "identity_backend": effective_identity_backend,
                    "effective_identity_weight": effective_identity_weight,
                    "instantid_model_name": instantid_cfg["model_name"] if family_backend == "instantid_sdxl" else "",
                    "instantid_controlnet_name": instantid_cfg["controlnet_name"] if family_backend == "instantid_sdxl" else "",
                    "instantid_provider": instantid_cfg["provider"] if family_backend == "instantid_sdxl" else "",
                },
            },
        )
        results.extend(imgs)
        final_debug = _read_identity_pack_progress_debug(angle_dir) if not imgs else {}
        validation = (
            _identity_pack_output_validator(
                imgs[0],
                angle_name=angle_name,
                job_id=job_id,
                identity_source_image=identity_source_image,
                pose_source_image=pose_source_image,
                master_embedding=master_embedding,
                required_pose_match=pose_selection["required_pose_match"],
                used_pose_fallback=pose_selection["used_pose_fallback"],
                pose_match_confident=pose_selection["pose_match_confident"],
                profile_preflight_override_used=profile_preflight_override_used,
                positive_prompt=positive_prompt,
                negative_prompt=negative_prompt,
                cfg_scale=cfg_scale,
                steps=steps,
                allow_crop_warnings=allow_crop_warnings,
                expression_yaw_tolerance=expression_yaw_tolerance,
                front_yaw_tolerance=front_yaw_tolerance,
                profile_min_abs_yaw=profile_min_abs_yaw_val,
                family_policy=family_policy,
            )
            if imgs else {
                **base_job_debug,
                **final_debug,
                "face_visibility_score": float(final_debug.get("face_visibility_score", 0.0)),
                "identity_similarity_to_master": final_debug.get("identity_similarity_to_master"),
                "accepted": False,
                "reason": final_debug.get("reason", "no_output_after_validation"),
                "reject_reason": final_debug.get("reject_reason", "no_output_after_validation"),
                "retry_params": None,
            }
        )
        console.print(f"  angle: {angle_name}")
        console.print(f"    job id: {job_id}")
        console.print(f"    expected match patterns: {patterns or [angle_name]}")
        console.print(f"    angle_family: {angle_family}")
        console.print(f"    generation_backend: {family_backend}")
        console.print(f"    effective_identity_backend: {effective_identity_backend}")
        console.print(f"    effective_identity_weight: {effective_identity_weight}")
        console.print(f"    vae_name: {vae_runtime['vae_name'] or 'checkpoint_embedded'}")
        if matched_refs:
            console.print(f"    matched Blender ref path: {pose_source_image}")
            if fallback_reason:
                console.print(f"    fallback reason: {fallback_reason}")
        else:
            console.print("    matched Blender ref path: none")
            console.print(f"    fallback reason: {fallback_reason}")
        console.print(f"    identity_source_image: {identity_source_image}")
        console.print(f"    adapter_source_image: {adapter_source_image}")
        console.print(f"    pose_source_image: {pose_source_image} ({pose_source_type})")
        console.print(f"    pose_source_angle: {validation['pose_source_angle']}")
        console.print(f"    face embedding source: {identity_source_image}")
        console.print(f"    face_visibility_score: {validation['face_visibility_score']:.2f}")
        yaw_text = "None" if validation["head_yaw_estimate"] is None else f"{validation['head_yaw_estimate']:.2f}"
        console.print(f"    head_yaw_estimate: {yaw_text}")
        pitch_text = "None" if validation["head_pitch_estimate"] is None else f"{validation['head_pitch_estimate']:.2f}"
        console.print(f"    head_pitch_estimate: {pitch_text}")
        console.print(f"    expected_yaw_sign: {validation['expected_yaw_sign']}")
        console.print(f"    observed_yaw_sign: {validation['observed_yaw_sign']}")
        console.print(f"    directional_match_valid: {validation['directional_match_valid']}")
        console.print(f"    profile_angle_valid: {validation['profile_angle_valid']}")
        console.print(f"    profile_min_abs_yaw: {validation['profile_min_abs_yaw']:.2f}")
        console.print(f"    angle_valid: {validation['angle_valid']}")
        console.print(f"    profile_detector_fallback_used: {validation['profile_detector_fallback_used']}")
        console.print(f"    profile_detector_fallback_reason: {validation['profile_detector_fallback_reason']}")
        console.print(f"    profile_framing_retry_used: {validation['profile_framing_retry_used']}")
        console.print(f"    profile_framing_retry_reason: {validation['profile_framing_retry_reason']}")
        console.print(f"    retry_pose_strength: {validation['retry_pose_strength']}")
        console.print(f"    retry_prompt_variant: {validation['retry_prompt_variant']}")
        console.print(f"    validation_angle_family: {validation['validation_angle_family']}")
        console.print(f"    validation_warning: {validation['validation_warning']}")
        console.print(f"    headshot_valid: {validation['headshot_valid']}")
        console.print(f"    crop_consistent: {validation['crop_consistent']}")
        console.print(f"    face_bbox: {validation['face_bbox']}")
        console.print(f"    face_area_ratio: {validation['face_area_ratio']:.4f}")
        console.print(
            f"    allowed_face_area: {validation['allowed_face_area_min']:.4f}..{validation['allowed_face_area_max']:.4f}"
        )
        console.print(f"    face_center_offset_x: {validation['face_center_offset_x']:.4f}")
        console.print(f"    face_center_offset_y: {validation['face_center_offset_y']:.4f}")
        console.print(
            f"    allowed_center_offset: x<={validation['allowed_center_offset_x']:.4f}, y<={validation['allowed_center_offset_y']:.4f}"
        )
        console.print(f"    crop_failure_reasons: {validation['crop_failure_reasons']}")
        console.print(f"    profile_preflight_override_used: {validation['profile_preflight_override_used']}")
        similarity = validation["identity_similarity_to_master"]
        similarity_text = "None" if similarity is None else f"{similarity:.4f}"
        console.print(f"    identity_similarity_to_master: {similarity_text}")
        status = "[yellow]warning[/yellow]" if validation["validation_warning"] else (
            "[green]accepted[/green]" if validation["accepted"] else "[red]rejected[/red]"
        )
        console.print(f"    status: {status}")
        console.print(f"    reason: {validation['reason']}")
        if validation["accepted"] and imgs:
            synced_path = _sync_identity_pack_ref(cdir, angle_name, imgs[0])
            synced_refs.append(synced_path)
            console.print(f"    synced_identity_ref: {synced_path}")
        elif validation["accepted"]:
            console.print("    synced_identity_ref: none")
        if not validation["accepted"]:
            failed_jobs.append(job_id)

    required_view_names = [str(item.get("name")) for item in angles if str(item.get("name", "")).strip()]
    reconcile = _reconcile_identity_pack_refs(cdir, required_view_names)
    if reconcile["excluded"]:
        for report in reconcile["excluded"]:
            console.print(f"[yellow]Excluded identity-pack artifact {Path(report['path']).name}: {report['reason']}[/yellow]")
    completion = identity_pack_completion_report(
        cdir=cdir,
        required_views=required_view_names,
    )
    accepted_count = completion["accepted_view_count"]
    required_count = len(required_view_names)
    # Accept pack if at least 80% of views are present (allows 1-2 hard angles to fail)
    min_acceptable = max(1, int(required_count * 0.8))
    if failed_jobs and accepted_count < min_acceptable:
        console.print(
            f"[red]Identity pack incomplete: {len(failed_jobs)} job(s) rejected by validation ({', '.join(failed_jobs)}).[/red]"
        )
        console.print(f"  required views: {required_count}")
        console.print(f"  accepted views present: {accepted_count}")
        console.print(f"  synced refs: {completion['synced_ref_count']}")
        if completion["missing_views"]:
            console.print(f"  missing views: {', '.join(completion['missing_views'])}")
        set_state(char, "identity_pack_partial" if completion["available_views"] else "master_selected")
        raise typer.Exit(1)
    if failed_jobs:
        console.print(
            f"[yellow]Identity pack near-complete: {accepted_count}/{required_count} views accepted "
            f"({len(failed_jobs)} skipped: {', '.join(failed_jobs)})[/yellow]"
        )
    else:
        console.print(f"[green]Identity pack complete: {len(results)} images[/green]")
    console.print(f"  synced refs: {completion['synced_ref_count']}/{required_count}")
    set_state(char, "identity_pack_complete")


def _compare_backend_availability(
    backend_id: str,
    backend_cfg: dict,
    *,
    client,
    models_dir_fn,
    instantid_cfg: dict,
) -> tuple[bool, str]:
    """Check if all required assets are present for a compare-lab backend.

    Returns (available, block_reason). block_reason is "" when available.
    """
    if backend_id == "instantid_sdxl":
        missing = []
        if not (
            (models_dir_fn() / "instantid" / instantid_cfg["model_name"]).exists()
            or (models_dir_fn() / "insightface" / instantid_cfg["model_name"]).exists()
        ):
            missing.append(f"instantid_model:{instantid_cfg['model_name']}")
        if not (models_dir_fn() / "controlnet" / instantid_cfg["controlnet_name"]).exists():
            missing.append(f"instantid_controlnet:{instantid_cfg['controlnet_name']}")
        return (not missing), ("missing_assets:" + ",".join(missing) if missing else "")

    if backend_id == "pulid_flux":
        flux_ckpt = str(backend_cfg.get("flux_checkpoint") or "flux1-dev.safetensors")
        fallback = str(backend_cfg.get("flux_checkpoint_fallback") or "")
        flux_ok = (models_dir_fn() / "checkpoints" / flux_ckpt).exists()
        if not flux_ok and fallback:
            flux_ok = (models_dir_fn() / "checkpoints" / fallback).exists()
            if flux_ok:
                flux_ckpt = fallback
        if not flux_ok:
            return False, f"missing_flux_checkpoint:{flux_ckpt}"
        pulid_model = str(backend_cfg.get("pulid_model") or "pulid_flux_v0.9.1.safetensors")
        # PulidFluxModelLoader uses ComfyUI folder_paths "pulid" → models/pulid/
        pulid_ok = (models_dir_fn() / "pulid" / pulid_model).exists()
        if not pulid_ok:
            return False, f"missing_pulid_model:{pulid_model}"
        try:
            obj_info = client.get_object_info()
        except Exception as exc:
            return False, f"comfyui_unreachable:{exc}"
        missing_nodes = [
            n for n in ("PulidFluxInsightFaceLoader", "PulidFluxEvaClipLoader", "PulidFluxModelLoader", "ApplyPulidFlux")
            if n not in obj_info
        ]
        if missing_nodes:
            return False, "missing_comfyui_nodes:" + ",".join(missing_nodes)
        return True, ""

    if backend_id == "pulid_flux_dwpose":
        flux_ckpt = str(backend_cfg.get("flux_checkpoint") or "flux1-dev.safetensors")
        fallback = str(backend_cfg.get("flux_checkpoint_fallback") or "")
        flux_ok = (models_dir_fn() / "checkpoints" / flux_ckpt).exists()
        if not flux_ok and fallback:
            flux_ok = (models_dir_fn() / "checkpoints" / fallback).exists()
            if flux_ok:
                flux_ckpt = fallback
        if not flux_ok:
            return False, f"missing_flux_checkpoint:{flux_ckpt}"
        pulid_model = str(backend_cfg.get("pulid_model") or "pulid_flux_v0.9.1.safetensors")
        if not (models_dir_fn() / "pulid" / pulid_model).exists():
            return False, f"missing_pulid_model:{pulid_model}"
        pose_controlnet = str(backend_cfg.get("pose_controlnet") or "flux_union_controlnet.safetensors")
        if not (models_dir_fn() / "controlnet" / pose_controlnet).exists():
            return False, f"missing_pose_controlnet:{pose_controlnet}"
        try:
            obj_info = client.get_object_info()
        except Exception as exc:
            return False, f"comfyui_unreachable:{exc}"
        required_nodes = [
            "PulidFluxInsightFaceLoader", "PulidFluxEvaClipLoader", "PulidFluxModelLoader", "ApplyPulidFlux",
            "DWPreprocessor", "ControlNetLoader", "SetUnionControlNetType", "ControlNetApplySD3",
        ]
        missing_nodes = [n for n in required_nodes if n not in obj_info]
        if missing_nodes:
            return False, "missing_comfyui_nodes:" + ",".join(missing_nodes)
        return True, ""

    if backend_id == "pulid_flux_cannypose":
        flux_ckpt = str(backend_cfg.get("flux_checkpoint") or "flux1-dev.safetensors")
        fallback = str(backend_cfg.get("flux_checkpoint_fallback") or "")
        flux_ok = (models_dir_fn() / "checkpoints" / flux_ckpt).exists()
        if not flux_ok and fallback:
            flux_ok = (models_dir_fn() / "checkpoints" / fallback).exists()
            if flux_ok:
                flux_ckpt = fallback
        if not flux_ok:
            return False, f"missing_flux_checkpoint:{flux_ckpt}"
        pulid_model = str(backend_cfg.get("pulid_model") or "pulid_flux_v0.9.1.safetensors")
        if not (models_dir_fn() / "pulid" / pulid_model).exists():
            return False, f"missing_pulid_model:{pulid_model}"
        pose_controlnet = str(backend_cfg.get("pose_controlnet") or "flux_union_controlnet.safetensors")
        if not (models_dir_fn() / "controlnet" / pose_controlnet).exists():
            return False, f"missing_pose_controlnet:{pose_controlnet}"
        try:
            obj_info = client.get_object_info()
        except Exception as exc:
            return False, f"comfyui_unreachable:{exc}"
        required_nodes = [
            "PulidFluxInsightFaceLoader", "PulidFluxEvaClipLoader", "PulidFluxModelLoader", "ApplyPulidFlux",
            "CannyEdgePreprocessor", "ControlNetLoader", "SetUnionControlNetType", "ControlNetApplySD3",
        ]
        missing_nodes = [n for n in required_nodes if n not in obj_info]
        if missing_nodes:
            return False, "missing_comfyui_nodes:" + ",".join(missing_nodes)
        return True, ""

    if backend_id == "pulid_flux_hybrid_angles":
        # Requires the union of pulid_flux_dwpose + pulid_flux_cannypose requirements.
        flux_ckpt = str(backend_cfg.get("flux_checkpoint") or "flux1-dev.safetensors")
        fallback = str(backend_cfg.get("flux_checkpoint_fallback") or "")
        flux_ok = (models_dir_fn() / "checkpoints" / flux_ckpt).exists()
        if not flux_ok and fallback:
            flux_ok = (models_dir_fn() / "checkpoints" / fallback).exists()
            if flux_ok:
                flux_ckpt = fallback
        if not flux_ok:
            return False, f"missing_flux_checkpoint:{flux_ckpt}"
        pulid_model = str(backend_cfg.get("pulid_model") or "pulid_flux_v0.9.1.safetensors")
        if not (models_dir_fn() / "pulid" / pulid_model).exists():
            return False, f"missing_pulid_model:{pulid_model}"
        pose_controlnet = str(backend_cfg.get("pose_controlnet") or "flux_union_controlnet.safetensors")
        if not (models_dir_fn() / "controlnet" / pose_controlnet).exists():
            return False, f"missing_pose_controlnet:{pose_controlnet}"
        try:
            obj_info = client.get_object_info()
        except Exception as exc:
            return False, f"comfyui_unreachable:{exc}"
        required_nodes = [
            "PulidFluxInsightFaceLoader", "PulidFluxEvaClipLoader", "PulidFluxModelLoader", "ApplyPulidFlux",
            "DWPreprocessor", "CannyEdgePreprocessor", "ControlNetLoader", "SetUnionControlNetType", "ControlNetApplySD3",
        ]
        missing_nodes = [n for n in required_nodes if n not in obj_info]
        if missing_nodes:
            return False, "missing_comfyui_nodes:" + ",".join(missing_nodes)
        return True, ""

    if backend_id == "infiniteyou":
        flux_ckpt = str(backend_cfg.get("flux_checkpoint") or "flux1-dev.safetensors")
        if not (models_dir_fn() / "checkpoints" / flux_ckpt).exists():
            return False, f"missing_flux_checkpoint:{flux_ckpt}"
        try:
            obj_info = client.get_object_info()
        except Exception as exc:
            return False, f"comfyui_unreachable:{exc}"
        missing_nodes = [n for n in ("InfiniteYouModelLoader", "ApplyInfiniteYou") if n not in obj_info]
        if missing_nodes:
            return False, "missing_comfyui_nodes:" + ",".join(missing_nodes)
        return True, ""

    return False, f"unknown_backend:{backend_id}"


def run_identity_pack_compare(
    char_id: str,
    *,
    backend_overrides: list[str] | None = None,
    angle_overrides: list[str] | None = None,
) -> None:
    """Compare Stage 2 identity generation across multiple backends.

    Writes to generated/identity_pack_compare/{backend}/{angle_name}/.
    Does NOT write canonical refs. Does NOT affect Stage 3.
    """
    from automation.character_factory.character import character_dir
    from automation.character_factory.runner import is_blender_ref, run_workflow
    from automation.character_factory.config import (
        generation_config, global_config, instantid_settings, models_dir,
        resolve_sdxl_vae_override,
    )
    from automation.character_factory.scoring import build_reference_embedding

    char = _load_char(char_id)
    client = _comfy()
    _require_comfy(client)
    _require_scoring_runtime("vfactory compare-identity-backends")

    cdir = character_dir(char_id)
    gen_cfg = generation_config().get("identity_pack", {})
    compare_cfg = gen_cfg.get("compare_lab", {})
    glob_cfg = global_config()
    defaults = glob_cfg.get("defaults", {})
    instantid_cfg = instantid_settings()

    # Angles: compare_lab.angles are plain strings; run_identity_pack angles are dicts
    raw_angles: list[str] = list(compare_cfg.get("angles", ["front", "left_three_quarter", "right_three_quarter"]))
    if angle_overrides:
        raw_angles = list(angle_overrides)
    # Build minimal angle dicts for _validated_blender_refs
    angle_dicts = [{"name": a} for a in raw_angles]

    backend_defs: list[dict] = list(compare_cfg.get("backends", [{"id": "instantid_sdxl", "label": "baseline"}]))
    if backend_overrides:
        backend_defs = [b for b in backend_defs if b["id"] in backend_overrides]

    # Master face
    master_imgs = (
        list((cdir / "refs" / "master_face").glob("*.png"))
        + list((cdir / "refs" / "master_face").glob("*.jpg"))
    )
    if not master_imgs:
        console.print("[red]No master face found. Run select-master first.[/red]")
        raise typer.Exit(1)
    selected_master_image = master_imgs[0]
    if is_blender_ref(selected_master_image):
        console.print(f"[red]Rejected identity source {selected_master_image}: Blender refs cannot become the master identity.[/red]")
        raise typer.Exit(1)
    master_embedding = build_reference_embedding([selected_master_image])
    if master_embedding is None:
        console.print(f"[red]Could not compute face embedding from master image: {selected_master_image}[/red]")
        raise typer.Exit(1)

    blender_refs, blender_ref_source = _blender_ref_images(cdir)
    valid_blender_refs_by_angle, blender_reports = _validated_blender_refs(
        blender_refs,
        angle_dicts,
        min_face_visibility=float(gen_cfg.get("blender_ref_min_face_visibility", 0.18)),
        announce=False,
    )

    console.print(f"\nCompare lab: {char_id} | {len(backend_defs)} backend(s) x {len(raw_angles)} angle(s)")
    if blender_refs:
        console.print(f"  Blender ref source: {blender_ref_source}")

    availability: dict[str, tuple[bool, str]] = {}
    for b in backend_defs:
        bid = b["id"]
        avail, reason = _compare_backend_availability(
            bid, b, client=client, models_dir_fn=models_dir, instantid_cfg=instantid_cfg
        )
        availability[bid] = (avail, reason)
        status = "[green]available[/green]" if avail else f"[red]blocked: {reason}[/red]"
        console.print(f"  backend {bid}: {status}")

    output_root = cdir / "generated" / "identity_pack_compare"
    family_policies = _identity_family_policies(gen_cfg)
    results_summary: list[dict] = []

    for b in backend_defs:
        bid = b["id"]
        blabel = b.get("label", bid)
        avail, block_reason = availability[bid]
        if not avail:
            for angle_name in raw_angles:
                results_summary.append({
                    "backend": bid, "angle": angle_name,
                    "status": "blocked", "reason": block_reason,
                    "output": None, "identity_sim": None, "face_visibility": None,
                })
            continue

        console.print(f"\n--- backend: {bid} ({blabel}) ---")
        for angle_name in raw_angles:
            angle_family = _identity_angle_family(angle_name)
            family_policy = dict(family_policies.get(angle_family) or {})
            angle_dir = output_root / bid / angle_name
            angle_dir.mkdir(parents=True, exist_ok=True)

            matched_refs = valid_blender_refs_by_angle.get(angle_name, [])
            angle_reports = [r for r in blender_reports if r.get("matched_angle") == angle_name]
            if not matched_refs and angle_name in EXPRESSION_ANGLES:
                matched_refs = valid_blender_refs_by_angle.get("front", [])
                angle_reports = [r for r in blender_reports if r.get("matched_angle") == "front"]
            pose_selection = _select_identity_pose_source(
                angle_name, matched_refs, selected_master_image, angle_reports, blender_reports
            )
            pose_source_image = pose_selection["pose_source_image"]
            identity_source_image = selected_master_image
            adapter_source_image = (
                pose_source_image if family_policy.get("adapter_source") == "pose" else identity_source_image
            )

            if bid in ("pulid_flux", "pulid_flux_dwpose", "pulid_flux_cannypose", "pulid_flux_hybrid_angles", "infiniteyou"):
                flux_ckpt = str(b.get("flux_checkpoint") or "flux1-dev.safetensors")
                fallback = str(b.get("flux_checkpoint_fallback") or "")
                if not (models_dir() / "checkpoints" / flux_ckpt).exists() and fallback:
                    if (models_dir() / "checkpoints" / fallback).exists():
                        flux_ckpt = fallback
                checkpoint_name = flux_ckpt
            else:
                checkpoint_name = _resolve_checkpoint_for_stage(char, defaults, gen_cfg, role="recommended_identity_checkpoint")

            is_flux_backend = bid in ("pulid_flux", "pulid_flux_dwpose", "pulid_flux_cannypose", "pulid_flux_hybrid_angles", "infiniteyou")
            vae_runtime = resolve_sdxl_vae_override(checkpoint_name, gen_cfg.get("vae_override"))

            params: dict[str, Any] = {
                "checkpoint": checkpoint_name,
                "width": defaults.get("image_width", 1024),
                "height": defaults.get("image_height", 1024),
                # FLUX uses cfg=1.0 and a small step count; SDXL uses generation.yaml values
                "steps": 4 if is_flux_backend else int(gen_cfg.get("steps", 35)) + int(family_policy.get("steps_bonus", 0)),
                "cfg_scale": 1.0 if is_flux_backend else round(
                    float(gen_cfg.get("cfg_scale", 7.0)) + float(family_policy.get("cfg_bonus", 0.0)), 2
                ),
                "sampler": "euler",
                "scheduler": "simple" if is_flux_backend else gen_cfg.get("scheduler", defaults.get("scheduler", "normal")),
                "positive_prompt": _join_prompt_parts([
                    _identity_stage_prompt_constraints(char),
                    char.get("hairstyle_lock_positive", ""),
                    _identity_stage_pose_prompt(angle_name),
                    _identity_family_prompt_guidance(angle_family),
                    _compose_stage_prompt(char, gen_cfg),
                    gen_cfg.get("structural_guidance_prompt", ""),
                ]),
                "negative_prompt": _join_prompt_parts([
                    char.get("hairstyle_lock_negative", ""),
                    _compose_stage_negative_prompt(char, gen_cfg),
                    _identity_stage_negative_prompt_constraints(),
                    _identity_stage_pose_negative_prompt(angle_name),
                    _identity_family_negative_guidance(angle_family),
                ]),
                "output_prefix": f"{char_id}_compare_{bid}_{angle_name}",
                "seed": random.randint(0, 2**32 - 1),
            }
            # FLUX backends embed their own 16-channel AE; do not inject SDXL VAE override.
            if vae_runtime["vae_name"] and not is_flux_backend:
                params["vae_name"] = vae_runtime["vae_name"]

            # concrete_backend tracks the actual injection backend used (relevant for hybrid routing)
            concrete_backend = bid

            if bid == "pulid_flux":
                effective_identity_backend = "pulid_flux"
                effective_identity_weight = float(b.get("pulid_weight") or 0.9)
                job_meta: dict = {"pulid_cfg": {
                    "pulid_model": b.get("pulid_model") or "pulid_flux_v0.9.1.safetensors",
                    "pulid_weight": effective_identity_weight,
                }}
            elif bid == "pulid_flux_dwpose":
                effective_identity_backend = "pulid_flux_dwpose"
                effective_identity_weight = float(b.get("pulid_weight") or 0.9)
                job_meta = {"pulid_dwpose_cfg": {
                    "pulid_model": b.get("pulid_model") or "pulid_flux_v0.9.1.safetensors",
                    "pulid_weight": effective_identity_weight,
                    "pose_controlnet": b.get("pose_controlnet") or "flux_union_controlnet.safetensors",
                    "pose_strength": float(b.get("pose_strength") or 0.6),
                    "pose_start": float(b.get("pose_start") or 0.0),
                    "pose_end": float(b.get("pose_end") or 0.8),
                }}
            elif bid == "pulid_flux_cannypose":
                effective_identity_backend = "pulid_flux_cannypose"
                effective_identity_weight = float(b.get("pulid_weight") or 0.9)
                job_meta = {"pulid_cannypose_cfg": {
                    "pulid_model": b.get("pulid_model") or "pulid_flux_v0.9.1.safetensors",
                    "pulid_weight": effective_identity_weight,
                    "pose_controlnet": b.get("pose_controlnet") or "flux_union_controlnet.safetensors",
                    "pose_strength": float(b.get("pose_strength") or 0.6),
                    "pose_start": float(b.get("pose_start") or 0.0),
                    "pose_end": float(b.get("pose_end") or 1.0),
                    "canny_low_threshold": int(b.get("canny_low_threshold") or 100),
                    "canny_high_threshold": int(b.get("canny_high_threshold") or 200),
                }}
            elif bid == "pulid_flux_hybrid_angles":
                # Route to cannypose for profile angles, dwpose for everything else.
                is_profile_angle = angle_name in ("left_profile", "right_profile")
                effective_identity_weight = float(b.get("pulid_weight") or 0.9)
                if is_profile_angle:
                    concrete_backend = "pulid_flux_cannypose"
                    effective_identity_backend = "pulid_flux_cannypose"
                    job_meta = {"pulid_cannypose_cfg": {
                        "pulid_model": b.get("pulid_model") or "pulid_flux_v0.9.1.safetensors",
                        "pulid_weight": effective_identity_weight,
                        "pose_controlnet": b.get("pose_controlnet") or "flux_union_controlnet.safetensors",
                        "pose_strength": float(b.get("canny_strength") or 0.6),
                        "pose_start": float(b.get("canny_start") or 0.0),
                        "pose_end": float(b.get("canny_end") or 1.0),
                        "canny_low_threshold": int(b.get("canny_low_threshold") or 100),
                        "canny_high_threshold": int(b.get("canny_high_threshold") or 200),
                    }}
                else:
                    concrete_backend = "pulid_flux_dwpose"
                    effective_identity_backend = "pulid_flux_dwpose"
                    job_meta = {"pulid_dwpose_cfg": {
                        "pulid_model": b.get("pulid_model") or "pulid_flux_v0.9.1.safetensors",
                        "pulid_weight": effective_identity_weight,
                        "pose_controlnet": b.get("pose_controlnet") or "flux_union_controlnet.safetensors",
                        "pose_strength": float(b.get("dwpose_strength") or 0.5),
                        "pose_start": float(b.get("dwpose_start") or 0.0),
                        "pose_end": float(b.get("dwpose_end") or 0.8),
                    }}
            elif bid == "infiniteyou":
                effective_identity_backend = "infiniteyou"
                effective_identity_weight = float(b.get("infiniteyou_weight") or 1.0)
                job_meta = {"infiniteyou_cfg": {
                    "infiniteyou_model": b.get("infiniteyou_model") or "infiniteyou_controlnet.safetensors",
                    "infiniteyou_image_proj": b.get("infiniteyou_image_proj") or "infiniteyou_image_proj.safetensors",
                    "infiniteyou_weight": effective_identity_weight,
                }}
            else:
                effective_identity_backend = "instantid_sdxl"
                effective_identity_weight = round(
                    float(instantid_cfg["weight"]) * float(family_policy.get("identity_weight_scale", 1.0)), 3
                )
                job_meta = {}

            if concrete_backend != bid:
                console.print(f"  angle: {angle_name} | backend: {bid} → {concrete_backend}")
            else:
                console.print(f"  angle: {angle_name} | backend: {bid}")
            try:
                imgs = run_workflow(
                    client, "02_identity_pack",
                    params=params,
                    output_dir=angle_dir,
                    ref_image_path=str(pose_source_image),
                    identity_source_image=str(identity_source_image),
                    adapter_source_image=str(adapter_source_image),
                    pose_source_image=str(pose_source_image),
                    identity_weight=effective_identity_weight,
                    allow_synthetic_adapter_source=bool(family_policy.get("allow_synthetic_adapter_source", False)),
                    ipadapter_provider=gen_cfg.get("ipadapter_provider", "CUDA"),
                    ipadapter_lora_strength=round(
                        float(gen_cfg.get("ipadapter_lora_strength", 0.6))
                        * float(family_policy.get("ipadapter_lora_strength_scale", 1.0)),
                        2,
                    ),
                    identity_backend=effective_identity_backend,
                    count=1,
                    job_metadata=job_meta,
                )
            except Exception as exc:
                console.print(f"    [red]error: {exc}[/red]")
                results_summary.append({
                    "backend": bid, "angle": angle_name, "effective_backend": concrete_backend,
                    "status": "error", "reason": str(exc),
                    "output": None, "identity_sim": None, "face_visibility": None,
                })
                continue

            if imgs:
                val = _identity_pack_output_validator(
                    imgs[0],
                    angle_name=angle_name,
                    job_id=f"compare:{bid}:{angle_name}",
                    identity_source_image=identity_source_image,
                    pose_source_image=pose_source_image,
                    master_embedding=master_embedding,
                    required_pose_match=pose_selection["required_pose_match"],
                    used_pose_fallback=pose_selection["used_pose_fallback"],
                    pose_match_confident=pose_selection["pose_match_confident"],
                    profile_preflight_override_used=False,
                    positive_prompt=str(params["positive_prompt"]),
                    negative_prompt=str(params["negative_prompt"]),
                    cfg_scale=float(params["cfg_scale"]),
                    steps=int(params["steps"]),
                    allow_crop_warnings=True,
                    expression_yaw_tolerance=_expression_yaw_tolerance(gen_cfg),
                    front_yaw_tolerance=_front_yaw_tolerance(gen_cfg),
                    profile_min_abs_yaw=_profile_min_abs_yaw(gen_cfg),
                    family_policy=family_policy,
                )
                status_str = "accepted" if val["accepted"] else "rejected"
                id_sim = val["identity_similarity_to_master"]
                face_vis = val["face_visibility_score"]
                id_sim_text = f"{id_sim:.3f}" if id_sim is not None else "None"
                console.print(
                    f"    status: {status_str} | face_vis: {face_vis:.2f} | identity_sim: {id_sim_text}"
                )
                results_summary.append({
                    "backend": bid, "angle": angle_name, "effective_backend": concrete_backend,
                    "status": status_str, "reason": val.get("reason", ""),
                    "output": str(imgs[0]),
                    "identity_sim": id_sim, "face_visibility": face_vis,
                })
            else:
                console.print("    [red]no output generated[/red]")
                results_summary.append({
                    "backend": bid, "angle": angle_name, "effective_backend": concrete_backend,
                    "status": "no_output", "reason": "run_workflow returned no images",
                    "output": None, "identity_sim": None, "face_visibility": None,
                })

    # Comparison table
    console.print("\n=== Compare Lab Results ===")
    console.print(f"{'backend':<22} {'angle':<28} {'status':<10} {'id_sim':<8} {'face_vis':<10} reason")
    console.print("-" * 96)
    for row in results_summary:
        id_sim_s = f"{row['identity_sim']:.3f}" if row["identity_sim"] is not None else "—"
        face_vis_s = f"{row['face_visibility']:.2f}" if row["face_visibility"] is not None else "—"
        reason_s = row["reason"]
        effective = row.get("effective_backend", row["backend"])
        if effective != row["backend"]:
            reason_s = f"[via:{effective}] {reason_s}"
        console.print(
            f"{row['backend']:<22} {row['angle']:<28} {row['status']:<10} {id_sim_s:<8} {face_vis_s:<10} {reason_s}"
        )
