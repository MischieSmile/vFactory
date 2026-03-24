"""Phase 2 ownership: Category B.

Orchestration ownership declared in ``src/vfactory/``.
Physical move to ``src/vfactory/`` deferred to Phase 3.
Do NOT add new public API here; extend via ``src/vfactory/core/`` modules.
"""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean
from typing import Any, Optional

try:
    import numpy as np
except ModuleNotFoundError:  # pragma: no cover - environment-dependent
    np = None  # type: ignore[assignment]

from .dataset_expansion import (
    DatasetExpansionSettings,
    load_dataset_expansion_settings,
    load_expansion_manifest,
)
try:
    from .scoring import (
        build_reference_embedding,
        estimate_head_pitch,
        estimate_head_yaw,
        get_face_diagnostics,
        score_image,
    )
    _SCORING_IMPORT_ERROR: Optional[BaseException] = None
except ModuleNotFoundError as exc:  # pragma: no cover - environment-dependent
    build_reference_embedding = None  # type: ignore[assignment]
    estimate_head_pitch = None  # type: ignore[assignment]
    estimate_head_yaw = None  # type: ignore[assignment]
    get_face_diagnostics = None  # type: ignore[assignment]
    score_image = None  # type: ignore[assignment]
    _SCORING_IMPORT_ERROR = exc


def _require_curation_runtime() -> None:
    if np is None:
        raise RuntimeError("dataset curation requires numpy")
    if _SCORING_IMPORT_ERROR is not None:
        raise RuntimeError(f"dataset curation scoring runtime unavailable: {_SCORING_IMPORT_ERROR}")


def _dedupe_list(values: list[str]) -> list[str]:
    seen: set[str] = set()
    deduped: list[str] = []
    for raw in values:
        value = str(raw).strip()
        if not value:
            continue
        key = value.lower()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(value)
    return deduped


def _safe_mean(values: list[float]) -> Optional[float]:
    if not values:
        return None
    return float(fmean(values))


def _clip01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _load_image(path: Path):
    try:
        import cv2
    except ImportError:  # pragma: no cover - runtime dependency guard
        return None
    return cv2.imread(str(path))


def _face_bbox_xywh(face_bbox: Optional[dict], face_diag: dict) -> Optional[tuple[int, int, int, int]]:
    if face_bbox:
        return (
            int(face_bbox.get("x", 0)),
            int(face_bbox.get("y", 0)),
            int(face_bbox.get("w", 0)),
            int(face_bbox.get("h", 0)),
        )
    bbox = face_diag.get("bbox")
    if bbox and len(bbox) >= 4:
        x0, y0, x1, y1 = bbox[:4]
        return int(x0), int(y0), int(max(1.0, x1 - x0)), int(max(1.0, y1 - y0))
    return None


def _contrast_score(img_bgr) -> float:
    import cv2

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return _clip01(float(gray.std()) / 64.0)


def _skin_texture_score(img_bgr, face_box: Optional[tuple[int, int, int, int]]) -> Optional[float]:
    if face_box is None:
        return None
    import cv2

    x, y, w, h = face_box
    x0 = max(0, x + int(0.12 * w))
    y0 = max(0, y + int(0.12 * h))
    x1 = min(img_bgr.shape[1], x + int(0.88 * w))
    y1 = min(img_bgr.shape[0], y + int(0.88 * h))
    if x1 <= x0 or y1 <= y0:
        return None
    roi = img_bgr[y0:y1, x0:x1]
    if roi.size == 0:
        return None
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    high_freq = float(np.mean(np.abs(gray.astype(np.float32) - blurred.astype(np.float32))))
    return _clip01((lap_var / 140.0) * 0.6 + (high_freq / 18.0) * 0.4)


def _eye_region_features(img_bgr, face_box: Optional[tuple[int, int, int, int]]) -> Optional[np.ndarray]:
    if face_box is None:
        return None
    import cv2

    x, y, w, h = face_box
    x0 = max(0, x + int(0.10 * w))
    y0 = max(0, y + int(0.18 * h))
    x1 = min(img_bgr.shape[1], x + int(0.90 * w))
    y1 = min(img_bgr.shape[0], y + int(0.52 * h))
    if x1 <= x0 or y1 <= y0:
        return None
    roi = img_bgr[y0:y1, x0:x1]
    if roi.size == 0:
        return None
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 40, 120)
    features = np.array(
        [
            float(gray.mean()) / 255.0,
            min(1.0, float(gray.std()) / 64.0),
            float((edges > 0).mean()),
            float((gray < 70).mean()),
        ],
        dtype=np.float32,
    )
    return features


def _build_glasses_reference_profile(reference_images: list[Path]) -> Optional[np.ndarray]:
    features: list[np.ndarray] = []
    for path in reference_images:
        img_bgr = _load_image(path)
        if img_bgr is None:
            continue
        diagnostics = get_face_diagnostics(path)
        face_box = _face_bbox_xywh(None, diagnostics)
        eye_features = _eye_region_features(img_bgr, face_box)
        if eye_features is not None:
            features.append(eye_features)
    if not features:
        return None
    return np.mean(np.stack(features, axis=0), axis=0)


def _glasses_consistency_score(candidate_features: Optional[np.ndarray], reference_profile: Optional[np.ndarray]) -> Optional[float]:
    if candidate_features is None or reference_profile is None:
        return None
    distance = float(np.linalg.norm(candidate_features - reference_profile))
    return _clip01(1.0 - (distance / 1.2))


def _face_geometry_score(face_diag: dict) -> Optional[float]:
    kps = face_diag.get("kps")
    if not kps or len(kps) < 5:
        return None
    pts = np.asarray(kps[:5], dtype=np.float32)
    left_eye, right_eye, nose, left_mouth, right_mouth = pts
    interpupil = float(np.linalg.norm(right_eye - left_eye))
    mouth_width = float(np.linalg.norm(right_mouth - left_mouth))
    if interpupil < 1.0 or mouth_width < 1.0:
        return 0.0
    eye_mid = (left_eye + right_eye) * 0.5
    mouth_mid = (left_mouth + right_mouth) * 0.5
    eye_tilt = abs(float(left_eye[1] - right_eye[1])) / interpupil
    mouth_tilt = abs(float(left_mouth[1] - right_mouth[1])) / mouth_width
    nose_balance = abs((float(nose[0]) - float(left_eye[0])) - (float(right_eye[0]) - float(nose[0]))) / interpupil
    mouth_balance = abs(float(mouth_mid[0]) - float(nose[0])) / interpupil
    vertical_den = max(1.0, float(mouth_mid[1] - eye_mid[1]))
    vertical_ratio = (float(nose[1]) - float(eye_mid[1])) / vertical_den
    vertical_penalty = abs(vertical_ratio - 0.46) / 0.46
    score = 1.0 - min(
        1.0,
        (eye_tilt * 0.22)
        + (mouth_tilt * 0.18)
        + (nose_balance * 0.30)
        + (mouth_balance * 0.20)
        + (vertical_penalty * 0.32),
    )
    return _clip01(score)


def _ai_artifact_score(
    *,
    contrast_score: float,
    skin_texture_score: Optional[float],
    face_geometry_score: Optional[float],
) -> float:
    skin = 0.4 if skin_texture_score is None else skin_texture_score
    geom = 0.5 if face_geometry_score is None else face_geometry_score
    naturalness = (contrast_score * 0.34) + (skin * 0.38) + (geom * 0.28)
    return _clip01(1.0 - naturalness)


def _blank_face_region(img_bgr, face_box: Optional[tuple[int, int, int, int]]):
    if face_box is None:
        return img_bgr
    masked = img_bgr.copy()
    x, y, w, h = face_box
    mean_color = tuple(int(v) for v in img_bgr.mean(axis=(0, 1)))
    x0 = max(0, x - int(0.08 * w))
    y0 = max(0, y - int(0.08 * h))
    x1 = min(masked.shape[1], x + int(1.08 * w))
    y1 = min(masked.shape[0], y + int(1.08 * h))
    masked[y0:y1, x0:x1] = mean_color
    return masked


def _phash(img_bgr, face_box: Optional[tuple[int, int, int, int]] = None) -> Optional[int]:
    if img_bgr is None:
        return None
    import cv2

    src = _blank_face_region(img_bgr, face_box) if face_box is not None else img_bgr
    gray = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
    dct = cv2.dct(np.float32(small))
    low = dct[:8, :8]
    values = low.flatten()[1:]
    median = float(np.median(values))
    bits = 0
    for value in values:
        bits = (bits << 1) | int(float(value) > median)
    return bits


def _hash_similarity(a: Optional[int], b: Optional[int], bit_count: int = 63) -> Optional[float]:
    if a is None or b is None:
        return None
    distance = (int(a) ^ int(b)).bit_count()
    return _clip01(1.0 - (distance / float(bit_count)))


def _composition_signature(
    *,
    face_box: Optional[tuple[int, int, int, int]],
    image_shape: Optional[tuple[int, int]],
    yaw: Optional[float],
    pitch: Optional[float],
) -> Optional[np.ndarray]:
    if face_box is None or image_shape is None:
        return None
    height, width = image_shape
    if width <= 0 or height <= 0:
        return None
    x, y, w, h = face_box
    cx = (x + (w * 0.5)) / float(width)
    cy = (y + (h * 0.5)) / float(height)
    area = (w * h) / float(width * height)
    return np.array(
        [
            cx,
            cy,
            area,
            (yaw or 0.0) / 90.0,
            (pitch or 0.0) / 90.0,
        ],
        dtype=np.float32,
    )


def _composition_similarity(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> Optional[float]:
    if a is None or b is None:
        return None
    diff = np.abs(a - b)
    return _clip01(1.0 - float(diff.mean()) / 0.35)


def _metric_below(value: Optional[float], threshold: Optional[float]) -> bool:
    return threshold is not None and value is not None and float(value) < float(threshold)


def _metric_above(value: Optional[float], threshold: Optional[float]) -> bool:
    return threshold is not None and value is not None and float(value) > float(threshold)


def _reference_image_pools(cdir: Path) -> dict[str, list[Path]]:
    from .character import collect_image_files

    identity_pack, _excluded_identity = collect_image_files(cdir / "generated" / "identity_pack", recursive=True)
    master, _excluded_master = collect_image_files(cdir / "refs" / "master_face", recursive=False)
    return {
        "identity_pack": [path for path in identity_pack if path.exists()],
        "master": [path for path in master if path.exists()],
    }


def _weighted_reference_paths(
    *,
    master_refs: list[Path],
    approved_identity_refs: list[Path],
    settings: DatasetExpansionSettings,
) -> list[Path]:
    weighted: list[Path] = []
    weighted.extend(master_refs * max(1, int(settings.identity.master_reference_weight)))
    weighted.extend(
        approved_identity_refs * max(1, int(settings.identity.identity_pack_reference_weight))
    )
    if weighted:
        return weighted
    return master_refs + approved_identity_refs


def _build_reference_anchors(cdir: Path, settings: DatasetExpansionSettings) -> dict[str, Any]:
    _require_curation_runtime()
    pools = _reference_image_pools(cdir)
    master_refs = pools["master"]
    identity_refs = pools["identity_pack"]
    master_embedding = build_reference_embedding(master_refs) if master_refs else None
    approved_identity_refs: list[Path] = []
    rejected_identity_refs: list[dict[str, Any]] = []
    for path in identity_refs:
        if master_embedding is None or score_image is None:
            approved_identity_refs.append(path)
            continue
        base = score_image(path, master_embedding=master_embedding, profile=settings.validation.base_profile)
        identity_score = base.get("identity_score")
        photographic_score = base.get("photographic_score")
        visibility_score = base.get("face_visibility_score")
        if _metric_below(identity_score, settings.identity.identity_pack_anchor_identity_score_min):
            rejected_identity_refs.append({
                "path": str(path),
                "reason": "identity_anchor_score",
                "scores": base,
            })
            continue
        if _metric_below(photographic_score, settings.identity.identity_pack_anchor_photographic_score_min):
            rejected_identity_refs.append({
                "path": str(path),
                "reason": "identity_anchor_photographic_score",
                "scores": base,
            })
            continue
        if _metric_below(visibility_score, settings.identity.identity_pack_anchor_face_visibility_min):
            rejected_identity_refs.append({
                "path": str(path),
                "reason": "identity_anchor_face_visibility",
                "scores": base,
            })
            continue
        approved_identity_refs.append(path)
    effective_identity_refs = approved_identity_refs or identity_refs
    selected_reference_images = _weighted_reference_paths(
        master_refs=master_refs,
        approved_identity_refs=effective_identity_refs,
        settings=settings,
    )
    reference_embedding = build_reference_embedding(selected_reference_images) if selected_reference_images else None
    if reference_embedding is None and master_embedding is not None:
        reference_embedding = master_embedding
    selected_physical_refs = _dedupe_list([str(path) for path in master_refs + effective_identity_refs])
    return {
        "reference_embedding": reference_embedding,
        "master_refs": master_refs,
        "identity_pack_refs": identity_refs,
        "approved_identity_pack_refs": effective_identity_refs,
        "rejected_identity_pack_refs": rejected_identity_refs,
        "selected_reference_images": [Path(path) for path in selected_physical_refs],
        "selected_reference_weighted_images": selected_reference_images,
    }


def _append_soft_penalty(item: dict, reason: str, weight: float, related_metric: Optional[str] = None, value: Optional[float] = None) -> None:
    penalties = list(item.get("soft_penalties") or [])
    if any(entry.get("reason") == reason for entry in penalties):
        return
    penalty = {
        "reason": reason,
        "weight": float(round(weight, 4)),
    }
    if related_metric:
        penalty["metric"] = related_metric
    if value is not None:
        penalty["value"] = None if value is None else float(round(value, 4))
    penalties.append(penalty)
    item["soft_penalties"] = penalties
    item["soft_penalty_total"] = float(round(sum(float(entry.get("weight", 0.0)) for entry in penalties), 4))


def evaluate_candidate_metrics(
    *,
    metrics: dict[str, Optional[float]],
    settings: DatasetExpansionSettings,
    context: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    hard = settings.validation.hard_reject
    review = settings.validation.review_minimum
    heuristics = settings.validation.heuristics
    context = context or {}
    axes = dict(context.get("axes") or {})
    flags = dict(context.get("flags") or {})
    quality_regime = str(axes.get("quality_regime") or "")
    low_light_like = bool(flags.get("low_light") or quality_regime in {"phone_camera", "slight_exposure_miss"} or axes.get("lighting") in {"low_light_evening", "mixed_screen_light"})
    phone_like = quality_regime in {"phone_camera", "slight_jpeg", "slight_exposure_miss"}
    contrast_hard_min = hard.contrast_score_min
    contrast_review_min = review.contrast_score_min
    skin_hard_min = hard.skin_texture_score_min
    skin_review_min = review.skin_texture_score_min
    if contrast_hard_min is not None:
        contrast_hard_min = float(contrast_hard_min) - (float(heuristics.low_light_contrast_relaxation) if low_light_like else 0.0) - (float(heuristics.phone_contrast_relaxation) if phone_like else 0.0)
    if contrast_review_min is not None:
        contrast_review_min = float(contrast_review_min) - (float(heuristics.low_light_contrast_relaxation) if low_light_like else 0.0) - (float(heuristics.phone_contrast_relaxation) if phone_like else 0.0)
    if skin_hard_min is not None:
        skin_hard_min = float(skin_hard_min) - (float(heuristics.low_light_texture_relaxation) if low_light_like else 0.0) - (float(heuristics.phone_texture_relaxation) if phone_like else 0.0)
    if skin_review_min is not None:
        skin_review_min = float(skin_review_min) - (float(heuristics.low_light_texture_relaxation) if low_light_like else 0.0) - (float(heuristics.phone_texture_relaxation) if phone_like else 0.0)
    hard_failures: list[str] = []
    review_reasons: list[str] = []
    soft_penalties: list[dict[str, Any]] = []

    if _metric_below(metrics.get("identity_score"), hard.identity_score_min):
        hard_failures.append("identity_drift")
    if _metric_below(metrics.get("face_visibility_score"), hard.face_visibility_min):
        hard_failures.append("face_visibility")
    if _metric_below(metrics.get("photographic_score"), hard.photographic_score_min):
        hard_failures.append("photographic_score")
    if _metric_below(metrics.get("blur_score"), hard.blur_score_min):
        hard_failures.append("blur_score")
    if _metric_below(metrics.get("contrast_score"), contrast_hard_min):
        hard_failures.append("low_contrast")
    if _metric_below(metrics.get("skin_texture_score"), skin_hard_min):
        hard_failures.append("plastic_skin")
    if _metric_below(metrics.get("glasses_consistency_score"), hard.glasses_consistency_min):
        hard_failures.append("glasses_drift")
    if _metric_below(metrics.get("face_geometry_score"), hard.face_geometry_score_min):
        hard_failures.append("facial_geometry")

    ai_hard_fail = _metric_above(metrics.get("ai_artifact_score"), hard.ai_artifact_score_max)
    ai_confirmed = any(reason in hard_failures for reason in ("plastic_skin", "facial_geometry", "low_contrast", "photographic_score"))
    if ai_hard_fail and ai_confirmed:
        hard_failures.append("ai_look")
    elif ai_hard_fail:
        soft_penalties.append({
            "reason": "ai_look_soft",
            "metric": "ai_artifact_score",
            "value": metrics.get("ai_artifact_score"),
            "weight": float(heuristics.ai_look_soft_penalty_weight),
        })

    if metrics.get("identity_score") is None:
        review_reasons.append("identity_score_missing")
    if _metric_below(metrics.get("identity_score"), review.identity_score_min):
        review_reasons.append("identity_similarity_borderline")
    if _metric_below(metrics.get("contrast_score"), contrast_review_min):
        review_reasons.append("contrast_borderline")
    if _metric_below(metrics.get("skin_texture_score"), skin_review_min):
        review_reasons.append("skin_texture_borderline")
    if _metric_below(metrics.get("glasses_consistency_score"), review.glasses_consistency_min):
        review_reasons.append("glasses_borderline")
    if _metric_below(metrics.get("face_geometry_score"), review.face_geometry_score_min):
        review_reasons.append("geometry_borderline")
    if _metric_above(metrics.get("ai_artifact_score"), review.ai_artifact_score_max):
        review_reasons.append("ai_artifact_borderline")

    for metric_name, rule in settings.validation.soft_penalties.items():
        if metric_name == "ai_artifact_score" and any(entry.get("reason") == "ai_look_soft" for entry in soft_penalties):
            continue
        value = metrics.get(metric_name)
        if value is None:
            continue
        rule_min = float(rule.min) if rule.min is not None else None
        if metric_name == "contrast_score" and rule_min is not None:
            rule_min -= (float(heuristics.low_light_contrast_relaxation) if low_light_like else 0.0)
            rule_min -= (float(heuristics.phone_contrast_relaxation) if phone_like else 0.0)
        if metric_name == "skin_texture_score" and rule_min is not None:
            rule_min -= (float(heuristics.low_light_texture_relaxation) if low_light_like else 0.0)
            rule_min -= (float(heuristics.phone_texture_relaxation) if phone_like else 0.0)
        severity = 0.0
        if rule_min is not None and value < rule_min:
            denom = max(abs(rule_min), 1e-6)
            severity = max(severity, min(1.0, (rule_min - float(value)) / denom))
        if rule.max is not None and value > float(rule.max):
            denom = max(abs(float(rule.max)), 1e-6)
            severity = max(severity, min(1.0, (float(value) - float(rule.max)) / denom))
        if severity <= 0.0 or float(rule.weight) <= 0.0:
            continue
        soft_penalties.append({
            "reason": f"{metric_name}_soft",
            "metric": metric_name,
            "value": value,
            "weight": float(round(max(0.02, float(rule.weight) * max(0.25, severity)), 4)),
        })

    visible_hands = bool(flags.get("visible_hands") or "hand_near_face" in list(context.get("imperfection_names") or []))
    if visible_hands:
        ai_artifact = float(metrics.get("ai_artifact_score") or 0.0)
        geometry = float(metrics.get("face_geometry_score") or 1.0)
        if ai_artifact >= float(heuristics.hand_quality_ai_artifact_min) or geometry <= float(heuristics.hand_quality_geometry_max):
            soft_penalties.append({
                "reason": "hand_quality_soft",
                "metric": "visible_hands",
                "value": 1.0,
                "weight": float(heuristics.hand_quality_soft_penalty_weight),
            })

    components = {
        "identity_score": float(metrics.get("identity_score") or 0.0) * 0.28,
        "blur_score": float(metrics.get("blur_score") or 0.0) * 0.10,
        "photographic_score": float(metrics.get("photographic_score") or 0.0) * 0.12,
        "face_visibility_score": float(metrics.get("face_visibility_score") or 0.0) * 0.10,
        "contrast_score": float(metrics.get("contrast_score") or 0.0) * 0.10,
        "skin_texture_score": float(metrics.get("skin_texture_score") or 0.0) * 0.12,
        "glasses_consistency_score": float(metrics.get("glasses_consistency_score") or 0.45) * 0.08,
        "face_geometry_score": float(metrics.get("face_geometry_score") or 0.45) * 0.05,
        "naturalness_score": (1.0 - float(metrics.get("ai_artifact_score") or 0.0)) * 0.05,
    }
    base_score = float(round(sum(components.values()), 4))
    soft_total = float(round(sum(float(entry.get("weight", 0.0)) for entry in soft_penalties), 4))
    final_score = float(round(max(0.0, base_score - soft_total), 4))
    review_penalty_floor = max(0.08, float(settings.validation.calibration.borderline_margin) * 2.0)

    if hard_failures:
        decision = "reject"
        decision_reason = ",".join(_dedupe_list(hard_failures))
    elif review_reasons or soft_total >= review_penalty_floor:
        decision = "review"
        decision_reason = ",".join(_dedupe_list(review_reasons or [entry["reason"] for entry in soft_penalties]))
    else:
        decision = "pass"
        decision_reason = "auto_pass"

    return {
        "hard_gate_failures": _dedupe_list(hard_failures),
        "review_reasons": _dedupe_list(review_reasons),
        "soft_penalties": soft_penalties,
        "validator_components": {key: float(round(value, 4)) for key, value in components.items()},
        "validator_score_before_penalties": base_score,
        "soft_penalty_total": soft_total,
        "composite_score": final_score,
        "decision": decision,
        "decision_reason": decision_reason,
    }


def _flatten_generated_samples(manifest: Optional[dict], expansion_dir: Path) -> list[dict]:
    if manifest and manifest.get("generated_samples"):
        flat: list[dict] = []
        for sample in manifest.get("generated_samples", []):
            outputs = sample.get("outputs") or []
            if not outputs:
                continue
            for output_path in outputs:
                flat.append({
                    "path": output_path,
                    "sample_id": sample.get("sample_id"),
                    "profile": sample.get("profile") or sample.get("output_dir", "legacy"),
                    "output_dir": sample.get("output_dir") or sample.get("profile", "legacy"),
                    "cluster_key": sample.get("cluster_key") or sample.get("profile", "legacy"),
                    "axes": dict(sample.get("axes") or {}),
                    "imperfection_names": list(sample.get("imperfection_names") or []),
                    "flags": dict(sample.get("flags") or {}),
                    "caption_blueprint": dict(sample.get("caption_blueprint") or {}),
                    "prompt_blocks": dict(sample.get("prompt_blocks") or {}),
                    "generation_params": dict(sample.get("generation_params") or {}),
                    "quota_matches": list(sample.get("quota_matches") or []),
                    "planning_scores": dict(sample.get("planning_scores") or {}),
                    "policy_notes": list(sample.get("policy_notes") or []),
                    "backend_config": dict(sample.get("backend_config") or {}),
                    "quality_mode": sample.get("quality_mode", ""),
                    "risk_flags": list(sample.get("risk_flags") or []),
                    "reference_pool": sample.get("reference_pool"),
                    "positive_prompt": sample.get("positive_prompt", ""),
                    "negative_prompt": sample.get("negative_prompt", ""),
                })
        if flat:
            return flat

    flat = []
    for profile_dir in sorted(expansion_dir.iterdir()):
        if not profile_dir.is_dir():
            continue
        for image_path in sorted(profile_dir.glob("*.png")) + sorted(profile_dir.glob("*.jpg")):
            flat.append({
                "path": str(image_path),
                "sample_id": image_path.stem,
                "profile": profile_dir.name,
                "output_dir": profile_dir.name,
                "cluster_key": profile_dir.name,
                "axes": {"framing": profile_dir.name},
                "imperfection_names": [],
                "flags": {},
                "caption_blueprint": {},
                "positive_prompt": "",
                "negative_prompt": "",
            })
    return flat


def build_caption_for_item(
    *,
    char: dict,
    settings: DatasetExpansionSettings,
    item: dict,
) -> str:
    trigger = str(char.get("trigger_token") or char.get("id") or "").strip()
    blueprint = dict(item.get("caption_blueprint") or {})
    core_tags = _dedupe_list(
        list(blueprint.get("core_identity_tags") or [])
        + list(settings.captions.core_identity_tags)
    )
    variable_tags = _dedupe_list(list(blueprint.get("variable_tags") or []))
    if not variable_tags:
        axes = item.get("axes") or {}
        for axis_name in settings.captions.variable_axes or settings.axis_order():
            value = axes.get(axis_name)
            if value:
                variable_tags.append(str(value).replace("_", " "))
        variable_tags.extend(str(name).replace("_", " ") for name in item.get("imperfection_names") or [])
        variable_tags = _dedupe_list(variable_tags)
    tags = []
    if settings.captions.include_trigger and trigger:
        tags.append(trigger)
    tags.extend(core_tags)
    max_variable = max(1, int(settings.captions.max_tags) - len(tags))
    tags.extend(variable_tags[:max_variable])
    return ", ".join(_dedupe_list(tags))


def _analyze_candidate(
    *,
    item: dict,
    char: dict,
    settings: DatasetExpansionSettings,
    reference_embedding,
    glasses_reference,
) -> dict:
    path = Path(item["path"])
    base = score_image(path, master_embedding=reference_embedding, profile=settings.validation.base_profile)
    result = {
        **item,
        **base,
        "caption": "",
        "composite_score": 0.0,
        "validator_score_before_penalties": 0.0,
        "soft_penalty_total": 0.0,
        "contrast_score": None,
        "skin_texture_score": None,
        "glasses_consistency_score": None,
        "face_geometry_score": None,
        "ai_artifact_score": None,
        "background_hash": None,
        "image_hash": None,
        "composition_signature": None,
        "head_yaw_estimate": None,
        "head_pitch_estimate": None,
        "hard_gate_failures": [],
        "review_reasons": [],
        "soft_penalties": [],
        "validator_components": {},
        "reject_reasons": [],
        "selection_status": "pending",
        "selection_reason": "",
        "selected_for_dataset": False,
        "calibration_bucket": "",
        "false_reject_review_candidate": False,
    }
    if not path.exists():
        result["decision"] = "reject"
        result["decision_reason"] = "missing_file"
        result["hard_gate_failures"] = ["missing_file"]
        result["reject_reasons"] = ["missing_file"]
        return result

    img_bgr = _load_image(path)
    if img_bgr is None:
        result["decision"] = "reject"
        result["decision_reason"] = "decode_failed"
        result["hard_gate_failures"] = ["decode_failed"]
        result["reject_reasons"] = ["decode_failed"]
        return result

    face_diag = get_face_diagnostics(path)
    face_box = _face_bbox_xywh(result.get("face_bbox"), face_diag)
    yaw = estimate_head_yaw(path)
    pitch = estimate_head_pitch(path)
    contrast = _contrast_score(img_bgr)
    skin_texture = _skin_texture_score(img_bgr, face_box)
    glasses_features = _eye_region_features(img_bgr, face_box)
    glasses_score = _glasses_consistency_score(glasses_features, glasses_reference)
    geometry_score = _face_geometry_score(face_diag)
    ai_score = _ai_artifact_score(
        contrast_score=contrast,
        skin_texture_score=skin_texture,
        face_geometry_score=geometry_score,
    )
    image_hash = _phash(img_bgr)
    background_hash = _phash(img_bgr, face_box=face_box)
    composition_signature = _composition_signature(
        face_box=face_box,
        image_shape=img_bgr.shape[:2],
        yaw=yaw,
        pitch=pitch,
    )

    result.update({
        "caption": build_caption_for_item(char=char, settings=settings, item=item),
        "contrast_score": float(round(contrast, 4)),
        "skin_texture_score": None if skin_texture is None else float(round(skin_texture, 4)),
        "glasses_consistency_score": None if glasses_score is None else float(round(glasses_score, 4)),
        "face_geometry_score": None if geometry_score is None else float(round(geometry_score, 4)),
        "ai_artifact_score": float(round(ai_score, 4)),
        "background_hash": background_hash,
        "image_hash": image_hash,
        "composition_signature": composition_signature.tolist() if composition_signature is not None else None,
        "head_yaw_estimate": yaw,
        "head_pitch_estimate": pitch,
    })

    metrics = {
        "identity_score": result.get("identity_score"),
        "face_visibility_score": result.get("face_visibility_score"),
        "photographic_score": result.get("photographic_score"),
        "blur_score": result.get("blur_score"),
        "contrast_score": result.get("contrast_score"),
        "skin_texture_score": result.get("skin_texture_score"),
        "glasses_consistency_score": result.get("glasses_consistency_score"),
        "face_geometry_score": result.get("face_geometry_score"),
        "ai_artifact_score": result.get("ai_artifact_score"),
    }
    evaluated = evaluate_candidate_metrics(metrics=metrics, settings=settings, context=item)
    result.update(evaluated)
    result["reject_reasons"] = _dedupe_list(
        list(result.get("hard_gate_failures") or [])
        + list(result.get("review_reasons") or [])
        + [entry.get("reason", "") for entry in result.get("soft_penalties") or [] if entry.get("reason")]
    )
    return result


def _reason_append(item: dict, reason: str) -> None:
    reasons = [part for part in str(item.get("decision_reason", "")).split(",") if part]
    if reason not in reasons:
        reasons.append(reason)
    item["decision_reason"] = ",".join(reasons)
    reject_reasons = list(item.get("reject_reasons") or [])
    if reason not in reject_reasons:
        reject_reasons.append(reason)
    item["reject_reasons"] = reject_reasons


def _refresh_decision_from_penalties(item: dict, settings: DatasetExpansionSettings) -> None:
    if item.get("decision") == "reject":
        return
    penalty_total = float(item.get("soft_penalty_total") or 0.0)
    review_penalty_floor = max(0.08, float(settings.validation.calibration.borderline_margin) * 2.0)
    if item.get("review_reasons") or penalty_total >= review_penalty_floor:
        item["decision"] = "review"
        reasons = list(item.get("review_reasons") or [])
        reasons.extend(entry.get("reason") for entry in item.get("soft_penalties") or [] if entry.get("reason"))
        item["decision_reason"] = ",".join(_dedupe_list([reason for reason in reasons if reason]))
    else:
        item["decision"] = "pass"
        item["decision_reason"] = "auto_pass"


def _apply_similarity_rejections(items: list[dict], settings: DatasetExpansionSettings) -> list[dict]:
    pair_stats: list[dict] = []
    active = [item for item in items if item.get("decision") != "reject"]
    for index, first in enumerate(active):
        first_sig = np.asarray(first["composition_signature"], dtype=np.float32) if first.get("composition_signature") else None
        for second in active[index + 1:]:
            second_sig = np.asarray(second["composition_signature"], dtype=np.float32) if second.get("composition_signature") else None
            overall_similarity = _hash_similarity(first.get("image_hash"), second.get("image_hash"))
            background_similarity = _hash_similarity(first.get("background_hash"), second.get("background_hash"))
            pose_similarity = _composition_similarity(first_sig, second_sig)
            first_axes = first.get("axes") or {}
            second_axes = second.get("axes") or {}
            same_environment = first_axes.get("environment") == second_axes.get("environment")
            same_framing = first_axes.get("framing") == second_axes.get("framing")
            same_profile = first.get("profile") == second.get("profile")
            same_camera = first_axes.get("camera") == second_axes.get("camera")
            same_expression = first_axes.get("expression") == second_axes.get("expression")
            same_lighting = first_axes.get("lighting") == second_axes.get("lighting")
            overlap_axes = sum([
                int(same_environment),
                int(same_framing),
                int(same_profile),
                int(same_camera),
                int(same_expression),
                int(same_lighting),
            ])
            action = "keep"
            pair_stats.append({
                "first": first.get("sample_id"),
                "second": second.get("sample_id"),
                "overall_similarity": overall_similarity,
                "background_similarity": background_similarity,
                "pose_similarity": pose_similarity,
                "same_environment": same_environment,
                "same_framing": same_framing,
                "same_profile": same_profile,
                "same_camera": same_camera,
                "same_expression": same_expression,
                "same_lighting": same_lighting,
                "axis_overlap_count": overlap_axes,
                "action": action,
            })
            lower = first if float(first.get("composite_score", 0.0)) <= float(second.get("composite_score", 0.0)) else second
            if overall_similarity is not None and overall_similarity >= settings.validation.duplicate_similarity_reject:
                lower["decision"] = "reject"
                hard_failures = list(lower.get("hard_gate_failures") or [])
                if "duplicate_similarity" not in hard_failures:
                    hard_failures.append("duplicate_similarity")
                lower["hard_gate_failures"] = hard_failures
                _reason_append(lower, "duplicate_similarity")
                pair_stats[-1]["action"] = "duplicate_hard_reject"
                continue
            if (
                background_similarity is not None
                and same_environment
                and same_camera
                and background_similarity >= settings.validation.background_similarity_reject
                and (overall_similarity or 0.0) >= settings.validation.duplicate_similarity_soft
            ):
                lower["decision"] = "reject"
                hard_failures = list(lower.get("hard_gate_failures") or [])
                if "background_similarity" not in hard_failures:
                    hard_failures.append("background_similarity")
                lower["hard_gate_failures"] = hard_failures
                _reason_append(lower, "background_similarity")
                pair_stats[-1]["action"] = "background_hard_reject"
                continue
            if (
                pose_similarity is not None
                and same_framing
                and same_profile
                and same_camera
                and same_expression
                and pose_similarity >= settings.validation.pose_similarity_reject
            ):
                lower["decision"] = "reject"
                hard_failures = list(lower.get("hard_gate_failures") or [])
                if "pose_crop_similarity" not in hard_failures:
                    hard_failures.append("pose_crop_similarity")
                lower["hard_gate_failures"] = hard_failures
                _reason_append(lower, "pose_crop_similarity")
                pair_stats[-1]["action"] = "pose_hard_reject"
                continue
            if overall_similarity is not None and overall_similarity >= settings.validation.duplicate_similarity_soft:
                _append_soft_penalty(
                    lower,
                    "duplicate_similarity_soft",
                    0.04 if overlap_axes < 4 else 0.06,
                    related_metric="overall_similarity",
                    value=overall_similarity,
                )
                pair_stats[-1]["action"] = "duplicate_soft_penalty"
            if (
                background_similarity is not None
                and same_environment
                and background_similarity >= settings.validation.background_similarity_soft
            ):
                _append_soft_penalty(
                    lower,
                    "background_similarity_soft",
                    0.03 if overlap_axes < 4 else 0.05,
                    related_metric="background_similarity",
                    value=background_similarity,
                )
                pair_stats[-1]["action"] = "background_soft_penalty"
            if (
                pose_similarity is not None
                and same_framing
                and same_profile
                and pose_similarity >= settings.validation.pose_similarity_soft
            ):
                _append_soft_penalty(
                    lower,
                    "pose_crop_similarity_soft",
                    0.03 if not same_expression else 0.05,
                    related_metric="pose_similarity",
                    value=pose_similarity,
                )
                pair_stats[-1]["action"] = "pose_soft_penalty"
            _refresh_decision_from_penalties(lower, settings)
    return pair_stats


def _cap_to_count(fraction: float, target_size: int, fallback: int = 1) -> int:
    return max(fallback, int(math.floor(float(target_size) * float(fraction))))


def _minimum_to_count(fraction: float, target_size: int) -> int:
    if fraction <= 0:
        return 0
    return max(1, int(math.ceil(float(target_size) * float(fraction))))


def _round_robin_by_cluster(items: list[dict]) -> list[dict]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for item in sorted(items, key=lambda entry: float(entry.get("composite_score", 0.0)), reverse=True):
        groups[str(item.get("cluster_key") or item.get("profile") or "cluster")].append(item)
    ordered_keys = sorted(
        groups,
        key=lambda key: float(groups[key][0].get("composite_score", 0.0)),
        reverse=True,
    )
    ordered: list[dict] = []
    depth = 0
    while True:
        emitted = False
        for key in ordered_keys:
            if depth < len(groups[key]):
                ordered.append(groups[key][depth])
                emitted = True
        if not emitted:
            break
        depth += 1
    return ordered


def _special_flag_keys(item: dict) -> list[str]:
    flags = item.get("flags") or {}
    mapping = {
        "selfie": "selfie_ratio",
        "clean_portrait": "clean_portrait_ratio",
        "low_light": "low_light_ratio",
        "full_body": "full_body_ratio",
        "mirror": "mirror_ratio",
        "visible_hands": "visible_hands_ratio",
        "hard_daylight": "hard_daylight_ratio",
        "close_portrait": "close_portrait_ratio",
    }
    return [quota_key for flag_name, quota_key in mapping.items() if flags.get(flag_name)]


def _would_break_caps(
    *,
    item: dict,
    selected_counts: dict[str, Counter[str]],
    special_counts: Counter[str],
    axis_cap_counts: dict[str, int],
    special_cap_counts: dict[str, int],
    target: int,
    relaxation: int = 0,
) -> Optional[str]:
    axes = item.get("axes") or {}
    for axis_name, cap in axis_cap_counts.items():
        value = axes.get(axis_name)
        if value and selected_counts[axis_name][value] >= cap + relaxation:
            return f"balance_cap:{axis_name}={value}"
    for key in _special_flag_keys(item):
        if special_counts[key] >= special_cap_counts.get(key, target) + relaxation:
            return f"balance_cap:{key}"
    return None


def _scarcity_gain(
    *,
    item: dict,
    selected_counts: dict[str, Counter[str]],
    special_counts: Counter[str],
    axis_min_counts: dict[str, int],
    special_min_counts: dict[str, int],
) -> int:
    gain = 0
    axes = item.get("axes") or {}
    for axis_name, minimum in axis_min_counts.items():
        value = axes.get(axis_name)
        if value and selected_counts[axis_name][value] < minimum:
            gain += 1
    for key in _special_flag_keys(item):
        if special_counts[key] < special_min_counts.get(key, 0):
            gain += 1
    return gain


def balance_candidates(
    items: list[dict],
    settings: DatasetExpansionSettings,
    target_size: Optional[int] = None,
) -> tuple[list[dict], dict[str, str]]:
    target = int(target_size or settings.target_dataset_size)
    eligible = [item for item in items if item.get("decision") in {"pass", "review", "approved"}]
    if not eligible:
        return [], {}

    cluster_limit = max(1, int(settings.balancing.max_per_cluster))
    cluster_counts: Counter[str] = Counter()
    cluster_trimmed: list[dict] = []
    excluded: dict[str, str] = {}
    for item in _round_robin_by_cluster(eligible):
        cluster_key = str(item.get("cluster_key") or item.get("profile") or "cluster")
        if cluster_counts[cluster_key] >= cluster_limit:
            excluded[str(item.get("sample_id") or item.get("path"))] = "cluster_overflow"
            continue
        cluster_counts[cluster_key] += 1
        cluster_trimmed.append(item)

    ordered = _round_robin_by_cluster(cluster_trimmed)
    axis_min_counts = {
        axis_name: _minimum_to_count(fraction, target)
        for axis_name, fraction in settings.balancing.axis_value_mins.items()
    }
    axis_cap_counts = {
        axis_name: _cap_to_count(fraction, target)
        for axis_name, fraction in settings.balancing.axis_value_caps.items()
    }
    special_min_counts = {
        key: _minimum_to_count(fraction, target)
        for key, fraction in settings.balancing.special_mins.items()
    }
    special_cap_counts = {
        key: _cap_to_count(fraction, target)
        for key, fraction in settings.balancing.special_caps.items()
    }
    profile_minimum = max(0, int(settings.balancing.min_per_profile))

    selected: list[dict] = []
    selected_counts: dict[str, Counter[str]] = defaultdict(Counter)
    special_counts: Counter[str] = Counter()
    per_profile_selected: Counter[str] = Counter()
    selected_keys: set[str] = set()

    def _accept(item: dict) -> None:
        item_key = str(item.get("sample_id") or item.get("path"))
        if item_key in selected_keys:
            return
        selected.append(item)
        selected_keys.add(item_key)
        per_profile_selected[str(item.get("profile") or "legacy")] += 1
        for axis_name, value in (item.get("axes") or {}).items():
            selected_counts[axis_name][value] += 1
        for key in _special_flag_keys(item):
            special_counts[key] += 1

    profile_groups: dict[str, list[dict]] = defaultdict(list)
    for item in ordered:
        profile_groups[str(item.get("profile") or "legacy")].append(item)
    for profile_name, group in sorted(profile_groups.items()):
        for item in group:
            if len(selected) >= target:
                break
            if per_profile_selected[profile_name] >= profile_minimum:
                break
            reason = _would_break_caps(
                item=item,
                selected_counts=selected_counts,
                special_counts=special_counts,
                axis_cap_counts=axis_cap_counts,
                special_cap_counts=special_cap_counts,
                target=target,
            )
            if reason:
                continue
            _accept(item)

    while len(selected) < target:
        remaining = [item for item in ordered if str(item.get("sample_id") or item.get("path")) not in selected_keys]
        if not remaining:
            break
        scarcity_ranked = sorted(
            remaining,
            key=lambda item: (
                _scarcity_gain(
                    item=item,
                    selected_counts=selected_counts,
                    special_counts=special_counts,
                    axis_min_counts=axis_min_counts,
                    special_min_counts=special_min_counts,
                ),
                float(item.get("composite_score", 0.0)),
            ),
            reverse=True,
        )
        best = scarcity_ranked[0]
        scarcity_gain = _scarcity_gain(
            item=best,
            selected_counts=selected_counts,
            special_counts=special_counts,
            axis_min_counts=axis_min_counts,
            special_min_counts=special_min_counts,
        )
        if scarcity_gain <= 0:
            break
        _accept(best)

    for relaxation in range(0, 3):
        for item in ordered:
            if len(selected) >= target:
                break
            item_key = str(item.get("sample_id") or item.get("path"))
            if item_key in selected_keys:
                continue
            reason = _would_break_caps(
                item=item,
                selected_counts=selected_counts,
                special_counts=special_counts,
                axis_cap_counts=axis_cap_counts,
                special_cap_counts=special_cap_counts,
                target=target,
                relaxation=relaxation,
            )
            if reason:
                excluded.setdefault(item_key, reason)
                continue
            _accept(item)
        if len(selected) >= target:
            break
    return selected, excluded


def split_balanced_candidates(
    items: list[dict],
    settings: DatasetExpansionSettings,
    *,
    train_ratio: float,
) -> tuple[list[dict], list[dict]]:
    if len(items) <= 1:
        return list(items), []
    total = len(items)
    val_ratio = max(0.0, 1.0 - float(train_ratio))
    val_target = max(1, int(round(total * val_ratio)))
    val_target = min(val_target, total - 1)
    train_target = total - val_target

    def _feature_map(item: dict) -> dict[str, str]:
        axes = item.get("axes") or {}
        features: dict[str, str] = {"profile": str(item.get("profile") or "legacy")}
        for axis_name in settings.balancing.split_axes:
            if axis_name == "profile":
                continue
            value = axes.get(axis_name)
            if value:
                features[axis_name] = str(value)
        for key in _special_flag_keys(item):
            features[f"special:{key}"] = "true"
        return features

    feature_totals: dict[str, Counter[str]] = defaultdict(Counter)
    for item in items:
        for feature_name, value in _feature_map(item).items():
            feature_totals[feature_name][value] += 1

    desired_val: dict[str, Counter[str]] = defaultdict(Counter)
    for feature_name, counter in feature_totals.items():
        for value, count in counter.items():
            target = int(round(count * val_ratio))
            if count > 1 and val_target > 0 and target == 0:
                target = 1
            desired_val[feature_name][value] = min(count, target)

    train: list[dict] = []
    val: list[dict] = []
    split_counts: dict[str, dict[str, Counter[str]]] = {
        "train": defaultdict(Counter),
        "val": defaultdict(Counter),
    }

    def _rarity_score(item: dict) -> float:
        score = 0.0
        for feature_name, value in _feature_map(item).items():
            score += 1.0 / float(feature_totals[feature_name][value])
        return score

    def _assignment_score(item: dict, split_name: str) -> tuple[float, float, float]:
        current_size = len(train) if split_name == "train" else len(val)
        target_size = train_target if split_name == "train" else val_target
        size_penalty = max(0, current_size + 1 - target_size) * 10.0
        fill_score = 0.0
        overflow_penalty = 0.0
        for feature_name, value in _feature_map(item).items():
            current_count = split_counts[split_name][feature_name][value]
            target_count = (desired_val[feature_name][value] if split_name == "val" else feature_totals[feature_name][value] - desired_val[feature_name][value])
            if current_count < target_count:
                fill_score += 1.0
            else:
                overflow_penalty += 0.35
        return (fill_score - size_penalty - overflow_penalty, -abs((current_size + 1) - target_size), float(item.get("composite_score", 0.0)))

    ordered_items = sorted(
        items,
        key=lambda item: (_rarity_score(item), float(item.get("composite_score", 0.0))),
        reverse=True,
    )
    for item in ordered_items:
        if len(train) >= train_target:
            chosen = "val"
        elif len(val) >= val_target:
            chosen = "train"
        else:
            train_score = _assignment_score(item, "train")
            val_score = _assignment_score(item, "val")
            chosen = "val" if val_score > train_score else "train"
        if chosen == "train":
            train.append(item)
        else:
            val.append(item)
        for feature_name, value in _feature_map(item).items():
            split_counts[chosen][feature_name][value] += 1

    if not val and train:
        val.append(train.pop())

    train.sort(key=lambda entry: float(entry.get("composite_score", 0.0)), reverse=True)
    val.sort(key=lambda entry: float(entry.get("composite_score", 0.0)), reverse=True)
    return train, val


def split_balance_report(
    *,
    source_items: list[dict],
    train_items: list[dict],
    val_items: list[dict],
    settings: DatasetExpansionSettings,
    train_ratio: float,
) -> dict[str, Any]:
    total = len(source_items)
    target_val = max(1, int(round(total * max(0.0, 1.0 - float(train_ratio))))) if total > 1 else 0
    target_val = min(target_val, max(0, total - 1))

    def _collect(items: list[dict]) -> dict[str, dict[str, int]]:
        payload: dict[str, dict[str, int]] = {"profile": dict(Counter(str(item.get("profile") or "legacy") for item in items))}
        for axis_name in settings.balancing.split_axes:
            if axis_name == "profile":
                continue
            payload[axis_name] = _distribution(items, axis_name)
        for key in sorted({flag for item in items for flag in _special_flag_keys(item)}):
            payload[key] = {"true": sum(1 for item in items if key in _special_flag_keys(item))}
        return payload

    train_distribution = _collect(train_items)
    val_distribution = _collect(val_items)
    unmet: dict[str, dict[str, int]] = {}
    for feature_name, distribution in _collect(source_items).items():
        if feature_name == "profile":
            source_distribution = distribution
        else:
            source_distribution = distribution
        for value, total_count in source_distribution.items():
            if feature_name.startswith("special:") and value != "true":
                continue
            expected_val = int(round(total_count * max(0.0, 1.0 - float(train_ratio))))
            if total_count > 1 and target_val > 0 and expected_val == 0:
                expected_val = 1
            actual_val = val_distribution.get(feature_name, {}).get(value, 0)
            if actual_val < min(expected_val, total_count):
                unmet.setdefault(feature_name, {})[value] = min(expected_val, total_count) - actual_val
    return {
        "source_count": total,
        "train_count": len(train_items),
        "val_count": len(val_items),
        "target_val_count": target_val,
        "distributions": {
            "train": train_distribution,
            "val": val_distribution,
        },
        "unmet_constraints": unmet,
        "small_dataset_mode": total <= 48,
    }


def _write_contact_sheet(images: list[Path], dest: Path, cols: int = 4) -> Optional[Path]:
    if not images:
        return None
    try:
        from PIL import Image, ImageDraw, ImageFont, ImageOps
    except ImportError:  # pragma: no cover - runtime dependency guard
        return None

    thumb_w = 256
    thumb_h = 256
    gutter = 16
    label_h = 28
    rows = int(math.ceil(len(images) / float(cols)))
    sheet = Image.new(
        "RGB",
        (cols * thumb_w + (cols + 1) * gutter, rows * (thumb_h + label_h) + (rows + 1) * gutter),
        color=(246, 246, 246),
    )
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    for index, image_path in enumerate(images):
        row = index // cols
        col = index % cols
        x = gutter + col * (thumb_w + gutter)
        y = gutter + row * (thumb_h + label_h + gutter)
        with Image.open(image_path) as img:
            thumb = ImageOps.contain(img.convert("RGB"), (thumb_w, thumb_h))
        sheet.paste(thumb, (x + (thumb_w - thumb.width) // 2, y + (thumb_h - thumb.height) // 2))
        draw.text((x, y + thumb_h + 4), f"[{index}] {image_path.name}", fill=(32, 32, 32), font=font)
    dest.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(dest, quality=90)
    return dest


def _distribution(items: list[dict], key: str) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for item in items:
        value = (item.get("axes") or {}).get(key)
        if value:
            counts[str(value)] += 1
    return dict(counts)


def _score_distribution(items: list[dict], keys: list[str]) -> dict[str, dict[str, Optional[float]]]:
    distributions: dict[str, dict[str, Optional[float]]] = {}
    for key in keys:
        values = sorted(float(item[key]) for item in items if item.get(key) is not None)
        if not values:
            distributions[key] = {"min": None, "avg": None, "max": None, "p25": None, "p75": None}
            continue
        p25_index = min(len(values) - 1, max(0, int(round((len(values) - 1) * 0.25))))
        p75_index = min(len(values) - 1, max(0, int(round((len(values) - 1) * 0.75))))
        distributions[key] = {
            "min": round(values[0], 4),
            "avg": round(float(fmean(values)), 4),
            "max": round(values[-1], 4),
            "p25": round(values[p25_index], 4),
            "p75": round(values[p75_index], 4),
        }
    return distributions


def _prompt_block_usage(items: list[dict]) -> dict[str, dict[str, Any]]:
    usage: dict[str, dict[str, Any]] = {}
    block_counters: dict[str, Counter[str]] = defaultdict(Counter)
    for item in items:
        prompt_blocks = item.get("prompt_blocks") or {}
        for block_name, values in prompt_blocks.items():
            values_list = values if isinstance(values, list) else [values]
            if values_list:
                usage.setdefault(block_name, {"sample_count": 0})
                usage[block_name]["sample_count"] += 1
            for value in values_list:
                if isinstance(value, str) and value.strip():
                    block_counters[block_name][value.strip()] += 1
    for block_name, counter in block_counters.items():
        usage.setdefault(block_name, {"sample_count": 0})
        usage[block_name]["unique_prompts"] = len(counter)
        usage[block_name]["top_prompts"] = dict(counter.most_common(5))
    return usage


def _scarcity_report(items: list[dict], settings: DatasetExpansionSettings, target_size: int) -> dict[str, Any]:
    report: dict[str, Any] = {"axis_mins": {}, "special_mins": {}}
    for axis_name, ratio in settings.balancing.axis_value_mins.items():
        minimum = _minimum_to_count(ratio, target_size)
        distribution = _distribution(items, axis_name)
        axis_cfg = settings.axes.get(axis_name)
        option_names = [option.name for option in axis_cfg.options] if axis_cfg else []
        if not option_names:
            option_names = sorted(distribution)
        report["axis_mins"][axis_name] = {
            value: {
                "observed": int(distribution.get(value, 0)),
                "target_min": minimum,
                "missing": max(0, minimum - int(distribution.get(value, 0))),
            }
            for value in option_names
        }
    special_counts = Counter()
    for item in items:
        for key in _special_flag_keys(item):
            special_counts[key] += 1
    for key, ratio in settings.balancing.special_mins.items():
        minimum = _minimum_to_count(ratio, target_size)
        observed = int(special_counts.get(key, 0))
        report["special_mins"][key] = {
            "observed": observed,
            "target_min": minimum,
            "missing": max(0, minimum - observed),
        }
    report["missing_regimes"] = {
        "axis_values": {
            axis_name: [value for value, info in values.items() if info["missing"] > 0]
            for axis_name, values in report["axis_mins"].items()
        },
        "special": [key for key, info in report["special_mins"].items() if info["missing"] > 0],
    }
    return report


def _metric_margin(value: Optional[float], threshold: Optional[float], *, direction: str) -> Optional[float]:
    if value is None or threshold is None:
        return None
    if direction == "min":
        return float(value) - float(threshold)
    return float(threshold) - float(value)


def _assign_calibration_bucket(item: dict, settings: DatasetExpansionSettings) -> str:
    margin = float(settings.validation.calibration.borderline_margin)
    if item.get("decision") == "reject":
        hard_failures = list(item.get("hard_gate_failures") or [])
        if not hard_failures:
            return "borderline_rejected"
        threshold_map = {
            "identity_drift": ("identity_score", settings.validation.hard_reject.identity_score_min, "min"),
            "face_visibility": ("face_visibility_score", settings.validation.hard_reject.face_visibility_min, "min"),
            "photographic_score": ("photographic_score", settings.validation.hard_reject.photographic_score_min, "min"),
            "blur_score": ("blur_score", settings.validation.hard_reject.blur_score_min, "min"),
            "low_contrast": ("contrast_score", settings.validation.hard_reject.contrast_score_min, "min"),
            "plastic_skin": ("skin_texture_score", settings.validation.hard_reject.skin_texture_score_min, "min"),
            "glasses_drift": ("glasses_consistency_score", settings.validation.hard_reject.glasses_consistency_min, "min"),
            "facial_geometry": ("face_geometry_score", settings.validation.hard_reject.face_geometry_score_min, "min"),
            "ai_look": ("ai_artifact_score", settings.validation.hard_reject.ai_artifact_score_max, "max"),
        }
        near_threshold = True
        for reason in hard_failures:
            metric_def = threshold_map.get(reason)
            if metric_def is None:
                near_threshold = False
                break
            metric_name, threshold, direction = metric_def
            metric_margin = _metric_margin(item.get(metric_name), threshold, direction=direction)
            if metric_margin is None or metric_margin < (-margin):
                near_threshold = False
                break
        return "borderline_rejected" if near_threshold else "hard_rejected"
    if item.get("decision") == "review":
        return "borderline_accepted" if float(item.get("composite_score") or 0.0) >= 0.48 else "borderline_rejected"
    if item.get("soft_penalties") or item.get("review_reasons"):
        return "borderline_accepted"
    return "accepted"


def _caption_stats(items: list[dict], char: dict, settings: DatasetExpansionSettings) -> dict:
    trigger = str(char.get("trigger_token") or char.get("id") or "").strip()
    with_trigger = 0
    with_variable_tags = 0
    with_core_tags = 0
    average_tag_count = 0.0
    tag_counts: list[int] = []
    caption_counter: Counter[str] = Counter()
    field_coverage: Counter[str] = Counter()
    for item in items:
        caption = str(item.get("caption", "")).strip()
        if not caption:
            continue
        caption_counter[caption] += 1
        if trigger and trigger in caption:
            with_trigger += 1
        parts = [part.strip() for part in caption.split(",") if part.strip()]
        if parts:
            tag_counts.append(len(parts))
        blueprint = item.get("caption_blueprint") or {}
        if blueprint.get("core_identity_tags"):
            with_core_tags += 1
        variable_tags = list(blueprint.get("variable_tags") or [])
        if variable_tags:
            with_variable_tags += 1
        variable_axis_values = blueprint.get("variable_axis_values") or {}
        if isinstance(variable_axis_values, dict) and variable_axis_values:
            for axis_name, value in variable_axis_values.items():
                if value:
                    field_coverage[axis_name] += 1
        else:
            for axis_name in settings.captions.variable_axes or settings.axis_order():
                if (item.get("axes") or {}).get(axis_name):
                    field_coverage[axis_name] += 1
    if tag_counts:
        average_tag_count = round(float(fmean(tag_counts)), 2)
    repeated_caption_count = sum(count for count in caption_counter.values() if count > 1)
    unique_count = len(caption_counter)
    return {
        "with_trigger": with_trigger,
        "with_core_tags": with_core_tags,
        "with_variable_tags": with_variable_tags,
        "average_tag_count": average_tag_count,
        "unique_caption_count": unique_count,
        "unique_caption_ratio": round((unique_count / len(items)), 4) if items else 0.0,
        "repeated_caption_count": repeated_caption_count,
        "field_coverage": dict(field_coverage),
        "top_repeated_captions": dict(caption_counter.most_common(5)),
    }


def _threshold_sensitivity_summary(items: list[dict], settings: DatasetExpansionSettings) -> dict[str, dict[str, int]]:
    margin = float(settings.validation.calibration.borderline_margin)
    checks = {
        "identity_score_hard": ("identity_score", settings.validation.hard_reject.identity_score_min, "min"),
        "identity_score_review": ("identity_score", settings.validation.review_minimum.identity_score_min, "min"),
        "contrast_score_hard": ("contrast_score", settings.validation.hard_reject.contrast_score_min, "min"),
        "contrast_score_review": ("contrast_score", settings.validation.review_minimum.contrast_score_min, "min"),
        "skin_texture_review": ("skin_texture_score", settings.validation.review_minimum.skin_texture_score_min, "min"),
        "ai_artifact_review": ("ai_artifact_score", settings.validation.review_minimum.ai_artifact_score_max, "max"),
    }
    summary: dict[str, dict[str, int]] = {}
    for label, (metric_name, threshold, direction) in checks.items():
        if threshold is None:
            continue
        counts = {"near_selected": 0, "near_rejected": 0, "near_review": 0}
        for item in items:
            margin_value = _metric_margin(item.get(metric_name), threshold, direction=direction)
            if margin_value is None or abs(margin_value) > margin:
                continue
            if item.get("selected_for_dataset"):
                counts["near_selected"] += 1
            elif item.get("decision") == "reject":
                counts["near_rejected"] += 1
            else:
                counts["near_review"] += 1
        summary[label] = counts
    return summary


def _heuristic_effect_summary(items: list[dict]) -> dict[str, dict[str, int]]:
    summary: dict[str, dict[str, int]] = defaultdict(lambda: {"affected": 0, "selected": 0, "rejected": 0})
    for item in items:
        reasons = {entry.get("reason") for entry in item.get("soft_penalties") or [] if entry.get("reason")}
        for reason in reasons:
            summary[reason]["affected"] += 1
            if item.get("selected_for_dataset"):
                summary[reason]["selected"] += 1
            if item.get("decision") == "reject":
                summary[reason]["rejected"] += 1
    return dict(summary)


def _training_risk_notes(items: list[dict], settings: DatasetExpansionSettings, target_size: int) -> list[str]:
    if not items:
        return ["no accepted images available for export"]
    notes: list[str] = []
    count = len(items)
    flags = Counter()
    environment_distribution = _distribution(items, "environment")
    quality_distribution = _distribution(items, "quality_regime")
    for item in items:
        for key in _special_flag_keys(item):
            flags[key] += 1
    if count < target_size:
        notes.append(f"accepted yield below target: {count}/{target_size}")
    close_ratio = flags.get("close_portrait_ratio", 0) / float(count)
    if close_ratio > 0.4:
        notes.append("too many close portraits relative to final set size")
    if flags.get("full_body_ratio", 0) < _minimum_to_count(settings.balancing.special_mins.get("full_body_ratio", 0.0), target_size):
        notes.append("too few full-body samples for broader subject conditioning")
    if flags.get("low_light_ratio", 0) < _minimum_to_count(settings.balancing.special_mins.get("low_light_ratio", 0.0), target_size):
        notes.append("too little low-light coverage")
    if flags.get("selfie_ratio", 0) < _minimum_to_count(settings.balancing.special_mins.get("selfie_ratio", 0.0), target_size):
        notes.append("too few selfie/phone-perspective images")
    if environment_distribution:
        max_environment_share = max(environment_distribution.values()) / float(count)
        if max_environment_share > 0.35:
            notes.append("same-environment concentration is high")
    clean_dslr_share = quality_distribution.get("clean_dslr", 0) / float(count)
    if clean_dslr_share > 0.5:
        notes.append("clean DSLR portraits dominate the export")
    imperfect_phone_like = (
        quality_distribution.get("phone_camera", 0)
        + quality_distribution.get("slight_jpeg", 0)
        + quality_distribution.get("slight_exposure_miss", 0)
    )
    if imperfect_phone_like < max(1, int(round(count * 0.12))):
        notes.append("too few imperfect or phone-like images")
    return notes


def _calibration_groups(items: list[dict]) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for item in items:
        if item.get("selection_status") == "selected":
            groups["selected"].append(item)
        elif item.get("decision") == "reject":
            groups["hard_rejected"].append(item)
        elif item.get("decision") == "review":
            groups["review_candidates"].append(item)
        elif item.get("selection_status") == "not_selected":
            groups["valid_but_not_selected"].append(item)
            if str(item.get("selection_reason", "")).startswith("balance_") or item.get("selection_reason") in {"balance_excluded", "cluster_overflow"}:
                groups["balance_excluded"].append(item)
    return groups


def curate_dataset(char_id: str) -> dict:
    from .character import character_dir, load_character

    char = load_character(char_id)
    cdir = character_dir(char_id)
    settings = load_dataset_expansion_settings()
    expansion_dir = cdir / "generated" / "dataset_expansion"
    if not expansion_dir.exists():
        return {
            "character_id": char_id,
            "items": [],
            "summary": {"total_generated": 0, "pass": 0, "review": 0, "reject": 0},
        }
    manifest_path = expansion_dir / "expansion_manifest.json"
    manifest = load_expansion_manifest(manifest_path)
    generated = _flatten_generated_samples(manifest, expansion_dir)
    if not generated:
        return {
            "character_id": char_id,
            "items": [],
            "summary": {"total_generated": 0, "pass": 0, "review": 0, "reject": 0},
        }
    _require_curation_runtime()

    reference_anchors = _build_reference_anchors(cdir, settings)
    reference_embedding = reference_anchors.get("reference_embedding")
    glasses_reference = _build_glasses_reference_profile(reference_anchors.get("selected_reference_images") or [])

    analyzed = [
        _analyze_candidate(
            item=item,
            char=char,
            settings=settings,
            reference_embedding=reference_embedding,
            glasses_reference=glasses_reference,
        )
        for item in generated
    ]
    similarity_stats = _apply_similarity_rejections(analyzed, settings)
    selected, excluded = balance_candidates(analyzed, settings, settings.target_dataset_size)
    selected_ids = {str(item.get("sample_id") or item.get("path")) for item in selected}

    calibration_buckets: dict[str, list[dict]] = defaultdict(list)
    false_reject_candidates: list[dict] = []

    for item in analyzed:
        item_key = str(item.get("sample_id") or item.get("path"))
        if item.get("decision") == "reject":
            item["selection_status"] = "ineligible"
            item["selection_reason"] = item.get("decision_reason", "validation_reject")
        elif item_key in selected_ids:
            item["selection_status"] = "selected"
            item["selection_reason"] = "balanced_select"
            item["selected_for_dataset"] = True
        else:
            item["selection_status"] = "not_selected"
            item["selection_reason"] = excluded.get(item_key, "balance_excluded")
        item["calibration_bucket"] = _assign_calibration_bucket(item, settings)
        review_reasons = set(item.get("review_reasons") or [])
        reject_reasons = set(item.get("reject_reasons") or [])
        false_reject = (
            (item.get("selection_status") == "not_selected" and not item.get("hard_gate_failures"))
            or bool(review_reasons.intersection(settings.validation.calibration.false_reject_reasons))
            or bool(reject_reasons.intersection(settings.validation.calibration.false_reject_reasons))
        )
        item["false_reject_review_candidate"] = false_reject
        calibration_buckets[item["calibration_bucket"]].append(item)
        if false_reject:
            false_reject_candidates.append(item)
    calibration_groups = _calibration_groups(analyzed)

    scorecards_dir = cdir / "review" / "scorecards"
    scorecards_dir.mkdir(parents=True, exist_ok=True)
    grouped: dict[str, list[dict]] = defaultdict(list)
    for item in analyzed:
        grouped[str(item.get("profile") or "legacy")].append(item)
    for profile_name, items in grouped.items():
        path = scorecards_dir / f"{profile_name}.json"
        path.write_text(json.dumps(items, indent=2))

    diagnostics_dir = expansion_dir / "diagnostics"
    diagnostics_dir.mkdir(parents=True, exist_ok=True)
    calibration_dir = diagnostics_dir / "calibration"
    calibration_dir.mkdir(parents=True, exist_ok=True)
    accepted_items = [item for item in analyzed if item.get("selected_for_dataset")]
    validation_pass_items = [item for item in analyzed if item.get("decision") == "pass"]
    non_selected_items = [item for item in analyzed if item.get("selection_status") == "not_selected"]
    rejected_items = [item for item in analyzed if item.get("decision") == "reject"]
    review_items = [item for item in analyzed if item.get("decision") == "review"]
    reject_histogram = Counter()
    for item in rejected_items:
        for reason in item.get("hard_gate_failures") or str(item.get("decision_reason", "")).split(","):
            if reason:
                reject_histogram[reason] += 1
    selection_histogram = Counter(item.get("selection_reason") for item in non_selected_items if item.get("selection_reason"))
    identity_scores = [float(item["identity_score"]) for item in analyzed if item.get("identity_score") is not None]
    duplicate_overall = [stat["overall_similarity"] for stat in similarity_stats if stat.get("overall_similarity") is not None]
    background_overall = [stat["background_similarity"] for stat in similarity_stats if stat.get("background_similarity") is not None]
    pose_overall = [stat["pose_similarity"] for stat in similarity_stats if stat.get("pose_similarity") is not None]
    similarity_actions = Counter(stat.get("action") for stat in similarity_stats if stat.get("action"))
    calibration_counts = {bucket: len(items) for bucket, items in calibration_buckets.items()}
    for bucket_name, bucket_items in calibration_buckets.items():
        (calibration_dir / f"{bucket_name}.json").write_text(json.dumps(bucket_items, indent=2))
    for group_name, group_items in calibration_groups.items():
        (calibration_dir / f"{group_name}.json").write_text(json.dumps(group_items, indent=2))
    if false_reject_candidates:
        (calibration_dir / "false_reject_review.json").write_text(json.dumps(false_reject_candidates, indent=2))
    yield_summary = {
        "accepted_count": len(accepted_items),
        "target_dataset_size": settings.target_dataset_size,
        "shortfall": max(0, int(settings.target_dataset_size) - len(accepted_items)),
        "acceptance_rate": round((len(accepted_items) / len(analyzed)), 4) if analyzed else 0.0,
        "insufficient_accepted_yield": len(accepted_items) < int(settings.target_dataset_size),
        "small_dataset_mode": len(accepted_items) <= 48,
    }
    threshold_sensitivity = _threshold_sensitivity_summary(analyzed, settings)
    heuristic_effects = _heuristic_effect_summary(analyzed)
    training_risk_notes = _training_risk_notes(accepted_items, settings, settings.target_dataset_size)
    suspicious_accepts = [
        item for item in accepted_items
        if float(item.get("composite_score") or 0.0) <= float(settings.validation.heuristics.suspicious_accept_composite_max)
        or float(item.get("soft_penalty_total") or 0.0) >= float(settings.validation.heuristics.suspicious_accept_soft_penalty_min)
        or item.get("decision") == "review"
    ]
    summary = {
        "character_id": char_id,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_generated": len(analyzed),
        "pass": len(validation_pass_items),
        "review": len(review_items),
        "reject": len(rejected_items),
        "selected": len(accepted_items),
        "not_selected": len(non_selected_items),
        "target_dataset_size": settings.target_dataset_size,
        "rejection_reasons": dict(reject_histogram),
        "selection_reasons": dict(selection_histogram),
        "calibration_buckets": calibration_counts,
        "calibration_groups": {name: len(items) for name, items in calibration_groups.items()},
        "yield_summary": yield_summary,
        "distribution": {
            "profile": dict(Counter(item.get("profile") for item in accepted_items)),
            "framing": _distribution(accepted_items, "framing"),
            "lighting": _distribution(accepted_items, "lighting"),
            "environment": _distribution(accepted_items, "environment"),
            "wardrobe": _distribution(accepted_items, "wardrobe"),
            "camera": _distribution(accepted_items, "camera"),
            "quality_regime": _distribution(accepted_items, "quality_regime"),
        },
        "duplicate_similarity_stats": {
            "pairs_evaluated": len(similarity_stats),
            "actions": dict(similarity_actions),
            "max_overall": round(max(duplicate_overall), 4) if duplicate_overall else None,
            "avg_overall": round(float(fmean(duplicate_overall)), 4) if duplicate_overall else None,
            "max_background": round(max(background_overall), 4) if background_overall else None,
            "avg_background": round(float(fmean(background_overall)), 4) if background_overall else None,
            "max_pose": round(max(pose_overall), 4) if pose_overall else None,
            "avg_pose": round(float(fmean(pose_overall)), 4) if pose_overall else None,
        },
        "identity_similarity_stats": {
            "all": {
                "min": round(min(identity_scores), 4) if identity_scores else None,
                "avg": round(float(fmean(identity_scores)), 4) if identity_scores else None,
                "max": round(max(identity_scores), 4) if identity_scores else None,
            },
            "selected": _score_distribution(accepted_items, ["identity_score"]).get("identity_score", {}),
        },
        "score_distributions": {
            "all": _score_distribution(
                analyzed,
                [
                    "identity_score",
                    "photographic_score",
                    "blur_score",
                    "contrast_score",
                    "skin_texture_score",
                    "glasses_consistency_score",
                    "face_geometry_score",
                    "ai_artifact_score",
                    "composite_score",
                ],
            ),
            "selected": _score_distribution(
                accepted_items,
                [
                    "identity_score",
                    "photographic_score",
                    "blur_score",
                    "contrast_score",
                    "skin_texture_score",
                    "glasses_consistency_score",
                    "face_geometry_score",
                    "ai_artifact_score",
                    "composite_score",
                ],
            ),
        },
        "caption_completeness_stats": {
            "all": _caption_stats(analyzed, char, settings),
            "selected": _caption_stats(accepted_items, char, settings),
        },
        "scarcity_report": _scarcity_report(accepted_items, settings, settings.target_dataset_size),
        "threshold_sensitivity": threshold_sensitivity,
        "heuristic_effects": heuristic_effects,
        "training_risk_notes": training_risk_notes,
        "prompt_block_usage": {
            "all": _prompt_block_usage(analyzed),
            "selected": _prompt_block_usage(accepted_items),
        },
        "accepted_vs_rejected_examples": {
            "accepted": [item.get("path") for item in sorted(accepted_items, key=lambda entry: float(entry.get("composite_score", 0.0)), reverse=True)[:8]],
            "rejected": [item.get("path") for item in sorted(rejected_items, key=lambda entry: float(entry.get("composite_score", 0.0)))[:8]],
        },
        "suspicious_accepts": [item.get("path") for item in sorted(suspicious_accepts, key=lambda entry: (float(entry.get("composite_score", 0.0)), -float(entry.get("soft_penalty_total", 0.0))))[:8]],
        "reference_anchor_stats": {
            "master_refs": len(reference_anchors.get("master_refs") or []),
            "identity_pack_refs": len(reference_anchors.get("identity_pack_refs") or []),
            "approved_identity_pack_refs": len(reference_anchors.get("approved_identity_pack_refs") or []),
            "rejected_identity_pack_refs": len(reference_anchors.get("rejected_identity_pack_refs") or []),
        },
    }

    accepted_sheet = _write_contact_sheet(
        [Path(item["path"]) for item in accepted_items[:24] if Path(item["path"]).exists()],
        diagnostics_dir / "accepted_contact_sheet.jpg",
    )
    rejected_sheet = _write_contact_sheet(
        [Path(item["path"]) for item in rejected_items[:24] if Path(item["path"]).exists()],
        diagnostics_dir / "rejected_contact_sheet.jpg",
    )
    borderline_accepted_sheet = _write_contact_sheet(
        [Path(item["path"]) for item in calibration_buckets.get("borderline_accepted", [])[:24] if Path(item["path"]).exists()],
        diagnostics_dir / "borderline_accepted_contact_sheet.jpg",
    )
    borderline_rejected_sheet = _write_contact_sheet(
        [Path(item["path"]) for item in calibration_buckets.get("borderline_rejected", [])[:24] if Path(item["path"]).exists()],
        diagnostics_dir / "borderline_rejected_contact_sheet.jpg",
    )
    false_reject_sheet = _write_contact_sheet(
        [Path(item["path"]) for item in false_reject_candidates[:24] if Path(item["path"]).exists()],
        diagnostics_dir / "false_reject_review_contact_sheet.jpg",
    )
    reason_contact_sheets: dict[str, str] = {}
    for reason, _count in reject_histogram.most_common(2):
        reason_items = [item for item in rejected_items if reason in set(item.get("hard_gate_failures") or [])]
        sheet = _write_contact_sheet(
            [Path(item["path"]) for item in reason_items[:24] if Path(item["path"]).exists()],
            diagnostics_dir / f"reject_reason_{reason}.jpg",
        )
        if sheet:
            reason_contact_sheets[f"reject:{reason}"] = str(sheet)
    for reason, _count in selection_histogram.most_common(2):
        reason_items = [item for item in non_selected_items if item.get("selection_reason") == reason]
        safe_name = reason.replace(":", "_").replace("=", "_")
        sheet = _write_contact_sheet(
            [Path(item["path"]) for item in reason_items[:24] if Path(item["path"]).exists()],
            diagnostics_dir / f"selection_reason_{safe_name}.jpg",
        )
        if sheet:
            reason_contact_sheets[f"selection:{reason}"] = str(sheet)
    summary["contact_sheets"] = {
        "accepted": str(accepted_sheet) if accepted_sheet else None,
        "rejected": str(rejected_sheet) if rejected_sheet else None,
        "borderline_accepted": str(borderline_accepted_sheet) if borderline_accepted_sheet else None,
        "borderline_rejected": str(borderline_rejected_sheet) if borderline_rejected_sheet else None,
        "false_reject_review": str(false_reject_sheet) if false_reject_sheet else None,
        "per_reason": reason_contact_sheets,
    }

    report = {
        "summary": summary,
        "items": analyzed,
        "calibration": {bucket: [item.get("sample_id") or item.get("path") for item in items] for bucket, items in calibration_buckets.items()},
        "false_reject_review": [item.get("sample_id") or item.get("path") for item in false_reject_candidates],
    }
    (cdir / "review" / "curation_manifest.json").write_text(json.dumps(report, indent=2))
    (diagnostics_dir / "report.json").write_text(json.dumps(report, indent=2))
    report_lines = [
        f"# Dataset Expansion Report: {char_id}",
        "",
        f"- Total generated: {summary['total_generated']}",
        f"- Pass: {summary['pass']}",
        f"- Review: {summary['review']}",
        f"- Reject: {summary['reject']}",
        f"- Selected for dataset: {summary['selected']}",
        f"- Not selected after balancing: {summary['not_selected']}",
        "",
        "## Rejection Reasons",
    ]
    for reason, count in sorted(reject_histogram.items(), key=lambda entry: entry[1], reverse=True):
        report_lines.append(f"- {reason}: {count}")
    report_lines.extend([
        "",
        "## Selection Reasons",
    ])
    for reason, count in sorted(selection_histogram.items(), key=lambda entry: entry[1], reverse=True):
        report_lines.append(f"- {reason}: {count}")
    report_lines.extend([
        "",
        "## Selected Distribution",
        f"- Framing: {json.dumps(summary['distribution']['framing'], sort_keys=True)}",
        f"- Lighting: {json.dumps(summary['distribution']['lighting'], sort_keys=True)}",
        f"- Environment: {json.dumps(summary['distribution']['environment'], sort_keys=True)}",
        f"- Wardrobe: {json.dumps(summary['distribution']['wardrobe'], sort_keys=True)}",
        f"- Camera: {json.dumps(summary['distribution']['camera'], sort_keys=True)}",
        f"- Quality regime: {json.dumps(summary['distribution']['quality_regime'], sort_keys=True)}",
        "",
        "## Similarity Stats",
        f"- Duplicate similarity: {json.dumps(summary['duplicate_similarity_stats'], sort_keys=True)}",
        f"- Identity similarity: {json.dumps(summary['identity_similarity_stats'], sort_keys=True)}",
        "",
        "## Yield",
        f"- Yield summary: {json.dumps(summary['yield_summary'], sort_keys=True)}",
        "",
        "## Scarcity Report",
        f"- Missing regimes: {json.dumps(summary['scarcity_report']['missing_regimes'], sort_keys=True)}",
        "",
        "## Calibration Buckets",
        f"- Buckets: {json.dumps(summary['calibration_buckets'], sort_keys=True)}",
        f"- Groups: {json.dumps(summary['calibration_groups'], sort_keys=True)}",
        "",
        "## Threshold Sensitivity",
        f"- Sensitivity: {json.dumps(summary['threshold_sensitivity'], sort_keys=True)}",
        "",
        "## Heuristic Effects",
        f"- Heuristics: {json.dumps(summary['heuristic_effects'], sort_keys=True)}",
        "",
        "## Prompt Block Usage",
        f"- Selected prompt blocks: {json.dumps(summary['prompt_block_usage']['selected'], sort_keys=True)}",
        "",
        "## Caption Stats",
        f"- Caption completeness: {json.dumps(summary['caption_completeness_stats']['selected'], sort_keys=True)}",
        "",
        "## Training Risk Notes",
        *[f"- {note}" for note in summary["training_risk_notes"]],
    ])
    (diagnostics_dir / "report.md").write_text("\n".join(report_lines))
    return report
