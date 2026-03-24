"""Phase 2 ownership: Category B.

Orchestration ownership declared in ``src/vfactory/``.
Physical move to ``src/vfactory/`` deferred to Phase 3.
Do NOT add new public API here; extend via ``src/vfactory/core/`` modules.
"""
from __future__ import annotations
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

from .face_utils import detect_primary_face_bbox, maybe_center_crop_face
from .runtime_validation import (
    collect_scoring_runtime_report,
    get_face_analysis_diagnostics,
    get_onnxruntime_diagnostics,
)

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

# ── InsightFace lazy singleton ─────────────────────────────────────────────

_face_analyzer = None          # FaceAnalysis instance, loaded once
_insightface_error: str = ""   # human-readable reason if load failed


def _prepare_onnxruntime() -> tuple[bool, str]:
    diag = get_onnxruntime_diagnostics()
    if diag["cuda_provider_available"]:
        return True, "CUDAExecutionProvider"
    if not diag["imported"]:
        return False, diag["error"] or "onnxruntime import failed"
    providers = diag["providers"]
    return False, ", ".join(providers) if providers else "no execution providers available"


def _get_face_analyzer():
    """Return the InsightFace FaceAnalysis singleton, or None if unavailable."""
    global _face_analyzer, _insightface_error
    if _face_analyzer is not None:
        return _face_analyzer
    if _insightface_error:
        return None  # already tried and failed

    try:
        _patch_similarity_transform_estimate()
        from insightface.app import FaceAnalysis
        from .config import project_root, global_config

        ort_ready, ort_reason = _prepare_onnxruntime()
        if not ort_ready:
            _insightface_error = f"onnxruntime GPU provider unavailable ({ort_reason})"
            return None

        face_diag = get_face_analysis_diagnostics()
        if not face_diag["models_ready"]:
            _insightface_error = face_diag["error"] or "antelopev2 model files missing or empty"
            return None

        cfg = global_config()
        insightface_root = (
            project_root()
            / cfg.get("paths", {}).get("models_dir", "models")
            / "insightface"
        )
        # FaceAnalysis expects models at {root}/models/{name}/*.onnx
        # Our layout: models/insightface/models/antelopev2/*.onnx  ✓
        app = FaceAnalysis(
            name="antelopev2",
            root=str(insightface_root),
            allowed_modules=["detection", "recognition", "genderage"],
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        app.prepare(ctx_id=0, det_size=(640, 640))
        # Lower detection threshold for AI-generated faces which often score
        # below the default 0.5 on SCRFD (synthetic skin textures / lighting).
        if hasattr(app, "det_model") and hasattr(app.det_model, "det_thresh"):
            app.det_model.det_thresh = 0.2
        _face_analyzer = app
    except ImportError:
        _insightface_error = "insightface not installed"
    except Exception as e:
        _insightface_error = str(e)

    return _face_analyzer


def _patch_similarity_transform_estimate() -> None:
    try:
        from skimage.transform import SimilarityTransform
    except Exception:
        return
    current = getattr(SimilarityTransform, "estimate", None)
    if current is None or getattr(current, "_character_factory_patched", False):
        return
    if not hasattr(SimilarityTransform, "from_estimate"):
        return

    def _patched_estimate(self, src, dst, *args, **kwargs):
        transformed = SimilarityTransform.from_estimate(src, dst, *args, **kwargs)
        self.params = transformed.params
        return True

    _patched_estimate._character_factory_patched = True  # type: ignore[attr-defined]
    SimilarityTransform.estimate = _patched_estimate


def insightface_status() -> tuple[bool, str]:
    """Return (available, reason_string) for use in doctor."""
    analyzer = _get_face_analyzer()
    if analyzer is not None:
        return True, "ready"
    return False, _insightface_error or "not available"


def scoring_runtime_status() -> tuple[bool, list[str]]:
    report = collect_scoring_runtime_report()
    return report["ready"], report["failures"]


def get_face_embedding(image_path: Path) -> Optional[np.ndarray]:
    """
    Return the L2-normalised 512-dim ArcFace embedding for the largest
    face in the image, or None if no face is detected / insightface unavailable.
    """
    face = _get_primary_face(image_path)
    if face is None:
        return None

    emb = face.normed_embedding  # already L2-normalised, shape (512,)
    return emb.astype(np.float32)


def get_face_diagnostics(image_path: Path) -> dict:
    face = _get_primary_face(image_path)
    if face is None:
        return {}

    bbox = getattr(face, "bbox", None)
    kps = getattr(face, "kps", None)
    pose = getattr(face, "pose", None)
    age = getattr(face, "age", None)
    gender = getattr(face, "gender", None)
    diagnostics = {}
    if bbox is not None:
        arr = np.asarray(bbox, dtype=np.float32).reshape(-1)
        if arr.size >= 4:
            diagnostics["bbox"] = [float(x) for x in arr[:4]]
    if kps is not None:
        diagnostics["kps"] = np.asarray(kps, dtype=np.float32).reshape(-1, 2).tolist()
    if pose is not None:
        diagnostics["pose"] = np.asarray(pose, dtype=np.float32).reshape(-1).tolist()
    if age is not None:
        try:
            diagnostics["age"] = int(age)
        except Exception:
            pass
    if gender is not None:
        try:
            diagnostics["gender"] = int(gender)
        except Exception:
            pass
    return diagnostics


def _get_primary_face(image_path: Path):
    """Return the largest detected face object for an image, or None."""
    app = _get_face_analyzer()
    if app is None or not CV2_AVAILABLE:
        return None

    import cv2
    img = cv2.imread(str(image_path))
    if img is None:
        return None

    faces = app.get(img)
    if not faces:
        return None

    # Pick the largest detected face by bounding-box area
    return max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))


def estimate_head_yaw(image_path: Path) -> Optional[float]:
    """
    Estimate head yaw in degrees.
    Negative ≈ looking left, positive ≈ looking right.
    """
    face = _get_primary_face(image_path)
    if face is None:
        return None

    pose = getattr(face, "pose", None)
    if pose is not None:
        pose_arr = np.asarray(pose, dtype=np.float32).reshape(-1)
        if pose_arr.size >= 2:
            return float(round(float(pose_arr[1]), 2))

    kps = getattr(face, "kps", None)
    bbox = getattr(face, "bbox", None)
    if kps is None or bbox is None:
        return None

    pts = np.asarray(kps, dtype=np.float32).reshape(-1, 2)
    if pts.shape[0] < 5:
        return None

    left_eye, right_eye, nose, left_mouth, right_mouth = pts[:5]
    face_mid_x = (
        ((left_eye[0] + right_eye[0]) * 0.5)
        + ((left_mouth[0] + right_mouth[0]) * 0.5)
    ) * 0.5
    bbox_width = max(1.0, float(bbox[2] - bbox[0]))
    normalizer = max(1.0, bbox_width * 0.35)
    yaw = ((float(nose[0]) - float(face_mid_x)) / normalizer) * 90.0
    yaw = max(-90.0, min(90.0, yaw))
    return float(round(yaw, 2))


def estimate_head_pitch(image_path: Path) -> Optional[float]:
    """
    Estimate head pitch in degrees when InsightFace pose is available.
    Positive/negative direction follows the upstream pose convention.
    """
    face = _get_primary_face(image_path)
    if face is None:
        return None

    pose = getattr(face, "pose", None)
    if pose is None:
        return None

    pose_arr = np.asarray(pose, dtype=np.float32).reshape(-1)
    if pose_arr.size < 1:
        return None
    return float(round(float(pose_arr[0]), 2))


def estimate_face_age(image_path: Path) -> Optional[float]:
    face = _get_primary_face(image_path)
    if face is None:
        return None
    age = getattr(face, "age", None)
    if age is None:
        return None
    try:
        return float(round(float(age), 2))
    except Exception:
        return None


def build_reference_embedding(image_paths: Iterable[Path]) -> Optional[np.ndarray]:
    """
    Average all available InsightFace embeddings into a single unit-normalised
    reference vector. Returns None when no usable faces are found.
    """
    embeddings: list[np.ndarray] = []
    for image_path in image_paths:
        emb = get_face_embedding(image_path)
        if emb is not None:
            embeddings.append(emb)

    if not embeddings:
        return None

    stacked = np.stack(embeddings, axis=0)
    centroid = stacked.mean(axis=0)
    norm = float(np.linalg.norm(centroid))
    if norm == 0.0:
        return None
    return (centroid / norm).astype(np.float32)


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity of two unit-normalised vectors — equals their dot product."""
    return float(np.dot(a, b))


# ── Basic CV scorers ───────────────────────────────────────────────────────

def _blur_score(img_bgr: "cv2.Mat") -> float:
    """Laplacian variance normalised to [0, 1]. ~300 = acceptably sharp at 1024px."""
    import cv2 as _cv2
    gray = _cv2.cvtColor(img_bgr, _cv2.COLOR_BGR2GRAY)
    lap_var = _cv2.Laplacian(gray, _cv2.CV_64F).var()
    return min(1.0, float(lap_var) / 300.0)


def _photographic_score(img_bgr: "cv2.Mat") -> float:
    """
    Cheap realism heuristic for discovery filtering.
    Penalises washed-out monochrome/sketch-like outputs by combining
    colorfulness, saturation, and tonal contrast.
    """
    import cv2 as _cv2

    img = img_bgr.astype("float32")
    b, g, r = _cv2.split(img)
    rg = np.abs(r - g)
    yb = np.abs(0.5 * (r + g) - b)
    colorfulness = np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)

    hsv = _cv2.cvtColor(img_bgr, _cv2.COLOR_BGR2HSV)
    saturation = float(hsv[:, :, 1].mean())

    gray = _cv2.cvtColor(img_bgr, _cv2.COLOR_BGR2GRAY)
    contrast = float(gray.std())

    color_score = min(1.0, colorfulness / 45.0)
    saturation_score = min(1.0, saturation / 70.0)
    contrast_score = min(1.0, contrast / 60.0)
    return max(0.0, min(1.0, 0.45 * color_score + 0.25 * saturation_score + 0.30 * contrast_score))


def _face_visibility_score(img_bgr: "cv2.Mat") -> tuple[float, Optional[dict]]:
    """
    Haar-cascade face detection — no insightface required.
    Returns (score, bbox) where score is face-area fraction normalised to ~[0,1].
    A face covering ~12 % of the frame → score ≈ 1.0.
    """
    bbox = detect_primary_face_bbox(img_bgr)
    if bbox is None:
        return 0.0, None

    h, w = img_bgr.shape[:2]
    x, y, fw, fh = int(bbox["x"]), int(bbox["y"]), int(bbox["w"]), int(bbox["h"])
    score = min(1.0, (fw * fh) / (w * h) * 8.0)
    return score, {"x": int(x), "y": int(y), "w": int(fw), "h": int(fh)}


def analyze_identity_stage_composition(image_path: Path, angle_family: str = "front") -> dict:
    """
    Conservative composition checks for identity-pack headshots.
    Rejects loose crops and likely hand/gesture contamination near the face.
    """
    report = {
        "composition_valid": False,
        "headshot_valid": False,
        "crop_consistent": False,
        "validation_angle_family": angle_family,
        "hand_detected": False,
        "crop_too_wide": False,
        "face_too_small": False,
        "torso_too_visible": False,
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
    if not image_path.exists():
        report["reject_reason"] = "missing_file"
        return report
    if not CV2_AVAILABLE:
        report["reject_reason"] = "cv2_unavailable"
        return report

    import cv2 as _cv2

    img_bgr = _cv2.imread(str(image_path))
    if img_bgr is None:
        report["reject_reason"] = "unreadable_image"
        return report

    invalid_reason = invalid_generation_reason(image_path)
    if invalid_reason is not None:
        report["reject_reason"] = f"invalid_generation:{invalid_reason}"
        return report

    height, width = img_bgr.shape[:2]
    _, face_bbox = _face_visibility_score(img_bgr)
    if not face_bbox:
        report["reject_reason"] = "face_not_detected"
        return report

    fx = int(face_bbox["x"])
    fy = int(face_bbox["y"])
    fw = int(face_bbox["w"])
    fh = int(face_bbox["h"])
    face_area = max(1, fw * fh)
    image_area = max(1, width * height)
    face_area_ratio = face_area / float(image_area)
    face_width_ratio = fw / float(width)
    face_height_ratio = fh / float(height)
    below_face_ratio = max(0.0, (height - (fy + fh)) / float(height))
    side_margin_ratio = min(fx, max(0, width - (fx + fw))) / float(width)
    top_margin_ratio = fy / float(height)
    face_center_offset_x = ((fx + (fw * 0.5)) - (width * 0.5)) / float(width)
    face_center_offset_y = ((fy + (fh * 0.5)) - (height * 0.5)) / float(height)
    report["face_bbox"] = {"x": fx, "y": fy, "w": fw, "h": fh}
    report["face_area_ratio"] = float(round(face_area_ratio, 4))
    report["face_center_offset_x"] = float(round(face_center_offset_x, 4))
    report["face_center_offset_y"] = float(round(face_center_offset_y, 4))

    crop_bands = {
        "front": {
            "face_area_min": 0.20,
            "face_area_max": 0.45,
            "center_offset_x_max": 0.06,
            "center_offset_y_max": 0.06,
            "face_area_floor": 0.12,
            "face_width_floor": 0.30,
            "face_height_floor": 0.34,
            "torso_max": 0.42,
            "wide_center_offset_x_max": 0.14,
            "wide_center_offset_y_max": 0.12,
        },
        "expression": {
            "face_area_min": 0.20,
            "face_area_max": 0.45,
            "center_offset_x_max": 0.08,
            "center_offset_y_max": 0.08,
            "face_area_floor": 0.12,
            "face_width_floor": 0.28,
            "face_height_floor": 0.32,
            "torso_max": 0.46,
            "wide_center_offset_x_max": 0.16,
            "wide_center_offset_y_max": 0.14,
        },
        "three_quarter": {
            "face_area_min": 0.16,
            "face_area_max": 0.50,
            "center_offset_x_max": 0.14,
            "center_offset_y_max": 0.12,
            "face_area_floor": 0.08,
            "face_width_floor": 0.22,
            "face_height_floor": 0.28,
            "torso_max": 0.50,
            "wide_center_offset_x_max": 0.22,
            "wide_center_offset_y_max": 0.18,
        },
        "chin": {
            "face_area_min": 0.20,
            "face_area_max": 0.48,
            "center_offset_x_max": 0.10,
            "center_offset_y_max": 0.14,
            "face_area_floor": 0.12,
            "face_width_floor": 0.26,
            "face_height_floor": 0.32,
            "torso_max": 0.52,
            "wide_center_offset_x_max": 0.18,
            "wide_center_offset_y_max": 0.20,
        },
        "profile": {
            "face_area_min": 0.10,
            "face_area_max": 0.55,
            "center_offset_x_max": 0.20,
            "center_offset_y_max": 0.12,
            "face_area_floor": 0.04,
            "face_width_floor": 0.14,
            "face_height_floor": 0.20,
            "torso_max": 0.52,
            "wide_center_offset_x_max": 0.28,
            "wide_center_offset_y_max": 0.20,
        },
    }
    band = crop_bands.get(angle_family, crop_bands["front"])
    report["allowed_face_area_min"] = float(band["face_area_min"])
    report["allowed_face_area_max"] = float(band["face_area_max"])
    report["allowed_center_offset_x"] = float(band["center_offset_x_max"])
    report["allowed_center_offset_y"] = float(band["center_offset_y_max"])

    crop_failure_reasons: list[str] = []
    if not (band["face_area_min"] <= face_area_ratio <= band["face_area_max"]):
        crop_failure_reasons.append("face_area_ratio")
    if abs(face_center_offset_x) > band["center_offset_x_max"]:
        crop_failure_reasons.append("face_center_offset_x")
    if abs(face_center_offset_y) > band["center_offset_y_max"]:
        crop_failure_reasons.append("face_center_offset_y")

    crop_consistent = not crop_failure_reasons

    face_too_small = (
        face_area_ratio < band["face_area_floor"]
        or face_width_ratio < band["face_width_floor"]
        or face_height_ratio < band["face_height_floor"]
    )
    torso_too_visible = below_face_ratio > band["torso_max"]
    crop_too_wide = face_too_small or torso_too_visible or (
        abs(face_center_offset_x) > band["wide_center_offset_x_max"]
        or abs(face_center_offset_y) > band["wide_center_offset_y_max"]
    )

    report["crop_consistent"] = crop_consistent
    report["crop_failure_reasons"] = crop_failure_reasons
    hsv = _cv2.cvtColor(img_bgr, _cv2.COLOR_BGR2HSV)
    ycrcb = _cv2.cvtColor(img_bgr, _cv2.COLOR_BGR2YCrCb)
    skin_hsv = _cv2.inRange(hsv, (0, 35, 45), (25, 255, 255))
    skin_ycrcb = _cv2.inRange(ycrcb, (0, 135, 85), (255, 180, 135))
    skin_mask = _cv2.bitwise_and(skin_hsv, skin_ycrcb)
    kernel = np.ones((5, 5), np.uint8)
    skin_mask = _cv2.morphologyEx(skin_mask, _cv2.MORPH_OPEN, kernel)
    skin_mask = _cv2.morphologyEx(skin_mask, _cv2.MORPH_CLOSE, kernel)

    proximity_mask = np.zeros((height, width), dtype=np.uint8)
    prox_x0 = max(0, int(fx - 0.65 * fw))
    prox_y0 = max(0, int(fy - 0.18 * fh))
    prox_x1 = min(width, int(fx + 1.65 * fw))
    prox_y1 = min(height, int(fy + 1.45 * fh))
    proximity_mask[prox_y0:prox_y1, prox_x0:prox_x1] = 255

    face_core_mask = np.zeros((height, width), dtype=np.uint8)
    core_x0 = max(0, int(fx - 0.12 * fw))
    core_y0 = max(0, int(fy - 0.10 * fh))
    core_x1 = min(width, int(fx + 1.12 * fw))
    core_y1 = min(height, int(fy + 1.10 * fh))
    face_core_mask[core_y0:core_y1, core_x0:core_x1] = 255

    neck_mask = np.zeros((height, width), dtype=np.uint8)
    neck_x0 = max(0, int(fx + 0.20 * fw))
    neck_x1 = min(width, int(fx + 0.80 * fw))
    neck_y0 = min(height, int(fy + 0.95 * fh))
    neck_y1 = min(height, int(fy + 1.55 * fh))
    neck_mask[neck_y0:neck_y1, neck_x0:neck_x1] = 255

    candidate_mask = _cv2.bitwise_and(skin_mask, proximity_mask)
    candidate_mask = _cv2.bitwise_and(candidate_mask, _cv2.bitwise_not(face_core_mask))
    candidate_mask = _cv2.bitwise_and(candidate_mask, _cv2.bitwise_not(neck_mask))

    contours, _ = _cv2.findContours(candidate_mask, _cv2.RETR_EXTERNAL, _cv2.CHAIN_APPROX_SIMPLE)
    hand_detected = False
    min_blob_area = max(0.012 * image_area, 0.28 * face_area)
    for contour in contours:
        area = float(_cv2.contourArea(contour))
        if area < min_blob_area:
            continue
        cx, cy, cw, ch = _cv2.boundingRect(contour)
        side_blob = cx + cw <= fx + int(0.25 * fw) or cx >= fx + int(0.75 * fw)
        upper_blob = cy <= fy + int(0.75 * fh)
        if side_blob or upper_blob:
            hand_detected = True
            break

    report["hand_detected"] = hand_detected
    report["crop_too_wide"] = crop_too_wide
    report["face_too_small"] = face_too_small
    report["torso_too_visible"] = torso_too_visible

    reject_reasons: list[str] = []
    if hand_detected:
        reject_reasons.append("hand_detected")
    if torso_too_visible:
        reject_reasons.append("torso_too_visible")
    if crop_too_wide:
        reject_reasons.append("crop_too_wide")
    if face_too_small and "face_too_small" not in reject_reasons:
        reject_reasons.append("face_too_small")

    report["headshot_valid"] = not reject_reasons
    if reject_reasons:
        report["reject_reason"] = ",".join(reject_reasons)
        return report

    report["composition_valid"] = True
    report["reject_reason"] = "accepted"
    return report


def invalid_generation_reason(image_path: Path) -> Optional[str]:
    """
    Detect obviously broken generation outputs before normal quality scoring.
    Conservative by design: catches decode failures, near-blank frames,
    and flat gray washes without trying to judge aesthetics.
    """
    if not image_path.exists():
        return "missing_file"
    if not CV2_AVAILABLE:
        return None

    import cv2 as _cv2

    img_bgr = _cv2.imread(str(image_path))
    if img_bgr is None:
        return "decode_failed"

    if img_bgr.size == 0:
        return "empty_image"

    gray = _cv2.cvtColor(img_bgr, _cv2.COLOR_BGR2GRAY)
    hsv = _cv2.cvtColor(img_bgr, _cv2.COLOR_BGR2HSV)
    mean_luma = float(gray.mean())
    std_luma = float(gray.std())
    mean_sat = float(hsv[:, :, 1].mean())

    if std_luma < 3.0:
        return "near_blank"
    if mean_luma >= 244.0 and std_luma < 8.0:
        return "washed_blank"
    if mean_luma <= 10.0 and std_luma < 8.0:
        return "black_blank"
    if std_luma < 10.0 and mean_sat < 12.0:
        return "gray_wash"
    return None


# ── Public API ─────────────────────────────────────────────────────────────

def score_image(
    image_path: Path,
    master_embedding: Optional[np.ndarray] = None,
    profile: str = "expansion",
    *,
    face_crop_fallback_enabled: bool = False,
    min_face_area_ratio: float = 0.10,
) -> dict:
    """
    Score one generated image.

    Returns:
        path                 — str
        blur_score           — float [0,1]
        face_visibility_score — float [0,1]
        identity_score       — float [0,1] or None (None when insightface unavailable)
        decision             — "pass" | "review" | "reject"
    """
    result: dict = {
        "path": str(image_path),
        "scored_image_path": str(image_path),
        "blur_score": 0.0,
        "face_visibility_score": 0.0,
        "photographic_score": 0.0,
        "identity_score": None,
        "decision": "reject",
        "decision_reason": "missing_file",
        "face_crop_fallback_applied": False,
    }

    if not image_path.exists():
        return result

    invalid_reason = invalid_generation_reason(image_path)
    if invalid_reason is not None:
        result["decision"] = "reject"
        result["decision_reason"] = f"invalid_generation:{invalid_reason}"
        return result

    if not CV2_AVAILABLE:
        result.update({
            "blur_score": 1.0,
            "face_visibility_score": 1.0,
            "decision": "review",
            "decision_reason": "cv2_unavailable",
        })
        return result

    import cv2
    working_path = image_path
    if face_crop_fallback_enabled:
        crop_result = maybe_center_crop_face(
            image_path,
            min_face_area_ratio=min_face_area_ratio,
            enabled=True,
        )
        if crop_result.get("applied"):
            working_path = Path(str(crop_result["image_path"]))
            result["face_crop_fallback_applied"] = True
            result["face_crop_fallback_image"] = str(working_path)
            if crop_result.get("crop_rect"):
                result["face_crop_rect"] = dict(crop_result["crop_rect"])
        if crop_result.get("source_face_area_ratio") is not None:
            result["source_face_area_ratio"] = float(crop_result["source_face_area_ratio"])

    img_bgr = cv2.imread(str(working_path))
    if img_bgr is None:
        result["decision_reason"] = "unreadable_image"
        return result

    result["scored_image_path"] = str(working_path)
    result["blur_score"] = float(_blur_score(img_bgr))
    face_visibility_score, bbox = _face_visibility_score(img_bgr)
    result["face_visibility_score"] = float(face_visibility_score)
    result["photographic_score"] = float(round(float(_photographic_score(img_bgr)), 4))
    if bbox:
        result["face_bbox"] = bbox

    # Identity score — only when master embedding is available
    if master_embedding is not None:
        candidate_emb = get_face_embedding(working_path)
        if candidate_emb is not None:
            result["identity_score"] = float(round(float(_cosine_sim(master_embedding, candidate_emb)), 4))

    # ── Decision logic from scoring.yaml ──────────────────────────────────
    from .config import scoring_config
    cfg = scoring_config()
    thresholds = cfg.get("thresholds", {})
    profile_cfg = cfg.get("profiles", {}).get(profile, {})
    reject_min = profile_cfg.get("reject_minimum", {})
    auto_pass_min = profile_cfg.get("auto_pass_minimum", {})

    blur_reject = reject_min.get("blur_score", thresholds.get("blur_score", {}).get("reject", 0.40))
    face_reject = reject_min.get("face_visibility_score", thresholds.get("face_visibility_score", {}).get("reject", 0.40))
    photo_reject = reject_min.get("photographic_score", 0.16)
    id_reject = reject_min.get("identity_score", thresholds.get("identity_score", {}).get("reject", 0.40))
    blur_pass = auto_pass_min.get("blur_score", thresholds.get("blur_score", {}).get("pass", 0.70))
    face_pass = auto_pass_min.get("face_visibility_score", thresholds.get("face_visibility_score", {}).get("pass", 0.70))
    photo_pass = auto_pass_min.get("photographic_score", 0.28)
    id_pass = auto_pass_min.get("identity_score", thresholds.get("identity_score", {}).get("pass", 0.65))

    id_score = result["identity_score"]
    reject_reasons: list[str] = []

    if result["blur_score"] < blur_reject:
        reject_reasons.append("blur_score")
    if result["face_visibility_score"] < face_reject:
        reject_reasons.append("face_visibility_score")
    if result["photographic_score"] < photo_reject:
        reject_reasons.append("photographic_score")
    if id_score is not None and id_score < id_reject:
        reject_reasons.append("identity_score")

    if reject_reasons:
        result["decision"] = "reject"
        result["decision_reason"] = ",".join(reject_reasons)
        return result

    blur_ok = result["blur_score"] >= blur_pass
    face_ok = result["face_visibility_score"] >= face_pass
    photo_ok = result["photographic_score"] >= photo_pass
    id_ok = id_score is not None and id_score >= id_pass

    if master_embedding is not None and id_score is None:
        result["decision"] = "review"
        result["decision_reason"] = "identity_score_missing"
        return result

    if blur_ok and face_ok and photo_ok and id_ok:
        result["decision"] = "pass"
        result["decision_reason"] = "auto_pass"
    else:
        result["decision"] = "review"
        result["decision_reason"] = "borderline"

    return result


def score_directory(
    directory: Path,
    master_face_path: Optional[Path | list[Path]] = None,
    profile: str = "expansion",
) -> list[dict]:
    """
    Score all PNG/JPG images in a directory.

    Computes the master face embedding once and reuses it for every image,
    so insightface loads its models only on the first call.
    """
    master_embedding: Optional[np.ndarray] = None
    if master_face_path is not None:
        if isinstance(master_face_path, list):
            reference_images = [path for path in master_face_path if path.exists()]
            master_embedding = build_reference_embedding(reference_images)
        elif master_face_path.exists():
            master_embedding = build_reference_embedding([master_face_path])

    images = sorted(directory.glob("*.png")) + sorted(directory.glob("*.jpg"))
    return [score_image(p, master_embedding, profile=profile) for p in images]
