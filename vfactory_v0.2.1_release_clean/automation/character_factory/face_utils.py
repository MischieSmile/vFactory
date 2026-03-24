"""Phase 2 ownership: Category B.

Orchestration ownership declared in ``src/vfactory/``.
Physical move to ``src/vfactory/`` deferred to Phase 3.
Do NOT add new public API here; extend via ``src/vfactory/core/`` modules.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False


def detect_primary_face_bbox(img_bgr: "cv2.Mat") -> Optional[dict[str, int]]:
    if not CV2_AVAILABLE:
        return None
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    if len(faces) == 0:
        return None
    x, y, fw, fh = max(faces, key=lambda f: int(f[2]) * int(f[3]))
    return {"x": int(x), "y": int(y), "w": int(fw), "h": int(fh)}


def face_area_ratio(img_bgr: "cv2.Mat", bbox: Optional[dict[str, int]]) -> float:
    if bbox is None:
        return 0.0
    height, width = img_bgr.shape[:2]
    image_area = max(1, int(width) * int(height))
    return (int(bbox["w"]) * int(bbox["h"])) / float(image_area)


def centered_face_crop(
    img_bgr: "cv2.Mat",
    bbox: Optional[dict[str, int]],
    *,
    target_face_area_ratio: float = 0.14,
    padding_scale: float = 1.8,
) -> tuple["cv2.Mat", dict[str, Any]]:
    if bbox is None or not CV2_AVAILABLE:
        return img_bgr, {"applied": False, "reason": "face_not_detected"}

    height, width = img_bgr.shape[:2]
    fx = int(bbox["x"])
    fy = int(bbox["y"])
    fw = max(1, int(bbox["w"]))
    fh = max(1, int(bbox["h"]))

    current_ratio = face_area_ratio(img_bgr, bbox)
    crop_side = int(max(fw, fh) * max(1.2, float(padding_scale)))
    if target_face_area_ratio > 0.0 and current_ratio > 0.0:
        desired_side = int(((fw * fh) / float(target_face_area_ratio)) ** 0.5)
        crop_side = max(crop_side, desired_side)
    crop_side = max(min(crop_side, max(width, height)), max(fw, fh))

    face_cx = fx + (fw // 2)
    face_cy = fy + (fh // 2)
    half_side = crop_side // 2

    x0 = max(0, face_cx - half_side)
    y0 = max(0, face_cy - half_side)
    x1 = min(width, x0 + crop_side)
    y1 = min(height, y0 + crop_side)
    x0 = max(0, x1 - crop_side)
    y0 = max(0, y1 - crop_side)

    cropped = img_bgr[y0:y1, x0:x1]
    if cropped.size == 0:
        return img_bgr, {"applied": False, "reason": "empty_crop"}

    crop_bbox = {
        "x": max(0, fx - x0),
        "y": max(0, fy - y0),
        "w": fw,
        "h": fh,
    }
    return cropped, {
        "applied": True,
        "reason": "face_centered_crop",
        "crop_rect": {"x": int(x0), "y": int(y0), "w": int(x1 - x0), "h": int(y1 - y0)},
        "cropped_face_bbox": crop_bbox,
    }


def maybe_center_crop_face(
    image_path: Path,
    *,
    min_face_area_ratio: float,
    enabled: bool,
) -> dict[str, Any]:
    if not enabled or not CV2_AVAILABLE:
        return {"applied": False, "image_path": str(image_path), "bbox": None, "face_area_ratio": 0.0}
    img_bgr = cv2.imread(str(image_path))
    if img_bgr is None:
        return {"applied": False, "image_path": str(image_path), "bbox": None, "face_area_ratio": 0.0}
    bbox = detect_primary_face_bbox(img_bgr)
    ratio = face_area_ratio(img_bgr, bbox)
    if bbox is None:
        return {"applied": False, "image_path": str(image_path), "bbox": None, "face_area_ratio": 0.0}

    height, width = img_bgr.shape[:2]
    face_cx = int(bbox["x"]) + (int(bbox["w"]) // 2)
    face_cy = int(bbox["y"]) + (int(bbox["h"]) // 2)
    offset_x = abs((face_cx / float(max(1, width))) - 0.5)
    offset_y = abs((face_cy / float(max(1, height))) - 0.5)
    should_crop = ratio < float(min_face_area_ratio) or offset_x > 0.12 or offset_y > 0.12
    if not should_crop:
        return {
            "applied": False,
            "image_path": str(image_path),
            "bbox": bbox,
            "face_area_ratio": round(ratio, 4),
        }

    cropped, meta = centered_face_crop(img_bgr, bbox, target_face_area_ratio=max(0.12, float(min_face_area_ratio)))
    if not meta.get("applied"):
        return {
            "applied": False,
            "image_path": str(image_path),
            "bbox": bbox,
            "face_area_ratio": round(ratio, 4),
        }
    crop_dir = image_path.parent / "_face_crops"
    crop_dir.mkdir(parents=True, exist_ok=True)
    crop_path = crop_dir / image_path.name
    cv2.imwrite(str(crop_path), cropped)
    return {
        "applied": True,
        "image_path": str(crop_path),
        "bbox": meta.get("cropped_face_bbox") or bbox,
        "face_area_ratio": round(face_area_ratio(cropped, meta.get("cropped_face_bbox") or bbox), 4),
        "source_face_area_ratio": round(ratio, 4),
        "crop_rect": meta.get("crop_rect"),
    }
