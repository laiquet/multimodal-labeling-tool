"""
Per-object measurements: size, shape, optional real-world units, colour and texture.

All geometry is in image pixels (pixel (i, j) covers [i, i+1) x [j, j+1)).
"""
import csv
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from ..models import (
    PolygonAnnotation, OBBAnnotation, KeypointAnnotation, LabelStatus, PolylineAnnotation, PointAnnotation,
)


def annotation_type(ann) -> str:
    if isinstance(ann, PolylineAnnotation):
        return "polyline"
    if isinstance(ann, PointAnnotation):
        return "point"
    if isinstance(ann, KeypointAnnotation):
        return "keypoints"
    if isinstance(ann, OBBAnnotation):
        return "obb"
    if isinstance(ann, PolygonAnnotation):
        return "polygon"
    return "bbox"


def is_plotted(ann) -> bool:
    """Unreviewed proposals aren't labels yet, so they're neither drawn nor measured."""
    return getattr(ann, "label_status", None) != LabelStatus.PROPOSED


def dimensions(ann) -> Tuple[float, float]:
    """Width and height of the object in pixels, measured along the image axes."""
    points = ann.outline()
    if not points:
        return 0.0, 0.0
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return max(xs) - min(xs), max(ys) - min(ys)


def oriented_dimensions(ann) -> Tuple[float, float, float, Tuple[float, float]]:
    """
    Length and breadth along the object itself (tightest rotated rectangle),
    the angle of the long side in degrees (0-180, counter-clockwise from the
    image x-axis, as seen on screen) and the rectangle's center.
    """
    points = ann.outline()
    if isinstance(ann, PolylineAnnotation) and len(points) >= 2:
        # Length along the line; breadth is the spread across its end-to-end direction
        (x0, y0), (x1, y1) = points[0], points[-1]
        angle = math.degrees(math.atan2(-(y1 - y0), x1 - x0)) % 180.0
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        return float(ann.length), 0.0, angle, ((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2)
    if len(points) < 3:
        center = points[0] if points else (0.0, 0.0)
        return 0.0, 0.0, 0.0, (float(center[0]), float(center[1]))
    (cx, cy), (w, h), _ = cv2.minAreaRect(np.array(points, dtype=np.float32))
    box = cv2.boxPoints(((cx, cy), (w, h), _))
    # Long side direction from the rectangle corners (robust to OpenCV's angle conventions)
    e1, e2 = box[1] - box[0], box[2] - box[1]
    long_edge = e1 if np.hypot(*e1) >= np.hypot(*e2) else e2
    length, breadth = max(w, h), min(w, h)
    # Image y points down; negate so angles read counter-clockwise on screen
    angle = math.degrees(math.atan2(-float(long_edge[1]), float(long_edge[0]))) % 180.0
    return float(length), float(breadth), angle, (float(cx), float(cy))


def perimeter(ann) -> float:
    """Closed outline length (holes not included); for a polyline, its length."""
    if isinstance(ann, PolylineAnnotation):
        return float(ann.length)
    points = ann.outline()
    if len(points) < 2:
        return 0.0
    pts = np.array(points + [points[0]], dtype=np.float64)
    return float(np.sum(np.hypot(*np.diff(pts, axis=0).T)))


def object_mask(ann, image_width: int, image_height: int) -> Tuple[np.ndarray, Tuple[int, int]]:
    """
    Boolean mask of the pixels inside the shape (pixel-center rule), cropped
    to the shape's bounding box. Returns (mask, (x0, y0)) where (x0, y0) is
    the crop origin in the image.
    """
    from skimage.draw import polygon
    points = ann.outline()
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x0 = max(0, int(math.floor(min(xs))))
    y0 = max(0, int(math.floor(min(ys))))
    x1 = min(image_width, int(math.ceil(max(xs))) + 1)
    y1 = min(image_height, int(math.ceil(max(ys))) + 1)
    mask = np.zeros((max(0, y1 - y0), max(0, x1 - x0)), dtype=bool)
    if mask.size and len(points) >= 3 and not isinstance(ann, PolylineAnnotation):
        rr, cc = polygon([y - 0.5 - y0 for y in ys], [x - 0.5 - x0 for x in xs], mask.shape)
        mask[rr, cc] = True
        for hole in getattr(ann, "holes", []):
            if len(hole) >= 3:
                rr, cc = polygon([p[1] - 0.5 - y0 for p in hole], [p[0] - 0.5 - x0 for p in hole], mask.shape)
                mask[rr, cc] = False
    return mask, (x0, y0)


GEOMETRY_COLUMNS = ["image", "object", "track_id", "class_id", "class_name", "type",
                    "area_px", "area_source", "width_px", "height_px",
                    "length_px", "breadth_px", "angle_deg", "perimeter_px", "circularity",
                    "center_x", "center_y"]
MM_COLUMNS = ["area_mm2", "width_mm", "height_mm", "length_mm", "breadth_mm", "perimeter_mm"]
APPEARANCE_COLUMNS = ["mean_r", "mean_g", "mean_b", "mean_gray", "std_gray",
                      "glcm_contrast", "glcm_homogeneity", "glcm_energy", "glcm_correlation"]

# Kept for callers that only need the basic set
MEASUREMENT_COLUMNS = GEOMETRY_COLUMNS


def columns(mm_per_pixel: float = 0.0, appearance: bool = False) -> List[str]:
    cols = list(GEOMETRY_COLUMNS)
    if mm_per_pixel > 0:
        cols += MM_COLUMNS
    if appearance:
        cols += APPEARANCE_COLUMNS
    return cols


def appearance_features(image_bgr: np.ndarray, ann) -> Dict[str, float]:
    """Mean colour, grey-level spread and GLCM texture inside the object."""
    from skimage.feature import graycomatrix, graycoprops

    h, w = image_bgr.shape[:2]
    mask, (x0, y0) = object_mask(ann, w, h)
    empty = {c: "" for c in APPEARANCE_COLUMNS}
    if not mask.any():
        return empty
    crop = image_bgr[y0:y0 + mask.shape[0], x0:x0 + mask.shape[1]]
    if crop.ndim == 2:
        crop = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
    crop = crop[..., :3]
    if crop.dtype != np.uint8:
        crop = cv2.normalize(crop, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    pixels = crop[mask]
    values = gray[mask].astype(np.float64)
    features = {
        "mean_b": float(pixels[:, 0].mean()),
        "mean_g": float(pixels[:, 1].mean()),
        "mean_r": float(pixels[:, 2].mean()),
        "mean_gray": float(values.mean()),
        "std_gray": float(values.std()),
    }

    # GLCM on 32 grey levels; outside pixels get an extra level that is dropped,
    # so only pairs of object pixels count
    levels = 32
    quantized = (gray.astype(np.uint16) * levels // 256).astype(np.uint8)
    quantized[~mask] = levels
    glcm = graycomatrix(quantized, distances=[1], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                        levels=levels + 1, symmetric=True, normed=False)
    glcm = glcm[:levels, :levels].astype(np.float64)
    totals = glcm.sum(axis=(0, 1), keepdims=True)
    if (totals == 0).all():
        features.update({c: "" for c in APPEARANCE_COLUMNS[5:]})
    else:
        glcm = glcm / np.where(totals == 0, 1, totals)
        for prop in ("contrast", "homogeneity", "energy", "correlation"):
            values = graycoprops(glcm, prop)[0]
            values = values[(totals.ravel() > 0)]
            features[f"glcm_{prop}"] = float(np.nan_to_num(values).mean())
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in features.items()}


def measure(image_name: str, annotations, image_width: int = 0, image_height: int = 0,
            mm_per_pixel: float = 0.0, image_bgr: Optional[np.ndarray] = None,
            image_tags=None) -> List[dict]:
    """
    One row per object: pixel area (exact mask pixels when the label came from
    a mask, otherwise the pixels inside the outline), size along the image
    axes and along the object, perimeter, circularity, and optionally
    real-world units (mm_per_pixel > 0) and colour/texture (image_bgr given).
    """
    rows = []
    plotted = [a for a in annotations if is_plotted(a)]
    for index, ann in enumerate(plotted, 1):
        width, height = dimensions(ann)
        length, breadth, angle, (cx, cy) = oriented_dimensions(ann)
        if isinstance(ann, PointAnnotation):
            cx, cy = ann.x, ann.y
        elif len(ann.outline()) >= 1 and not isinstance(ann, PolylineAnnotation):
            xs = [p[0] for p in ann.outline()]
            ys = [p[1] for p in ann.outline()]
            cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
        perim = perimeter(ann)
        area = ann.pixel_area(image_width or None, image_height or None)
        circularity = 4 * math.pi * ann.area / perim ** 2 if perim > 0 else 0.0
        row = {
            "image": image_name,
            "object": index,
            "track_id": "" if ann.track_id is None else ann.track_id,
            "class_id": ann.class_id,
            "class_name": ann.class_name,
            "type": annotation_type(ann),
            "area_px": area,
            "area_source": "mask" if ann.mask_area is not None else "outline",
            "width_px": round(width, 2),
            "height_px": round(height, 2),
            "length_px": round(length, 2),
            "breadth_px": round(breadth, 2),
            "angle_deg": round(angle, 1),
            "perimeter_px": round(perim, 2),
            "circularity": round(min(circularity, 1.0), 4) if ann.area > 0 else "",
            "center_x": round(cx, 2),
            "center_y": round(cy, 2),
        }
        if image_tags:
            row["image_tags"] = ";".join(image_tags)
        for key in ("created_by", "reviewed_by"):
            if getattr(ann, key, ""):
                row[key] = getattr(ann, key)
        for name, value in (getattr(ann, "attributes", None) or {}).items():
            row[f"attr_{name}"] = "" if value is None else value
        if mm_per_pixel > 0:
            s = mm_per_pixel
            row.update({
                "area_mm2": round(area * s * s, 4),
                "width_mm": round(width * s, 3),
                "height_mm": round(height * s, 3),
                "length_mm": round(length * s, 3),
                "breadth_mm": round(breadth * s, 3),
                "perimeter_mm": round(perim * s, 3),
            })
        if image_bgr is not None:
            row.update(appearance_features(image_bgr, ann))
        rows.append(row)
    return rows


def write_measurements_csv(path: str, rows: List[dict], fieldnames: Optional[List[str]] = None):
    """Write rows; columns are the union of the rows' keys in the standard order."""
    if fieldnames is None:
        present = set().union(*(r.keys() for r in rows)) if rows else set(GEOMETRY_COLUMNS)
        standard = GEOMETRY_COLUMNS + MM_COLUMNS + APPEARANCE_COLUMNS
        fieldnames = [c for c in standard if c in present]
        meta = [c for c in ("image_tags", "created_by", "reviewed_by") if c in present]
        fieldnames += meta + sorted(c for c in present if c.startswith("attr_"))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    # utf-8-sig so Excel shows non-ASCII file names correctly
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def format_length(px: float, mm_per_pixel: float = 0.0) -> str:
    """'123 px' or '15.4 mm' when a scale is set."""
    if mm_per_pixel > 0:
        mm = px * mm_per_pixel
        return f"{mm:.1f} mm" if mm >= 10 else f"{mm:.2f} mm"
    return f"{px:.0f} px"
