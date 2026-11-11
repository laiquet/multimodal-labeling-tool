"""
Shape operations: conversion between annotation types, copying, overlap (IoU).
"""
import copy
import math
import time
import uuid
from typing import Optional, Tuple

import cv2
import numpy as np

from ..models import PolygonAnnotation, BBoxAnnotation, OBBAnnotation, KeypointAnnotation, Keypoint


def _base_fields(ann) -> dict:
    """Fields a converted shape keeps from the original (new id, accepted label)."""
    return dict(
        class_id=ann.class_id, class_name=ann.class_name, color=ann.color,
        source=ann.source, confidence=ann.confidence, notes=ann.notes,
        track_id=ann.track_id,
    )


def to_bbox(ann) -> BBoxAnnotation:
    """Axis-aligned box enclosing the shape."""
    points = ann.outline()
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return BBoxAnnotation(x=min(xs), y=min(ys), width=max(xs) - min(xs), height=max(ys) - min(ys),
                          **_base_fields(ann))


def to_obb(ann) -> OBBAnnotation:
    """Tightest rotated rectangle around the shape."""
    rect = cv2.minAreaRect(np.array(ann.outline(), dtype=np.float32))
    corners = [(float(x), float(y)) for x, y in cv2.boxPoints(rect)]
    return OBBAnnotation(points=corners, **_base_fields(ann))


def to_polygon(ann) -> PolygonAnnotation:
    """Polygon with the same outline (boxes become 4-point polygons)."""
    return PolygonAnnotation(points=list(ann.outline()), mask_area=ann.mask_area, **_base_fields(ann))


def to_keypoints(ann, schema) -> KeypointAnnotation:
    """
    Keypoint instance with the shape's bounding box and no keypoints placed
    yet (all 'not labeled'), ready for the Keypoints tool.
    """
    x0, y0, x1, y1 = bounds(ann)
    return KeypointAnnotation(x=x0, y=y0, width=x1 - x0, height=y1 - y0, auto_box=False,
                              keypoints=[Keypoint() for _ in schema.names], **_base_fields(ann))


def duplicate(ann):
    """Deep copy with a fresh id and timestamps (e.g. copying labels to another image)."""
    new = copy.deepcopy(ann)
    new.id = str(uuid.uuid4())
    new.created_at = new.modified_at = time.time()
    return new


def bounds(ann) -> Tuple[float, float, float, float]:
    points = ann.outline()
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return min(xs), min(ys), max(xs), max(ys)


def _mask_in_region(ann, x0: int, y0: int, w: int, h: int) -> np.ndarray:
    """Pixels (center rule) of `ann` inside the region [x0, x0+w) x [y0, y0+h)."""
    from skimage.draw import polygon
    mask = np.zeros((h, w), dtype=bool)
    points = ann.outline()
    if len(points) >= 3 and w > 0 and h > 0:
        rr, cc = polygon([p[1] - 0.5 - y0 for p in points], [p[0] - 0.5 - x0 for p in points], (h, w))
        mask[rr, cc] = True
    return mask


def iou(a, b) -> float:
    """Intersection over union of two shapes, measured in pixels."""
    if len(a.outline()) < 3 or len(b.outline()) < 3:
        return 0.0
    ax0, ay0, ax1, ay1 = bounds(a)
    bx0, by0, bx1, by1 = bounds(b)
    if ax1 < bx0 or bx1 < ax0 or ay1 < by0 or by1 < ay0:
        return 0.0
    x0, y0 = int(math.floor(min(ax0, bx0))), int(math.floor(min(ay0, by0)))
    x1, y1 = int(math.ceil(max(ax1, bx1))) + 1, int(math.ceil(max(ay1, by1))) + 1
    ma = _mask_in_region(a, x0, y0, x1 - x0, y1 - y0)
    mb = _mask_in_region(b, x0, y0, x1 - x0, y1 - y0)
    union = np.count_nonzero(ma | mb)
    return float(np.count_nonzero(ma & mb)) / union if union else 0.0


def center(ann) -> Tuple[float, float]:
    x0, y0, x1, y1 = bounds(ann)
    return (x0 + x1) / 2, (y0 + y1) / 2


def diagonal(ann) -> float:
    x0, y0, x1, y1 = bounds(ann)
    return math.hypot(x1 - x0, y1 - y0)


def greedy_match(list_a, list_b, score_fn, min_score: float, same_class: bool = True):
    """
    Pair items of list_a with list_b by highest score first; each item used once.
    Returns [(i, j, score)].
    """
    candidates = []
    for i, a in enumerate(list_a):
        for j, b in enumerate(list_b):
            if same_class and a.class_id != b.class_id:
                continue
            s = score_fn(a, b)
            if s >= min_score:
                candidates.append((s, i, j))
    candidates.sort(reverse=True)
    used_a, used_b, pairs = set(), set(), []
    for s, i, j in candidates:
        if i not in used_a and j not in used_b:
            used_a.add(i)
            used_b.add(j)
            pairs.append((i, j, s))
    return pairs
