"""
Shape operations: conversion between annotation types, copying, overlap (IoU),
and polygon editing (merge, subtract, split, fill holes, simplify, smooth).

The editing operations work on raster masks like the brush tool does: pixel
(i, j) covers [i, i+1) x [j, j+1), a vertex at x maps to the pixel round(x - 0.5)
and a contour pixel maps back to its center (+0.5). They are exact to a pixel.
"""
import copy
import math
import time
import uuid
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from ..models import PolygonAnnotation, BBoxAnnotation, OBBAnnotation, KeypointAnnotation, Keypoint

Ring = List[Tuple[float, float]]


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
    """Polygon with the same outline (boxes become 4-point polygons); holes are kept."""
    return PolygonAnnotation(points=list(ann.outline()), mask_area=ann.mask_area,
                             holes=[list(h) for h in getattr(ann, "holes", [])], **_base_fields(ann))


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


def _rings(ann) -> Tuple[Ring, List[Ring]]:
    return list(ann.outline()), [list(h) for h in getattr(ann, "holes", [])]


def _closed(ann) -> bool:
    return len(ann.outline()) >= 3 and not isinstance(ann, KeypointAnnotation) and type(ann).__name__ not in (
        "PolylineAnnotation", "PointAnnotation")


def _scale_for(w: int, h: int) -> int:
    """Supersampling factor for the editing operations: 4 (error ~0.1 px) unless the region is large."""
    area = max(1, w * h)
    return 4 if area <= 2_000_000 else 2 if area <= 8_000_000 else 1


def fill_rings(mask: np.ndarray, outer: Sequence, holes: Sequence = (), x0: float = 0, y0: float = 0,
               scale: int = 1):
    """
    Set the pixels whose centers are inside `outer` and not inside a hole
    (uint8 mask, origin (x0, y0), `scale` mask pixels per image pixel).
    """
    from skimage.draw import polygon
    h, w = mask.shape[:2]

    def draw(ring, value):
        if len(ring) >= 3:
            arr = np.asarray(ring, dtype=np.float64)
            rr, cc = polygon((arr[:, 1] - y0) * scale - 0.5, (arr[:, 0] - x0) * scale - 0.5, (h, w))
            mask[rr, cc] = value
    draw(outer, 1)
    for hole in holes:
        draw(hole, 0)
    return mask


def shape_mask(ann, width: int, height: int, x0: float = 0, y0: float = 0, scale: int = 1) -> np.ndarray:
    """uint8 mask (height x width) of a closed shape with its holes; origin (x0, y0)."""
    mask = np.zeros((height, width), dtype=np.uint8)
    if _closed(ann):
        outer, holes = _rings(ann)
        fill_rings(mask, outer, holes, x0, y0, scale)
    return mask


def _contour_points(contour, x0: float, y0: float, scale: int = 1) -> Ring:
    return [((float(p[0][0]) + 0.5) / scale + x0, (float(p[0][1]) + 0.5) / scale + y0) for p in contour]


def mask_to_shapes(mask: np.ndarray, x0: float = 0, y0: float = 0, epsilon: float = 0.0,
                   min_area: int = 1, scale: int = 1) -> List[Tuple[Ring, List[Ring], float]]:
    """
    Connected regions of `mask` as (outer, holes, pixel_area), largest first;
    `scale` mask pixels per image pixel, origin (x0, y0). `epsilon` > 0
    simplifies the rings (Douglas-Peucker, in image pixels).
    """
    binary = np.ascontiguousarray(mask > 0, dtype=np.uint8)  # C order (RLE decoding gives Fortran order)
    contours, hierarchy = cv2.findContours(binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return []
    hierarchy = hierarchy[0]
    eps = epsilon * scale
    shapes = []
    for i, contour in enumerate(contours):
        if hierarchy[i][3] != -1:  # A hole contour; holes are traced below from the hole pixels
            continue
        filled = np.zeros_like(binary)
        cv2.drawContours(filled, contours, i, 1, thickness=-1)
        pixels = np.count_nonzero(filled & binary) / (scale * scale)
        if pixels < min_area:
            continue
        outer = cv2.approxPolyDP(contour, eps, True) if eps > 0 else contour
        if len(outer) < 3:
            continue
        holes = []
        if hierarchy[i][2] != -1:
            hole_mask = filled & (1 - binary)
            hole_contours, _ = cv2.findContours(hole_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for hole in hole_contours:
                if eps > 0:
                    hole = cv2.approxPolyDP(hole, eps, True)
                if len(hole) >= 3:
                    holes.append(_contour_points(hole, x0, y0, scale))
        shapes.append((_contour_points(outer, x0, y0, scale), holes, pixels))
    shapes.sort(key=lambda s: -s[2])
    return shapes


def _region(anns, pad: int = 2) -> Tuple[int, int, int, int]:
    """Integer region (x0, y0, w, h) covering all shapes."""
    boxes = [bounds(a) for a in anns]
    x0 = int(math.floor(min(b[0] for b in boxes))) - pad
    y0 = int(math.floor(min(b[1] for b in boxes))) - pad
    x1 = int(math.ceil(max(b[2] for b in boxes))) + pad
    y1 = int(math.ceil(max(b[3] for b in boxes))) + pad
    return x0, y0, x1 - x0, y1 - y0


class _Canvas:
    """A supersampled mask region shared by the shapes of one operation."""

    def __init__(self, anns):
        self.x0, self.y0, w, h = _region(anns)
        self.scale = _scale_for(w, h)
        self.w, self.h = w * self.scale, h * self.scale

    def mask(self, ann) -> np.ndarray:
        return shape_mask(ann, self.w, self.h, self.x0, self.y0, self.scale)

    def shapes(self, mask, template, epsilon: float = 0.25) -> List[PolygonAnnotation]:
        out = []
        for outer, holes, _ in mask_to_shapes(mask, self.x0, self.y0, epsilon, min_area=1, scale=self.scale):
            poly = PolygonAnnotation(points=outer, holes=holes, **_base_fields(template))
            poly.attributes = dict(getattr(template, "attributes", {}) or {})
            out.append(poly)
        return out


def merge(anns: Sequence) -> List[PolygonAnnotation]:
    """Union of closed shapes (class and fields of the first). Disjoint parts stay separate polygons."""
    anns = [a for a in anns if _closed(a)]
    if not anns:
        return []
    canvas = _Canvas(anns)
    mask = np.zeros((canvas.h, canvas.w), dtype=np.uint8)
    for a in anns:
        mask |= canvas.mask(a)
    return canvas.shapes(mask, anns[0])


def subtract(target, cutters: Sequence) -> List[PolygonAnnotation]:
    """`target` minus the cutters; may leave holes or split it into pieces (none if nothing is left)."""
    if not _closed(target):
        return []
    canvas = _Canvas([target])
    mask = canvas.mask(target)
    for c in cutters:
        if _closed(c):
            mask &= 1 - canvas.mask(c)
    return canvas.shapes(mask, target)


def intersect(a, b) -> List[PolygonAnnotation]:
    if not (_closed(a) and _closed(b)):
        return []
    canvas = _Canvas([a, b])
    return canvas.shapes(canvas.mask(a) & canvas.mask(b), a)


def split(target, line: Sequence[Tuple[float, float]], gap: float = 0.0) -> List[PolygonAnnotation]:
    """
    Cut `target` along a polyline (at least 2 points); returns the pieces, or
    the shape (one piece) when the line doesn't cross it. The cut is one
    supersampled pixel wide (a 4-connected line, which always separates),
    or `gap` image pixels when wider.
    """
    if not _closed(target) or len(line) < 2:
        return []
    canvas = _Canvas([target])
    mask = canvas.mask(target)
    arr = np.asarray(line, dtype=np.float64)
    pts = np.round((arr - (canvas.x0, canvas.y0)) * canvas.scale - 0.5).astype(np.int32)
    width = int(round(gap * canvas.scale))
    if width <= 1:
        cv2.polylines(mask, [pts], False, 0, thickness=1, lineType=cv2.LINE_4)
    else:
        cv2.polylines(mask, [pts], False, 0, thickness=width, lineType=cv2.LINE_8)
    return canvas.shapes(mask, target)


def fill_holes(ann) -> PolygonAnnotation:
    poly = to_polygon(ann)
    poly.id = ann.id
    poly.holes = []
    poly.mask_area = None
    poly.attributes = dict(getattr(ann, "attributes", {}) or {})
    return poly


def _dp(ring: Ring, tolerance: float) -> Ring:
    arr = np.asarray(ring, dtype=np.float32).reshape(-1, 1, 2)
    return [(float(x), float(y)) for x, y in cv2.approxPolyDP(arr, tolerance, True).reshape(-1, 2)]


def simplify(ann, tolerance: float = 1.0) -> PolygonAnnotation:
    """Fewer vertices (Douglas-Peucker); rings that collapse below 3 points are kept as they were."""
    poly = fill_holes(ann)
    outer = _dp(ann.outline(), tolerance)
    poly.points = outer if len(outer) >= 3 else list(ann.outline())
    poly.holes = [r for r in (_dp(h, tolerance) for h in getattr(ann, "holes", [])) if len(r) >= 3]
    return poly


def _chaikin(ring: Ring, iterations: int) -> Ring:
    for _ in range(iterations):
        out = []
        n = len(ring)
        for i in range(n):
            (ax, ay), (bx, by) = ring[i], ring[(i + 1) % n]
            out.append((0.75 * ax + 0.25 * bx, 0.75 * ay + 0.25 * by))
            out.append((0.25 * ax + 0.75 * bx, 0.25 * ay + 0.75 * by))
        ring = out
    return ring


def smooth(ann, iterations: int = 2, tolerance: float = 0.3) -> PolygonAnnotation:
    """Rounded outline (Chaikin corner cutting), then lightly simplified to keep the vertex count sane."""
    poly = fill_holes(ann)
    poly.points = _dp(_chaikin(list(ann.outline()), iterations), tolerance)
    poly.holes = [_dp(_chaikin(h, iterations), tolerance) for h in getattr(ann, "holes", []) if len(h) >= 3]
    return poly


def _signed_area(ring) -> float:
    return 0.5 * sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(ring, ring[1:] + ring[:1]))


def single_ring(ann) -> Ring:
    """
    The outline as ONE ring, holes joined by zero-width keyhole bridges (for
    formats with one simple polygon per instance, like YOLO segmentation).
    """
    outer = list(ann.outline())
    holes = [list(h) for h in getattr(ann, "holes", []) if len(h) >= 3]
    if not holes or len(outer) < 3:
        return outer
    from ..studio.dataset.masks import keyhole_merge
    sign = _signed_area(outer) >= 0
    oriented = [h if (_signed_area(h) >= 0) != sign else h[::-1] for h in holes]
    return keyhole_merge([outer] + oriented)


def ellipse_points(cx: float, cy: float, rx: float, ry: float, angle_deg: float = 0.0,
                   segments: Optional[int] = None) -> Ring:
    """Polygon approximating an ellipse (used by the ellipse/circle tool)."""
    rx, ry = abs(rx), abs(ry)
    if segments is None:
        segments = int(min(128, max(16, math.pi * (rx + ry) / 4)))
    a = math.radians(angle_deg)
    ca, sa = math.cos(a), math.sin(a)
    pts = []
    for i in range(segments):
        t = 2 * math.pi * i / segments
        x, y = rx * math.cos(t), ry * math.sin(t)
        pts.append((cx + x * ca - y * sa, cy + x * sa + y * ca))
    return pts


def _mask_in_region(ann, x0: int, y0: int, w: int, h: int) -> np.ndarray:
    """Pixels (center rule) of `ann` inside the region [x0, x0+w) x [y0, y0+h)."""
    from skimage.draw import polygon
    mask = np.zeros((h, w), dtype=bool)
    points = ann.outline()
    if len(points) >= 3 and w > 0 and h > 0:
        rr, cc = polygon([p[1] - 0.5 - y0 for p in points], [p[0] - 0.5 - x0 for p in points], (h, w))
        mask[rr, cc] = True
        for hole in getattr(ann, "holes", []):
            if len(hole) >= 3:
                rr, cc = polygon([p[1] - 0.5 - y0 for p in hole], [p[0] - 0.5 - x0 for p in hole], (h, w))
                mask[rr, cc] = False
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


def _seg_dist(p, a, b) -> float:
    (px, py), (ax, ay), (bx, by) = p, a, b
    dx, dy = bx - ax, by - ay
    seg = dx * dx + dy * dy
    t = 0.0 if seg == 0 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / seg))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _line_dist(points, line) -> float:
    """Mean distance from `points` to the polyline `line`."""
    if len(line) == 1:
        return sum(math.dist(p, line[0]) for p in points) / len(points)
    return sum(min(_seg_dist(p, a, b) for a, b in zip(line, line[1:])) for p in points) / len(points)


def similarity(a, b, tolerance: float = 5.0) -> float:
    """
    Match score in [0, 1]: IoU for shapes with an area; for points and
    polylines 1 - (mean distance / tolerance px). Different kinds score 0.
    """
    kinds = {type(x).__name__ for x in (a, b)}
    if kinds & {"PointAnnotation", "PolylineAnnotation"}:
        if len(kinds) != 1:
            return 0.0
        pa, pb = list(a.outline()), list(b.outline())
        if not pa or not pb:
            return 0.0
        d = (_line_dist(pa, pb) + _line_dist(pb, pa)) / 2
        return max(0.0, 1.0 - d / tolerance)
    return iou(a, b)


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
