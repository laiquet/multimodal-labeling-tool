"""
Image rotation / straightening with matching annotation transforms.

Coordinate convention: annotations use continuous image coordinates where
pixel (i, j) covers [i, i+1] x [j, j+1] (same as the Qt scene). OpenCV's
warpAffine uses pixel-centre coordinates, so matrices are converted with a
half-pixel shift before warping.

Angles are in degrees, positive = clockwise on screen (y axis points down).
"""
import copy
import logging
log = logging.getLogger(__name__)
import math
import os
import shutil
import tempfile
from enum import Enum
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from ..models import (
    Annotation, PolygonAnnotation, BBoxAnnotation, OBBAnnotation, KeypointAnnotation, Keypoint,
    PolylineAnnotation, PointAnnotation,
)


class RotationMode(Enum):
    """How the output canvas is sized for non right-angle rotations."""
    EXPAND = "expand"  # Grow canvas so no pixels are lost (corners filled)
    CROP = "crop"      # Largest centred crop with original aspect and no empty corners
    KEEP = "keep"      # Keep original size (corners of the image are cut off)


BACKUP_DIR_NAME = ".original_images"
MIN_ANNOTATION_AREA = 1.0  # px^2; smaller annotations are dropped after clipping


def normalize_angle(angle: float) -> float:
    """Normalize angle to (-180, 180]."""
    angle = math.fmod(angle, 360.0)
    if angle <= -180.0:
        angle += 360.0
    elif angle > 180.0:
        angle -= 360.0
    return angle


def is_right_angle(angle: float, tol: float = 1e-6) -> bool:
    return abs(angle / 90.0 - round(angle / 90.0)) < tol / 90.0


def _cos_sin(angle: float) -> Tuple[float, float]:
    """cos/sin that are exact for multiples of 90 degrees."""
    if is_right_angle(angle):
        quarter = int(round(angle / 90.0)) % 4
        return [(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)][quarter]
    rad = math.radians(angle)
    return math.cos(rad), math.sin(rad)


def rotation_geometry(width: int, height: int, angle: float,
                      mode: RotationMode = RotationMode.EXPAND
                      ) -> Tuple[np.ndarray, int, int]:
    """
    Compute the affine matrix (2x3, continuous coordinates) and output size
    for rotating a width x height image by `angle` degrees clockwise.
    """
    angle = normalize_angle(angle)
    c, s = _cos_sin(angle)
    ac, as_ = abs(c), abs(s)

    if is_right_angle(angle) or mode == RotationMode.EXPAND:
        new_w = int(round(width * ac + height * as_))
        new_h = int(round(width * as_ + height * ac))
    elif mode == RotationMode.CROP:
        # Largest centred rectangle with the source aspect ratio that fits
        # entirely inside the rotated image.
        scale = min(width / (width * ac + height * as_),
                    height / (width * as_ + height * ac))
        new_w = max(1, int(math.floor(width * scale)))
        new_h = max(1, int(math.floor(height * scale)))
    else:
        new_w, new_h = width, height

    cx, cy = width / 2.0, height / 2.0
    ncx, ncy = new_w / 2.0, new_h / 2.0
    # p' = R (p - c) + c'   with clockwise rotation in a y-down system
    matrix = np.array([
        [c, -s, ncx - c * cx + s * cy],
        [s, c, ncy - s * cx - c * cy],
    ], dtype=np.float64)
    return matrix, new_w, new_h


def angle_to_nearest_axis(x1: float, y1: float, x2: float, y2: float) -> float:
    """
    Rotation (degrees clockwise) that makes the line p1->p2 exactly horizontal
    or vertical, whichever is closer. Result is in [-45, 45].
    """
    line_angle = math.degrees(math.atan2(y2 - y1, x2 - x1))  # clockwise from +x
    # Distance to the nearest multiple of 90 degrees
    nearest = round(line_angle / 90.0) * 90.0
    return -(line_angle - nearest)


# ---------------------------------------------------------------------------
# Pixel operations
# ---------------------------------------------------------------------------

def read_image(path: str) -> Optional[np.ndarray]:
    """
    Read an image preserving channels/bit depth (unicode-path safe), turned by
    its EXIF orientation: the pixels as displayed, which the annotations refer to.
    """
    from .image_io import imread
    return imread(path, cv2.IMREAD_UNCHANGED)


def rotate_pixels(image: np.ndarray, angle: float,
                  mode: RotationMode = RotationMode.EXPAND) -> np.ndarray:
    """Rotate image pixels. Right angles are lossless."""
    angle = normalize_angle(angle)
    if is_right_angle(angle):
        quarter = int(round(angle / 90.0)) % 4
        if quarter == 0:
            return image.copy()
        code = {1: cv2.ROTATE_90_CLOCKWISE,
                2: cv2.ROTATE_180,
                3: cv2.ROTATE_90_COUNTERCLOCKWISE}[quarter]
        return cv2.rotate(image, code)

    h, w = image.shape[:2]
    matrix, new_w, new_h = rotation_geometry(w, h, angle, mode)
    # Convert continuous-coordinate matrix to OpenCV pixel-centre convention:
    # p'_c = A p_c + (A [0.5, 0.5, 1] - 0.5)
    pix = matrix.copy()
    pix[:, 2] = matrix @ np.array([0.5, 0.5, 1.0]) - 0.5
    return cv2.warpAffine(image, pix, (new_w, new_h),
                          flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_CONSTANT,
                          borderValue=0)


def encode_image(image: np.ndarray, path: str) -> Optional[bytes]:
    """Encode image in the format implied by the file extension."""
    ext = Path(path).suffix.lower() or ".png"
    params = []
    if ext in (".jpg", ".jpeg"):
        params = [cv2.IMWRITE_JPEG_QUALITY, 97]
    elif ext == ".webp":
        params = [cv2.IMWRITE_WEBP_QUALITY, 97]
    ok, buf = cv2.imencode(ext, image, params)
    if not ok:
        return None
    return buf.tobytes()


def write_bytes_atomic(path: str, data: bytes):
    """Write file contents via temp file + rename so a crash never leaves a half-written image."""
    directory = os.path.dirname(os.path.abspath(path))
    fd, tmp_path = tempfile.mkstemp(dir=directory, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def backup_original(path: str) -> Optional[str]:
    """
    Copy the untouched original to <dir>/.original_images/<name> the first
    time an image is modified. Later rotations never overwrite this backup.
    """
    src = Path(path)
    backup_dir = src.parent / BACKUP_DIR_NAME
    dst = backup_dir / src.name
    if dst.exists():
        return str(dst)
    try:
        backup_dir.mkdir(exist_ok=True)
        shutil.copy2(src, dst)
        return str(dst)
    except OSError as e:
        log.warning(f"[Rotation] Could not back up original {src}: {e}")
        return None


# ---------------------------------------------------------------------------
# Annotation operations
# ---------------------------------------------------------------------------

def _apply(matrix: np.ndarray, points) -> List[Tuple[float, float]]:
    out = []
    for x, y in points:
        out.append((matrix[0, 0] * x + matrix[0, 1] * y + matrix[0, 2],
                    matrix[1, 0] * x + matrix[1, 1] * y + matrix[1, 2]))
    return out


def _is_right_angle(matrix: np.ndarray) -> bool:
    """True for rotations by a multiple of 90 degrees (no scaling)."""
    a = np.asarray(matrix, dtype=float)[:2, :2]
    return bool(np.allclose(a, np.round(a)) and np.isclose(abs(np.linalg.det(a)), 1.0))


def _clip_polygon(points, width: float, height: float) -> List[Tuple[float, float]]:
    """Sutherland-Hodgman clip of a polygon against [0,width] x [0,height]."""
    def clip(pts, inside, intersect):
        if not pts:
            return []
        result = []
        prev = pts[-1]
        for cur in pts:
            if inside(cur):
                if not inside(prev):
                    result.append(intersect(prev, cur))
                result.append(cur)
            elif inside(prev):
                result.append(intersect(prev, cur))
            prev = cur
        return result

    def at_x(xv):
        return lambda a, b: (xv, a[1] + (b[1] - a[1]) * (xv - a[0]) / (b[0] - a[0]))

    def at_y(yv):
        return lambda a, b: (a[0] + (b[0] - a[0]) * (yv - a[1]) / (b[1] - a[1]), yv)

    pts = list(points)
    pts = clip(pts, lambda p: p[0] >= 0, at_x(0.0))
    pts = clip(pts, lambda p: p[0] <= width, at_x(float(width)))
    pts = clip(pts, lambda p: p[1] >= 0, at_y(0.0))
    pts = clip(pts, lambda p: p[1] <= height, at_y(float(height)))
    return pts


def _polygon_area(points) -> float:
    n = len(points)
    if n < 3:
        return 0.0
    area = 0.0
    for i in range(n):
        j = (i + 1) % n
        area += points[i][0] * points[j][1] - points[j][0] * points[i][1]
    return abs(area) / 2.0


def _inside(points, width: float, height: float, eps: float = 1e-6) -> bool:
    return all(-eps <= x <= width + eps and -eps <= y <= height + eps for x, y in points)


def transform_annotation(ann: Annotation, matrix: np.ndarray,
                         new_w: int, new_h: int) -> Optional[Annotation]:
    """
    Return a transformed copy of `ann`, clipped to the new image bounds,
    or None if nothing of it remains inside the image.

    Bounding boxes rotated by a non right angle become the axis-aligned box
    enclosing the rotated rectangle.
    """
    new_ann = copy.deepcopy(ann)
    # Only right-angle rotations keep the pixel grid, and with it the mask
    # pixel count; any clipping below also drops it.
    if not _is_right_angle(matrix):
        new_ann.mask_area = None

    if isinstance(ann, KeypointAnnotation):
        return _transform_keypoints(ann, new_ann, matrix, new_w, new_h)

    if isinstance(ann, BBoxAnnotation):
        corners = _apply(matrix, [(ann.x, ann.y), (ann.x + ann.width, ann.y),
                                  (ann.x + ann.width, ann.y + ann.height),
                                  (ann.x, ann.y + ann.height)])
        xs = [p[0] for p in corners]
        ys = [p[1] for p in corners]
        x0, x1 = max(0.0, min(xs)), min(float(new_w), max(xs))
        y0, y1 = max(0.0, min(ys)), min(float(new_h), max(ys))
        if (x1 - x0) * (y1 - y0) < MIN_ANNOTATION_AREA or x1 <= x0 or y1 <= y0:
            return None
        new_ann.x, new_ann.y = x0, y0
        new_ann.width, new_ann.height = x1 - x0, y1 - y0
        return new_ann

    if isinstance(ann, OBBAnnotation):
        pts = _apply(matrix, ann.points)
        if not _inside(pts, new_w, new_h):
            new_ann.mask_area = None
            clipped = _clip_polygon(pts, new_w, new_h)
            if _polygon_area(clipped) < MIN_ANNOTATION_AREA:
                return None
            # Fit the tightest oriented rectangle to the visible part
            rect = cv2.minAreaRect(np.array(clipped, dtype=np.float32))
            pts = [(float(x), float(y)) for x, y in cv2.boxPoints(rect)]
        new_ann.points = pts
        return new_ann

    if isinstance(ann, PolygonAnnotation):
        pts = _apply(matrix, ann.points)
        if not _inside(pts, new_w, new_h):
            new_ann.mask_area = None
            pts = _clip_polygon(pts, new_w, new_h)
            if len(pts) < 3 or _polygon_area(pts) < MIN_ANNOTATION_AREA:
                return None
        new_ann.points = pts
        holes = []
        for hole in ann.holes:
            moved = _apply(matrix, hole)
            if not _inside(moved, new_w, new_h):
                moved = _clip_polygon(moved, new_w, new_h)
            if len(moved) >= 3 and _polygon_area(moved) > 0:
                holes.append(moved)
        new_ann.holes = holes
        return new_ann

    if isinstance(ann, PointAnnotation):
        (x, y), = _apply(matrix, [(ann.x, ann.y)])
        if not (0 <= x <= new_w and 0 <= y <= new_h):
            return None
        new_ann.x, new_ann.y = x, y
        return new_ann

    if isinstance(ann, PolylineAnnotation):
        moved = _apply(matrix, ann.points)
        pts = [(min(max(x, 0.0), float(new_w)), min(max(y, 0.0), float(new_h))) for x, y in moved]
        if not any(0 <= x <= new_w and 0 <= y <= new_h for x, y in moved):
            return None  # Approximate: a line crossing the image without a vertex inside is dropped
        new_ann.points = pts
        return new_ann

    return new_ann


def _transform_keypoints(ann: KeypointAnnotation, new_ann: KeypointAnnotation, matrix: np.ndarray,
                         new_w: int, new_h: int) -> Optional[KeypointAnnotation]:
    """
    Move each labeled keypoint with the image; points that leave the image
    become not labeled. The box follows the points (auto box) or is
    transformed like a bounding box. None when nothing is left.
    """
    labeled = [i for i, k in enumerate(ann.keypoints) if k.labeled]
    moved = _apply(matrix, [(ann.keypoints[i].x, ann.keypoints[i].y) for i in labeled]) if labeled else []
    keypoints = [Keypoint() for _ in ann.keypoints]
    for i, (x, y) in zip(labeled, moved):
        if 0 <= x <= new_w and 0 <= y <= new_h:
            keypoints[i] = Keypoint(x, y, ann.keypoints[i].visibility)
    new_ann.keypoints = keypoints

    corners = _apply(matrix, [(ann.x, ann.y), (ann.x + ann.width, ann.y),
                              (ann.x + ann.width, ann.y + ann.height), (ann.x, ann.y + ann.height)])
    xs = [p[0] for p in corners]
    ys = [p[1] for p in corners]
    x0, x1 = max(0.0, min(xs)), min(float(new_w), max(xs))
    y0, y1 = max(0.0, min(ys)), min(float(new_h), max(ys))
    box_left = x1 > x0 and y1 > y0 and (x1 - x0) * (y1 - y0) >= MIN_ANNOTATION_AREA
    if ann.auto_box and new_ann.fit_box(new_w, new_h):
        return new_ann
    if not box_left:
        # The box left the image but some points didn't: box them instead
        return new_ann if new_ann.fit_box(new_w, new_h) else None
    new_ann.x, new_ann.y, new_ann.width, new_ann.height = x0, y0, x1 - x0, y1 - y0
    return new_ann


def transform_annotations(annotations, matrix: np.ndarray, new_w: int, new_h: int
                          ) -> Tuple[list, int]:
    """Transform a list of annotations. Returns (new_list, num_dropped)."""
    result = []
    dropped = 0
    for ann in annotations:
        new_ann = transform_annotation(ann, matrix, new_w, new_h)
        if new_ann is None:
            dropped += 1
        else:
            new_ann.touch()
            result.append(new_ann)
    return result, dropped
