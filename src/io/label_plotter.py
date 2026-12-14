"""
Draw annotations (polygons, bounding boxes, oriented boxes) onto images.

Used by the Plot dialog to preview labeled images, save annotated copies and
export per-object measurements. Labels are read with the existing importers:
YOLO .txt (detection, segmentation, OBB) and SAM 2 .json.
"""
import contextlib
import io
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from ..models import (
    ImageEntry, PolygonAnnotation, BBoxAnnotation, OBBAnnotation, KeypointAnnotation, OCCLUDED,
)
from ..models.keypoints import keypoint_color
from ..models.class_def import DEFAULT_COLORS
from .exporters import YOLOExporter, SAM2Exporter
from .image_transform import encode_image
from .measure import (  # noqa: F401  (re-exported for existing callers)
    annotation_type, is_plotted, dimensions, oriented_dimensions, measure,
    write_measurements_csv, columns, format_length, MEASUREMENT_COLUMNS,
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
LABEL_EXTENSIONS = (".txt", ".json")

DIMENSIONS_AXIS = "axis"  # Width/height along the image axes
DIMENSIONS_OBJECT = "object"  # Length/breadth along the object's own axes


@dataclass
class PlotStyle:
    """How annotations are drawn."""
    thickness: int = 0  # Outline width in px; 0 = scale with image size
    fill_opacity: float = 0.25  # 0 = outlines only
    show_labels: bool = True
    show_dimensions: bool = True  # Size lines through each object's center
    dimension_mode: str = DIMENSIONS_AXIS
    mm_per_pixel: float = 0.0  # > 0: label lengths in mm


# Files ----------------------------------------------------------------------

def list_images(folder: str) -> List[str]:
    """Image files directly inside `folder`, sorted by name."""
    return sorted(
        str(p) for p in Path(folder).iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def find_label(image_path: str, labels_dir: Optional[str] = None) -> Optional[str]:
    """
    Find the label file (<stem>.txt for YOLO, <stem>.json for SAM 2) for an
    image in <labels_dir>, then next to the image, ../labels/ and labels/.
    """
    image = Path(image_path)
    folders = [Path(labels_dir)] if labels_dir else []
    folders += [image.parent, image.parent.parent / "labels", image.parent / "labels"]
    for folder in folders:
        for ext in LABEL_EXTENSIONS:
            candidate = folder / (image.stem + ext)
            if candidate.is_file():
                return str(candidate)
    return None


def find_class_names(label_path: str) -> Optional[List[str]]:
    """labelmap.txt / classes.txt / labels.txt near a label file, if any."""
    with contextlib.redirect_stdout(io.StringIO()):  # The lookup logs to stdout
        return YOLOExporter.find_labelmap(label_path)


def read_class_names(path: str) -> List[str]:
    """One class name per line; line number = class id."""
    with open(path, "r", encoding="utf-8-sig") as f:
        return [line.strip() for line in f if line.strip()]


def load_annotations(label_path: str, width: int, height: int,
                     class_names: Optional[Sequence[str]] = None) -> list:
    """
    Read a label file into annotations in pixel coordinates.
    .json = SAM 2 masks, anything else = YOLO txt (detection,
    segmentation or OBB; 4-corner lines become oriented boxes).
    """
    image = ImageEntry(path=label_path, width=width, height=height)
    names = list(class_names) if class_names else None

    if label_path.lower().endswith(".json"):
        annotations = _load_sam2_json(label_path, names)
    else:
        # The importer logs every line; keep the console readable for big folders
        with contextlib.redirect_stdout(io.StringIO()):
            annotations, _ = YOLOExporter.import_labels(label_path, image, names)

    result = []
    for ann in annotations:
        # Exactly 4 corners in a YOLO txt line is the OBB format
        if (isinstance(ann, PolygonAnnotation) and len(ann.points) == 4
                and not label_path.lower().endswith(".json")):
            ann = OBBAnnotation(class_id=ann.class_id, class_name=ann.class_name,
                                confidence=ann.confidence, points=ann.points)
        if names is None:
            ann.class_name = str(ann.class_id)
        result.append(ann)
    return result


def _load_sam2_json(label_path: str, names: Optional[List[str]]) -> list:
    """
    SAM 2 JSON (RLE masks) -> polygons, keeping each mask's exact pixel
    count as the annotation's mask area.
    """
    with open(label_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    annotations = []
    for item in data.get("annotations", []):
        segmentation = item.get("segmentation", {})
        counts = segmentation.get("counts", "")
        size = segmentation.get("size", [0, 0])
        if not counts or not size[0] or not size[1]:
            continue
        mask = SAM2Exporter._rle_to_mask(counts, size[0], size[1])
        points = SAM2Exporter._mask_to_polygon(mask)
        if len(points) < 3:
            continue
        class_id = item.get("category_id", 0)
        annotations.append(PolygonAnnotation(
            class_id=class_id,
            class_name=names[class_id] if names and class_id < len(names) else str(class_id),
            points=points,
            mask_area=int(np.count_nonzero(mask)),
        ))
    return annotations


def count_by_type(annotations) -> Dict[str, int]:
    counts = {"polygon": 0, "bbox": 0, "obb": 0, "keypoints": 0}
    for ann in annotations:
        if isinstance(ann, KeypointAnnotation):
            counts["keypoints"] += 1
        elif isinstance(ann, OBBAnnotation):
            counts["obb"] += 1
        elif isinstance(ann, PolygonAnnotation):
            counts["polygon"] += 1
        elif isinstance(ann, BBoxAnnotation):
            counts["bbox"] += 1
    return counts


def save_image(image: np.ndarray, path: str) -> bool:
    """Write an image (format from the extension), unicode-path safe."""
    data = encode_image(image, path)
    if data is None:
        return False
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(data)
    return True


# Drawing --------------------------------------------------------------------

def class_color(class_id: int, class_colors: Optional[Dict[int, str]] = None) -> str:
    if class_colors and class_id in class_colors:
        return class_colors[class_id]
    return DEFAULT_COLORS[class_id % len(DEFAULT_COLORS)]


def _hex_to_bgr(color: str) -> Tuple[int, int, int]:
    color = color.lstrip("#")
    if len(color) != 6:
        return (0, 0, 255)
    r, g, b = (int(color[i:i + 2], 16) for i in (0, 2, 4))
    return (b, g, r)


def to_bgr8(image: np.ndarray) -> np.ndarray:
    """Convert any loaded image (gray, BGRA, 16-bit) to 8-bit BGR for drawing."""
    if image.dtype != np.uint8:
        image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image.copy()


def _outline(ann) -> Optional[np.ndarray]:
    points = ann.outline()
    minimum = 1 if _kind(ann) == "point" else 2 if _kind(ann) == "polyline" else 3
    if len(points) < minimum:
        return None
    return np.round(np.array(points, dtype=np.float64)).astype(np.int32)


def _kind(ann) -> str:
    return annotation_type(ann)


def _holes(ann) -> List[np.ndarray]:
    return [np.round(np.array(h, dtype=np.float64)).astype(np.int32)
            for h in getattr(ann, "holes", []) if len(h) >= 3]


def render(image: np.ndarray, annotations, style: PlotStyle = PlotStyle(),
           class_colors: Optional[Dict[int, str]] = None,
           use_annotation_colors: bool = False, skeletons: Optional[Dict[int, list]] = None) -> np.ndarray:
    """
    Return a copy of `image` (8-bit BGR) with the annotations drawn on it.
    Colors come from `class_colors` by class id, or each annotation's own
    color when `use_annotation_colors` is set (project annotations).
    Keypoint instances also get their points, and skeleton lines from
    `skeletons` (class id -> [(a, b), ...]).
    """
    canvas = to_bgr8(image)
    h, w = canvas.shape[:2]
    thickness = style.thickness or max(1, round(max(h, w) / 600))

    shapes = []
    for ann in annotations:
        if not is_plotted(ann):
            continue
        pts = _outline(ann)
        if pts is None:
            continue
        color = ann.color if use_annotation_colors else class_color(ann.class_id, class_colors)
        shapes.append((ann, pts, _hex_to_bgr(color)))

    if style.fill_opacity > 0 and shapes:
        overlay = canvas.copy()
        for ann, pts, bgr in shapes:
            if _kind(ann) in ("polyline", "point"):
                continue
            mask = np.zeros(canvas.shape[:2], dtype=np.uint8)
            cv2.fillPoly(mask, [pts], 1, lineType=cv2.LINE_8)
            for hole in _holes(ann):
                cv2.fillPoly(mask, [hole], 0, lineType=cv2.LINE_8)
            overlay[mask > 0] = bgr
        cv2.addWeighted(overlay, style.fill_opacity, canvas, 1 - style.fill_opacity, 0, dst=canvas)

    for ann, pts, bgr in shapes:
        kind = _kind(ann)
        if kind == "point":
            x, y = int(pts[0][0]), int(pts[0][1])
            radius = max(3, thickness * 3)
            cv2.circle(canvas, (x, y), radius, bgr, thickness, lineType=cv2.LINE_AA)
            cv2.drawMarker(canvas, (x, y), bgr, cv2.MARKER_CROSS, radius * 2, max(1, thickness // 2))
            continue
        cv2.polylines(canvas, [pts], kind != "polyline", bgr, thickness, lineType=cv2.LINE_AA)
        for hole in _holes(ann):
            cv2.polylines(canvas, [hole], True, bgr, thickness, lineType=cv2.LINE_AA)

    for ann, _, bgr in shapes:
        if isinstance(ann, KeypointAnnotation):
            _draw_keypoints(canvas, ann, (skeletons or {}).get(ann.class_id, []), bgr, thickness)

    font_scale = max(0.4, max(h, w) / 1600)
    font_thickness = max(1, round(font_scale * 1.5))
    placed: List[Tuple[int, int, int, int]] = []  # Tags drawn so far

    if style.show_dimensions:
        for ann, _, _ in shapes:
            _draw_dimensions(canvas, ann, style, thickness, font_scale * 0.85, font_thickness, placed)

    if style.show_labels:
        for ann, pts, bgr in shapes:
            text = ann.class_name or str(ann.class_id)
            if ann.track_id is not None:
                text += f" #{ann.track_id}"
            if ann.confidence is not None:
                text += f" {ann.confidence:.2f}"
            _draw_label(canvas, text, pts, bgr, font_scale, font_thickness, placed)

    return canvas


def _draw_keypoints(canvas: np.ndarray, ann, skeleton, bgr, thickness: int):
    """Skeleton lines, then the points: filled = visible, ring = occluded."""
    kps = ann.keypoints
    as_int = lambda k: (int(round(k.x)), int(round(k.y)))
    for a, b in skeleton:
        if a < len(kps) and b < len(kps) and kps[a].labeled and kps[b].labeled:
            cv2.line(canvas, as_int(kps[a]), as_int(kps[b]), bgr, thickness, cv2.LINE_AA)
    radius = max(3, thickness * 2 + 1)
    for i, kp in enumerate(kps):
        if not kp.labeled:
            continue
        color = _hex_to_bgr(keypoint_color(i))
        if kp.visibility == OCCLUDED:
            cv2.circle(canvas, as_int(kp), radius, color, max(1, thickness), cv2.LINE_AA)
        else:
            cv2.circle(canvas, as_int(kp), radius, color, cv2.FILLED, cv2.LINE_AA)
            cv2.circle(canvas, as_int(kp), radius, (0, 0, 0), 1, cv2.LINE_AA)


def _dimension_line(canvas: np.ndarray, p1, p2, thickness: int, cap: int):
    """White measuring line with end caps, on a dark outline so it shows on any image."""
    d = np.array(p2, dtype=float) - np.array(p1, dtype=float)
    norm = np.hypot(*d) or 1.0
    n = np.array([-d[1], d[0]]) / norm * cap  # Perpendicular, cap long
    as_int = lambda p: tuple(int(round(v)) for v in p)
    caps = [(as_int(np.array(p) - n), as_int(np.array(p) + n)) for p in (p1, p2)]
    for color, width in (((0, 0, 0), thickness + 2), ((255, 255, 255), thickness)):
        cv2.line(canvas, as_int(p1), as_int(p2), color, width, cv2.LINE_AA)
        for a, b in caps:
            cv2.line(canvas, a, b, color, width, cv2.LINE_AA)


def _text_tag(canvas: np.ndarray, text: str, x: int, y: int, font_scale: float, thickness: int,
              placed: List[Tuple[int, int, int, int]]):
    """White text on a dark tag with its top-left near (x, y), kept inside the image and clear of other tags."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    pad = max(2, thickness * 2)
    tag_w, tag_h = tw + 2 * pad, th + baseline + 2 * pad
    h, w = canvas.shape[:2]
    x = int(np.clip(x, 0, max(0, w - tag_w)))
    y = int(np.clip(y, 0, max(0, h - tag_h)))
    rect = (x, y, x + tag_w, y + tag_h)
    while any(_overlaps(rect, other) for other in placed) and rect[3] + tag_h <= h:
        rect = (x, rect[1] + tag_h, x + tag_w, rect[3] + tag_h)
    placed.append(rect)
    cv2.rectangle(canvas, rect[:2], rect[2:], (30, 30, 30), cv2.FILLED)
    cv2.putText(canvas, text, (rect[0] + pad, rect[3] - baseline - pad), font, font_scale,
                (255, 255, 255), thickness, cv2.LINE_AA)


def _draw_dimensions(canvas: np.ndarray, ann, style: PlotStyle, thickness: int, font_scale: float,
                     font_thickness: int, placed: List[Tuple[int, int, int, int]]):
    """
    Two measuring lines crossing at the object's center, each labelled with
    its length: width/height along the image axes, or length/breadth along
    the object's own axes (style.dimension_mode).
    """
    cap = 3 * thickness + 3
    gap = cap + 2
    tag_h = _tag_height(font_scale, font_thickness)
    fmt = lambda px: format_length(px, style.mm_per_pixel)

    kind = _kind(ann)
    if kind == "point":
        return
    if kind == "polyline":  # Its length, next to its last point
        end = ann.outline()[-1]
        _text_tag(canvas, f"L {fmt(ann.length)}", int(end[0] + gap), int(end[1] - tag_h / 2),
                  font_scale, font_thickness, placed)
        return

    if style.dimension_mode == DIMENSIONS_OBJECT:
        length, breadth, angle, (cx, cy) = oriented_dimensions(ann)
        theta = math.radians(angle)
        u = np.array([math.cos(theta), -math.sin(theta)])  # Long axis (screen y points down)
        v = np.array([math.sin(theta), math.cos(theta)])  # Short axis
        c = np.array([cx, cy])
        a1, a2 = c - u * length / 2, c + u * length / 2
        b1, b2 = c - v * breadth / 2, c + v * breadth / 2
        _dimension_line(canvas, a1, a2, thickness, cap)
        _dimension_line(canvas, b1, b2, thickness, cap)
        end_a = max((a1, a2), key=lambda p: p[0])  # Tag at the right-hand end of each line
        end_b = max((b1, b2), key=lambda p: p[0])
        _text_tag(canvas, f"L {fmt(length)}", int(end_a[0] + gap), int(end_a[1] - tag_h / 2),
                  font_scale, font_thickness, placed)
        _text_tag(canvas, f"B {fmt(breadth)}", int(end_b[0] + gap), int(end_b[1] - tag_h / 2),
                  font_scale, font_thickness, placed)
        return

    points = ann.outline()
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2

    _dimension_line(canvas, (x0, cy), (x1, cy), thickness, cap)
    _dimension_line(canvas, (cx, y0), (cx, y1), thickness, cap)

    # Width just above the horizontal line, right of the crossing;
    # height right of the vertical line, near its top end
    _text_tag(canvas, f"W {fmt(x1 - x0)}", int(cx + gap), int(cy - gap) - tag_h,
              font_scale, font_thickness, placed)
    _text_tag(canvas, f"H {fmt(y1 - y0)}", int(cx + gap), int(y0 + gap),
              font_scale, font_thickness, placed)


def _tag_height(font_scale: float, thickness: int) -> int:
    (_, th), baseline = cv2.getTextSize("Hg", cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    return th + baseline + 2 * max(2, thickness * 2)


def _overlaps(a, b) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _draw_label(canvas: np.ndarray, text: str, pts: np.ndarray, bgr, font_scale: float,
                thickness: int, placed: List[Tuple[int, int, int, int]]):
    """
    Class name on a filled tag above the shape's top-left corner, kept inside
    the image and moved down past tags already drawn there.
    """
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    pad = max(2, thickness * 2)
    tag_w, tag_h = tw + 2 * pad, th + baseline + 2 * pad
    h, w = canvas.shape[:2]

    x = int(np.clip(pts[:, 0].min(), 0, max(0, w - tag_w)))
    y_top = int(pts[:, 1].min()) - tag_h
    if y_top < 0:  # No room above: put the tag just inside the shape
        y_top = int(np.clip(pts[:, 1].min(), 0, max(0, h - tag_h)))

    rect = (x, y_top, x + tag_w, y_top + tag_h)
    while any(_overlaps(rect, other) for other in placed) and rect[3] + tag_h <= h:
        rect = (x, rect[1] + tag_h, x + tag_w, rect[3] + tag_h)
    placed.append(rect)
    y_top, y_bottom = rect[1], rect[3]

    cv2.rectangle(canvas, (x, y_top), (x + tag_w, y_bottom), bgr, cv2.FILLED)
    # Dark text on light colors, white text on dark colors
    luminance = 0.114 * bgr[0] + 0.587 * bgr[1] + 0.299 * bgr[2]
    text_color = (0, 0, 0) if luminance > 150 else (255, 255, 255)
    cv2.putText(canvas, text, (x + pad, y_bottom - baseline - pad), font, font_scale,
                text_color, thickness, cv2.LINE_AA)
