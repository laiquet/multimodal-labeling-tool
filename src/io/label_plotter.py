"""
Draw annotations (polygons, bounding boxes, oriented boxes) onto images.

Used by the Plot dialog to preview labeled images, save annotated copies and
export per-object measurements. Labels are read with the existing importers:
YOLO .txt (detection, segmentation, OBB) and SAM 2 .json.
"""
import contextlib
import csv
import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from ..models import (
    ImageEntry, PolygonAnnotation, BBoxAnnotation, OBBAnnotation, LabelStatus,
)
from ..models.class_def import DEFAULT_COLORS
from .exporters import YOLOExporter, SAM2Exporter
from .image_transform import encode_image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
LABEL_EXTENSIONS = (".txt", ".json")


@dataclass
class PlotStyle:
    """How annotations are drawn."""
    thickness: int = 0  # Outline width in px; 0 = scale with image size
    fill_opacity: float = 0.25  # 0 = outlines only
    show_labels: bool = True
    show_dimensions: bool = True  # Width/height lines through each object's center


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
    counts = {"polygon": 0, "bbox": 0, "obb": 0}
    for ann in annotations:
        if isinstance(ann, OBBAnnotation):
            counts["obb"] += 1
        elif isinstance(ann, PolygonAnnotation):
            counts["polygon"] += 1
        elif isinstance(ann, BBoxAnnotation):
            counts["bbox"] += 1
    return counts


def annotation_type(ann) -> str:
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


MEASUREMENT_COLUMNS = ["image", "object", "class_id", "class_name", "type",
                       "area_px", "area_source", "width_px", "height_px"]


def measure(image_name: str, annotations, image_width: int = 0, image_height: int = 0) -> List[dict]:
    """
    One row per object: pixel area (exact mask pixels when the label came from
    a mask, otherwise the pixels inside the outline), width and height.
    """
    rows = []
    plotted = [a for a in annotations if is_plotted(a)]
    for index, ann in enumerate(plotted, 1):
        width, height = dimensions(ann)
        rows.append({
            "image": image_name,
            "object": index,
            "class_id": ann.class_id,
            "class_name": ann.class_name,
            "type": annotation_type(ann),
            "area_px": ann.pixel_area(image_width or None, image_height or None),
            "area_source": "mask" if ann.mask_area is not None else "outline",
            "width_px": round(width, 2),
            "height_px": round(height, 2),
        })
    return rows


def write_measurements_csv(path: str, rows: List[dict]):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    # utf-8-sig so Excel shows non-ASCII file names correctly
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=MEASUREMENT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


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
    if len(points) < 3:
        return None
    return np.round(np.array(points, dtype=np.float64)).astype(np.int32)


def render(image: np.ndarray, annotations, style: PlotStyle = PlotStyle(),
           class_colors: Optional[Dict[int, str]] = None,
           use_annotation_colors: bool = False) -> np.ndarray:
    """
    Return a copy of `image` (8-bit BGR) with the annotations drawn on it.
    Colors come from `class_colors` by class id, or each annotation's own
    color when `use_annotation_colors` is set (project annotations).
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
        for _, pts, bgr in shapes:
            cv2.fillPoly(overlay, [pts], bgr, lineType=cv2.LINE_AA)
        cv2.addWeighted(overlay, style.fill_opacity, canvas, 1 - style.fill_opacity, 0, dst=canvas)

    for _, pts, bgr in shapes:
        cv2.polylines(canvas, [pts], True, bgr, thickness, lineType=cv2.LINE_AA)

    font_scale = max(0.4, max(h, w) / 1600)
    font_thickness = max(1, round(font_scale * 1.5))
    placed: List[Tuple[int, int, int, int]] = []  # Tags drawn so far

    if style.show_dimensions:
        for ann, _, _ in shapes:
            _draw_dimensions(canvas, ann, thickness, font_scale * 0.85, font_thickness, placed)

    if style.show_labels:
        for ann, pts, bgr in shapes:
            text = ann.class_name or str(ann.class_id)
            if ann.confidence is not None:
                text += f" {ann.confidence:.2f}"
            _draw_label(canvas, text, pts, bgr, font_scale, font_thickness, placed)

    return canvas


def _dimension_line(canvas: np.ndarray, p1, p2, thickness: int, cap: int, vertical: bool):
    """White measuring line with end caps, on a dark outline so it shows on any image."""
    p1 = tuple(int(round(v)) for v in p1)
    p2 = tuple(int(round(v)) for v in p2)
    if vertical:
        caps = [((p[0] - cap, p[1]), (p[0] + cap, p[1])) for p in (p1, p2)]
    else:
        caps = [((p[0], p[1] - cap), (p[0], p[1] + cap)) for p in (p1, p2)]
    for color, width in (((0, 0, 0), thickness + 2), ((255, 255, 255), thickness)):
        cv2.line(canvas, p1, p2, color, width, cv2.LINE_AA)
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


def _draw_dimensions(canvas: np.ndarray, ann, thickness: int, font_scale: float,
                     font_thickness: int, placed: List[Tuple[int, int, int, int]]):
    """
    Horizontal line across the object's width and vertical line across its
    height, crossing at the center of its extent, each with its length in px.
    """
    points = ann.outline()
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    width, height = x1 - x0, y1 - y0
    cap = 3 * thickness + 3

    _dimension_line(canvas, (x0, cy), (x1, cy), thickness, cap, vertical=False)
    _dimension_line(canvas, (cx, y0), (cx, y1), thickness, cap, vertical=True)

    gap = cap + 2
    # Width just above the horizontal line, right of the crossing;
    # height right of the vertical line, near its top end
    _text_tag(canvas, f"W {width:.0f} px", int(cx + gap), int(cy - gap) - _tag_height(font_scale, font_thickness),
              font_scale, font_thickness, placed)
    _text_tag(canvas, f"H {height:.0f} px", int(cx + gap), int(y0 + gap),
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
