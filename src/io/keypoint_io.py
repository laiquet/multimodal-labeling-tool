"""
Keypoint (pose / landmark) exports, validation and YOLO Pose import.

Formats:
    YOLO Pose     one .txt per image: cls cx cy w h  x1 y1 [v1] ... (normalized),
                  data.yaml with kpt_shape, names, flip_idx, kpt_names
    COCO          handled by COCOExporter (keypoints, num_keypoints, skeleton)
                  using coco_keypoint_fields / coco_category_fields from here
    CVAT XML 1.1  "CVAT for images": skeleton labels with one points element per keypoint
    Datumaro      annotations/default.json with points + PointsCategories
    JSON / CSV    plain coordinates, names, visibility, image size, instance ids

Visibility everywhere: 0 = not labeled, 1 = occluded, 2 = visible (COCO).
Coordinates are image pixels, origin at the image's top-left corner.
Only accepted labels are exported; proposals are left out like in the other exports.
"""
import csv
import json
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from ..models import (
    ImageEntry, KeypointAnnotation, Keypoint, KeypointSchema, NOT_LABELED, OCCLUDED, VISIBLE,
    VISIBILITY_NAMES, PolygonAnnotation, OBBAnnotation, PolylineAnnotation, PointAnnotation,
)
from ..models.keypoints import flip_idx_errors

ERROR = "error"
WARNING = "warning"
INFO = "info"


@dataclass
class ExportIssue:
    level: str  # error | warning | info
    message: str
    image: str = ""
    annotation_id: Optional[str] = None


@dataclass
class PoseExportOptions:
    ndim: int = 3  # 3 = x, y, visibility; 2 = x, y only
    write_flip_idx: bool = True


# Helpers ----------------------------------------------------------------------

def export_attributes(ann) -> dict:
    """An annotation's attribute values plus who made and reviewed it (empty fields left out)."""
    out = dict(getattr(ann, "attributes", None) or {})
    for key in ("created_by", "reviewed_by"):
        value = getattr(ann, key, "")
        if value:
            out[key] = value
    return out

def ensure_image_size(image: ImageEntry) -> bool:
    """Images never opened in the viewer have no size yet; read it from the file header."""
    if image.width > 0 and image.height > 0:
        return True
    try:
        from .image_io import image_size
        image.width, image.height = image_size(image.path)
        return True
    except Exception:
        return False


def keypoint_instances(image: ImageEntry) -> List[KeypointAnnotation]:
    """Accepted keypoint instances on an image."""
    return [a for a in image.labels if isinstance(a, KeypointAnnotation)]


def pose_classes(project) -> list:
    """Classes that have a keypoint schema, by id."""
    return sorted((c for c in project.classes if c.keypoints is not None), key=lambda c: c.id)


def schema_points(ann: KeypointAnnotation, schema: KeypointSchema,
                  width: int, height: int) -> Tuple[List[Tuple[float, float, int]], int]:
    """
    The instance's keypoints in schema order, exactly schema length (missing
    ones padded as not labeled). Labeled points outside the image become not
    labeled. Returns (points, number dropped as outside).
    """
    points, dropped = [], 0
    for i in range(schema.num_keypoints):
        kp = ann.keypoints[i] if i < len(ann.keypoints) else Keypoint()
        if not kp.labeled:
            points.append((0.0, 0.0, NOT_LABELED))
            continue
        if width > 0 and height > 0 and not (0 <= kp.x <= width and 0 <= kp.y <= height):
            points.append((0.0, 0.0, NOT_LABELED))
            dropped += 1
            continue
        points.append((float(kp.x), float(kp.y), int(kp.visibility)))
    return points, dropped


def clipped_box(ann, width: int, height: int) -> Optional[Tuple[float, float, float, float]]:
    """(x, y, w, h) of the box inside the image, None when nothing is left."""
    x0, y0 = max(0.0, ann.x), max(0.0, ann.y)
    x1, y1 = min(float(width), ann.x + ann.width), min(float(height), ann.y + ann.height)
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1 - x0, y1 - y0


def _r(v: float, nd: int = 2) -> float:
    return round(float(v), nd)


# Validation -------------------------------------------------------------------

def validate(project, target: str, options: Optional[PoseExportOptions] = None) -> List[ExportIssue]:
    """
    Problems to show before exporting keypoints. target: 'yolo', 'coco',
    'cvat', 'datumaro', 'json' or 'csv'. Errors block the export.
    """
    options = options or PoseExportOptions()
    issues: List[ExportIssue] = []
    classes = {c.id: c for c in project.classes}
    instances = 0
    used_pose_classes = set()
    other_shapes = 0

    for image in project.images:
        kp_anns = keypoint_instances(image)
        other_shapes += sum(1 for a in image.labels if not isinstance(a, KeypointAnnotation))
        if not kp_anns:
            continue
        if not ensure_image_size(image):
            issues.append(ExportIssue(ERROR, "Can't read the image size", image.filename))
            continue
        for ann in kp_anns:
            cls = classes.get(ann.class_id)
            label = ann.class_name or str(ann.class_id)
            if cls is None or cls.keypoints is None:
                what = "instance left out" if target == "yolo" else "exported without its keypoint names"
                issues.append(ExportIssue(WARNING, f"'{label}' has no keypoint schema; {what}",
                                          image.filename, ann.id))
                continue
            schema = cls.keypoints
            instances += 1
            used_pose_classes.add(cls.id)
            if len(ann.keypoints) != schema.num_keypoints:
                issues.append(ExportIssue(WARNING, f"'{label}' has {len(ann.keypoints)} keypoints but its schema "
                                          f"has {schema.num_keypoints}; exported in schema order, extra points "
                                          "dropped, missing ones as not labeled", image.filename, ann.id))
            points, dropped = schema_points(ann, schema, image.width, image.height)
            if dropped:
                issues.append(ExportIssue(WARNING, f"'{label}': {dropped} keypoint(s) outside the image are "
                                          "exported as not labeled", image.filename, ann.id))
            labeled = [p for p in points if p[2] > 0]
            if not labeled:
                issues.append(ExportIssue(WARNING, f"'{label}': no keypoints labeled", image.filename, ann.id))
            outside_box = [p for p in labeled if not (ann.x - 0.5 <= p[0] <= ann.x + ann.width + 0.5
                                                      and ann.y - 0.5 <= p[1] <= ann.y + ann.height + 0.5)]
            if outside_box:
                issues.append(ExportIssue(WARNING, f"'{label}': {len(outside_box)} keypoint(s) outside its box",
                                          image.filename, ann.id))
            if clipped_box(ann, image.width, image.height) is None:
                level = ERROR if target == "yolo" else WARNING
                issues.append(ExportIssue(level, f"'{label}': the box is outside the image", image.filename, ann.id))
            if target == "yolo" and options.ndim == 2 and any(p[2] == NOT_LABELED for p in points):
                issues.append(ExportIssue(WARNING, f"'{label}': missing keypoints can't be marked in the x,y "
                                          "format (they are written as 0,0 and read as real points) - "
                                          "use x,y,visibility", image.filename, ann.id))

    if instances == 0:
        issues.insert(0, ExportIssue(ERROR, "No keypoint instances to export (only accepted labels count)."))
    if other_shapes and target == "yolo":
        issues.append(ExportIssue(INFO, f"{other_shapes} box/polygon label(s) without keypoints are not part "
                                  "of a pose dataset and are left out."))
    if other_shapes and target == "cvat":
        skeleton_ids = {c.id for c in pose_classes(project)}
        clash = sum(1 for img in project.images for a in img.labels
                    if not isinstance(a, KeypointAnnotation) and a.class_id in skeleton_ids)
        if clash:
            issues.append(ExportIssue(WARNING, f"{clash} box/polygon label(s) of keypoint classes are left out "
                                      "(in CVAT a skeleton label can't hold boxes or polygons)."))

    if target == "yolo":
        issues.extend(_yolo_config_issues(project, used_pose_classes, options))
    return issues


def _yolo_config_issues(project, used: set, options: PoseExportOptions) -> List[ExportIssue]:
    try:
        config = YoloPoseConfig.build(project, options, used)
    except ValueError as e:
        return [ExportIssue(ERROR, str(e))]
    return [ExportIssue(WARNING, w) for w in config.warnings]


def has_errors(issues: Sequence[ExportIssue]) -> bool:
    return any(i.level == ERROR for i in issues)


# YOLO Pose --------------------------------------------------------------------

@dataclass
class YoloPoseConfig:
    """Dataset-wide settings of a YOLO pose export (one kpt_shape for all classes)."""
    class_index: Dict[int, int]  # project class id -> YOLO class index (0..n-1)
    names: List[str]
    schemas: Dict[int, KeypointSchema]  # project class id -> schema
    num_keypoints: int
    ndim: int
    flip_idx: Optional[List[int]]
    warnings: List[str] = field(default_factory=list)

    @classmethod
    def build(cls, project, options: PoseExportOptions, used: Optional[set] = None) -> "YoloPoseConfig":
        """
        Classes in the dataset: keypoint classes that have instances (all
        keypoint classes when none have any yet). Raises ValueError when they
        can't share one kpt_shape.
        """
        if options.ndim not in (2, 3):
            raise ValueError("Keypoint dimensions must be 2 (x, y) or 3 (x, y, visibility).")
        candidates = pose_classes(project)
        if used is None:
            used = {a.class_id for img in project.images for a in keypoint_instances(img)}
        chosen = [c for c in candidates if c.id in used] or candidates
        if not chosen:
            raise ValueError("No class has a keypoint schema. Define one for the class first.")
        for c in chosen:
            problems = c.keypoints.validate()
            if problems:
                raise ValueError(f"Keypoint schema of '{c.name}': {problems[0]}")
        counts = {c.name: c.keypoints.num_keypoints for c in chosen}
        if len(set(counts.values())) > 1:
            detail = ", ".join(f"{n}: {k}" for n, k in counts.items())
            raise ValueError("YOLO Pose needs the same number of keypoints for every class "
                             f"(kpt_shape is shared) - {detail}.")
        k = chosen[0].keypoints.num_keypoints
        warnings = []
        flip = None
        if options.write_flip_idx:
            flips = {tuple(c.keypoints.flip_idx) for c in chosen}
            if () in flips:
                missing = [c.name for c in chosen if not c.keypoints.flip_idx]
                warnings.append("flip_idx not written: no left/right pairs defined for "
                                f"{', '.join(missing)} (Ultralytics then turns off left-right flip "
                                "augmentation). Define them in the keypoint schema.")
            elif len(flips) > 1:
                warnings.append("flip_idx not written: classes pair their keypoints differently.")
            else:
                flip = list(next(iter(flips)))
                if flip_idx_errors(flip, k):
                    raise ValueError("flip_idx: " + flip_idx_errors(flip, k)[0])
        return cls(
            class_index={c.id: i for i, c in enumerate(chosen)},
            names=[c.name for c in chosen],
            schemas={c.id: c.keypoints for c in chosen},
            num_keypoints=k, ndim=options.ndim, flip_idx=flip, warnings=warnings,
        )

    def label_lines(self, image: ImageEntry) -> List[str]:
        """YOLO Pose label lines for one image (its size must be known)."""
        if image.width <= 0 or image.height <= 0:
            return []
        lines = []
        for ann in keypoint_instances(image):
            if ann.class_id not in self.class_index:
                continue
            line = yolo_pose_line(ann, self.schemas[ann.class_id], self.class_index[ann.class_id],
                                  image.width, image.height, self.ndim)
            if line:
                lines.append(line)
        return lines

    def write_yaml(self, path: Path, splits: Dict[str, str]):
        """data.yaml for Ultralytics. No 'path:' key, so folders resolve next to the file."""
        with open(path, "w", encoding="utf-8") as f:
            f.write("# YOLO Pose dataset\n")
            f.write(f"# Generated: {datetime.now().isoformat()}\n\n")
            for key in ("train", "val", "test"):
                if key in splits:
                    f.write(f"{key}: {splits[key]}\n")
            f.write("\n# Keypoints: number of points, dims (2 = x,y; 3 = x,y,visibility)\n")
            f.write(f"kpt_shape: [{self.num_keypoints}, {self.ndim}]\n")
            if self.flip_idx is not None:
                f.write("# Index each keypoint becomes when the image is mirrored left-right\n")
                f.write(f"flip_idx: [{', '.join(str(i) for i in self.flip_idx)}]\n")
            f.write(f"\nnc: {len(self.names)}\n")
            f.write("names:\n")
            for i, name in enumerate(self.names):
                f.write(f"  {i}: {json.dumps(name)}\n")
            f.write("\n# Keypoint names per class\nkpt_names:\n")
            for cid, i in self.class_index.items():
                names = ", ".join(json.dumps(n) for n in self.schemas[cid].names)
                f.write(f"  {i}: [{names}]\n")


def yolo_pose_line(ann: KeypointAnnotation, schema: KeypointSchema, class_index: int,
                   width: int, height: int, ndim: int = 3) -> Optional[str]:
    box = clipped_box(ann, width, height)
    if box is None:
        return None
    x, y, w, h = box
    clamp = lambda v: min(1.0, max(0.0, v))
    parts = [str(class_index), f"{clamp((x + w / 2) / width):.6f}", f"{clamp((y + h / 2) / height):.6f}",
             f"{clamp(w / width):.6f}", f"{clamp(h / height):.6f}"]
    points, _ = schema_points(ann, schema, width, height)
    for px, py, v in points:
        if v == NOT_LABELED:
            parts += ["0.000000", "0.000000"]
        else:
            parts += [f"{clamp(px / width):.6f}", f"{clamp(py / height):.6f}"]
        if ndim == 3:
            parts.append(str(v))
    return " ".join(parts)


def read_pose_yaml(path: str) -> dict:
    """kpt_shape, names, flip_idx, kpt_names and an optional skeleton from a YOLO data.yaml."""
    import yaml
    with open(path, "r", encoding="utf-8-sig") as f:
        data = yaml.safe_load(f) or {}
    names = data.get("names", {})
    if isinstance(names, list):
        names = dict(enumerate(names))
    return {"kpt_shape": data.get("kpt_shape"), "names": {int(k): str(v) for k, v in names.items()},
            "flip_idx": data.get("flip_idx") or [], "kpt_names": data.get("kpt_names") or {},
            "skeleton": data.get("skeleton") or []}


def parse_skeleton(value, k: int) -> List[List[int]]:
    """Skeleton pairs from a data.yaml / config (0-based; 1-based COCO style is detected); bad pairs dropped."""
    try:
        pairs = [[int(a), int(b)] for a, b in (value or [])]
    except (TypeError, ValueError):
        return []
    if pairs and min(min(p) for p in pairs) >= 1 and max(max(p) for p in pairs) == k:
        pairs = [[a - 1, b - 1] for a, b in pairs]  # 1-based (COCO convention)
    return [p for p in pairs if 0 <= p[0] < k and 0 <= p[1] < k and p[0] != p[1]]


def find_pose_yaml(label_file: str) -> Optional[str]:
    """A data.yaml / *.yaml with kpt_shape in the label file's folder or up to three levels above."""
    folder = Path(label_file).parent
    for _ in range(4):
        for candidate in sorted(folder.glob("*.yaml")) + sorted(folder.glob("*.yml")):
            try:
                if read_pose_yaml(str(candidate)).get("kpt_shape"):
                    return str(candidate)
            except Exception:
                continue
        folder = folder.parent
    return None


def import_yolo_pose(label_file: str, width: int, height: int, kpt_shape: Sequence[int]) -> List[dict]:
    """
    Parse a YOLO Pose label file. Returns dicts with class_index, box
    (x, y, w, h in px), keypoints [(x, y, v)] in px, confidence (or None).
    With 2-dim keypoints, points at (0, 0) or negative count as not labeled.
    """
    k, ndim = int(kpt_shape[0]), int(kpt_shape[1])
    expected = 5 + k * ndim
    result = []
    with open(label_file, "r", encoding="utf-8-sig") as f:
        for line in f:
            parts = line.split()
            if not parts:
                continue
            if len(parts) not in (expected, expected + 1):
                raise ValueError(f"{Path(label_file).name}: a line has {len(parts)} values, "
                                 f"expected {expected} for kpt_shape [{k}, {ndim}]")
            values = [float(v) for v in parts[1:]]
            confidence = values.pop() if len(parts) == expected + 1 else None
            cx, cy, w, h = values[:4]
            keypoints = []
            for i in range(k):
                chunk = values[4 + i * ndim: 4 + (i + 1) * ndim]
                px, py = chunk[0] * width, chunk[1] * height
                if ndim == 3:
                    v = int(round(chunk[2]))
                    v = v if v in (OCCLUDED, VISIBLE) else NOT_LABELED
                else:
                    v = NOT_LABELED if (chunk[0] <= 0 and chunk[1] <= 0) or chunk[0] < 0 or chunk[1] < 0 else VISIBLE
                keypoints.append((px, py, v) if v else (0.0, 0.0, NOT_LABELED))
            result.append(dict(class_index=int(float(parts[0])),
                               box=((cx - w / 2) * width, (cy - h / 2) * height, w * width, h * height),
                               keypoints=keypoints, confidence=confidence))
    return result


# COCO -------------------------------------------------------------------------

def coco_category_fields(schema: KeypointSchema) -> dict:
    """keypoints (names) and skeleton (1-based pairs) for a COCO category."""
    return {"keypoints": list(schema.names),
            "skeleton": [[a + 1, b + 1] for a, b in schema.skeleton]}


def coco_keypoint_fields(ann: KeypointAnnotation, schema: KeypointSchema, width: int, height: int) -> dict:
    """keypoints [x, y, v, ...] and num_keypoints for a COCO annotation."""
    points, _ = schema_points(ann, schema, width, height)
    flat = []
    for x, y, v in points:
        flat += [_r(x), _r(y), v]
    return {"keypoints": flat, "num_keypoints": sum(1 for p in points if p[2] > 0)}


# CVAT XML 1.1 -----------------------------------------------------------------

def _svg_for(schema: KeypointSchema) -> str:
    """Skeleton layout CVAT shows in its label editor: nodes on a circle, with the edges."""
    k = schema.num_keypoints
    if schema.has_template:  # The class's own skeleton layout
        pos = [(10 + 80 * x, 10 + 80 * y) for x, y in schema.layout]
    else:
        pos = [(50 + 40 * math.cos(2 * math.pi * i / max(k, 1) - math.pi / 2),
                50 + 40 * math.sin(2 * math.pi * i / max(k, 1) - math.pi / 2)) for i in range(k)]
    parts = []
    for a, b in schema.skeleton:
        (x1, y1), (x2, y2) = pos[a], pos[b]
        parts.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="black" '
                     f'data-type="edge" data-node-from="{a + 1}" stroke-width="0.5" data-node-to="{b + 1}"></line>')
    for i, (x, y) in enumerate(pos):
        name = schema.names[i].replace('"', "&quot;")
        parts.append(f'<circle r="1.5" stroke="black" fill="#b3b3b3" cx="{x:.1f}" cy="{y:.1f}" '
                     f'stroke-width="0.1" data-type="element node" data-element-id="{i + 1}" '
                     f'data-node-id="{i + 1}" data-label-name="{name}"></circle>')
    return "".join(parts)


def _sub(parent, tag, text=None, **attrs):
    el = ET.SubElement(parent, tag, {k: str(v) for k, v in attrs.items()})
    if text is not None:
        el.text = str(text)
    return el


def _cvat_value(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _cvat_attributes(element, ann):
    for name, value in export_attributes(ann).items():
        if value is not None:
            _sub(element, "attribute", _cvat_value(value), name=name)
    return element


def _cvat_mask(img, common, ann, width: int, height: int):
    import numpy as np
    from .shape_ops import shape_mask
    mask = shape_mask(ann, width, height)
    ys, xs = np.nonzero(mask)
    if not len(xs):
        left = top = right = bottom = 0
        crop = np.zeros((1, 1), dtype=np.uint8)
    else:
        left, top, right, bottom = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
        crop = mask[top:bottom + 1, left:right + 1]
    flat = crop.flatten()
    change = np.flatnonzero(np.diff(flat)) + 1
    runs = np.diff(np.concatenate([[0], change, [flat.size]])).tolist()
    if flat.size and flat[0] == 1:
        runs = [0] + runs
    return _sub(img, "mask", **common, rle=", ".join(str(r) for r in runs),
                left=left, top=top, width=right - left + 1, height=bottom - top + 1, z_order=0)


def export_cvat_xml(project, path: str) -> Dict[str, int]:
    """CVAT for images 1.1. Keypoint classes become skeleton labels. Returns counts."""
    skeleton_classes = {c.id: c for c in pose_classes(project)}
    now = datetime.now().isoformat()
    root = ET.Element("annotations")
    _sub(root, "version", "1.1")
    meta = _sub(root, "meta")
    task = _sub(meta, "task")
    _sub(task, "id", 0)
    _sub(task, "name", project.name or "annotations")
    _sub(task, "size", len(project.images))
    _sub(task, "mode", "annotation")
    _sub(task, "overlap", 0)
    _sub(task, "bugtracker")
    _sub(task, "created", now)
    _sub(task, "updated", now)
    _sub(task, "flipped", "False")
    labels = _sub(task, "labels")
    for c in sorted(project.classes, key=lambda c: c.id):
        label = _sub(labels, "label")
        _sub(label, "name", c.name)
        _sub(label, "color", c.color)
        _sub(label, "type", "skeleton" if c.id in skeleton_classes else "any")
        specs = _sub(label, "attributes")
        for a in getattr(c, "attributes", []):
            spec = _sub(specs, "attribute")
            _sub(spec, "name", a.name)
            _sub(spec, "mutable", "False")
            kind = {"bool": "checkbox", "choice": "select", "int": "number",
                    "float": "number", "text": "text"}[a.kind]
            _sub(spec, "input_type", kind)
            _sub(spec, "default_value", "" if a.default is None else _cvat_value(a.default))
            values = ([_cvat_value(v) for v in a.choices] if a.kind == "choice"
                      else ["false", "true"] if a.kind == "bool" else [])
            _sub(spec, "values", "\n".join(values))
        if c.id in skeleton_classes:
            _sub(label, "svg", _svg_for(c.keypoints))
    for c in skeleton_classes.values():
        for name in c.keypoints.names:
            sub = _sub(labels, "label")
            _sub(sub, "name", name)
            _sub(sub, "color", c.color)
            _sub(sub, "type", "points")
            _sub(sub, "attributes")
            _sub(sub, "parent", c.name)
    class_names = {c.name for c in project.classes}
    for tag in getattr(project, "tag_definitions", []):
        if tag not in class_names:  # Image tags are CVAT "tag" labels
            label = _sub(labels, "label")
            _sub(label, "name", tag)
            _sub(label, "color", "#888888")
            _sub(label, "type", "tag")
            _sub(label, "attributes")
    _sub(meta, "dumped", now)

    counts = {"images": 0, "skeletons": 0, "boxes": 0, "polygons": 0}
    for index, image in enumerate(project.images):
        ensure_image_size(image)
        img = _sub(root, "image", id=index, name=image.filename, width=image.width, height=image.height)
        counts["images"] += 1
        for tag in getattr(image, "tags", []):
            _sub(img, "tag", label=tag, source="manual")
        for ann in image.labels:
            source = "manual" if ann.source.value == "manual" else "auto"
            common = {"label": ann.class_name, "source": source, "occluded": 0}
            if isinstance(ann, KeypointAnnotation):
                cls = skeleton_classes.get(ann.class_id)
                if cls is None:  # No schema: keep the box
                    _sub(img, "box", **common, xtl=f"{ann.x:.2f}", ytl=f"{ann.y:.2f}",
                         xbr=f"{ann.x + ann.width:.2f}", ybr=f"{ann.y + ann.height:.2f}", z_order=0)
                    counts["boxes"] += 1
                    continue
                skel = _sub(img, "skeleton", label=ann.class_name, source=source, z_order=0)
                _cvat_attributes(skel, ann)
                points, _ = schema_points(ann, cls.keypoints, image.width, image.height)
                for name, (x, y, v) in zip(cls.keypoints.names, points):
                    _sub(skel, "points", label=name, source=source,
                         outside=int(v == NOT_LABELED), occluded=int(v == OCCLUDED), points=f"{x:.2f},{y:.2f}")
                counts["skeletons"] += 1
            elif ann.class_id in skeleton_classes:
                continue  # A skeleton label can't hold other shapes (reported by validate)
            elif isinstance(ann, (PolylineAnnotation, PointAnnotation)):
                tag = "polyline" if isinstance(ann, PolylineAnnotation) else "points"
                pts = ";".join(f"{x:.2f},{y:.2f}" for x, y in ann.outline())
                _cvat_attributes(_sub(img, tag, **common, points=pts, z_order=0), ann)
                counts[tag] = counts.get(tag, 0) + 1
            elif isinstance(ann, PolygonAnnotation) and ann.holes:
                # CVAT polygons have no holes: write the mask (CVAT 2.x RLE, row-major
                # runs starting with background, over the shape's box)
                _cvat_attributes(_cvat_mask(img, common, ann, image.width, image.height), ann)
                counts["masks"] = counts.get("masks", 0) + 1
            elif isinstance(ann, (PolygonAnnotation, OBBAnnotation)):
                pts = ";".join(f"{x:.2f},{y:.2f}" for x, y in ann.points)
                _cvat_attributes(_sub(img, "polygon", **common, points=pts, z_order=0), ann)
                counts["polygons"] += 1
            else:
                _cvat_attributes(_sub(img, "box", **common, xtl=f"{ann.x:.2f}", ytl=f"{ann.y:.2f}",
                                      xbr=f"{ann.x + ann.width:.2f}", ybr=f"{ann.y + ann.height:.2f}",
                                      z_order=0), ann)
                counts["boxes"] += 1

    ET.indent(root)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    return counts


# Datumaro ---------------------------------------------------------------------

def export_datumaro(project, folder: str) -> Dict[str, int]:
    """
    Datumaro dataset: <folder>/annotations/default.json. Keypoint instances
    are a bbox and a points annotation in the same group; keypoint names and
    skeleton (1-based joints, as in COCO) are in the points categories.
    """
    classes = sorted(project.classes, key=lambda c: c.id)
    label_id = {c.id: i for i, c in enumerate(classes)}
    categories = {
        "label": {"labels": [{"name": c.name, "parent": "",
                              "attributes": [a.name for a in getattr(c, "attributes", [])]} for c in classes],
                  "attributes": []},
        "points": {"items": [{"label_id": label_id[c.id], "labels": list(c.keypoints.names),
                              "joints": [[a + 1, b + 1] for a, b in c.keypoints.skeleton]}
                             for c in classes if c.keypoints is not None]},
    }
    items = []
    counts = {"images": 0, "instances": 0, "shapes": 0}
    group = 0
    for image in project.images:
        ensure_image_size(image)
        anns = []
        for ann in image.labels:
            lid = label_id.get(ann.class_id)
            if lid is None:
                continue
            common = {"attributes": export_attributes(ann), "label_id": lid, "z_order": 0}
            if ann.track_id is not None:
                common["attributes"]["track_id"] = ann.track_id
            if isinstance(ann, KeypointAnnotation):
                group += 1
                anns.append({"id": len(anns), "type": "bbox", "group": group,
                             "bbox": [_r(ann.x), _r(ann.y), _r(ann.width), _r(ann.height)], **common})
                schema = project.keypoint_schema(ann.class_id)
                if schema is not None:
                    points, _ = schema_points(ann, schema, image.width, image.height)
                    anns.append({"id": len(anns), "type": "points", "group": group,
                                 "points": [c for x, y, _ in points for c in (_r(x), _r(y))],
                                 "visibility": [v for _, _, v in points], **common})
                counts["instances"] += 1
            elif isinstance(ann, (PolylineAnnotation, PointAnnotation)):
                kind = "polyline" if isinstance(ann, PolylineAnnotation) else "points"
                extra = {} if kind == "polyline" else {"visibility": [2]}
                anns.append({"id": len(anns), "type": kind, "group": 0,
                             "points": [c for x, y in ann.outline() for c in (_r(x), _r(y))], **extra, **common})
                counts["shapes"] += 1
            elif isinstance(ann, PolygonAnnotation) and ann.holes:
                # Datumaro polygons have no holes: one mask annotation (COCO RLE)
                from .exporters import coco_rle
                from .shape_ops import shape_mask
                anns.append({"id": len(anns), "type": "mask", "group": 0,
                             "rle": coco_rle(shape_mask(ann, image.width, image.height)), **common})
                counts["shapes"] += 1
            elif isinstance(ann, (PolygonAnnotation, OBBAnnotation)):
                anns.append({"id": len(anns), "type": "polygon", "group": 0,
                             "points": [c for x, y in ann.points for c in (_r(x), _r(y))], **common})
                counts["shapes"] += 1
            else:
                anns.append({"id": len(anns), "type": "bbox", "group": 0,
                             "bbox": [_r(ann.x), _r(ann.y), _r(ann.width), _r(ann.height)], **common})
                counts["shapes"] += 1
        item_attrs = {"tags": list(image.tags)} if getattr(image, "tags", None) else {}
        items.append({"id": Path(image.filename).stem, "annotations": anns, "attr": item_attrs,
                      "image": {"path": image.filename, "size": [image.height, image.width]}})
        counts["images"] += 1

    data = {"dm_format_version": "1.0", "media_type": 2, "infos": {}, "categories": categories, "items": items}
    out = Path(folder) / "annotations"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "default.json", "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    return counts


# Plain JSON / CSV ---------------------------------------------------------------

def _instances(project):
    """(image, ann, schema) for every accepted keypoint instance."""
    for image in project.images:
        anns = keypoint_instances(image)
        if anns:
            ensure_image_size(image)
        for ann in anns:
            yield image, ann, project.keypoint_schema(ann.class_id)


def _named_points(ann, schema, width, height):
    """[(index, name, x, y, v)] in schema order (instance order without a schema)."""
    if schema is not None:
        points, _ = schema_points(ann, schema, width, height)
        names = schema.names
    else:
        points = [k.as_tuple() if k.labeled else (0.0, 0.0, NOT_LABELED) for k in ann.keypoints]
        names = [f"point_{i + 1}" for i in range(len(points))]
    return [(i, names[i], x, y, v) for i, (x, y, v) in enumerate(points)]


def export_keypoints_json(project, path: str) -> Dict[str, int]:
    """Every instance with raw pixel coordinates, names, visibility, image size and ids."""
    classes = [{"id": c.id, "name": c.name, "color": c.color, "keypoints": list(c.keypoints.names),
                "skeleton": [list(e) for e in c.keypoints.skeleton], "flip_idx": list(c.keypoints.flip_idx)}
               for c in pose_classes(project)]
    images: Dict[str, dict] = {}
    count = 0
    for image, ann, schema in _instances(project):
        entry = images.setdefault(image.path, {"file": image.filename, "path": image.path,
                                               "width": image.width, "height": image.height,
                                               "tags": list(getattr(image, "tags", [])), "instances": []})
        entry["instances"].append({
            "instance_id": ann.id,
            "track_id": ann.track_id,
            "class_id": ann.class_id,
            "class_name": ann.class_name,
            "source": ann.source.value,
            "confidence": ann.confidence,
            "attributes": export_attributes(ann),
            "bbox": [_r(ann.x), _r(ann.y), _r(ann.width), _r(ann.height)],
            "keypoints": [{"index": i, "name": name,
                           "x": _r(x) if v else None, "y": _r(y) if v else None,
                           "visibility": v, "visibility_name": VISIBILITY_NAMES[v]}
                          for i, name, x, y, v in _named_points(ann, schema, image.width, image.height)],
        })
        count += 1
    data = {"format": "image-annotator-keypoints", "version": 1,
            "coordinates": "pixels, origin at the top-left corner of the image",
            "visibility": {str(k): v for k, v in VISIBILITY_NAMES.items()},
            "classes": classes, "images": list(images.values())}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    return {"images": len(images), "instances": count}


CSV_COLUMNS = ["image", "image_width", "image_height", "instance_id", "track_id", "class_id", "class_name",
               "bbox_x", "bbox_y", "bbox_w", "bbox_h", "keypoint_index", "keypoint_name", "x", "y",
               "visibility", "visibility_name", "image_tags", "attributes"]


def export_keypoints_csv(project, path: str) -> Dict[str, int]:
    """One row per keypoint (long format), so classes with different schemas fit one table."""
    rows, instances = 0, 0
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:  # Excel-friendly
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for image, ann, schema in _instances(project):
            instances += 1
            base = {"image": image.filename, "image_width": image.width, "image_height": image.height,
                    "instance_id": ann.id, "track_id": "" if ann.track_id is None else ann.track_id,
                    "class_id": ann.class_id, "class_name": ann.class_name,
                    "bbox_x": _r(ann.x), "bbox_y": _r(ann.y), "bbox_w": _r(ann.width), "bbox_h": _r(ann.height),
                    "image_tags": ";".join(getattr(image, "tags", [])),
                    "attributes": json.dumps(export_attributes(ann), ensure_ascii=False) if export_attributes(ann) else ""}
            for i, name, x, y, v in _named_points(ann, schema, image.width, image.height):
                writer.writerow({**base, "keypoint_index": i, "keypoint_name": name,
                                 "x": _r(x) if v else "", "y": _r(y) if v else "",
                                 "visibility": v, "visibility_name": VISIBILITY_NAMES[v]})
                rows += 1
    return {"instances": instances, "rows": rows}
