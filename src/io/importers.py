"""
Import labels made in other tools into the open project:

    Pascal VOC    a folder of <image stem>.xml (boxes)
    LabelMe       a folder of <image stem>.json (polygon, rectangle, circle,
                  line, linestrip, point; image flags become tags)
    CVAT XML 1.1  "CVAT for images" (box, polygon, polyline, points, mask,
                  skeleton, attributes, image tags)
    COCO          instances and keypoints (polygons, RLE masks with holes,
                  keypoint schema from the categories, attributes, image tags)
    DeepLabCut    a project (config.yaml) or CollectedData CSV/H5: keypoint
                  instances with the bodyparts and skeleton as the schema;
                  frames are matched by path and their images added to the
                  project when missing (see io/deeplabcut.py)

Files are matched to project images by file name (case-insensitive), then
by stem. Classes are matched by name and created when missing. Imported
labels are accepted labels (source "manual"), with the file's attribute
values where the format has them.
"""
import json
import logging
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..models import (
    BBoxAnnotation, ClassDefinition, Keypoint, KeypointAnnotation, KeypointSchema, PointAnnotation,
    PolygonAnnotation, PolylineAnnotation, Project,
)

log = logging.getLogger(__name__)

FORMATS = {
    "voc": "Pascal VOC (folder of XML files)",
    "labelme": "LabelMe (folder of JSON files)",
    "cvat": "CVAT XML 1.1 (annotations.xml)",
    "coco": "COCO JSON (instances / keypoints)",
    "dlc": "DeepLabCut (config.yaml or CollectedData CSV / H5)",
}


@dataclass
class ImportResult:
    images: int = 0                    # Project images that received labels or tags
    annotations: int = 0
    tags: int = 0
    new_classes: List[str] = field(default_factory=list)
    unmatched: List[str] = field(default_factory=list)  # Image names in the file not in the project
    skipped: Dict[str, int] = field(default_factory=dict)  # Reason -> count
    added_images: int = 0              # Images the import added to the project (DeepLabCut)

    def skip(self, reason: str, n: int = 1):
        self.skipped[reason] = self.skipped.get(reason, 0) + n

    def summary(self) -> str:
        parts = [f"Imported {self.annotations} label(s) into {self.images} image(s)"]
        if self.added_images:
            parts.append(f"{self.added_images} image(s) added to the project")
        if self.tags:
            parts.append(f"{self.tags} image tag(s)")
        if self.new_classes:
            parts.append(f"new classes: {', '.join(self.new_classes)}")
        if self.unmatched:
            parts.append(f"{len(self.unmatched)} image(s) in the file are not in the project")
        for reason, n in self.skipped.items():
            parts.append(f"{n} skipped ({reason})")
        return "; ".join(parts)


class _Target:
    """Finds project images and classes, and records what was added."""

    def __init__(self, project: Project, result: ImportResult):
        self.project = project
        self.result = result
        self.by_name = {}
        self.by_stem = {}
        for image in project.images:
            self.by_name.setdefault(image.filename.lower(), image)
            self.by_stem.setdefault(Path(image.filename).stem.lower(), image)
        self.touched = set()

    def image(self, name: str):
        name = name.replace("\\", "/").split("/")[-1]
        image = self.by_name.get(name.lower()) or self.by_stem.get(Path(name).stem.lower())
        if image is None:
            self.result.unmatched.append(name)
        return image

    def cls(self, name: str) -> ClassDefinition:
        name = (name or "object").strip() or "object"
        cls = self.project.get_class_by_name(name)
        if cls is None:
            cls = self.project.add_class(name)
            self.result.new_classes.append(name)
        return cls

    def add(self, image, ann, attributes: Optional[dict] = None):
        cls = self.project.get_class_by_id(ann.class_id)
        if cls is not None:
            ann.color = cls.color
            ann.class_name = cls.name
        if attributes:
            values = {}
            for name, value in attributes.items():
                definition = cls.attribute(name) if cls else None
                try:
                    values[name] = definition.coerce(value) if definition else value
                except ValueError:
                    values[name] = value  # Kept; Check Labels reports it
            ann.attributes.update(values)
        image.add_annotation(ann)
        self.touched.add(id(image))
        self.result.annotations += 1

    def add_tags(self, image, tags):
        for tag in tags:
            tag = str(tag).strip()
            if not tag:
                continue
            if tag not in self.project.tag_definitions:
                self.project.tag_definitions.append(tag)
            if tag not in image.tags:
                image.tags.append(tag)
                image.dirty = True
                self.touched.add(id(image))
                self.result.tags += 1

    def finish(self):
        self.result.images = len(self.touched)
        self.result.unmatched = sorted(set(self.result.unmatched))
        return self.result


def _fields(cls: ClassDefinition) -> dict:
    return dict(class_id=cls.id, class_name=cls.name, color=cls.color)


def _box(cls, x0, y0, x1, y1):
    x0, x1 = sorted((float(x0), float(x1)))
    y0, y1 = sorted((float(y0), float(y1)))
    return BBoxAnnotation(x=x0, y=y0, width=x1 - x0, height=y1 - y0, **_fields(cls))


def _mask_polygons(mask: np.ndarray, cls, result: ImportResult) -> List[PolygonAnnotation]:
    """Mask -> polygons with holes (one per connected part)."""
    from .shape_ops import mask_to_shapes
    shapes = mask_to_shapes(mask, epsilon=0.5)
    if not shapes:
        result.skip("empty mask")
    return [PolygonAnnotation(points=outer, holes=holes, mask_area=int(round(pixels)), **_fields(cls))
            for outer, holes, pixels in shapes]


# Pascal VOC ---------------------------------------------------------------------

def import_voc(project: Project, folder: str) -> ImportResult:
    result = ImportResult()
    target = _Target(project, result)
    for xml_path in sorted(Path(folder).glob("*.xml")):
        try:
            root = ET.parse(xml_path).getroot()
        except ET.ParseError as e:
            result.skip(f"unreadable XML ({e})")
            continue
        filename = root.findtext("filename") or (xml_path.stem + ".jpg")
        image = target.image(filename)
        if image is None:
            continue
        for obj in root.iter("object"):
            box = obj.find("bndbox")
            if box is None:
                result.skip("object without bndbox")
                continue
            try:
                # VOC corners are 1-based pixel indices, inclusive
                x0 = float(box.findtext("xmin")) - 1
                y0 = float(box.findtext("ymin")) - 1
                x1 = float(box.findtext("xmax"))
                y1 = float(box.findtext("ymax"))
            except (TypeError, ValueError):
                result.skip("bad bndbox")
                continue
            cls = target.cls(obj.findtext("name"))
            attributes = {key: obj.findtext(key) for key in ("pose", "truncated", "difficult", "occluded")
                          if obj.findtext(key) not in (None, "", "Unspecified", "0")}
            target.add(image, _box(cls, x0, y0, x1, y1), attributes)
    return target.finish()


# LabelMe ------------------------------------------------------------------------

def import_labelme(project: Project, folder: str) -> ImportResult:
    from .shape_ops import ellipse_points
    result = ImportResult()
    target = _Target(project, result)
    for json_path in sorted(Path(folder).glob("*.json")):
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            result.skip(f"unreadable JSON ({e})")
            continue
        if not isinstance(data, dict) or "shapes" not in data:
            continue  # Not a LabelMe file
        image = target.image(data.get("imagePath") or json_path.stem)
        if image is None:
            continue
        target.add_tags(image, [k for k, v in (data.get("flags") or {}).items() if v])
        for shape in data["shapes"]:
            kind = shape.get("shape_type") or "polygon"
            points = [(float(x), float(y)) for x, y in shape.get("points") or []]
            cls = target.cls(shape.get("label"))
            attributes = {k: v for k, v in (shape.get("flags") or {}).items() if v}
            if shape.get("description"):
                attributes["description"] = shape["description"]
            if kind == "polygon" and len(points) >= 3:
                ann = PolygonAnnotation(points=points, **_fields(cls))
            elif kind == "rectangle" and len(points) == 2:
                ann = _box(cls, *points[0], *points[1])
            elif kind == "circle" and len(points) == 2:
                (cx, cy), (px, py) = points
                r = math.dist((cx, cy), (px, py))
                ann = PolygonAnnotation(points=ellipse_points(cx, cy, r, r), **_fields(cls))
            elif kind in ("line", "linestrip") and len(points) >= 2:
                ann = PolylineAnnotation(points=points, **_fields(cls))
            elif kind == "point" and points:
                ann = PointAnnotation(x=points[0][0], y=points[0][1], **_fields(cls))
            elif kind == "mask" and shape.get("mask") and len(points) == 2:
                ann = _labelme_mask(shape, points, cls, result)
                if ann is None:
                    continue
            else:
                result.skip(f"LabelMe {kind}")
                continue
            if shape.get("group_id") is not None:
                try:
                    ann.track_id = int(shape["group_id"])
                except (TypeError, ValueError):
                    pass
            target.add(image, ann, attributes)
    return target.finish()


def _labelme_mask(shape, points, cls, result):
    """LabelMe 5 mask shape: a base64 PNG covering the box given by two points."""
    import base64
    import cv2
    try:
        data = np.frombuffer(base64.b64decode(shape["mask"]), np.uint8)
        mask = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    except Exception:
        mask = None
    if mask is None:
        result.skip("unreadable LabelMe mask")
        return None
    polygons = _mask_polygons(mask > 0, cls, result)
    if not polygons:
        return None
    x0, y0 = points[0]
    poly = polygons[0]
    poly.points = [(x + x0, y + y0) for x, y in poly.points]
    poly.holes = [[(x + x0, y + y0) for x, y in h] for h in poly.holes]
    return poly


# CVAT XML -----------------------------------------------------------------------

def _cvat_points(text: str) -> List[Tuple[float, float]]:
    out = []
    for pair in (text or "").split(";"):
        if "," in pair:
            x, y = pair.split(",")[:2]
            out.append((float(x), float(y)))
    return out


def _cvat_attrs(element) -> dict:
    return {a.get("name"): a.text for a in element.findall("attribute") if a.get("name")}


def import_cvat_xml(project: Project, path: str) -> ImportResult:
    result = ImportResult()
    target = _Target(project, result)
    root = ET.parse(path).getroot()

    # Skeleton labels: their keypoint names (sub-labels) in order
    skeletons: Dict[str, List[str]] = {}
    for label in root.iter("label"):
        parent = label.findtext("parent")
        if parent:
            skeletons.setdefault(parent, []).append(label.findtext("name"))

    for img in root.iter("image"):
        image = target.image(img.get("name", ""))
        if image is None:
            continue
        target.add_tags(image, [t.get("label") for t in img.findall("tag")])
        for el in img:
            kind = el.tag
            if kind in ("tag",):
                continue
            label = el.get("label")
            if label is None:
                continue
            cls = target.cls(label)
            attrs = _cvat_attrs(el)
            created_by = attrs.pop("created_by", None)
            reviewed_by = attrs.pop("reviewed_by", None)
            if kind == "box":
                ann = _box(cls, el.get("xtl"), el.get("ytl"), el.get("xbr"), el.get("ybr"))
                rotation = float(el.get("rotation") or 0)
                if rotation:
                    from ..models import OBBAnnotation
                    cx, cy = ann.x + ann.width / 2, ann.y + ann.height / 2
                    a = math.radians(rotation)
                    corners = []
                    for dx, dy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                        px, py = dx * ann.width / 2, dy * ann.height / 2
                        corners.append((cx + px * math.cos(a) - py * math.sin(a),
                                        cy + px * math.sin(a) + py * math.cos(a)))
                    ann = OBBAnnotation(points=corners, **_fields(cls))
            elif kind == "polygon":
                ann = PolygonAnnotation(points=_cvat_points(el.get("points")), **_fields(cls))
            elif kind == "polyline":
                ann = PolylineAnnotation(points=_cvat_points(el.get("points")), **_fields(cls))
            elif kind == "points":
                pts = _cvat_points(el.get("points"))
                for x, y in pts[1:]:  # One CVAT points shape may hold several points
                    target.add(image, PointAnnotation(x=x, y=y, **_fields(cls)), dict(attrs))
                if not pts:
                    continue
                ann = PointAnnotation(x=pts[0][0], y=pts[0][1], **_fields(cls))
            elif kind == "mask":
                ann = _cvat_mask(el, cls, result)
                if ann is None:
                    continue
            elif kind == "skeleton":
                ann = _cvat_skeleton(el, cls, skeletons.get(label, []), target)
                if ann is None:
                    result.skip("empty skeleton")
                    continue
            else:
                result.skip(f"CVAT {kind}")
                continue
            if created_by:
                ann.created_by = created_by
            if reviewed_by:
                ann.reviewed_by = reviewed_by
            target.add(image, ann, attrs)
    return target.finish()


def _cvat_mask(el, cls, result):
    """CVAT 2.x mask: row-major runs (starting with background) over a box."""
    try:
        runs = [int(v) for v in el.get("rle", "").replace(" ", "").split(",") if v]
        left, top = int(float(el.get("left"))), int(float(el.get("top")))
        width, height = int(float(el.get("width"))), int(float(el.get("height")))
    except (TypeError, ValueError):
        result.skip("bad CVAT mask")
        return None
    flat = np.zeros(width * height, dtype=np.uint8)
    pos, value = 0, 0
    for run in runs:
        if value:
            flat[pos:pos + run] = 1
        pos += run
        value ^= 1
    polygons = _mask_polygons(flat.reshape(height, width), cls, result)
    if not polygons:
        return None
    poly = polygons[0]
    poly.points = [(x + left, y + top) for x, y in poly.points]
    poly.holes = [[(x + left, y + top) for x, y in h] for h in poly.holes]
    return poly


def _cvat_skeleton(el, cls, names: List[str], target: _Target) -> Optional[KeypointAnnotation]:
    from ..models.keypoints import NOT_LABELED, OCCLUDED, VISIBLE
    if cls.keypoints is None and names:
        cls.keypoints = KeypointSchema(names=list(names))
    order = list(cls.keypoints.names) if cls.keypoints else names
    keypoints = [Keypoint() for _ in order]
    for p in el.findall("points"):
        name = p.get("label")
        pts = _cvat_points(p.get("points"))
        if name not in order or not pts or p.get("outside") == "1":
            continue
        visibility = OCCLUDED if p.get("occluded") == "1" else VISIBLE
        keypoints[order.index(name)] = Keypoint(pts[0][0], pts[0][1], visibility)
    labeled = [k for k in keypoints if k.visibility != NOT_LABELED]
    if not labeled:
        return None
    ann = KeypointAnnotation(keypoints=keypoints, **_fields(cls))
    ann.fit_box()
    return ann


# COCO ---------------------------------------------------------------------------

def import_coco(project: Project, path: str) -> ImportResult:
    from ..models.keypoints import NOT_LABELED
    result = ImportResult()
    target = _Target(project, result)
    data = json.loads(Path(path).read_text(encoding="utf-8"))

    categories = {}
    for cat in data.get("categories", []):
        cls = target.cls(cat.get("name") or str(cat.get("id")))
        if cat.get("keypoints") and cls.keypoints is None:
            skeleton = [(a - 1, b - 1) for a, b in cat.get("skeleton") or []
                        if 0 < a <= len(cat["keypoints"]) and 0 < b <= len(cat["keypoints"])]
            cls.keypoints = KeypointSchema(names=list(cat["keypoints"]), skeleton=skeleton)
        categories[cat.get("id")] = cls

    images = {}
    for img in data.get("images", []):
        image = target.image(img.get("file_name", ""))
        if image is None:
            continue
        images[img.get("id")] = (image, img)
        target.add_tags(image, img.get("tags") or [])
        if not image.width and img.get("width"):
            image.width, image.height = int(img["width"]), int(img["height"])

    for a in data.get("annotations", []):
        entry = images.get(a.get("image_id"))
        cls = categories.get(a.get("category_id"))
        if entry is None:
            continue
        if cls is None:
            result.skip("unknown category")
            continue
        image, img = entry
        attrs = dict(a.get("attributes") or {})
        created_by = attrs.pop("created_by", None)
        reviewed_by = attrs.pop("reviewed_by", None)
        seg = a.get("segmentation")
        anns = []
        if a.get("keypoints") and cls.keypoints is not None:
            values = a["keypoints"]
            kps = []
            for i in range(cls.keypoints.num_keypoints):
                x, y, v = (values[3 * i:3 * i + 3] + [0, 0, 0])[:3]
                kps.append(Keypoint(float(x), float(y), int(v)) if v else Keypoint())
            x, y, w, h = a.get("bbox") or (0, 0, 0, 0)
            ann = KeypointAnnotation(x=x, y=y, width=w, height=h, keypoints=kps, auto_box=not w, **_fields(cls))
            if not w and any(k.visibility != NOT_LABELED for k in kps):
                ann.fit_box()
            anns.append(ann)
        elif isinstance(seg, dict) and seg.get("counts") is not None:
            from ..studio.dataset.masks import rle_decode
            anns += _mask_polygons(rle_decode(seg), cls, result)
        elif isinstance(seg, list) and seg:
            parts = [PolygonAnnotation(points=[(float(p[i]), float(p[i + 1])) for i in range(0, len(p) - 1, 2)],
                                       **_fields(cls)) for p in seg if len(p) >= 6]
            if len(parts) > 1 and img.get("width") and img.get("height"):
                # Several parts of one object: keep them as one shape when they overlap
                from .shape_ops import merge
                parts = merge(parts)
            anns += parts
        elif a.get("bbox"):
            x, y, w, h = a["bbox"]
            anns.append(_box(cls, x, y, x + w, y + h))
        else:
            result.skip("annotation without geometry")
        for ann in anns:
            if a.get("score") is not None:
                ann.confidence = float(a["score"])
            if created_by:
                ann.created_by = created_by
            if reviewed_by:
                ann.reviewed_by = reviewed_by
            target.add(image, ann, attrs)
    return target.finish()


def import_deeplabcut(project: Project, path: str, add_images: bool = True) -> ImportResult:
    """
    DeepLabCut labels as keypoint instances. The class is named after the
    project's Task (or "animal"); its keypoint schema is the bodyparts and the
    skeleton from config.yaml. Frames are matched to project images by full
    path, then by "<folder>/<file>" (DeepLabCut frame names repeat across
    videos), then by a unique file name; images that aren't in the project are
    added when `add_images` is set.
    """
    from .deeplabcut import read_dlc, box_from_points
    from .keypoint_io import ensure_image_size
    from ..models import ImageEntry
    data = read_dlc(path)
    result = ImportResult()
    target = _Target(project, result)
    for w in data.warnings[:50]:
        log.warning("DeepLabCut import: %s", w)
    if not data.bodyparts:
        raise ValueError("No bodyparts found in the DeepLabCut labels")

    cls = target.cls(data.task or "animal")
    if cls.keypoints is None or not cls.keypoints.names:
        cls.keypoints = KeypointSchema(names=list(data.bodyparts), skeleton=list(data.skeleton))
    elif [n.lower() for n in cls.keypoints.names] != [b.lower() for b in data.bodyparts]:
        raise ValueError(f"The class '{cls.name}' already has keypoints {cls.keypoints.names}, which differ "
                         f"from the DeepLabCut bodyparts {data.bodyparts}. Rename the class or its schema first.")
    elif not cls.keypoints.skeleton and data.skeleton:
        cls.keypoints.skeleton = list(data.skeleton)

    def key(p: str) -> str:
        try:
            return str(Path(p).resolve()).lower()
        except OSError:
            return str(p).lower()

    by_path = {key(img.path): img for img in project.images}
    by_tail, by_name = {}, {}
    for img in project.images:
        parts = Path(img.path).parts
        by_tail.setdefault("/".join(parts[-2:]).lower(), []).append(img)
        by_name.setdefault(Path(img.path).name.lower(), []).append(img)

    for frame in data.frames:
        image = by_path.get(key(frame.image_path)) if frame.image_path else None
        if image is None:
            tail = "/".join(Path(frame.rel_path).parts[-2:]).lower()
            hits = by_tail.get(tail) or []
            if len(hits) != 1:
                hits = [h for h in by_name.get(Path(frame.rel_path).name.lower(), [])] if not hits else hits
            image = hits[0] if len(hits) == 1 else None
        if image is None and add_images and frame.image_path:
            image = ImageEntry(path=frame.image_path)
            project.images.append(image)
            by_path[key(frame.image_path)] = image
            result.added_images += 1
        if image is None:
            result.unmatched.append(frame.rel_path)
            continue
        ensure_image_size(image)
        for indiv, points in frame.instances.items():
            box = box_from_points(points, image.width, image.height)
            if box is None:
                continue  # an individual with no labelled point in this frame
            x, y, w, h = box
            kps = [Keypoint(float(q[0]), float(q[1]), 2) if q is not None else Keypoint() for q in points]
            ann = KeypointAnnotation(x=x, y=y, width=w, height=h, auto_box=True, keypoints=kps,
                                     **_fields(cls))
            if data.multianimal:
                ann.attributes["individual"] = indiv
            target.add(image, ann)
        image.dirty = True
    return target.finish()


IMPORTERS = {"voc": import_voc, "labelme": import_labelme, "cvat": import_cvat_xml, "coco": import_coco,
             "dlc": import_deeplabcut}


def import_labels(project: Project, fmt: str, path: str) -> ImportResult:
    """Import `path` (a folder for voc/labelme, a file otherwise) into `project`."""
    return IMPORTERS[fmt](project, path)
