"""
Quality checks over a project's labels: empty images, tiny / degenerate /
duplicate shapes, shapes outside the image, unknown and rare classes,
missing or invalid attribute values, and unreviewed proposals.
"""
from collections import Counter
from dataclasses import dataclass
from typing import List, Optional

from ..models import LabelStatus, KeypointAnnotation, PolylineAnnotation, PointAnnotation
from .measure import is_plotted
from .shape_ops import greedy_match, similarity


@dataclass
class CheckSettings:
    min_area: float = 25.0  # Shapes smaller than this (px²) are flagged
    duplicate_iou: float = 0.9  # Same-class shapes overlapping this much are duplicates
    rare_class_count: int = 10  # Classes with fewer objects than this are flagged
    edge_tolerance: float = 1.0  # px a shape may stick out of the image


@dataclass
class Issue:
    kind: str  # Short category, e.g. "Tiny shape"
    message: str
    image_index: int = -1  # -1 = project-wide
    image_name: str = ""
    annotation_id: Optional[str] = None
    severity: str = "warning"  # "error" or "warning" or "info"


def _image_size(image):
    if image.width > 0 and image.height > 0:
        return image.width, image.height
    try:
        from .image_io import image_size
        return image_size(image.path)  # Reads the header only
    except Exception:
        return 0, 0


def _keypoint_issues(ann, schema, label: str, index: int, name: str, tol: float) -> List[Issue]:
    """Keypoint instances: schema present and matching, points labeled and inside the box."""
    if schema is None:
        return [Issue("No keypoint schema", f"{label}: the class has no keypoint schema", index, name, ann.id, "error")]
    issues = []
    if len(ann.keypoints) != schema.num_keypoints:
        issues.append(Issue("Keypoint count", f"{label}: {len(ann.keypoints)} keypoints, the schema has "
                            f"{schema.num_keypoints}", index, name, ann.id, "error"))
    labeled = [k for k in ann.keypoints if k.labeled]
    if not labeled:
        issues.append(Issue("No keypoints", f"{label}: no keypoints placed", index, name, ann.id))
    elif len(labeled) < len(ann.keypoints):
        issues.append(Issue("Missing keypoints", f"{label}: {len(ann.keypoints) - len(labeled)} of "
                            f"{len(ann.keypoints)} keypoints not labeled", index, name, ann.id, "info"))
    outside = [k for k in labeled if not (ann.x - tol <= k.x <= ann.x + ann.width + tol
                                          and ann.y - tol <= k.y <= ann.y + ann.height + tol)]
    if outside:
        issues.append(Issue("Keypoint outside box", f"{label}: {len(outside)} keypoint(s) outside the box",
                            index, name, ann.id))
    return issues


def _attribute_issues(ann, cls, label: str, index: int, name: str) -> List[Issue]:
    """Required attributes without a value, and values that don't fit their definition."""
    if cls is None:
        return []
    issues = []
    values = getattr(ann, "attributes", None) or {}
    for definition in cls.attributes:
        value = values.get(definition.name)
        if value is None or value == "":
            if definition.required:
                issues.append(Issue("Missing attribute", f"{label}: '{definition.name}' has no value",
                                    index, name, ann.id))
            continue
        try:
            definition.coerce(value)
        except (ValueError, TypeError) as e:
            issues.append(Issue("Invalid attribute", f"{label}: {e}", index, name, ann.id, "error"))
    return issues


def _overlap(a, b) -> float:
    """IoU for areas; points and lines score by distance (see shape_ops.similarity)."""
    return 0.0 if a is b else similarity(a, b)


def _degenerate(ann) -> bool:
    points = ann.outline()
    if isinstance(ann, PointAnnotation):
        return False
    if isinstance(ann, PolylineAnnotation):
        return len(points) < 2 or ann.length <= 0
    return len(points) < 3 or ann.area <= 0


def run_checks(project, settings: CheckSettings = CheckSettings()) -> List[Issue]:
    issues: List[Issue] = []
    class_ids = {c.id for c in project.classes}
    class_counts = Counter()

    for index, image in enumerate(project.images):
        name = image.filename
        labels = [a for a in image.annotations if is_plotted(a)]
        proposals = [a for a in image.annotations if a.label_status == LabelStatus.PROPOSED]

        if not image.annotations:
            issues.append(Issue("Empty image", "No labels", index, name, severity="info"))
        if proposals:
            issues.append(Issue("Unreviewed proposals",
                                f"{len(proposals)} proposal(s) not accepted or rejected yet",
                                index, name, proposals[0].id, "info"))

        width, height = _image_size(image)
        tol = settings.edge_tolerance
        for ann in labels:
            class_counts[ann.class_id] += 1
            points = ann.outline()
            label = f"{ann.class_name or ann.class_id}"
            if _degenerate(ann):
                what = "no length" if isinstance(ann, PolylineAnnotation) else "no area"
                issues.append(Issue("Degenerate shape", f"{label}: {what}", index, name, ann.id, "error"))
                continue
            issues.extend(_attribute_issues(ann, project.get_class_by_id(ann.class_id), label, index, name))
            if ann.area < settings.min_area and not isinstance(ann, (PolylineAnnotation, PointAnnotation)):
                issues.append(Issue("Tiny shape", f"{label}: {ann.area:.1f} px²", index, name, ann.id))
            if ann.class_id not in class_ids:
                issues.append(Issue("Unknown class", f"Class id {ann.class_id} is not in the project",
                                    index, name, ann.id, "error"))
            if width and height:
                xs = [p[0] for p in points]
                ys = [p[1] for p in points]
                if min(xs) < -tol or min(ys) < -tol or max(xs) > width + tol or max(ys) > height + tol:
                    issues.append(Issue("Outside image", f"{label} extends past the image edge",
                                        index, name, ann.id))
            if isinstance(ann, KeypointAnnotation):
                issues.extend(_keypoint_issues(ann, project.keypoint_schema(ann.class_id), label,
                                               index, name, tol))

        # Duplicates: same class, (almost) the same shape
        for i, j, overlap in greedy_match(labels, labels, _overlap, settings.duplicate_iou):
            if i < j:
                issues.append(Issue("Duplicate shape",
                                    f"{labels[i].class_name or labels[i].class_id}: two shapes overlap {overlap:.0%}",
                                    index, name, labels[j].id))

    for cls in project.classes:
        n = class_counts.get(cls.id, 0)
        if n < settings.rare_class_count:
            issues.append(Issue("Rare class", f"'{cls.name}' has only {n} object(s)", severity="info"))
    return issues
