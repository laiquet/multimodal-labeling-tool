"""
Quality checks over a project's labels: empty images, tiny / degenerate /
duplicate shapes, shapes outside the image, unknown and rare classes, and
unreviewed proposals.
"""
from collections import Counter
from dataclasses import dataclass, field
from typing import List, Optional

from ..models import LabelStatus
from .measure import is_plotted
from .shape_ops import iou, greedy_match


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
        from PIL import Image
        with Image.open(image.path) as im:  # Reads the header only
            return im.size
    except Exception:
        return 0, 0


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
            if len(points) < 3 or ann.area <= 0:
                issues.append(Issue("Degenerate shape", f"{label}: no area", index, name, ann.id, "error"))
                continue
            if ann.area < settings.min_area:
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

        # Duplicates: same class, (almost) the same shape
        for i, j, overlap in greedy_match(labels, labels, lambda a, b: 0.0 if a is b else iou(a, b),
                                          settings.duplicate_iou):
            if i < j:
                issues.append(Issue("Duplicate shape",
                                    f"{labels[i].class_name or labels[i].class_id}: two shapes overlap {overlap:.0%}",
                                    index, name, labels[j].id))

    for cls in project.classes:
        n = class_counts.get(cls.id, 0)
        if n < settings.rare_class_count:
            issues.append(Issue("Rare class", f"'{cls.name}' has only {n} object(s)", severity="info"))
    return issues
