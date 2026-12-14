"""
Dataset statistics for a project: objects per class and type, object sizes,
objects per image, labelling progress.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, List

from ..models import LabelStatus
from .measure import annotation_type, is_plotted


@dataclass
class DatasetStats:
    images: int = 0
    labelled_images: int = 0
    reviewed_images: int = 0
    objects: int = 0
    proposals: int = 0
    per_class: Dict[str, int] = field(default_factory=dict)
    per_type: Dict[str, int] = field(default_factory=dict)
    areas_per_class: Dict[str, List[float]] = field(default_factory=dict)  # px² per object
    objects_per_image: List[int] = field(default_factory=list)
    # Annotator name ("" = not recorded) -> {"created": labels made, "reviewed": labels
    # accepted/reviewed, "images_reviewed": images marked reviewed}
    per_annotator: Dict[str, Dict[str, int]] = field(default_factory=dict)
    per_tag: Dict[str, int] = field(default_factory=dict)  # Image tag -> images


def compute(project) -> DatasetStats:
    stats = DatasetStats(images=len(project.images))
    names = {c.id: c.name for c in project.classes}
    per_class, per_type = Counter(), Counter()
    areas = defaultdict(list)
    people = defaultdict(lambda: {"created": 0, "reviewed": 0, "images_reviewed": 0})
    tags = Counter()
    for image in project.images:
        tags.update(getattr(image, "tags", []))
        if image.reviewed:
            people[getattr(image, "reviewed_by", "") or ""]["images_reviewed"] += 1
        labels = [a for a in image.annotations if is_plotted(a)]
        stats.proposals += sum(1 for a in image.annotations if a.label_status == LabelStatus.PROPOSED)
        stats.objects_per_image.append(len(labels))
        if labels:
            stats.labelled_images += 1
        if image.reviewed:
            stats.reviewed_images += 1
        for ann in labels:
            name = names.get(ann.class_id, ann.class_name or str(ann.class_id))
            per_class[name] += 1
            per_type[annotation_type(ann)] += 1
            areas[name].append(ann.area)
            people[getattr(ann, "created_by", "") or ""]["created"] += 1
            if getattr(ann, "reviewed_by", ""):
                people[ann.reviewed_by]["reviewed"] += 1
    stats.objects = sum(per_class.values())
    # Every project class appears, even with zero objects
    for name in names.values():
        per_class.setdefault(name, 0)
    stats.per_class = dict(sorted(per_class.items(), key=lambda kv: (-kv[1], kv[0])))
    stats.per_type = dict(per_type)
    stats.areas_per_class = dict(areas)
    stats.per_annotator = dict(sorted(people.items(), key=lambda kv: (kv[0] == "", kv[0].lower())))
    stats.per_tag = dict(sorted(tags.items(), key=lambda kv: (-kv[1], kv[0])))
    return stats
