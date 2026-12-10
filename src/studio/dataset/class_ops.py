"""
Class management on an annotation project: rename, merge, reorder, delete.

Each function changes the Project in place and returns the number of
annotations affected. Class ids of annotations are kept consistent with the
class list (the annotation studio looks classes up by id).
"""
from __future__ import annotations

from typing import Dict, List, Sequence


def rename_class(project, class_id: int, new_name: str) -> int:
    new_name = new_name.strip()
    if not new_name:
        raise ValueError("Class name cannot be empty")
    other = project.get_class_by_name(new_name)
    if other is not None and other.id != class_id:
        raise ValueError(f"A class named '{new_name}' already exists (use merge)")
    cls = project.get_class_by_id(class_id)
    if cls is None:
        raise KeyError(class_id)
    cls.name = new_name
    n = 0
    for img in project.images:
        for ann in img.annotations:
            if ann.class_id == class_id:
                ann.class_name = new_name
                img.dirty = True
                n += 1
    project.touch()
    return n


def merge_classes(project, source_ids: Sequence[int], target_id: int) -> int:
    """Move every annotation of source_ids to target_id and remove the source classes."""
    target = project.get_class_by_id(target_id)
    if target is None:
        raise KeyError(target_id)
    sources = {s for s in source_ids if s != target_id}
    n = 0
    for img in project.images:
        for ann in img.annotations:
            if ann.class_id in sources:
                ann.class_id = target.id
                ann.class_name = target.name
                ann.color = target.color
                img.dirty = True
                n += 1
    project.classes = [c for c in project.classes if c.id not in sources]
    project.touch()
    return n


def reorder_classes(project, ordered_ids: Sequence[int]) -> Dict[int, int]:
    """
    Renumber classes so their ids follow ordered_ids (0..N-1); annotations are
    updated. Returns old id -> new id. Training indices follow this order.
    """
    ids = [c.id for c in project.classes]
    if sorted(ordered_ids) != sorted(ids):
        raise ValueError("ordered_ids must contain every class id exactly once")
    mapping = {old: new for new, old in enumerate(ordered_ids)}
    for c in project.classes:
        c.id = mapping[c.id]
    project.classes.sort(key=lambda c: c.id)
    for img in project.images:
        for ann in img.annotations:
            if ann.class_id in mapping:
                ann.class_id = mapping[ann.class_id]
                img.dirty = True
    project.touch()
    return mapping


def delete_class(project, class_id: int, delete_annotations: bool = True) -> int:
    n = 0
    for img in project.images:
        before = len(img.annotations)
        if delete_annotations:
            img.annotations = [a for a in img.annotations if a.class_id != class_id]
        n += before - len(img.annotations)
        if before != len(img.annotations):
            img.dirty = True
    project.classes = [c for c in project.classes if c.id != class_id]
    project.touch()
    return n


def class_usage(project) -> List[dict]:
    counts: Dict[int, int] = {}
    proposals: Dict[int, int] = {}
    for img in project.images:
        for ann in img.annotations:
            d = proposals if ann.is_proposed else counts
            d[ann.class_id] = d.get(ann.class_id, 0) + 1
    return [{"id": c.id, "name": c.name, "color": c.color, "accepted": counts.get(c.id, 0),
             "proposed": proposals.get(c.id, 0)} for c in sorted(project.classes, key=lambda c: c.id)]
