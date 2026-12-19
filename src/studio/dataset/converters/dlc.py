"""
DeepLabCut labelled data -> manifest (keypoint instances).

Reads a DeepLabCut project folder (config.yaml + labeled-data/*/CollectedData_*)
with src/io/deeplabcut.py. Each labelled individual becomes one keypoint
instance of a single class (the project's Task, or "animal") whose keypoint
names are the bodyparts and whose skeleton comes from config.yaml. DeepLabCut
has no boxes: each instance's box is fitted around its labelled points with a
10 % margin, which pose models (YOLO pose) need.
"""
from __future__ import annotations

from pathlib import Path

from ..manifest import DatasetManifest, Instance, KIND_KEYPOINTS
from .common import ClassTable, ImportReport, new_record, stable_instance_id, finish


def is_dlc_folder(folder: Path) -> bool:
    folder = Path(folder)
    if (folder / "config.yaml").is_file() and (folder / "labeled-data").is_dir():
        return True
    if any((c.parent / "labeled-data").is_dir() for c in folder.glob("*/config.yaml")):
        return True  # a folder holding the project
    return any(folder.glob("CollectedData_*.csv")) or any(folder.glob("*/CollectedData_*.csv")) \
        or any(folder.glob("labeled-data/*/CollectedData_*"))


def import_dlc(root: Path) -> tuple:
    from src.io.deeplabcut import read_dlc, box_from_points
    data = read_dlc(str(root))
    report = ImportReport()
    for w in data.warnings:
        report.warn(w)
    classes = ClassTable([data.task or "animal"])
    cls = classes.classes[0]
    cls.keypoint_names = list(data.bodyparts)
    cls.skeleton = [list(e) for e in data.skeleton]
    manifest = DatasetManifest(name=data.task or Path(root).name)
    seen = set()
    for frame in data.frames:
        if not frame.image_path:
            report.skipped_images += 1
            continue
        if frame.image_path in seen:
            continue
        seen.add(frame.image_path)
        try:
            rec = new_record(Path(frame.image_path))
        except Exception as e:
            report.skipped_images += 1
            report.warn(f"{frame.rel_path}: unreadable ({e})")
            continue
        for indiv, points in frame.instances.items():
            box = box_from_points(points, rec.width, rec.height)
            if box is None:
                continue
            kps = [[float(q[0]), float(q[1]), 2] if q is not None else [0.0, 0.0, 0] for q in points]
            rec.instances.append(Instance(stable_instance_id(rec.image_id, frame.rel_path, indiv), 0,
                                          KIND_KEYPOINTS, list(box), keypoints=kps, area=box[2] * box[3]))
            report.instances += 1
        manifest.images.append(rec)
        report.images += 1
    return finish(manifest, classes), report
