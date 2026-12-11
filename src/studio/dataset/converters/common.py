"""Shared helpers for the format converters."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from ..manifest import ClassInfo, DatasetManifest, ImageRecord, Instance, KIND_POLYGON
from ..masks import ConversionReport, mask_to_polygon, bbox_of_mask

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")


@dataclass
class ImportReport:
    images: int = 0
    instances: int = 0
    skipped_images: int = 0
    skipped_instances: int = 0
    lossy_masks: int = 0
    min_mask_iou: float = 1.0
    warnings: List[str] = field(default_factory=list)

    def warn(self, msg: str, limit: int = 200):
        if len(self.warnings) < limit:
            self.warnings.append(msg)
        elif len(self.warnings) == limit:
            self.warnings.append("... further warnings omitted")

    def add_conversion(self, rep: ConversionReport, where: str):
        if rep.lossy:
            self.lossy_masks += 1
            self.warn(f"{where}: " + "; ".join(rep.warnings))
        self.min_mask_iou = min(self.min_mask_iou, rep.iou)

    def to_dict(self) -> dict:
        return dict(self.__dict__)


class ClassTable:
    """Builds the contiguous class list while importing."""

    def __init__(self, names: Optional[Sequence[str]] = None):
        self.classes: List[ClassInfo] = []
        self._by_name: Dict[str, int] = {}
        for n in names or []:
            self.index(n)

    def index(self, name: str) -> int:
        key = str(name)
        if key not in self._by_name:
            self._by_name[key] = len(self.classes)
            self.classes.append(ClassInfo(index=len(self.classes), name=key))
        return self._by_name[key]


def image_size(path: Path) -> Tuple[int, int]:
    """Displayed (EXIF-oriented) size, as Ultralytics and the annotation tool use."""
    from src.io.image_io import image_size as oriented_size
    return oriented_size(str(path))


def file_id(path: Path) -> str:
    from ...safety import sha1_file
    return sha1_file(path)


def stable_instance_id(image_id: str, *parts) -> str:
    """Deterministic id for imported labels: re-importing the same data gives the same ids."""
    h = hashlib.sha1((image_id + "|" + "|".join(str(p) for p in parts)).encode()).hexdigest()
    return f"imp-{h[:24]}"


def find_images(folder: Path, recursive: bool = True) -> List[Path]:
    from ...safety import iter_files
    return list(iter_files(folder, IMAGE_EXTENSIONS, recursive=recursive))


def mask_instance(mask, class_index: int, image_id: str, key, report: ImportReport, where: str,
                  epsilon: float = 0.0) -> Optional[Instance]:
    """Binary mask -> polygon Instance (keyhole encoding), recording any loss."""
    ring, rep = mask_to_polygon(mask, epsilon=epsilon)
    report.add_conversion(rep, where)
    if len(ring) < 3:
        report.skipped_instances += 1
        return None
    bbox = bbox_of_mask(mask)
    return Instance(instance_id=stable_instance_id(image_id, key), class_index=class_index, kind=KIND_POLYGON,
                    bbox=list(bbox), polygon=[[x, y] for x, y in ring], area=float(rep.mask_pixels),
                    mask_area=int(rep.mask_pixels), source="manual")


def new_record(path: Path, image_id: Optional[str] = None) -> ImageRecord:
    w, h = image_size(path)
    return ImageRecord(image_id=image_id or file_id(path), file_name=path.name, source_path=str(path),
                       width=w, height=h)


def finish(manifest: DatasetManifest, classes: ClassTable) -> DatasetManifest:
    manifest.classes = classes.classes
    return manifest
