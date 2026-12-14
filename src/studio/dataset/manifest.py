"""
Unified internal dataset representation.

A DatasetManifest is a self-contained, JSON-serialisable description of a
dataset: classes (with contiguous training indices), images (identified by
the SHA-1 of their bytes, so the id is stable across renames and machines)
and instances (identified by the annotation's UUID from the project, or a
deterministic id for imported labels).

Every converter reads or writes this representation, and dataset versions
are frozen manifests. Only *accepted* annotations are ground truth; proposals
that were never reviewed are counted but excluded (never silently treated as
verified labels).
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

FORMAT_VERSION = 1

KIND_BBOX = "bbox"
KIND_POLYGON = "polygon"
KIND_OBB = "obb"
KIND_KEYPOINTS = "keypoints"
KINDS = (KIND_BBOX, KIND_POLYGON, KIND_OBB, KIND_KEYPOINTS)

SPLITS = ("train", "val", "test")


@dataclass
class ClassInfo:
    index: int                  # contiguous training index 0..N-1
    name: str
    color: str = ""
    source_id: Optional[int] = None   # class id in the annotation project
    keypoint_names: List[str] = field(default_factory=list)
    flip_idx: List[int] = field(default_factory=list)
    skeleton: List[List[int]] = field(default_factory=list)


@dataclass
class Instance:
    instance_id: str
    class_index: int
    kind: str
    bbox: List[float]                               # x, y, w, h in pixels
    polygon: Optional[List[List[float]]] = None     # polygon / obb ring, pixel-centre coords
    keypoints: Optional[List[List[float]]] = None   # [x, y, visibility]
    track_id: Optional[int] = None
    source: str = "manual"
    status: str = "accepted"                        # accepted | proposed
    confidence: Optional[float] = None
    model_name: str = ""
    area: float = 0.0
    mask_area: Optional[int] = None

    @property
    def has_mask(self) -> bool:
        return self.kind in (KIND_POLYGON, KIND_OBB) and bool(self.polygon) and len(self.polygon) >= 3


@dataclass
class ImageRecord:
    image_id: str                   # sha1 of the file bytes
    file_name: str
    source_path: str                # where the image came from
    width: int
    height: int
    blob: str = ""                  # path relative to the workspace (frozen copy)
    split: Optional[str] = None
    group: Optional[str] = None     # leakage group (session, video, duplicate cluster)
    reviewed: bool = False
    instances: List[Instance] = field(default_factory=list)
    excluded_proposals: int = 0
    project_index: Optional[int] = None

    def resolve_path(self, workspace_root: Optional[Path] = None) -> str:
        if self.blob and workspace_root is not None:
            p = Path(workspace_root) / self.blob
            if p.exists():
                return str(p)
        return self.source_path


@dataclass
class DatasetManifest:
    name: str = "dataset"
    classes: List[ClassInfo] = field(default_factory=list)
    images: List[ImageRecord] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    source_project: str = ""
    split_config: Dict[str, Any] = field(default_factory=dict)
    conversion_reports: Dict[str, Any] = field(default_factory=dict)
    format_version: int = FORMAT_VERSION

    # -- queries ----------------------------------------------------------
    @property
    def class_names(self) -> List[str]:
        return [c.name for c in sorted(self.classes, key=lambda c: c.index)]

    def split_images(self, split: str) -> List[ImageRecord]:
        return [im for im in self.images if im.split == split]

    def num_instances(self) -> int:
        return sum(len(im.instances) for im in self.images)

    def kinds(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for im in self.images:
            for inst in im.instances:
                out[inst.kind] = out.get(inst.kind, 0) + 1
        return out

    def image_by_id(self, image_id: str) -> Optional[ImageRecord]:
        for im in self.images:
            if im.image_id == image_id:
                return im
        return None

    # -- serialisation ----------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "DatasetManifest":
        if int(d.get("format_version", 1)) > FORMAT_VERSION:
            raise ValueError(f"Manifest format {d.get('format_version')} is newer than this app supports")
        classes = [ClassInfo(**c) for c in d.get("classes", [])]
        images = []
        for im in d.get("images", []):
            im = dict(im)
            insts = [Instance(**i) for i in im.pop("instances", [])]
            images.append(ImageRecord(instances=insts, **im))
        return cls(
            name=d.get("name", "dataset"), classes=classes, images=images,
            created_at=d.get("created_at", time.time()), source_project=d.get("source_project", ""),
            split_config=d.get("split_config", {}), conversion_reports=d.get("conversion_reports", {}),
            format_version=int(d.get("format_version", FORMAT_VERSION)),
        )

    def save(self, path: Path):
        from ..safety import atomic_write_text
        atomic_write_text(path, json.dumps(self.to_dict(), separators=(",", ":")))

    @classmethod
    def load(cls, path: Path) -> "DatasetManifest":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    def content_hash(self) -> str:
        """Hash of everything that affects training (not timestamps or names)."""
        payload = {
            "classes": [(c.index, c.name, c.keypoint_names, c.flip_idx) for c in self.classes],
            "images": [
                (im.image_id, im.split, im.group,
                 [(i.instance_id, i.class_index, i.kind, i.bbox, i.polygon, i.keypoints) for i in im.instances])
                for im in sorted(self.images, key=lambda x: x.image_id)
            ],
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


# ---------------------------------------------------------------------------
# Building a manifest from an annotation project
# ---------------------------------------------------------------------------

def _image_size(entry) -> tuple:
    if entry.width > 0 and entry.height > 0:
        return entry.width, entry.height
    from src.io.image_io import image_size
    return image_size(entry.path)


def annotation_to_instance(ann, class_index: int) -> Optional[Instance]:
    """Convert one project annotation (any type) to an Instance."""
    from ...models import PolygonAnnotation, BBoxAnnotation, OBBAnnotation, KeypointAnnotation
    status = "proposed" if ann.is_proposed else "accepted"
    common = dict(instance_id=ann.id, class_index=class_index, track_id=ann.track_id,
                  source=ann.source.value, status=status, confidence=ann.confidence,
                  model_name=ann.model_name or "", mask_area=ann.mask_area)
    if isinstance(ann, KeypointAnnotation):
        kps = [[float(k.x), float(k.y), int(k.visibility)] for k in ann.keypoints]
        return Instance(kind=KIND_KEYPOINTS, bbox=[ann.x, ann.y, ann.width, ann.height], keypoints=kps,
                        area=float(ann.width * ann.height), **common)
    if isinstance(ann, OBBAnnotation):
        if len(ann.points) != 4:
            return None
        return Instance(kind=KIND_OBB, bbox=list(ann.get_bounding_box()),
                        polygon=[[float(x), float(y)] for x, y in ann.points], area=float(ann.area), **common)
    if isinstance(ann, PolygonAnnotation):
        if len(ann.points) < 3:
            return None
        points = ann.points
        if ann.holes:
            from src.io.shape_ops import single_ring
            points = single_ring(ann)  # Holes as keyhole bridges, like YOLO labels
        return Instance(kind=KIND_POLYGON, bbox=list(ann.get_bounding_box()),
                        polygon=[[float(x), float(y)] for x, y in points], area=float(ann.area), **common)
    if isinstance(ann, BBoxAnnotation):
        return Instance(kind=KIND_BBOX, bbox=[ann.x, ann.y, ann.width, ann.height],
                        area=float(ann.width * ann.height), **common)
    return None


def manifest_from_project(project, name: str = "", include_unlabeled: bool = False,
                          keep_empty_classes: bool = False,
                          hash_fn: Optional[Callable[[str], str]] = None,
                          progress: Optional[Callable[[int, int], bool]] = None,
                          image_indices: Optional[Sequence[int]] = None) -> DatasetManifest:
    """
    Snapshot an annotation project as a manifest.

    Accepted annotations become instances; proposals are counted per image
    (excluded_proposals) but not included. Images without accepted labels are
    skipped unless include_unlabeled (they then act as background images).
    progress(done, total) returning False cancels (raises InterruptedError).
    """
    from ..safety import sha1_file
    hash_fn = hash_fn or sha1_file
    indices = list(image_indices) if image_indices is not None else list(range(len(project.images)))

    used_ids = set()
    for i in indices:
        for ann in project.images[i].annotations:
            if not ann.is_proposed:
                used_ids.add(ann.class_id)
    proj_classes = sorted(project.classes, key=lambda c: c.id)
    chosen = [c for c in proj_classes if keep_empty_classes or c.id in used_ids]
    # Annotations may reference classes missing from the class list (older projects)
    known = {c.id for c in chosen}
    extra_ids = sorted(used_ids - known - {c.id for c in proj_classes})
    classes: List[ClassInfo] = []
    for c in chosen:
        kp = c.keypoints
        classes.append(ClassInfo(
            index=len(classes), name=c.name, color=c.color, source_id=c.id,
            keypoint_names=list(kp.names) if kp else [], flip_idx=list(kp.flip_idx) if kp else [],
            skeleton=[list(e) for e in kp.skeleton] if kp else [],
        ))
    for cid in extra_ids:
        classes.append(ClassInfo(index=len(classes), name=f"class_{cid}", source_id=cid))
    index_of = {c.source_id: c.index for c in classes}

    manifest = DatasetManifest(name=name or project.name, classes=classes,
                               source_project=getattr(project, "root_path", "") or "")
    total = len(indices)
    for done, i in enumerate(indices):
        entry = project.images[i]
        accepted = [a for a in entry.annotations if not a.is_proposed]
        proposals = sum(1 for a in entry.annotations if a.is_proposed)
        if not accepted and not include_unlabeled:
            if progress and progress(done + 1, total) is False:
                raise InterruptedError()
            continue
        try:
            w, h = _image_size(entry)
        except Exception:
            w, h = 0, 0  # corrupted / unreadable: kept so validation reports it
        instances = []
        for ann in accepted:
            inst = annotation_to_instance(ann, index_of.get(ann.class_id, 0))
            if inst is not None:
                instances.append(inst)
        try:
            image_id = hash_fn(entry.path)
        except OSError:
            image_id = "missing-" + hashlib.sha1(entry.path.encode()).hexdigest()
        manifest.images.append(ImageRecord(
            image_id=image_id, file_name=entry.filename, source_path=entry.path, width=w, height=h,
            reviewed=bool(entry.reviewed), instances=instances, excluded_proposals=proposals,
            project_index=i,
        ))
        if progress and progress(done + 1, total) is False:
            raise InterruptedError()
    return manifest


def instance_to_annotation(inst: Instance, class_name: str, class_id: int, color: str = "#FF0000",
                           proposed: bool = False, model_name: str = ""):
    """Inverse: build a project annotation from an Instance (used by importers and prediction import)."""
    from ...models import (PolygonAnnotation, BBoxAnnotation, OBBAnnotation, KeypointAnnotation,
                           Keypoint, AnnotationSource, LabelStatus)
    try:
        source = AnnotationSource(inst.source)
    except ValueError:
        source = AnnotationSource.MANUAL
    fields = dict(class_id=class_id, class_name=class_name, color=color, source=source,
                  confidence=inst.confidence, track_id=inst.track_id, mask_area=inst.mask_area,
                  model_name=model_name or inst.model_name,
                  label_status=LabelStatus.PROPOSED if proposed else LabelStatus.ACCEPTED)
    if inst.kind == KIND_POLYGON and inst.polygon:
        return PolygonAnnotation(points=[(float(x), float(y)) for x, y in inst.polygon], **fields)
    if inst.kind == KIND_OBB and inst.polygon:
        return OBBAnnotation(points=[(float(x), float(y)) for x, y in inst.polygon], **fields)
    x, y, w, h = inst.bbox
    if inst.kind == KIND_KEYPOINTS:
        return KeypointAnnotation(x=x, y=y, width=w, height=h, auto_box=False,
                                  keypoints=[Keypoint(k[0], k[1], int(k[2])) for k in (inst.keypoints or [])],
                                  **fields)
    return BBoxAnnotation(x=x, y=y, width=w, height=h, **fields)


def iter_instances(manifest: DatasetManifest, splits: Optional[Iterable[str]] = None):
    wanted = set(splits) if splits else None
    for im in manifest.images:
        if wanted is not None and im.split not in wanted:
            continue
        for inst in im.instances:
            yield im, inst
