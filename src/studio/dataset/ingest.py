"""
Ingestion: import image folders, archives and labelled datasets in any
supported format, and turn them into regular annotation projects (so the
Annotation Studio can open, review and correct them).

    detect_format(folder)            -> best-guess format name
    import_any(path, fmt, **opts)    -> (manifest, ImportReport)   folders or .zip/.tar archives
    manifest_to_project(manifest)    -> Project with the labels as annotations
    import_to_project(...)           -> saved project file path
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from .manifest import DatasetManifest, instance_to_annotation
from .converters.common import ImportReport, find_images, new_record, ClassTable, finish

FORMATS = {
    "images": "Images only (no labels)",
    "yolo": "YOLO (detection / segmentation / OBB / pose)",
    "dlc": "DeepLabCut project (config.yaml + labeled-data)",
    "coco": "COCO JSON",
    "voc": "Pascal VOC XML",
    "masks_binary": "Binary masks (one PNG per image)",
    "masks_indexed": "Indexed instance masks (one PNG per image)",
    "sam2": "SAM 2 / SA-1B JSON",
}


def _guess_mask_kind(masks_dir: Path) -> str:
    """images/ + masks/: indexed instance masks if any mask holds several object ids, else binary."""
    import numpy as np
    from PIL import Image
    for p in sorted(masks_dir.glob("*.png"))[:20]:
        try:
            values = set(np.unique(np.asarray(Image.open(p))).tolist()) - {0, 255}
        except Exception:
            continue
        if len(values) > 1:
            return "masks_indexed"
    return "masks_binary"


def detect_format(folder: Path) -> str:
    folder = Path(folder)
    from .converters.dlc import is_dlc_folder
    if is_dlc_folder(folder):
        return "dlc"
    if (folder / "data.yaml").exists() or (folder / "labels").is_dir() \
            or any(folder.glob("*/labels")) or any(folder.glob("labels/*")):
        return "yolo"
    if list(folder.glob("*.json")) and any("annotations" in p.name or "instances" in p.name or "coco" in p.name.lower()
                                           for p in folder.rglob("*.json")):
        return "coco"
    if (folder / "Annotations").is_dir() or list(folder.glob("*.xml")):
        return "voc"
    if (folder / "SegmentationObject").is_dir():
        return "masks_indexed"
    if (folder / "images").is_dir() and (folder / "masks").is_dir():
        return _guess_mask_kind(folder / "masks")
    if any(p.with_suffix(".json").exists() for p in find_images(folder)[:20]):
        return "sam2"
    return "images"


def _prepare_source(path: Path, extract_root: Optional[Path]) -> Path:
    """Folders are used as they are; archives are safely extracted first."""
    path = Path(path)
    if path.is_dir():
        return path
    if path.suffix.lower() in (".zip", ".tar", ".gz", ".tgz", ".bz2", ".xz"):
        from ..safety import safe_extract, unique_dir
        if extract_root is None:
            raise ValueError("An extraction folder is needed to import an archive")
        dest = unique_dir(extract_root, path.stem.replace(".tar", ""))
        safe_extract(path, dest)
        entries = [p for p in dest.iterdir()]
        return entries[0] if len(entries) == 1 and entries[0].is_dir() else dest
    raise ValueError(f"Not a folder or a supported archive: {path}")


def import_any(path: Path, fmt: str = "auto", extract_root: Optional[Path] = None, **options) -> tuple:
    root = _prepare_source(path, extract_root)
    if fmt == "auto":
        fmt = detect_format(root)
    if fmt == "images":
        report = ImportReport()
        manifest = DatasetManifest(name=root.name)
        for p in find_images(root):
            try:
                manifest.images.append(new_record(p))
                report.images += 1
            except Exception as e:
                report.skipped_images += 1
                report.warn(f"{p.name}: unreadable ({e})")
        return finish(manifest, ClassTable(options.get("class_names") or [])), report
    if fmt == "dlc":
        from .converters.dlc import import_dlc
        return import_dlc(root)
    if fmt == "yolo":
        from .converters.yolo import import_yolo
        return import_yolo(root, options.get("class_names"))
    if fmt == "coco":
        from .converters.coco import import_coco
        json_path = options.get("json_path")
        if not json_path:
            candidates = sorted(root.rglob("*.json"), key=lambda p: p.stat().st_size, reverse=True)
            if not candidates:
                raise ValueError("No COCO JSON file found")
            json_path = candidates[0]
        images_dir = Path(options["images_dir"]) if options.get("images_dir") else Path(json_path).parent
        return import_coco(Path(json_path), images_dir)
    if fmt == "voc":
        from .converters.voc import import_voc
        images = root / "JPEGImages" if (root / "JPEGImages").is_dir() else root
        ann = root / "Annotations" if (root / "Annotations").is_dir() else None
        return import_voc(images, ann)
    if fmt in ("masks_binary", "masks_indexed"):
        from .converters.masks_fmt import import_masks
        images = Path(options.get("images_dir") or (root / "JPEGImages" if (root / "JPEGImages").is_dir()
                                                    else root / "images"))
        masks = Path(options.get("masks_dir") or (root / "SegmentationObject"
                                                  if (root / "SegmentationObject").is_dir() else root / "masks"))
        class_masks = options.get("class_masks_dir")
        if class_masks is None and (root / "SegmentationClass").is_dir():
            class_masks = root / "SegmentationClass"
        return import_masks(images, masks, mode="binary" if fmt == "masks_binary" else "indexed",
                            class_name=options.get("class_name", "object"), class_masks_dir=class_masks,
                            class_names=options.get("class_names"),
                            split_components=options.get("split_components", True),
                            epsilon=float(options.get("epsilon", 0.0)))
    if fmt == "sam2":
        from .converters.sam2_fmt import import_sam2
        return import_sam2(root, options.get("class_names"))
    raise ValueError(f"Unknown format {fmt}")


def manifest_to_project(manifest: DatasetManifest, name: str = ""):
    """Build an annotation Project from a manifest (labels become accepted annotations)."""
    from ...models import Project, ImageEntry, ClassDefinition, KeypointSchema
    project = Project(name=name or manifest.name)
    project.classes = []
    for c in sorted(manifest.classes, key=lambda c: c.index):
        cd = ClassDefinition(c.index, c.name, c.color or "")
        if c.keypoint_names:
            cd.keypoints = KeypointSchema(names=list(c.keypoint_names),
                                          skeleton=[tuple(e) for e in c.skeleton],
                                          flip_idx=list(c.flip_idx))
        project.classes.append(cd)
    if not project.classes:
        project.classes = [ClassDefinition(0, "object")]
    by_index = {c.id: c for c in project.classes}
    for im in manifest.images:
        entry = ImageEntry(path=im.source_path, filename=im.file_name, width=im.width, height=im.height)
        for inst in im.instances:
            cd = by_index.get(inst.class_index, project.classes[0])
            entry.annotations.append(instance_to_annotation(inst, cd.name, cd.id, cd.color,
                                                            proposed=inst.status == "proposed"))
        entry.labeled = bool(entry.annotations)
        project.images.append(entry)
    return project


def import_to_project(path: Path, project_file: Path, fmt: str = "auto", extract_root: Optional[Path] = None,
                      **options) -> tuple:
    """Import and save as an annotation project. Returns (project_file, manifest, report)."""
    from ...io.project_io import ProjectIO
    manifest, report = import_any(path, fmt, extract_root, **options)
    project = manifest_to_project(manifest, Path(project_file).stem)
    project_file = Path(project_file)
    if not ProjectIO.save_to_file(project, str(project_file)):
        raise IOError(f"Could not write {project_file}")
    return project_file, manifest, report
