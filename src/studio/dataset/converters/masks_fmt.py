"""
Binary-mask and indexed-instance-mask datasets (PNG).

Import modes
  binary   one mask per image (same file stem, any extension) where pixels > 0
           are foreground. Each connected component becomes an instance
           (split_components=True) or the whole mask is one instance.
  indexed  one mask per image where each pixel value is an instance id
           (0 = background; 255 is ignored as the VOC "void" border). Classes
           come from an optional class mask folder (per-pixel class index,
           majority vote per instance; VOC SegmentationClass) or from a single
           class name.

Every mask is converted to a keyhole polygon and the loss is measured
(ImportReport.lossy_masks / min_mask_iou).

Export writes indexed instance masks (uint16 PNG, value = instance number)
plus a JSON sidecar mapping instance numbers to classes and instance ids, and
optional per-class binary masks.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np

from ..manifest import DatasetManifest, KIND_POLYGON, KIND_OBB, KIND_BBOX
from ..masks import polygon_to_mask, bbox_to_mask, indexed_mask_to_instances
from .common import ClassTable, ImportReport, find_images, new_record, mask_instance, finish

MASK_EXTS = (".png", ".bmp", ".tif", ".tiff")


def _find_mask(folder: Path, stem: str) -> Optional[Path]:
    for ext in MASK_EXTS:
        p = folder / (stem + ext)
        if p.exists():
            return p
    return None


def _read_mask(path: Path) -> np.ndarray:
    from PIL import Image
    with Image.open(path) as im:
        if im.mode == "P":   # palette PNG (VOC): the index *is* the value
            return np.asarray(im)
        arr = np.asarray(im)
    if arr.ndim == 3:
        arr = arr[..., 0]
    return arr


def import_masks(images_dir: Path, masks_dir: Path, mode: str = "binary", class_name: str = "object",
                 class_masks_dir: Optional[Path] = None, class_names: Optional[Sequence[str]] = None,
                 split_components: bool = True, min_area: int = 4, ignore_values: Sequence[int] = (0, 255),
                 epsilon: float = 0.0) -> tuple:
    import cv2
    images_dir, masks_dir = Path(images_dir), Path(masks_dir)
    classes = ClassTable(class_names or [])
    report = ImportReport()
    manifest = DatasetManifest(name=images_dir.name)
    for img_path in find_images(images_dir):
        try:
            rec = new_record(img_path)
        except Exception as e:
            report.skipped_images += 1
            report.warn(f"{img_path.name}: unreadable ({e})")
            continue
        mpath = _find_mask(masks_dir, img_path.stem)
        if mpath is not None:
            mask = _read_mask(mpath)
            if mask.shape[:2] != (rec.height, rec.width):
                report.warn(f"{mpath.name}: size {mask.shape[1]}x{mask.shape[0]} differs from image; skipped")
                report.skipped_images += 1
                continue
            if mode == "binary":
                fg = (mask > 0).astype(np.uint8)
                ci = classes.index(class_name)
                if split_components:
                    n, labels = cv2.connectedComponents(fg, connectivity=8)
                    parts = [(k, (labels == k).astype(np.uint8)) for k in range(1, n)]
                else:
                    parts = [(1, fg)] if fg.any() else []
                for k, m in parts:
                    if m.sum() < min_area:
                        report.skipped_instances += 1
                        continue
                    inst = mask_instance(m, ci, rec.image_id, ("bin", k), report, f"{mpath.name}#{k}", epsilon)
                    if inst:
                        rec.instances.append(inst)
                        report.instances += 1
            elif mode == "indexed":
                cmask = None
                if class_masks_dir is not None:
                    cp = _find_mask(Path(class_masks_dir), img_path.stem)
                    if cp is not None:
                        cmask = _read_mask(cp)
                for value, m in indexed_mask_to_instances(mask, ignore=ignore_values):
                    if m.sum() < min_area:
                        report.skipped_instances += 1
                        continue
                    if cmask is not None:
                        vals, counts = np.unique(cmask[m > 0], return_counts=True)
                        keep = [(v, c) for v, c in zip(vals, counts) if int(v) not in set(ignore_values)]
                        if not keep:
                            report.skipped_instances += 1
                            continue
                        cval = int(max(keep, key=lambda t: t[1])[0])
                        name = (class_names[cval - 1] if class_names and 0 < cval <= len(class_names)
                                else f"class_{cval}")
                        ci = classes.index(name)
                    else:
                        ci = classes.index(class_name)
                    inst = mask_instance(m, ci, rec.image_id, ("idx", value), report, f"{mpath.name}#{value}",
                                         epsilon)
                    if inst:
                        rec.instances.append(inst)
                        report.instances += 1
            else:
                raise ValueError("mode must be 'binary' or 'indexed'")
        manifest.images.append(rec)
        report.images += 1
    return finish(manifest, classes), report


def instance_masks(im, include_boxes: bool = True):
    """(instance, binary mask) for an image record."""
    out = []
    for inst in im.instances:
        if inst.kind in (KIND_POLYGON, KIND_OBB) and inst.polygon:
            out.append((inst, polygon_to_mask(inst.polygon, im.height, im.width)))
        elif include_boxes and inst.kind == KIND_BBOX:
            out.append((inst, bbox_to_mask(inst.bbox, im.height, im.width)))
    return out


def export_masks(manifest: DatasetManifest, out_dir: Path, per_class_binary: bool = False,
                 include_boxes: bool = False) -> Dict[str, int]:
    from PIL import Image
    out_dir = Path(out_dir)
    (out_dir / "instances").mkdir(parents=True, exist_ok=True)
    if per_class_binary:
        (out_dir / "binary").mkdir(parents=True, exist_ok=True)
    names = {c.index: c.name for c in manifest.classes}
    written = 0
    instances = 0
    for im in manifest.images:
        pairs = instance_masks(im, include_boxes)
        if not pairs:
            continue
        stem = Path(im.file_name).stem
        index_mask = np.zeros((im.height, im.width), dtype=np.uint16)
        sidecar = []
        for k, (inst, m) in enumerate(pairs, start=1):
            index_mask[m > 0] = k
            sidecar.append({"value": k, "class_index": inst.class_index, "class_name": names.get(inst.class_index),
                            "instance_id": inst.instance_id})
        Image.fromarray(index_mask).save(out_dir / "instances" / f"{stem}.png")
        (out_dir / "instances" / f"{stem}.json").write_text(json.dumps(sidecar), encoding="utf-8")
        if per_class_binary:
            for ci in sorted({inst.class_index for inst, _ in pairs}):
                union = np.zeros((im.height, im.width), dtype=np.uint8)
                for inst, m in pairs:
                    if inst.class_index == ci:
                        union |= m
                Image.fromarray(union * 255).save(out_dir / "binary" / f"{stem}__{names.get(ci, ci)}.png")
        written += 1
        instances += len(pairs)
    (out_dir / "classes.json").write_text(json.dumps([names[i] for i in sorted(names)]), encoding="utf-8")
    return {"images": written, "instances": instances}
