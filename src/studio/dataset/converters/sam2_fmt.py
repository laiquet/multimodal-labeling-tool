"""
SAM 2 data interface for images: SA-1B style folders.

    <out>/<split>/<stem>.jpg
    <out>/<split>/<stem>.json   {"image": {...}, "annotations": [{"segmentation": {"size": [h, w],
                                 "counts": <COCO compressed RLE>}, "bbox": [...], "area": ...,
                                 "category_id": ..., "id": ...}]}

This is the layout the official SAM 2 training code reads for SA-1B
(training/dataset/vos_raw_dataset.SA1BRawDataset: images as single-frame
videos, masks as compressed RLE). Class information is kept in
category_id / classes.json but SAM 2 itself is class-agnostic.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Dict, Optional

from ..manifest import DatasetManifest, SPLITS
from ..masks import rle_encode, encode_coco_string, rle_decode
from .masks_fmt import instance_masks
from .common import ClassTable, ImportReport, find_images, new_record, mask_instance, finish


def export_sam2(manifest: DatasetManifest, out_dir: Path, workspace_root=None, include_boxes: bool = False) -> Dict:
    out_dir = Path(out_dir)
    counts = {s: 0 for s in SPLITS}
    for n, im in enumerate(manifest.images, start=1):
        split = im.split if im.split in SPLITS else "train"
        pairs = instance_masks(im, include_boxes)
        if not pairs:
            continue
        d = out_dir / split
        d.mkdir(parents=True, exist_ok=True)
        stem = f"sa_{n:06d}"
        src = Path(im.resolve_path(workspace_root))
        dst = d / (stem + src.suffix.lower())
        if not dst.exists():
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)
        anns = []
        for k, (inst, m) in enumerate(pairs, start=1):
            rle = rle_encode(m)
            anns.append({"id": k, "category_id": inst.class_index, "bbox": [float(v) for v in inst.bbox],
                         "area": int(m.sum()), "instance_id": inst.instance_id,
                         "segmentation": {"size": rle["size"], "counts": encode_coco_string(rle["counts"])}})
        data = {"image": {"image_id": n, "file_name": dst.name, "width": im.width, "height": im.height,
                          "source_image_id": im.image_id}, "annotations": anns}
        (d / (stem + ".json")).write_text(json.dumps(data), encoding="utf-8")
        counts[split] += 1
    (out_dir / "classes.json").write_text(json.dumps(manifest.class_names), encoding="utf-8")
    return counts


def import_sam2(folder: Path, class_names: Optional[list] = None) -> tuple:
    """Read SA-1B style folders (also the per-image JSON written by File → Export → SAM 2)."""
    folder = Path(folder)
    names = class_names
    if names is None and (folder / "classes.json").exists():
        from ...safety import load_json
        names = load_json(folder / "classes.json")
    classes = ClassTable(names or [])
    report = ImportReport()
    manifest = DatasetManifest(name=folder.name)
    for img_path in find_images(folder):
        js = img_path.with_suffix(".json")
        try:
            rec = new_record(img_path)
        except Exception as e:
            report.skipped_images += 1
            report.warn(f"{img_path.name}: unreadable ({e})")
            continue
        for part in reversed(img_path.relative_to(folder).parts[:-1]):
            if part.lower() in ("train", "val", "valid", "test"):
                rec.split = "val" if part.lower() == "valid" else part.lower()
                break
        if js.exists():
            from ...safety import load_json
            data = load_json(js, limit=512 * 1024 * 1024)
            for a in data.get("annotations", []):
                seg = a.get("segmentation") or {}
                if not seg.get("counts"):
                    report.skipped_instances += 1
                    continue
                cid = int(a.get("category_id", 0) or 0)
                while cid >= len(classes.classes):
                    classes.index(f"class_{len(classes.classes)}")
                m = rle_decode(seg)
                inst = mask_instance(m, cid, rec.image_id, a.get("id"), report, f"{js.name}#{a.get('id')}")
                if inst:
                    rec.instances.append(inst)
                    report.instances += 1
        manifest.images.append(rec)
        report.images += 1
    if not classes.classes:
        classes.index("object")
    return finish(manifest, classes), report
