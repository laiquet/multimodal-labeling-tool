"""
COCO JSON import / export.

Import handles bbox-only annotations, polygon segmentations (several parts are
joined with keyhole bridges into one ring), RLE masks (uncompressed and
compressed, converted to polygons with a measured loss report) and keypoints
(category keypoint names and 1-based skeletons).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from ..manifest import (DatasetManifest, Instance, KIND_BBOX, KIND_POLYGON, KIND_OBB, KIND_KEYPOINTS, SPLITS)
from ..masks import keyhole_merge, rle_decode, polygon_to_mask, mask_iou, rle_encode, encode_coco_string
from .common import ClassTable, ImportReport, new_record, stable_instance_id, mask_instance, finish


def _resolve_image(images_dir: Path, file_name: str) -> Optional[Path]:
    from ...safety import safe_join, UnsafePathError
    try:
        p = safe_join(images_dir, file_name)
    except UnsafePathError:
        return None
    if p.exists():
        return p
    alt = images_dir / Path(file_name).name
    return alt if alt.exists() else None


def import_coco(json_path: Path, images_dir: Optional[Path] = None, split: Optional[str] = None) -> tuple:
    from ...safety import load_json
    json_path = Path(json_path)
    images_dir = Path(images_dir) if images_dir else json_path.parent
    data = load_json(json_path, limit=2 * 1024 ** 3)
    report = ImportReport()
    cats = sorted(data.get("categories", []), key=lambda c: c["id"])
    classes = ClassTable([c["name"] for c in cats])
    cat_index = {c["id"]: i for i, c in enumerate(cats)}
    for i, c in enumerate(cats):
        if c.get("keypoints"):
            classes.classes[i].keypoint_names = list(c["keypoints"])
            classes.classes[i].skeleton = [[a - 1, b - 1] for a, b in c.get("skeleton", [])]
    anns_by_image: Dict[int, list] = {}
    for a in data.get("annotations", []):
        anns_by_image.setdefault(a["image_id"], []).append(a)

    manifest = DatasetManifest(name=json_path.stem)
    for img in data.get("images", []):
        path = _resolve_image(images_dir, img["file_name"])
        if path is None:
            report.skipped_images += 1
            report.warn(f"image not found: {img['file_name']}")
            continue
        try:
            rec = new_record(path)
        except Exception as e:
            report.skipped_images += 1
            report.warn(f"{path.name}: unreadable ({e})")
            continue
        rec.split = split if split in SPLITS else None
        H, W = rec.height, rec.width
        for a in anns_by_image.get(img["id"], []):
            ci = cat_index.get(a.get("category_id"))
            if ci is None:
                report.skipped_instances += 1
                continue
            key = a.get("id")
            seg = a.get("segmentation")
            bbox = [float(v) for v in a.get("bbox", [0, 0, 0, 0])]
            inst = None
            if a.get("keypoints") and classes.classes[ci].keypoint_names:
                k = a["keypoints"]
                kps = [[float(k[j]), float(k[j + 1]), int(k[j + 2])] for j in range(0, len(k), 3)]
                inst = Instance(stable_instance_id(rec.image_id, key), ci, KIND_KEYPOINTS, bbox, keypoints=kps,
                                area=float(a.get("area", bbox[2] * bbox[3])))
            elif isinstance(seg, list) and seg:
                rings = [[[p[j], p[j + 1]] for j in range(0, len(p) - 1, 2)] for p in seg if len(p) >= 6]
                if rings:
                    ring = keyhole_merge(rings) if len(rings) > 1 else rings[0]
                    if len(rings) > 1:
                        src = np.zeros((H, W), np.uint8)
                        for r in rings:
                            src |= polygon_to_mask(r, H, W)
                        iou = mask_iou(src, polygon_to_mask(ring, H, W))
                        report.min_mask_iou = min(report.min_mask_iou, iou)
                    xs = [p[0] for p in ring]
                    ys = [p[1] for p in ring]
                    inst = Instance(stable_instance_id(rec.image_id, key), ci, KIND_POLYGON,
                                    [min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)],
                                    polygon=[list(p) for p in ring], area=float(a.get("area", 0)))
            elif isinstance(seg, dict) and seg.get("counts") is not None:
                mask = rle_decode(seg)
                inst = mask_instance(mask, ci, rec.image_id, key, report, f"{path.name}#{key}")
            if inst is None and bbox[2] > 0 and bbox[3] > 0:
                inst = Instance(stable_instance_id(rec.image_id, key), ci, KIND_BBOX, bbox,
                                area=bbox[2] * bbox[3])
            if inst is None:
                report.skipped_instances += 1
                continue
            if "score" in a:
                inst.confidence = float(a["score"])
            rec.instances.append(inst)
            report.instances += 1
        manifest.images.append(rec)
        report.images += 1
    return finish(manifest, classes), report


def export_coco(manifest: DatasetManifest, out_json: Path, splits=None, image_paths: Optional[Dict[str, str]] = None,
                rle_masks: bool = False) -> Dict:
    """Write COCO JSON. image_paths maps image_id -> file_name to record (default: manifest file name)."""
    wanted = set(splits) if splits else None
    cats = []
    for c in sorted(manifest.classes, key=lambda c: c.index):
        cat = {"id": c.index + 1, "name": c.name, "supercategory": ""}
        if c.keypoint_names:
            cat["keypoints"] = list(c.keypoint_names)
            cat["skeleton"] = [[a + 1, b + 1] for a, b in c.skeleton]
        cats.append(cat)
    images, anns = [], []
    ann_id = 1
    for n, im in enumerate(manifest.images, start=1):
        if wanted is not None and im.split not in wanted:
            continue
        images.append({"id": n, "file_name": (image_paths or {}).get(im.image_id, im.file_name),
                       "width": im.width, "height": im.height})
        for inst in im.instances:
            a = {"id": ann_id, "image_id": n, "category_id": inst.class_index + 1,
                 "bbox": [round(v, 2) for v in inst.bbox], "area": float(inst.area or inst.bbox[2] * inst.bbox[3]),
                 "iscrowd": 0, "attributes": {"instance_id": inst.instance_id}}
            if inst.kind in (KIND_POLYGON, KIND_OBB) and inst.polygon:
                if rle_masks:
                    m = polygon_to_mask(inst.polygon, im.height, im.width)
                    rle = rle_encode(m)
                    a["segmentation"] = {"counts": encode_coco_string(rle["counts"]), "size": rle["size"]}
                else:
                    a["segmentation"] = [[round(v, 2) for p in inst.polygon for v in p]]
            if inst.kind == KIND_KEYPOINTS and inst.keypoints:
                a["keypoints"] = [v for k in inst.keypoints for v in (round(k[0], 2), round(k[1], 2), int(k[2]))]
                a["num_keypoints"] = sum(1 for k in inst.keypoints if k[2] > 0)
            if inst.confidence is not None:
                a["score"] = inst.confidence
            anns.append(a)
            ann_id += 1
    data = {"info": {"description": manifest.name}, "images": images, "annotations": anns, "categories": cats}
    out_json = Path(out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(data), encoding="utf-8")
    return {"images": len(images), "annotations": len(anns)}
