"""
Dataset analytics: counts, class distribution and imbalance, resolutions,
box sizes and aspect ratios (COCO small / medium / large buckets), mask
coverage, review status and split distribution. Pure numbers (no plotting),
JSON-serialisable so they can be stored with a dataset version.
"""
from __future__ import annotations

from collections import Counter
from typing import Dict, List

import numpy as np

from .manifest import DatasetManifest, KIND_POLYGON, KIND_OBB, SPLITS

SMALL_AREA = 32 ** 2     # COCO definitions
MEDIUM_AREA = 96 ** 2


def size_bucket(area: float) -> str:
    if area < SMALL_AREA:
        return "small"
    if area < MEDIUM_AREA:
        return "medium"
    return "large"


def _hist(values: List[float], bins: int = 20) -> Dict[str, List[float]]:
    if not values:
        return {"edges": [], "counts": []}
    counts, edges = np.histogram(np.asarray(values, dtype=float), bins=bins)
    return {"edges": [float(e) for e in edges], "counts": [int(c) for c in counts]}


def _describe(values: List[float]) -> Dict[str, float]:
    if not values:
        return {}
    a = np.asarray(values, dtype=float)
    return {"min": float(a.min()), "p25": float(np.percentile(a, 25)), "median": float(np.median(a)),
            "p75": float(np.percentile(a, 75)), "max": float(a.max()), "mean": float(a.mean())}


def compute_analytics(manifest: DatasetManifest) -> Dict:
    n_cls = len(manifest.classes)
    per_class = [0] * n_cls
    per_class_images = [0] * n_cls
    kinds = Counter()
    widths, heights, megapixels = [], [], []
    box_w, box_h, box_area, aspect = [], [], [], []
    rel_area = []
    coverage = []
    buckets = Counter()
    instances_per_image = []
    reviewed = 0
    unlabeled = 0
    excluded = 0
    resolutions = Counter()
    split_counts = {s: {"images": 0, "instances": 0, "per_class": [0] * n_cls} for s in SPLITS}

    for im in manifest.images:
        instances_per_image.append(len(im.instances))
        reviewed += int(im.reviewed)
        excluded += im.excluded_proposals
        if not im.instances:
            unlabeled += 1
        if im.width and im.height:
            widths.append(im.width)
            heights.append(im.height)
            megapixels.append(im.width * im.height / 1e6)
            resolutions[f"{im.width}x{im.height}"] += 1
        seen_classes = set()
        mask_px = 0.0
        for inst in im.instances:
            kinds[inst.kind] += 1
            if 0 <= inst.class_index < n_cls:
                per_class[inst.class_index] += 1
                seen_classes.add(inst.class_index)
            x, y, w, h = inst.bbox
            if w > 0 and h > 0:
                box_w.append(w)
                box_h.append(h)
                box_area.append(w * h)
                aspect.append(w / h)
                buckets[size_bucket(inst.area if inst.area > 0 else w * h)] += 1
                if im.width and im.height:
                    rel_area.append(w * h / (im.width * im.height))
            if inst.kind in (KIND_POLYGON, KIND_OBB):
                mask_px += inst.mask_area if inst.mask_area else inst.area
        for k in seen_classes:
            per_class_images[k] += 1
        if im.width and im.height and any(i.kind in (KIND_POLYGON, KIND_OBB) for i in im.instances):
            coverage.append(min(1.0, mask_px / (im.width * im.height)))
        if im.split in split_counts:
            sc = split_counts[im.split]
            sc["images"] += 1
            sc["instances"] += len(im.instances)
            for inst in im.instances:
                if 0 <= inst.class_index < n_cls:
                    sc["per_class"][inst.class_index] += 1

    nonzero = [c for c in per_class if c > 0]
    imbalance = (max(nonzero) / min(nonzero)) if nonzero else 0.0
    return {
        "num_images": len(manifest.images),
        "num_instances": sum(per_class),
        "num_classes": n_cls,
        "class_names": manifest.class_names,
        "instances_per_class": per_class,
        "images_per_class": per_class_images,
        "imbalance_ratio": float(imbalance),
        "kinds": dict(kinds),
        "reviewed_images": reviewed,
        "background_images": unlabeled,
        "excluded_proposals": excluded,
        "instances_per_image": _describe(instances_per_image),
        "image_width": _describe(widths),
        "image_height": _describe(heights),
        "megapixels": _describe(megapixels),
        "top_resolutions": resolutions.most_common(10),
        "box_width": _describe(box_w),
        "box_height": _describe(box_h),
        "box_area_hist": _hist([float(np.sqrt(a)) for a in box_area]),
        "box_relative_area": _describe(rel_area),
        "aspect_ratio": _describe(aspect),
        "aspect_ratio_hist": _hist([float(np.log2(a)) for a in aspect if a > 0]),
        "size_buckets": dict(buckets),
        "mask_coverage": _describe(coverage),
        "splits": split_counts,
    }
