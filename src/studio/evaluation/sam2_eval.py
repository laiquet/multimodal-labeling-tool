"""
SAM 2 evaluation: reproducible prompt protocols.

This is *prompt-assisted* segmentation evaluation: every prompt is derived
from the ground-truth mask, so the numbers say how well the model segments an
object once a user points at it — not how well it finds objects on its own
(SAM 2 is not an automatic detector, and no automatic-segmentation metric is
reported here).

Protocols (deterministic, so pretrained vs fine-tuned are comparable):
- "1 point":  one positive click at the interior point farthest from the
              mask boundary (SAM paper / RITM "center" click);
- "box":      the tight ground-truth box;
- "k clicks": start with the 1-point click, then add up to K-1 corrective
              clicks, each at the centre of the largest error region
              (positive in a miss, negative in a false area), feeding the
              previous low-res mask logits back as a mask prompt
              (official sample_one_point_from_error_center semantics).
              Reports IoU after each click and NoC@85 / NoC@90 (clicks
              needed to reach that IoU; K+1 when never reached).
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from src.io.image_io import imread as _imread  # unicode-safe, EXIF orientation applied
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def center_point(mask: np.ndarray) -> Tuple[float, float]:
    """Interior point with the largest distance to the boundary (x, y in pixel-centre coordinates)."""
    import cv2
    m = np.pad(mask.astype(np.uint8), 1)
    dist = cv2.distanceTransform(m, cv2.DIST_L2, 5)[1:-1, 1:-1]
    y, x = np.unravel_index(int(np.argmax(dist)), dist.shape)
    return float(x) + 0.5, float(y) + 0.5


def box_of(mask: np.ndarray) -> Tuple[float, float, float, float]:
    ys, xs = np.nonzero(mask)
    return float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)


def next_click(gt: np.ndarray, pred: np.ndarray) -> Optional[Tuple[float, float, int]]:
    """Centre of the largest error region: (x, y, label) — label 1 for a miss, 0 for a false area."""
    import cv2
    fn = np.logical_and(gt, ~pred).astype(np.uint8)
    fp = np.logical_and(~gt, pred).astype(np.uint8)
    d_fn = cv2.distanceTransform(np.pad(fn, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    d_fp = cv2.distanceTransform(np.pad(fp, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    if d_fn.max() == 0 and d_fp.max() == 0:
        return None
    if d_fn.max() >= d_fp.max():
        y, x = np.unravel_index(int(np.argmax(d_fn)), d_fn.shape)
        return float(x) + 0.5, float(y) + 0.5, 1
    y, x = np.unravel_index(int(np.argmax(d_fp)), d_fp.shape)
    return float(x) + 0.5, float(y) + 0.5, 0


def evaluate_sam2(ws, model: Dict[str, Any], version_id: str, split: str, options: Dict[str, Any],
                  out_dir: Path, progress=None) -> Dict[str, Any]:
    import cv2
    from ..adapters import get_adapter
    from ..dataset import DatasetStore
    from ..dataset.manifest import KIND_POLYGON, KIND_OBB
    from ..dataset.masks import polygon_to_mask, mask_iou, mask_dice, mask_to_polygon
    from .metrics import boundary_iou
    from .service import split_images

    manifest = DatasetStore(ws).load_manifest(version_id)
    images = split_images(manifest, split)
    max_clicks = int(options.get("max_clicks", 5))
    max_instances = int(options.get("max_instances", 2000))
    if progress:
        progress(0.0, f"Loading SAM 2 model; {len(images)} image(s) in the '{split}' split", phase=True)
    predictor = get_adapter("sam2").load_predictor(model, options)
    if progress:
        progress(0.0, f"Prompting objects with up to {max_clicks} click(s) and a box each", phase=True)
    per_click: List[List[float]] = [[] for _ in range(max_clicks)]
    box_iou_l, box_dice_l, pt_dice_l, b_iou_l = [], [], [], []
    noc85, noc90 = [], []
    per_class: Dict[int, List[float]] = {}
    records = []
    t_total, n_calls, seen = 0.0, 0, 0
    total = sum(len(im.instances) for im in images)
    for im in images:
        insts = [i for i in im.instances if i.kind in (KIND_POLYGON, KIND_OBB) and i.polygon]
        if not insts or seen >= max_instances:
            continue
        path = im.resolve_path(ws.root)
        img = cv2.cvtColor(_imread(path), cv2.COLOR_BGR2RGB)
        rec = {"image_id": im.image_id, "file_name": im.file_name, "path": path, "project_index": im.project_index,
               "instances": []}
        for inst in insts:
            if seen >= max_instances:
                break
            gt = polygon_to_mask(inst.polygon, im.height, im.width).astype(bool)
            if gt.sum() < 4:
                continue
            seen += 1
            # Box protocol
            t0 = time.perf_counter()
            masks, scores, _ = predictor.predict_masks(img, box=box_of(gt), multimask=False)
            t_total += time.perf_counter() - t0
            n_calls += 1
            bm = masks[0]
            b_iou = mask_iou(bm, gt)
            box_iou_l.append(b_iou)
            box_dice_l.append(mask_dice(bm, gt))
            # Click protocol
            pts, lbls, logits = [], [], None
            ious = []
            x, y = center_point(gt)
            click = (x, y, 1)
            pred_mask = None
            for k in range(max_clicks):
                if click is None:
                    ious.append(ious[-1])
                    continue
                pts.append(click[:2])
                lbls.append(click[2])
                t0 = time.perf_counter()
                masks, scores, lo = predictor.predict_masks(img, points=pts, labels=lbls, mask_input=logits,
                                                            multimask=(k == 0))
                t_total += time.perf_counter() - t0
                n_calls += 1
                j = int(np.argmax(scores))
                pred_mask = masks[j]
                logits = lo[j:j + 1]
                iou = mask_iou(pred_mask, gt)
                ious.append(iou)
                if k == 0:
                    first_mask = pred_mask
                    pt_dice_l.append(mask_dice(pred_mask, gt))
                    b_iou_l.append(boundary_iou(pred_mask, gt))
                click = next_click(gt, pred_mask)
            for k, v in enumerate(ious):
                per_click[k].append(v)
            noc85.append(next((k + 1 for k, v in enumerate(ious) if v >= 0.85), max_clicks + 1))
            noc90.append(next((k + 1 for k, v in enumerate(ious) if v >= 0.90), max_clicks + 1))
            per_class.setdefault(inst.class_index, []).append(ious[0])
            ring, _ = mask_to_polygon(first_mask.astype(np.uint8), epsilon=1.0)  # 1-click result for the viewer
            rec["instances"].append({"instance_id": inst.instance_id, "class_index": inst.class_index,
                                     "iou_1pt": ious[0], "iou_box": b_iou, "iou_clicks": ious,
                                     "points": ring})
        records.append(rec)
        if progress:
            progress(0.95 * min(1.0, seen / max(1, min(total, max_instances))), f"Prompting: {seen} objects")
    if progress:
        progress(0.95, f"Evaluated {seen} object(s); computing metrics and saving", phase=True)
    if seen == 0:
        raise ValueError(f"No mask annotations in the '{split}' split to evaluate SAM 2 on")
    names = manifest.class_names
    metrics: Dict[str, Any] = {
        "kind": "sam2_prompt", "split": split, "instances": seen, "protocol": "prompt-assisted (GT-derived prompts)",
        "iou_1pt": float(np.mean(per_click[0])), "dice_1pt": float(np.mean(pt_dice_l)),
        "iou_box": float(np.mean(box_iou_l)), "dice_box": float(np.mean(box_dice_l)),
        "boundary_iou_1pt": float(np.mean(b_iou_l)),
        "iou_vs_clicks": [float(np.mean(v)) for v in per_click],
        "noc85": float(np.mean(noc85)), "noc90": float(np.mean(noc90)), "max_clicks": max_clicks,
        "per_class_iou_1pt": {names[c] if c < len(names) else str(c): float(np.mean(v)) for c, v in per_class.items()},
        "latency_ms": 1000 * t_total / max(1, n_calls),
        "class_names": names,
    }
    metrics["mean_iou"] = (metrics["iou_1pt"] + metrics["iou_box"]) / 2
    metrics["mean_dice"] = (metrics["dice_1pt"] + metrics["dice_box"]) / 2
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "details.json").write_text(json.dumps({"kind": "sam2_prompt", "class_names": names,
                                                      "images": records}, default=float), encoding="utf-8")
    return metrics
