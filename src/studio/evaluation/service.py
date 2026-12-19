"""
Evaluation runs.

evaluate_class_aware(): run a class-aware model (YOLO / RT-DETR) over one
split of a frozen dataset version, compute COCO-style box (and mask) metrics
with our evaluator, add Ultralytics' own validator numbers for reference, and
store per-image predictions so the error viewer can show ground truth vs
prediction, false positives and misses.

Model classes are mapped to dataset classes by name, so a model can be
evaluated on any dataset (e.g. a newly imported annotated set); classes the
dataset doesn't have are reported and their detections dropped.

Pose models are also scored on their keypoints: OKS-based keypoint AP (the
COCO keypoint protocol), and mean pixel error / PCK per landmark.

The independent test split is only ever used here (evaluation), never for
training, early stopping or hyperparameter search.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from ..db import new_id
from ..dataset.manifest import DatasetManifest, KIND_POLYGON, KIND_OBB, KIND_KEYPOINTS
from ..dataset.masks import polygon_to_mask
from .metrics import GT, Det, ImageEval, coco_ap, operating_point, f1_curve, semantic_scores, keypoint_errors


def split_images(manifest: DatasetManifest, split: str):
    if split == "all":
        return list(manifest.images)
    return [im for im in manifest.images if im.split == split]


def ground_truth(im, use_masks: bool, use_kps: bool = False) -> List[GT]:
    out = []
    for inst in im.instances:
        if use_kps:
            # A pose model is trained on keypoint instances only: other shapes aren't its ground truth
            if inst.kind != KIND_KEYPOINTS:
                continue
            kps = np.asarray(inst.keypoints or [], float).reshape(-1, 3)
            out.append(GT(inst.class_index, tuple(inst.bbox), float(inst.bbox[2] * inst.bbox[3]), None,
                          inst.instance_id, kps=kps))
            continue
        mask = None
        if use_masks:
            if inst.kind in (KIND_POLYGON, KIND_OBB) and inst.polygon:
                mask = polygon_to_mask(inst.polygon, im.height, im.width).astype(bool)
            else:
                continue  # box-only labels have no mask ground truth
        area = float(mask.sum()) if mask is not None else float(inst.bbox[2] * inst.bbox[3])
        out.append(GT(inst.class_index, tuple(inst.bbox), area, mask, inst.instance_id))
    return out


def class_mapping(model_names: Dict[int, str], manifest: DatasetManifest) -> tuple:
    by_name = {c.name.lower(): c.index for c in manifest.classes}
    mapping = {}
    unmatched = []
    for k, n in model_names.items():
        idx = by_name.get(str(n).lower())
        if idx is None:
            unmatched.append(str(n))
        else:
            mapping[int(k)] = idx
    return mapping, unmatched


def evaluate_class_aware(adapter, ws, model: Dict[str, Any], version_id: str, split: str,
                         options: Dict[str, Any], out_dir: Path, progress=None) -> Dict[str, Any]:
    from ..dataset import DatasetStore
    manifest = DatasetStore(ws).load_manifest(version_id)
    images = split_images(manifest, split)
    if not images:
        raise ValueError(f"The '{split}' split of this dataset version is empty")
    use_masks = model["task"] == "segment"
    use_kps = model["task"] == "pose"
    opts = dict(options)
    opts["conf"] = float(options.get("eval_conf", 0.001))  # low threshold for AP, as COCO / Ultralytics do

    def phase(frac, msg):
        if progress:
            progress(frac, msg, phase=True)

    phase(0.0, f"Loading model; {len(images)} image(s) in the '{split}' split")
    predictor = adapter.load_predictor(model, opts)
    phase(0.0, "Predicting")
    mapping, unmatched = class_mapping(predictor.names, manifest)
    n_cls = len(manifest.classes)
    evals: List[ImageEval] = []
    records = []
    t_total = 0.0
    shapes = {}
    for i, im in enumerate(images):
        path = im.resolve_path(ws.root)
        t0 = time.perf_counter()
        preds = predictor.predict(path, conf=opts["conf"], return_masks=use_masks)
        t_total += time.perf_counter() - t0
        shapes[im.image_id] = (im.height, im.width)
        ev = ImageEval(im.image_id, ground_truth(im, use_masks, use_kps))
        rec_preds = []
        for p in preds:
            c = mapping.get(int(p["class_id"]))
            if c is None:
                continue
            mask = None
            if use_masks:
                mask = p.get("mask")
                if mask is None:
                    continue
                mask = mask.astype(bool)
                if mask.shape != (im.height, im.width):
                    import cv2
                    mask = cv2.resize(mask.astype(np.uint8), (im.width, im.height),
                                      interpolation=cv2.INTER_NEAREST).astype(bool)
            area = float(mask.sum()) if mask is not None else float(p["bbox"][2] * p["bbox"][3])
            kps = None
            if use_kps and p.get("keypoints_xy") is not None:
                kps = np.asarray(p["keypoints_xy"], float).reshape(len(p["keypoints_xy"]), -1)
            ev.dets.append(Det(c, tuple(p["bbox"]), float(p["confidence"]), area, mask, kps=kps))
            rec_preds.append({"class_index": c, "confidence": float(p["confidence"]),
                              "bbox": [float(v) for v in p["bbox"]], "points": p.get("points"),
                              "keypoints": p.get("keypoints")})
        evals.append(ev)
        records.append({"image_id": im.image_id, "file_name": im.file_name, "path": path,
                        "project_index": im.project_index, "predictions": rec_preds})
        if progress:
            # predictions are most of the work; metric computation and the official check get the rest
            progress(0.8 * (i + 1) / len(images), f"Predicting: {i + 1}/{len(images)} images")

    phase(0.8, f"Predicted {len(images)} image(s); computing COCO metrics")
    conf = float(options.get("conf", 0.25))
    metrics: Dict[str, Any] = {"split": split, "images": len(images), "num_classes": n_cls,
                               "class_names": manifest.class_names, "unmatched_model_classes": unmatched,
                               "latency_ms": 1000 * t_total / max(1, len(images))}
    box = coco_ap(evals, n_cls, use_masks=False) if not use_masks else None
    if use_masks:
        # boxes from masks' predictions are still useful: evaluate boxes too
        box_evals = [ImageEval(e.image_id, [GT(g.cls, g.box, g.box[2] * g.box[3], None, g.id) for g in e.gts],
                               [Det(d.cls, d.box, d.score, d.box[2] * d.box[3]) for d in e.dets]) for e in evals]
        box = coco_ap(box_evals, n_cls)
        mask = coco_ap(evals, n_cls, use_masks=True)
        metrics.update({"mask_" + k: v for k, v in mask.items() if k != "pr_curves"})
        metrics["mask_pr_curves"] = mask["pr_curves"]
        for a in ("small", "medium", "large"):
            metrics[f"mask_mAP50_95_{a}"] = coco_ap(evals, n_cls, use_masks=True, area=a)["mAP50_95"]
        metrics.update(semantic_scores(evals, n_cls, conf, lambda iid: shapes[iid]))
    metrics.update({k: v for k, v in box.items() if k != "pr_curves"})
    metrics["pr_curves"] = box["pr_curves"]
    size_evals = box_evals if use_masks else evals
    for a in ("small", "medium", "large"):
        metrics[f"mAP50_95_{a}"] = coco_ap(size_evals, n_cls, area=a)["mAP50_95"]
    if use_kps:
        kp = coco_ap(evals, n_cls, use_kps=True)
        metrics.update({"kp_" + k: v for k, v in kp.items() if k != "pr_curves"})
        metrics["kp_pr_curves"] = kp["pr_curves"]
        metrics.update(keypoint_errors(evals, conf))
        metrics["keypoint_names"] = {c.index: list(c.keypoint_names) for c in manifest.classes if c.keypoint_names}
    op = operating_point(evals, n_cls, conf, 0.5, use_masks)
    metrics["operating_point"] = {k: v for k, v in op.items() if k != "errors"}
    metrics.update({"precision": op["precision"], "recall": op["recall"], "f1": op["f1"]})
    metrics["f1_curve"] = f1_curve(evals, n_cls, use_masks)
    metrics["best_conf"] = metrics["f1_curve"]["best_conf"]
    if options.get("official", True):
        phase(0.9, "Running Ultralytics val for comparison")
        try:
            metrics["official"] = adapter.official_val(ws, model, version_id, split if split != "all" else "val",
                                                       options)
        except Exception as e:
            metrics["official_error"] = str(e)

    phase(0.97, "Saving results")
    out_dir.mkdir(parents=True, exist_ok=True)
    by_id = {r["image_id"]: r for r in records}
    for err in op["errors"]:
        r = by_id.get(err["image_id"])
        if r is not None:
            r["errors"] = err
    from ..db import json_safe
    (out_dir / "details.json").write_text(json.dumps(json_safe({
        "kind": "class_aware", "use_masks": use_masks, "conf": conf, "class_names": manifest.class_names,
        "images": records}), default=_json_default), encoding="utf-8")
    return metrics


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def run_evaluation_job(ctx) -> Dict[str, Any]:
    from ..adapters import get_adapter
    from ..registry import ModelRegistry
    p = ctx.payload
    reg = ModelRegistry(ctx.ws)
    model = reg.get(p["model_id"])
    if model is None:
        raise KeyError(f"Model {p['model_id']} not found")
    reg.require_trusted(model)
    adapter = get_adapter(model["adapter"])
    eval_id = new_id("ev_")
    out_dir = ctx.ws.root / "evaluations" / eval_id
    options = dict(p.get("options") or {})
    options.setdefault("device", ctx.device)

    split = p.get("split", "val")
    ctx.log(f"Evaluating {model['name']} v{model['version']} ({model['task']}) on the '{split}' split")
    last_logged = [-1]

    def progress(frac, msg, phase=False):
        # phase changes are always written; per-item progress is logged every 10 %
        step = int(frac * 10)
        if phase or step > last_logged[0]:
            ctx.log(msg)
            last_logged[0] = step
        ctx.progress(frac, message=msg, force=phase)
        ctx.check_stop()

    metrics = adapter.evaluate(ctx.ws, model, p["version_id"], p.get("split", "val"), options, out_dir, progress)
    row = dict(id=eval_id, model_id=model["id"], dataset_version_id=p["version_id"], split=p.get("split", "val"),
               kind=metrics.get("kind", "class_aware"), created_at=time.time(), metrics_json=metrics,
               params_json=options, details_path=str(out_dir / "details.json"))
    ctx.db.insert("evaluations", row)
    summary_keys = ("mAP50", "mAP50_95", "mask_mAP50", "mask_mAP50_95", "kp_mAP50", "kp_mAP50_95",
                    "kp_mean_error_px", "kp_pck0.1", "precision", "recall", "f1", "mean_iou",
                    "mean_dice", "iou_1pt", "iou_box", "dice_box")
    if p.get("update_model_metrics", True):
        current = dict(model.get("metrics") or {})
        split_name = p.get("split", "val")
        for k in summary_keys:
            if k in metrics and isinstance(metrics[k], (int, float)):
                current[f"{split_name}/{k}"] = metrics[k]
        reg.update(model["id"], metrics_json=current)
    ctx.log("Done: " + ", ".join(f"{k}={metrics[k]:.4f}" for k in summary_keys
                                  if isinstance(metrics.get(k), (int, float))))
    return {"evaluation_id": eval_id, "summary": {k: metrics.get(k) for k in summary_keys if k in metrics}}


def load_details(evaluation: Dict[str, Any]) -> Dict[str, Any]:
    path = evaluation.get("details_path")
    if not path or not Path(path).exists():
        return {}
    return json.loads(Path(path).read_text(encoding="utf-8"))


def list_evaluations(ws, model_id: Optional[str] = None) -> List[Dict[str, Any]]:
    if model_id:
        return ws.db.query("SELECT * FROM evaluations WHERE model_id = ? ORDER BY created_at DESC", (model_id,))
    return ws.db.query("SELECT e.*, m.name AS model_name, m.version AS model_version FROM evaluations e "
                       "LEFT JOIN models m ON m.id = e.model_id ORDER BY e.created_at DESC")
