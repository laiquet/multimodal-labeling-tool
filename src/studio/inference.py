"""
Inference: run registered models on images, folders and videos, and turn
predictions into *proposals* in an annotation project.

Predictions imported into a project are always proposals (LabelStatus.PROPOSED,
with model name and confidence as provenance) — they only become ground truth
when a person accepts them in the Annotation Studio.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional

import numpy as np

from .dataset.converters.common import IMAGE_EXTENSIONS

VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v")

_PREDICTOR_CACHE: Dict[tuple, Any] = {}


def load_predictor(ws, model: Dict[str, Any], options: Dict[str, Any], cache: bool = True):
    """Predictor for a registered model (refuses untrusted pickle checkpoints)."""
    from .adapters import get_adapter
    from .registry import ModelRegistry
    ModelRegistry(ws).require_trusted(model)
    key = (model["id"], str(options.get("device", "cpu")))
    if cache and key in _PREDICTOR_CACHE:
        pred = _PREDICTOR_CACHE[key]
        if hasattr(pred, "options"):
            pred.options = dict(options)
        return pred
    pred = get_adapter(model["adapter"]).load_predictor(model, options)
    if cache:
        if len(_PREDICTOR_CACHE) > 4:
            _PREDICTOR_CACHE.clear()
        _PREDICTOR_CACHE[key] = pred
    return pred


def clear_cache():
    _PREDICTOR_CACHE.clear()


def expand_sources(sources: Iterable[str]) -> List[str]:
    """Image files from a mix of files and folders (sorted, no symlinks)."""
    from .safety import iter_files
    out = []
    for s in sources:
        p = Path(s)
        if p.is_dir():
            out.extend(str(f) for f in iter_files(p, IMAGE_EXTENSIONS))
        elif p.suffix.lower() in IMAGE_EXTENSIONS and p.exists():
            out.append(str(p))
    return out


def extract_video_frames(video: str, out_dir: Path, stride: int = 10, max_frames: int = 500) -> List[str]:
    """Save every stride-th frame as PNG (so frames can be predicted, reviewed and annotated)."""
    import cv2
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise IOError(f"Cannot open video {video}")
    out_dir.mkdir(parents=True, exist_ok=True)
    paths, i = [], 0
    stem = Path(video).stem
    while len(paths) < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if i % max(1, stride) == 0:
            p = out_dir / f"{stem}_f{i:06d}.png"
            cv2.imwrite(str(p), frame)
            paths.append(str(p))
        i += 1
    cap.release()
    return paths


def predict_many(predictor, paths: List[str], options: Dict[str, Any],
                 progress: Optional[Callable[[int, int], bool]] = None) -> List[Dict[str, Any]]:
    """Run a class-aware predictor over images. Returns [{path, predictions, latency_ms}]."""
    results = []
    for i, p in enumerate(paths):
        t0 = time.perf_counter()
        preds = predictor.predict(p, conf=options.get("conf"), iou=options.get("iou"),
                                  max_det=options.get("max_det"), classes=options.get("classes"),
                                  imgsz=options.get("imgsz"))
        dt = (time.perf_counter() - t0) * 1000
        for d in preds:
            d.pop("mask", None)
            d.pop("low_res_logits", None)
        results.append({"path": p, "predictions": preds, "latency_ms": dt})
        if progress and progress(i + 1, len(paths)) is False:
            break
    return results


def run_predict_job(ctx) -> Dict[str, Any]:
    """Batch inference job: payload {model_id, sources, options, embed (bool)} -> JSON file of results."""
    from .registry import ModelRegistry
    p = ctx.payload
    model = ModelRegistry(ctx.ws).get(p["model_id"])
    if model is None:
        raise KeyError(p["model_id"])
    options = dict(p.get("options") or {})
    options.setdefault("device", ctx.device)
    predictor = load_predictor(ctx.ws, model, options, cache=False)
    paths = list(p.get("paths") or expand_sources(p.get("sources") or []))

    def prog(done, total):
        ctx.progress(done / max(1, total), message=f"{done}/{total} images")
        return not ctx.should_stop()

    results = predict_many(predictor, paths, options, prog)
    out = {"model_id": model["id"], "model_name": f"{model['name']} v{model['version']}", "results": results}
    if p.get("embed") and hasattr(predictor, "model") and hasattr(predictor.model, "embed"):
        ctx.progress(1.0, message="computing embeddings")
        out["embeddings"] = compute_embeddings(predictor, paths, options)
    out_path = Path(p.get("out_path") or (ctx.run_dir / "predictions.json"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, default=_json), encoding="utf-8")
    return {"out_path": str(out_path), "images": len(results)}


def compute_embeddings(predictor, paths: List[str], options: Dict[str, Any], batch: int = 16) -> Dict[str, List[float]]:
    """Global image embeddings from the model's backbone (Ultralytics model.embed), L2-normalised."""
    from .adapters.yolo import resolve_device
    emb = {}
    for i in range(0, len(paths), batch):
        chunk = paths[i:i + batch]
        vecs = predictor.model.embed(chunk, imgsz=options.get("imgsz", 640),
                                     device=resolve_device(options.get("device", "cpu")), verbose=False)
        for p, v in zip(chunk, vecs):
            a = v.detach().float().cpu().numpy().ravel()
            n = np.linalg.norm(a)
            emb[p] = (a / n if n > 0 else a).tolist()
    return emb


def _json(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def predictions_to_proposals(project, image_index: int, predictions: List[Dict[str, Any]], model_name: str,
                             class_map: Optional[Callable[[Dict[str, Any]], tuple]] = None) -> int:
    """
    Add predictions to a project image as PROPOSED annotations (headless use;
    the GUI uses its own undoable path). class_map(pred) -> (class_id, name, color);
    default maps by class name and creates missing classes.
    """
    from ..models import (PolygonAnnotation, BBoxAnnotation, AnnotationSource, LabelStatus, ClassDefinition,
                          KeypointAnnotation, Keypoint)
    image = project.images[image_index]

    def default_map(p):
        cls = project.get_class_by_name(p["class_name"])
        if cls is None:
            new_id = max((c.id for c in project.classes), default=-1) + 1
            cls = ClassDefinition(new_id, p["class_name"])
            project.classes.append(cls)
        return cls.id, cls.name, cls.color

    added = 0
    for p in predictions:
        cid, cname, color = (class_map or default_map)(p)
        fields = dict(class_id=cid, class_name=cname, color=color, source=AnnotationSource.YOLO,
                      label_status=LabelStatus.PROPOSED, confidence=p.get("confidence"), model_name=model_name,
                      mask_area=p.get("mask_area"))
        if p.get("shape") == "polygon" and p.get("points"):
            ann = PolygonAnnotation(points=[tuple(pt) for pt in p["points"]], **fields)
        elif p.get("shape") == "keypoints" and p.get("keypoints"):
            x, y, w, h = p["bbox"]
            ann = KeypointAnnotation(x=x, y=y, width=w, height=h, auto_box=False,
                                     keypoints=[Keypoint(float(k[0]), float(k[1]), int(k[2])) for k in p["keypoints"]],
                                     **fields)
        else:
            x, y, w, h = p["bbox"]
            ann = BBoxAnnotation(x=x, y=y, width=w, height=h, **fields)
        image.add_annotation(ann)
        added += 1
    return added
