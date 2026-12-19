"""
Model registry.

Every trained checkpoint is copied into <workspace>/models/<id>/ (so deleting
a run never breaks a registered model) with its lineage: experiment, dataset
version, metrics, classes, origin (pretrained baseline / fine-tuned /
scratch-trained / imported), licence and the pre/post-processing it needs.
Models with the same name form versions (1, 2, ...).

Status: staged -> active (used for AI-assisted annotation) -> archived.
Deleting requires confirm=True and removes the copied files.

Imported checkpoints: SAM 2 checkpoints are loaded weights-only (no code can
run). Ultralytics .pt files are full pickles; importing one records it as
untrusted until the user confirms they trust its source, and untrusted models
are never loaded.
"""
from __future__ import annotations

import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from .db import new_id
from .safety import sha256_file, safe_filename

STATUSES = ("staged", "active", "archived")
ORIGINS = ("pretrained", "fine-tuned", "scratch", "imported")


class UntrustedModelError(RuntimeError):
    pass


class ModelRegistry:
    def __init__(self, workspace):
        self.ws = workspace
        self.db = workspace.db

    def list(self, include_archived: bool = True, task: Optional[str] = None,
             adapter: Optional[str] = None) -> List[Dict[str, Any]]:
        sql = "SELECT * FROM models WHERE 1=1"
        args: list = []
        if not include_archived:
            sql += " AND status != 'archived'"
        if task:
            sql += " AND task = ?"
            args.append(task)
        if adapter:
            sql += " AND adapter = ?"
            args.append(adapter)
        return self.db.query(sql + " ORDER BY created_at DESC", args)

    def get(self, model_id: str) -> Optional[Dict[str, Any]]:
        return self.db.get("models", model_id)

    def _next_version(self, name: str) -> int:
        rows = self.db.query("SELECT MAX(version) AS v FROM models WHERE name = ?", (name,))
        return int(rows[0]["v"] or 0) + 1 if rows else 1

    def _store(self, model_id: str, checkpoint: str) -> Path:
        src = Path(checkpoint)
        dst_dir = self.ws.root / "models" / model_id
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / (safe_filename(src.stem) + src.suffix)
        shutil.copy2(src, dst)
        return dst

    def register(self, name: str, adapter: str, task: str, checkpoint: str, architecture: str = "",
                 origin: str = "fine-tuned", experiment_id: Optional[str] = None,
                 dataset_version_id: Optional[str] = None, metrics: Optional[Dict[str, Any]] = None,
                 classes: Optional[List[str]] = None, trusted: bool = True, notes: str = "",
                 copy: bool = True) -> Dict[str, Any]:
        from .adapters import get_adapter
        if origin not in ORIGINS:
            raise ValueError(f"origin must be one of {ORIGINS}")
        ad = get_adapter(adapter)
        model_id = new_id("mdl_")
        path = self._store(model_id, checkpoint) if copy else Path(checkpoint)
        row = dict(
            id=model_id, name=name, version=self._next_version(name), adapter=adapter, task=task,
            architecture=architecture, origin=origin, checkpoint_path=str(path), sha256=sha256_file(path),
            size_bytes=path.stat().st_size, experiment_id=experiment_id, dataset_version_id=dataset_version_id,
            metrics_json=metrics or {}, classes_json=classes or [], status="staged",
            license=ad.license, preprocessing_json=preprocessing_info(adapter, task),
            trusted=int(bool(trusted)), notes=notes, created_at=time.time(),
        )
        self.db.insert("models", row)
        return self.get(model_id)

    def register_from_experiment(self, exp: Dict[str, Any], checkpoint: str,
                                 metrics: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        from .dataset import DatasetStore
        classes: List[str] = []
        if exp.get("dataset_version_id"):
            v = DatasetStore(self.ws).get_version(exp["dataset_version_id"])
            if v:
                classes = [c["name"] for c in (v.get("classes") or [])]
        origin = "scratch" if exp.get("pretrained") == "scratch" else "fine-tuned"
        return self.register(name=exp["name"], adapter=exp["adapter"], task=exp["task"], checkpoint=checkpoint,
                             architecture=exp.get("model_variant", ""), origin=origin, experiment_id=exp["id"],
                             dataset_version_id=exp.get("dataset_version_id"), metrics=metrics or {},
                             classes=classes, trusted=True)

    def import_checkpoint(self, path: str, adapter: str, task: str, name: str = "", architecture: str = "",
                          trusted: bool = False, origin: str = "imported") -> Dict[str, Any]:
        """Register an external checkpoint. Weights-only loadable files are trusted automatically."""
        from .safety import is_weights_only_loadable
        safe = is_weights_only_loadable(path)
        model = self.register(name=name or Path(path).stem, adapter=adapter, task=task, checkpoint=path,
                              architecture=architecture, origin=origin, trusted=trusted or safe,
                              notes="" if (trusted or safe) else "Untrusted pickle checkpoint: confirm its source "
                                                                 "before loading.")
        if model["trusted"]:
            try:
                from .adapters import get_adapter
                classes = get_adapter(adapter).classes_of_checkpoint(model["checkpoint_path"])
                if classes:
                    self.db.update("models", model["id"], {"classes_json": classes})
            except Exception:
                pass
        return self.get(model["id"])

    def register_pretrained(self, adapter: str, task: str, variant_id: str) -> Dict[str, Any]:
        """A pretrained baseline (e.g. SAM 2.1 tiny) so it can be evaluated and compared."""
        from .adapters import get_adapter
        ad = get_adapter(adapter)
        v = next(v for v in ad.variants(task) if v.id == variant_id)
        if adapter in ("yolo", "rtdetr"):
            from .adapters.yolo import ensure_weights
            path = ensure_weights(v.weights, self.ws.weights_dir)
        elif adapter != "sam2":
            raise ValueError(f"{ad.display_name} has no ready-to-use pretrained baseline: its models are trained "
                             "on your dataset's own keypoints")
        else:
            from .adapters.sam2 import ensure_sam2_weights
            path = ensure_sam2_weights(v.weights, self.ws.weights_dir)
        existing = self.db.query("SELECT * FROM models WHERE origin = 'pretrained' AND architecture = ? AND task = ?",
                                 (variant_id, task))
        if existing:
            return existing[0]
        return self.register(name=f"{v.label} (pretrained)", adapter=adapter, task=task, checkpoint=path,
                             architecture=variant_id, origin="pretrained", trusted=True, copy=False)

    def set_trusted(self, model_id: str, trusted: bool = True):
        self.db.update("models", model_id, {"trusted": int(trusted),
                                            "notes": "" if trusted else "Untrusted pickle checkpoint"})

    def require_trusted(self, model: Dict[str, Any]):
        if not model.get("trusted"):
            raise UntrustedModelError(f"Model '{model['name']}' is an untrusted pickle checkpoint. Mark it trusted "
                                      "in the Model Registry only if you trust where it came from.")

    def set_status(self, model_id: str, status: str):
        if status not in STATUSES:
            raise ValueError(f"status must be one of {STATUSES}")
        self.db.update("models", model_id, {"status": status})

    def activate(self, model_id: str):
        """Mark as the active model for its task (others of the same adapter/task go back to staged)."""
        m = self.get(model_id)
        if m is None:
            raise KeyError(model_id)
        self.require_trusted(m)
        self.db.execute("UPDATE models SET status = 'staged' WHERE status = 'active' AND adapter = ? AND task = ?",
                        (m["adapter"], m["task"]))
        self.set_status(model_id, "active")

    def active_model(self, adapter: str, task: str) -> Optional[Dict[str, Any]]:
        rows = self.db.query("SELECT * FROM models WHERE status = 'active' AND adapter = ? AND task = ?",
                             (adapter, task))
        return rows[0] if rows else None

    def update(self, model_id: str, **values):
        allowed = {"name", "notes", "license", "metrics_json", "classes_json"}
        self.db.update("models", model_id, {k: v for k, v in values.items() if k in allowed})

    def delete(self, model_id: str, confirm: bool = False):
        if not confirm:
            raise PermissionError("Deleting a model needs confirmation")
        m = self.get(model_id)
        if m is None:
            return
        own_dir = self.ws.root / "models" / model_id
        if own_dir.exists():
            shutil.rmtree(own_dir)
        self.db.execute("DELETE FROM models WHERE id = ?", (model_id,))

    def compare(self, model_ids: List[str]) -> Dict[str, Any]:
        rows = [self.get(i) for i in model_ids]
        rows = [r for r in rows if r]
        keys = sorted({k for r in rows for k in (r.get("metrics") or {})})
        return {"models": [{"id": r["id"], "name": r["name"], "version": r["version"], "origin": r["origin"],
                            "architecture": r["architecture"], "size_mb": round(r["size_bytes"] / 2 ** 20, 1),
                            "metrics": r.get("metrics") or {}} for r in rows], "metric_keys": keys}

    def evaluations(self, model_id: str) -> List[Dict[str, Any]]:
        return self.db.query("SELECT * FROM evaluations WHERE model_id = ? ORDER BY created_at DESC", (model_id,))


def preprocessing_info(adapter: str, task: str) -> Dict[str, Any]:
    if adapter in ("yolo", "rtdetr"):
        return {
            "input": "RGB image, letterboxed (aspect-preserving resize + grey 114 padding) to imgsz x imgsz",
            "normalisation": "pixel / 255, NCHW float32",
            "output": ("boxes (xyxy), class ids, confidences" + {"segment": ", per-instance mask prototypes",
                                                                  "pose": ", keypoints (x, y, confidence) per instance"
                                                                  }.get(task, "")),
            "postprocessing": "confidence threshold; NMS (YOLO26 / RT-DETR are end-to-end, NMS-free); "
                              "undo letterbox to original image coordinates",
        }
    if adapter == "sam2":
        return {
            "input": "RGB image resized to 1024 x 1024 (no letterbox), ImageNet mean/std normalisation",
            "prompts": "points (x, y, label 1 = positive, 0 = negative), boxes (x0, y0, x1, y1), optional low-res "
                       "mask logits; all in original image pixels",
            "output": "mask logits per prompt (threshold 0), predicted IoU, object score",
            "postprocessing": "upsample masks to the original size, threshold at 0, optional hole filling",
        }
    if adapter == "mmpose":
        return {
            "input": "top-down: each object's box (x padding) cropped and warped to the input size (192x256 or "
                     "256x256), ImageNet mean/std normalisation; the whole image when no detector gives boxes",
            "output": "SimCC x/y distributions per keypoint, decoded to (x, y, score)",
            "postprocessing": "keypoints mapped back to image pixels; keypoints below the keypoint confidence "
                              "are marked not visible",
        }
    if adapter == "deeplabcut":
        return {
            "input": "whole RGB image (DeepLabCut bottom-up, one animal per image), ImageNet normalisation",
            "output": "per-keypoint heatmaps + location refinement, decoded to (x, y, likelihood)",
            "postprocessing": "keypoints below the keypoint confidence (pcutoff) are marked not visible; the box "
                              "is drawn around the visible keypoints",
        }
    if adapter == "maskrcnn":
        return {
            "input": "RGB image scaled down so its longest side is at most imgsz, pixel / 255; torchvision "
                     "then resizes (800-1333) and normalises with ImageNet mean/std",
            "output": "boxes (xyxy), class ids (0 = background), scores, per-instance mask probabilities",
            "postprocessing": "score threshold; masks thresholded at 0.5 and traced into polygons",
        }
    return {}
