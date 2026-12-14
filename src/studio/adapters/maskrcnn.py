"""
torchvision Mask R-CNN: an instance-segmentation alternative to YOLO-seg.

Licence: torchvision code and its COCO weights are BSD-3-Clause, so models
trained with it carry no AGPL obligations (unlike Ultralytics YOLO).
Slower than YOLO, often more accurate on few, well-separated objects and on
fine mask boundaries.

Training reads the dataset version's manifest directly (polygons become
masks; box-only labels are left out or used as box masks). One checkpoint
file holds the weights, the class names and the variant.
"""
from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from ..params import BOOL, CHOICE, FLOAT, INT, Param, ParamSchema
from .base import Capabilities, ExportFormat, ModelAdapter, ModelVariant, TrainResult

METRICS = ["train_loss", "val_loss", "mask_mAP50", "mask_mAP50_95", "mAP50"]

VARIANTS = {
    "maskrcnn_resnet50_fpn_v2": ("Mask R-CNN ResNet-50 FPN v2", 46.4, True),
    "maskrcnn_resnet50_fpn": ("Mask R-CNN ResNet-50 FPN", 44.4, False),
}


def _params() -> List[Param]:
    return [
        Param("epochs", "Epochs", INT, 30, "Passes over the training set.", "general", False, 1, 1000),
        Param("batch", "Batch size", INT, 2, "Images per batch (Mask R-CNN is memory hungry).", "general", False,
              1, 64),
        Param("imgsz", "Longest side", INT, 1024, "Images are resized so the longest side is at most this.",
              "general", False, 256, 4096, step=32, unit="px"),
        Param("lr0", "Learning rate", FLOAT, 0.005, "SGD learning rate.", "optimization", False, 1e-6, 1.0,
              decimals=6),
        Param("momentum", "Momentum", FLOAT, 0.9, "", "optimization", True, 0.0, 0.999),
        Param("weight_decay", "Weight decay", FLOAT, 0.0001, "", "optimization", True, 0.0, 0.1, decimals=6),
        Param("warmup_iters", "Warm-up iterations", INT, 200, "Linear LR warm-up.", "optimization", True, 0, 10000),
        Param("scheduler", "LR schedule", CHOICE, "cosine", "", "optimization", True, choices=["cosine", "step"]),
        Param("hflip", "Horizontal flips", BOOL, True, "Randomly mirror training images.", "augmentation", True),
        Param("box_policy", "Box-only labels", CHOICE, "skip", "Mask R-CNN learns masks: box-only labels are left "
              "out (skip) or used as rectangular masks (as_mask, lossy).", "general", True,
              choices=["skip", "as_mask"]),
        Param("trainable_layers", "Trainable backbone layers", INT, 3, "0 = frozen backbone, 5 = all layers.",
              "general", True, 0, 5),
        Param("seed", "Random seed", INT, 0, "", "general", True, 0, 2 ** 31 - 1),
        Param("patience", "Early stopping patience", INT, 10, "Stop after this many epochs without a better "
              "validation mask mAP (0 = never).", "general", True, 0, 1000),
        Param("workers", "Data loader workers", INT, 0, "", "general", True, 0, 32),
    ]


def _build_model(variant: str, num_classes: int, start: str = "coco", trainable_layers: int = 3):
    """
    torchvision model with heads for num_classes (+ background).
    start: "coco" (COCO-trained weights, downloaded once), "imagenet" (backbone
    only) or "none" (no download: weights come from a checkpoint).
    """
    import torchvision
    from torchvision.models.detection import faster_rcnn, mask_rcnn
    builder = getattr(torchvision.models.detection, variant)
    model = builder(weights="DEFAULT" if start == "coco" else None,
                    weights_backbone="DEFAULT" if start == "imagenet" else None,
                    trainable_backbone_layers=trainable_layers if start != "none" else 5)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = faster_rcnn.FastRCNNPredictor(in_features, num_classes + 1)
    in_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = mask_rcnn.MaskRCNNPredictor(in_mask, 256, num_classes + 1)
    return model


def _device(device: str):
    import torch
    if device and device != "cpu" and torch.cuda.is_available():
        return torch.device("cuda:0" if device in ("cuda", "0", "gpu") else
                            f"cuda:{device}" if str(device).isdigit() else device)
    return torch.device("cpu")


class _Dataset:
    """Manifest images -> (image tensor, target) at most `imgsz` on the longest side."""

    def __init__(self, images, root, imgsz: int, box_policy: str, train: bool, hflip: bool):
        self.images = [im for im in images if self._usable(im, box_policy)]
        self.root = root
        self.imgsz = imgsz
        self.box_policy = box_policy
        self.train = train
        self.hflip = hflip

    @staticmethod
    def _usable(im, box_policy):
        return any(inst.polygon or box_policy == "as_mask" for inst in im.instances)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        import cv2
        import torch
        from src.io.image_io import imread
        from ..dataset.masks import bbox_to_mask, polygon_to_mask
        im = self.images[i]
        img = imread(im.resolve_path(self.root))
        if img is None:
            raise OSError(f"Could not read {im.file_name}")
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        img = img[..., :3]
        if img.dtype != np.uint8:
            img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        h, w = img.shape[:2]
        masks, labels = [], []
        for inst in im.instances:
            if inst.polygon:
                m = polygon_to_mask(inst.polygon, h, w)
            elif self.box_policy == "as_mask":
                m = bbox_to_mask(inst.bbox, h, w)
            else:
                continue
            if m.any():
                masks.append(m)
                labels.append(inst.class_index + 1)  # 0 = background
        scale = min(1.0, self.imgsz / max(h, w))
        if scale < 1.0:
            size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
            img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
            masks = [cv2.resize(m, size, interpolation=cv2.INTER_NEAREST) for m in masks]
        flip = self.train and self.hflip and random.random() < 0.5
        if flip:
            img = img[:, ::-1]
            masks = [m[:, ::-1] for m in masks]
        boxes, keep = [], []
        for k, m in enumerate(masks):
            ys, xs = np.nonzero(m)
            if len(xs) == 0:
                continue
            boxes.append([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
            keep.append(k)
        rgb = np.ascontiguousarray(img[..., ::-1])
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor([labels[k] for k in keep], dtype=torch.int64),
            "masks": torch.from_numpy(np.stack([np.ascontiguousarray(masks[k]) for k in keep])
                                      if keep else np.zeros((0,) + img.shape[:2], np.uint8)),
        }
        return tensor, target, im, scale


def _collate(batch):
    return tuple(zip(*batch))


class MaskRcnnAdapter(ModelAdapter):
    id = "maskrcnn"
    display_name = "Mask R-CNN (torchvision)"
    license = "BSD-3-Clause"
    license_note = ("torchvision code and COCO weights are BSD-3-Clause: trained models can be used and shipped "
                    "commercially without AGPL obligations.")

    def capabilities(self) -> Capabilities:
        return Capabilities(
            tasks=["segment"],
            task_labels={"segment": "Instance segmentation (masks)"},
            label_kinds={"segment": ["polygon", "obb"]},
            aug_label_types={"segment": []},
            class_aware=True, prompt_conditioned=False, supports_resume=False, supports_multi_gpu=False,
            supports_scratch=False, supports_hpo=True,
            metrics={"segment": METRICS}, primary_metric={"segment": "mask_mAP50_95"},
            description="Two-stage instance segmentation (torchvision Mask R-CNN). Permissive licence; slower "
                        "than YOLO, strong on fine mask boundaries.",
        )

    def variants(self, task: str) -> List[ModelVariant]:
        return [ModelVariant(id=k, label=label, weights=k, size="l", params_m=pm, family="Mask R-CNN",
                             recommended=rec) for k, (label, pm, rec) in VARIANTS.items()]

    def param_schema(self, task: str) -> ParamSchema:
        return ParamSchema(_params()).for_task(task)

    def export_formats(self, task: str) -> List[ExportFormat]:
        return [ExportFormat("pt", "PyTorch checkpoint (.pt)", ".pt"),
                ExportFormat("torchscript", "TorchScript", ".torchscript")]

    # -- training -------------------------------------------------------------------
    def train(self, ctx) -> TrainResult:
        import torch
        from ..dataset import DatasetStore
        exp = ctx.experiment
        p = dict(ctx.params)
        random.seed(p.get("seed", 0))
        torch.manual_seed(p.get("seed", 0))
        manifest = DatasetStore(ctx.ws).load_manifest(exp["dataset_version_id"])
        names = manifest.class_names
        root = ctx.ws.root
        train_images = manifest.split_images("train")
        val_images = manifest.split_images("val") or train_images
        policy = p.get("box_policy", "skip")
        train_ds = _Dataset(train_images, root, p["imgsz"], policy, True, p.get("hflip", True))
        val_ds = _Dataset(val_images, root, p["imgsz"], policy, False, False)
        if not len(train_ds):
            raise ValueError("No training image has polygon labels (Mask R-CNN learns masks)")
        ctx.log(f"Mask R-CNN: {len(train_ds)} training / {len(val_ds)} validation image(s), classes {names}")

        device = _device(ctx.device)
        start = exp.get("pretrained") or ""
        custom = start not in ("", "official", "scratch")
        model = _build_model(exp["model_variant"], len(names),
                             "none" if custom else "imagenet" if start == "scratch" else "coco",
                             p.get("trainable_layers", 3))
        if custom:
            state = torch.load(exp["pretrained"], map_location="cpu", weights_only=False)
            model.load_state_dict(state["model"], strict=False)
            ctx.log(f"Starting from {exp['pretrained']}")
        model.to(device)
        loader = torch.utils.data.DataLoader(train_ds, batch_size=p["batch"], shuffle=True,
                                             num_workers=p.get("workers", 0), collate_fn=_collate)
        params = [q for q in model.parameters() if q.requires_grad]
        opt = torch.optim.SGD(params, lr=p["lr0"], momentum=p.get("momentum", 0.9),
                              weight_decay=p.get("weight_decay", 1e-4))
        epochs = p["epochs"]
        total_iters = max(1, epochs * len(loader))
        warmup = p.get("warmup_iters", 200)

        def lr_at(it):
            if it < warmup:
                return p["lr0"] * (0.001 + 0.999 * it / max(1, warmup))
            if p.get("scheduler", "cosine") == "cosine":
                return p["lr0"] * 0.5 * (1 + math.cos(math.pi * it / total_iters))
            return p["lr0"] * (0.1 ** (it * 3 // total_iters))

        weights_dir = Path(ctx.run_dir) / "weights"
        weights_dir.mkdir(parents=True, exist_ok=True)
        best_path, last_path = weights_dir / "best.pt", weights_dir / "last.pt"
        best, best_epoch, stale, it = -1.0, 0, 0, 0
        final: Dict[str, Any] = {}
        for epoch in range(1, epochs + 1):
            model.train()
            t0 = time.time()
            losses = []
            for b, (images, targets, _, _) in enumerate(loader):
                if ctx.should_stop():
                    break
                for group in opt.param_groups:
                    group["lr"] = lr_at(it)
                images = [x.to(device) for x in images]
                targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
                loss_dict = model(images, targets)
                loss = sum(loss_dict.values())
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Loss became {loss.item()} at epoch {epoch}; lower the learning rate")
                opt.zero_grad()
                loss.backward()
                opt.step()
                losses.append(float(loss))
                it += 1
                ctx.progress((epoch - 1 + (b + 1) / len(loader)) / epochs, epoch, epochs,
                             f"epoch {epoch}/{epochs}, batch {b + 1}/{len(loader)}, loss {np.mean(losses):.3f}")
            if ctx.should_stop() and not losses:
                break
            metrics = {"train_loss": float(np.mean(losses)) if losses else float("nan"),
                       "lr": lr_at(it), "epoch_time_s": time.time() - t0}
            metrics.update(self._validate(model, val_ds, device, len(names)))
            ctx.report_epoch(epoch, metrics)
            state = {"model": model.state_dict(), "classes": names, "variant": exp["model_variant"],
                     "imgsz": p["imgsz"], "epoch": epoch, "metrics": metrics}
            torch.save(state, last_path)
            score = metrics.get("mask_mAP50_95", 0.0)
            score = -1.0 if score != score else score  # NaN
            if score > best:
                best, best_epoch, stale = score, epoch, 0
                torch.save(state, best_path)
                final = dict(metrics)
            else:
                stale += 1
            ctx.set_checkpoints(str(best_path), str(last_path))
            if p.get("patience") and stale >= p["patience"]:
                ctx.log(f"Early stop: no better validation mask mAP for {stale} epochs")
                break
            if ctx.should_stop():
                break
        final["best_epoch"] = float(best_epoch)
        stopped = ctx.should_stop()
        return TrainResult(status="stopped" if stopped else "completed",
                           best_checkpoint=str(best_path) if best_path.exists() else "",
                           last_checkpoint=str(last_path) if last_path.exists() else "",
                           final_metrics=final, message="Stopped by user" if stopped else "")

    def _validate(self, model, dataset, device, num_classes: int) -> Dict[str, float]:
        """Validation loss (train-mode forward without gradients) and COCO mask/box mAP."""
        import torch
        from ..evaluation.metrics import Det, GT, ImageEval, coco_ap
        evals, val_losses = [], []
        for i in range(len(dataset)):
            image, target, im, _ = dataset[i]
            with torch.no_grad():
                model.train()
                losses = model([image.to(device)], [{k: v.to(device) for k, v in target.items()}])
                val_losses.append(float(sum(losses.values())))
                model.eval()
                out = model([image.to(device)])[0]
            gts = [GT(int(lbl) - 1, _xywh(box), float(m.sum()), m.numpy().astype(bool))
                   for box, lbl, m in zip(target["boxes"].tolist(), target["labels"].tolist(), target["masks"])]
            masks = (out["masks"][:, 0] > 0.5).cpu().numpy()
            dets = [Det(int(lbl) - 1, _xywh(box), float(s), float(m.sum()), m)
                    for box, lbl, s, m in zip(out["boxes"].tolist(), out["labels"].tolist(),
                                              out["scores"].tolist(), masks)]
            evals.append(ImageEval(im.image_id, gts, dets))
        model.train()
        seg = coco_ap(evals, num_classes, use_masks=True)
        det = coco_ap(evals, num_classes, use_masks=False)
        return {"val_loss": float(np.mean(val_losses)) if val_losses else float("nan"),
                "mask_mAP50": seg["mAP50"], "mask_mAP50_95": seg["mAP50_95"], "mAP50": det["mAP50"]}

    # -- evaluation / inference -----------------------------------------------------------
    def evaluate(self, ws, model, version_id, split, options, out_dir, progress=None):
        from ..evaluation.service import evaluate_class_aware
        return evaluate_class_aware(self, ws, model, version_id, split, options, out_dir, progress)

    def load_predictor(self, model, options):
        return MaskRcnnPredictor(model["checkpoint_path"] if isinstance(model, dict) else model, options)

    def classes_of_checkpoint(self, path: str) -> List[str]:
        import torch
        try:
            return list(torch.load(path, map_location="cpu", weights_only=False).get("classes", []))
        except Exception:
            return []

    def export(self, model, fmt, options, out_dir: Path) -> Dict[str, Any]:
        import torch
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        checkpoint = model["checkpoint_path"]
        if fmt == "pt":
            target = out_dir / Path(checkpoint).name
            target.write_bytes(Path(checkpoint).read_bytes())
            return {"path": str(target)}
        if fmt == "torchscript":
            predictor = MaskRcnnPredictor(checkpoint, {"device": "cpu"})
            scripted = torch.jit.script(predictor.model)
            target = out_dir / (Path(checkpoint).stem + ".torchscript")
            scripted.save(str(target))
            (out_dir / "classes.json").write_text(json.dumps(predictor.class_list), encoding="utf-8")
            return {"path": str(target)}
        raise NotImplementedError(f"{self.display_name} has no export to {fmt}")


def _xywh(box):
    x0, y0, x1, y1 = box
    return (x0, y0, x1 - x0, y1 - y0)


class MaskRcnnPredictor:
    """Returns the app's prediction dicts (pixel coordinates of the original image)."""

    def __init__(self, checkpoint: str, options: Dict[str, Any]):
        import torch
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.class_list = list(state["classes"])
        self.names = dict(enumerate(self.class_list))
        self.imgsz = int(state.get("imgsz", 1024))
        self.options = options
        self.device = _device(options.get("device", "cpu"))
        self.model = _build_model(state.get("variant", "maskrcnn_resnet50_fpn_v2"), len(self.class_list), "none")
        self.model.load_state_dict(state["model"])
        self.model.to(self.device).eval()

    def predict(self, image, conf: Optional[float] = None, return_masks: bool = False, max_det: Optional[int] = None,
                **_ignored) -> List[Dict[str, Any]]:
        import cv2
        import torch
        from src.io.image_io import imread
        from ..dataset.masks import mask_to_polygon
        img = imread(image) if isinstance(image, (str, Path)) else image
        if img is None:
            return []
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        img = img[..., :3]
        if img.dtype != np.uint8:
            img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        h, w = img.shape[:2]
        scale = min(1.0, self.imgsz / max(h, w))
        small = cv2.resize(img, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA) \
            if scale < 1.0 else img
        tensor = torch.from_numpy(np.ascontiguousarray(small[..., ::-1])).permute(2, 0, 1).float() / 255.0
        with torch.no_grad():
            out = self.model([tensor.to(self.device)])[0]
        threshold = conf if conf is not None else self.options.get("conf", 0.25)
        limit = max_det or self.options.get("max_det", 300)
        results = []
        for box, label, score, mask in zip(out["boxes"].tolist(), out["labels"].tolist(), out["scores"].tolist(),
                                           out["masks"][:, 0].cpu().numpy()):
            if score < threshold or len(results) >= limit:
                continue
            m = (mask > 0.5).astype(np.uint8)
            if scale < 1.0:
                m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
            x0, y0, x1, y1 = (v / scale for v in box)
            cls = int(label) - 1
            d = {"class_id": cls, "class_name": self.names.get(cls, str(cls)), "confidence": float(score),
                 "bbox": (x0, y0, x1 - x0, y1 - y0), "shape": "bbox", "mask_area": None}
            ring, rep = mask_to_polygon(m, epsilon=1.0)
            if len(ring) >= 3:
                d.update(shape="polygon", points=ring, mask_area=int(rep.mask_pixels))
            if return_masks:
                d["mask"] = m
            results.append(d)
        return results
