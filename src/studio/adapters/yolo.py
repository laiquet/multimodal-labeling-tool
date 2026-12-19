"""
Ultralytics YOLO adapter: object detection, instance segmentation and pose
(keypoint) estimation, plus RT-DETR detection through the same engine.

Verified against ultralytics 8.4.x (cfg/default.yaml): YOLO26 is the current
generation and the default; YOLO11 and YOLOv8 checkpoints remain supported.
Pretrained weights are looked up in the app's weights/ folder first and
downloaded from the official Ultralytics release assets when missing (needs
internet once; afterwards training works offline).

Licence: Ultralytics YOLO code and weights are AGPL-3.0 (an Enterprise
licence is required for closed-source commercial use / redistribution).
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..params import Param, ParamSchema, INT, FLOAT, BOOL, CHOICE
from .base import Capabilities, ExportFormat, ModelAdapter, ModelVariant, TrainResult

SIZES = (("n", "Nano"), ("s", "Small"), ("m", "Medium"), ("l", "Large"), ("x", "Extra-large"))
PARAMS_M = {  # official parameter counts (millions), detect / segment
    "yolo26": {"n": (2.4, 2.7), "s": (9.5, 10.4), "m": (20.4, 23.6), "l": (24.8, 28.0), "x": (55.7, 62.8)},
    "yolo11": {"n": (2.6, 2.9), "s": (9.4, 10.1), "m": (20.1, 22.4), "l": (25.3, 27.6), "x": (56.9, 62.1)},
    "yolov8": {"n": (3.2, 3.4), "s": (11.2, 11.8), "m": (25.9, 27.3), "l": (43.7, 46.0), "x": (68.2, 71.8)},
}
FAMILY_LABEL = {"yolo26": "YOLO26", "yolo11": "YOLO11", "yolov8": "YOLOv8"}
POSE_PARAMS_M = {  # official pose model parameter counts (millions) where published
    "yolo11": {"n": 2.9, "s": 9.9, "m": 20.9, "l": 26.2, "x": 58.8},
    "yolov8": {"n": 3.3, "s": 11.6, "m": 26.4, "l": 44.4, "x": 69.4},
}
TASK_SUFFIX = {"detect": "", "segment": "-seg", "pose": "-pose"}

DET_METRICS = ["precision", "recall", "f1", "mAP50", "mAP50_95"]
SEG_METRICS = DET_METRICS + ["mask_precision", "mask_recall", "mask_f1", "mask_mAP50", "mask_mAP50_95"]
POSE_METRICS = DET_METRICS + ["pose_precision", "pose_recall", "pose_f1", "pose_mAP50", "pose_mAP50_95"]


def _p(*a, **k) -> Param:
    return Param(*a, **k)


def _yolo_params(task: str) -> List[Param]:
    win = sys.platform == "win32"
    seg = ["segment"]
    return [
        # General --------------------------------------------------------------
        _p("epochs", "Epochs", INT, 100, "Passes over the training set.", "general", False, 1, 10000),
        _p("batch", "Batch size", INT, 16, "Images per batch. -1 = automatic estimate from free GPU memory "
           "(~60%).", "general", False, -1, 1024, compat="-1 (auto) needs a CUDA GPU."),
        _p("batch_fraction", "Auto-batch memory fraction", FLOAT, None, "Instead of a batch size, use this "
           "fraction of GPU memory (0.1-0.95). Overrides Batch size.", "general", True, 0.1, 0.95, nullable=True),
        _p("imgsz", "Image size", INT, 640, "Training resolution (square, multiple of 32).", "general", False,
           32, 4096, step=32, unit="px"),
        _p("multi_scale", "Multi-scale range", FLOAT, 0.0, "Randomly vary the training size by this fraction "
           "of imgsz each batch (0 = off).", "general", True, 0.0, 0.5),
        _p("seed", "Random seed", INT, 0, "Seed for weight init, shuffling and augmentation.", "general", True,
           0, 2 ** 31 - 1),
        _p("deterministic", "Deterministic", BOOL, True, "Deterministic algorithms (reproducible, may be slower).",
           "general", True),
        _p("workers", "Data loader workers", INT, 2 if win else 8, "Parallel processes loading images.",
           "general", True, 0, 64),
        _p("nbs", "Nominal batch (gradient accumulation)", INT, 64, "Gradients are accumulated over "
           "round(nbs / batch) batches before each optimizer step.", "general", True, 1, 1024),
        _p("amp", "Precision", CHOICE, "fp16", "Mixed precision speeds up training and saves memory.",
           "general", True, choices=["fp16", "bf16", "fp32"],
           choice_labels=["Mixed FP16 (AMP)", "Mixed BF16", "Full FP32"]),
        _p("cache", "Cache images", CHOICE, "off", "Cache decoded images in RAM or on disk for speed.",
           "general", True, choices=["off", "ram", "disk"]),
        _p("save_period", "Checkpoint every N epochs", INT, -1, "Extra checkpoints (-1 = only last/best).",
           "general", True, -1, 10000),
        _p("patience", "Early stopping patience", INT, 50, "Stop after this many epochs without improvement "
           "(0 = never).", "general", False, 0, 10000),
        _p("time", "Time limit", FLOAT, None, "Maximum training time in hours (overrides epochs).", "general", True,
           0.01, 1000, nullable=True, unit="h"),
        _p("freeze", "Freeze first N layers", INT, None, "Freeze the first N model layers (e.g. 10 = backbone) "
           "for transfer learning.", "general", True, 0, 100, nullable=True),
        _p("rect", "Rectangular batches", BOOL, False, "Minimal padding batches (disables shuffle, mosaic).",
           "general", True),
        _p("close_mosaic", "Disable mosaic for last N epochs", INT, 10, "", "general", True, 0, 10000),
        _p("fraction", "Dataset fraction", FLOAT, 1.0, "Train on this fraction of the training images.", "general",
           True, 0.01, 1.0),
        _p("single_cls", "Single class", BOOL, False, "Treat every class as one class.", "general", True),
        _p("box_policy", "Box-only images", CHOICE, "skip_image",
           "Segmentation needs masks. Images whose labels are only boxes are left out (skip_image) or the boxes "
           "are used as rectangular masks (as_polygon, lossy).", "general", True,
           choices=["skip_image", "as_polygon"], tasks=seg),
        # Optimization -----------------------------------------------------------
        _p("optimizer", "Optimizer", CHOICE, "auto", "auto picks SGD / MuSGD / AdamW from dataset size and "
           "iterations.", "optimization", False,
           choices=["auto", "SGD", "MuSGD", "Adam", "Adamax", "AdamW", "NAdam", "RAdam", "RMSProp"]),
        _p("lr0", "Initial learning rate", FLOAT, 0.01, "SGD ~1e-2, Adam/AdamW ~1e-3. Ignored when optimizer=auto.",
           "optimization", True, 1e-7, 1.0, decimals=6),
        _p("lrf", "Final LR fraction", FLOAT, 0.01, "Final LR = lr0 * lrf.", "optimization", True, 1e-4, 1.0),
        _p("momentum", "Momentum / Adam beta1", FLOAT, 0.937, "SGD momentum, or beta1 for Adam-type optimizers "
           "(beta2 is fixed at 0.999 by Ultralytics).", "optimization", True, 0.0, 0.999),
        _p("weight_decay", "Weight decay", FLOAT, 0.0005, "L2 regularisation.", "optimization", True, 0.0, 0.1,
           decimals=6),
        _p("scheduler", "LR schedule", CHOICE, "linear", "Linear decay or cosine annealing to lr0*lrf.",
           "optimization", True, choices=["linear", "cosine"]),
        _p("warmup_epochs", "Warm-up epochs", FLOAT, 3.0, "", "optimization", True, 0.0, 100.0),
        _p("warmup_momentum", "Warm-up momentum", FLOAT, 0.8, "", "optimization", True, 0.0, 0.999),
        _p("warmup_bias_lr", "Warm-up bias LR", FLOAT, 0.1, "", "optimization", True, 0.0, 1.0),
        # Loss -------------------------------------------------------------------
        _p("box", "Box loss gain", FLOAT, 7.5, "Weight of the box regression loss.", "loss", True, 0.0, 100.0),
        _p("cls", "Classification loss gain", FLOAT, 0.5, "", "loss", True, 0.0, 100.0),
        _p("dfl", "DFL / L1 box loss gain", FLOAT, 1.5, "Distribution focal loss (L1 on DFL-free YOLO26).", "loss",
           True, 0.0, 100.0),
        _p("cls_pw", "Class weighting power", FLOAT, 0.0, "Class-imbalance weighting: 0 = none, 1 = full inverse "
           "frequency.", "loss", True, 0.0, 1.0),
        _p("overlap_mask", "Overlapping masks", BOOL, True, "Merge instance masks into one mask during training.",
           "loss", True, tasks=seg),
        _p("mask_ratio", "Mask downsample ratio", INT, 4, "Training mask resolution = imgsz / ratio.", "loss", True,
           1, 16, tasks=seg),
        _p("pose", "Keypoint loss gain", FLOAT, 12.0, "Weight of the keypoint location loss.", "loss", True,
           0.0, 100.0, tasks=["pose"]),
        _p("kobj", "Keypoint visibility loss gain", FLOAT, 1.0, "Weight of the keypoint objectness (is it "
           "visible?) loss.", "loss", True, 0.0, 100.0, tasks=["pose"]),
        _p("rle", "RLE keypoint loss gain", FLOAT, 1.0, "Residual log-likelihood loss gain (YOLO26 pose heads).",
           "loss", True, 0.0, 100.0, tasks=["pose"]),
    ]


def _native_aug_params(task: str) -> List[Param]:
    seg = ["segment"]
    g = "augment_native"
    return [
        _p("hsv_h", "HSV hue", FLOAT, 0.015, "Hue jitter (fraction).", g, False, 0.0, 1.0),
        _p("hsv_s", "HSV saturation", FLOAT, 0.7, "", g, False, 0.0, 1.0),
        _p("hsv_v", "HSV value", FLOAT, 0.4, "", g, False, 0.0, 1.0),
        _p("degrees", "Rotation (deg)", FLOAT, 0.0, "", g, False, 0.0, 180.0),
        _p("translate", "Translation (fraction)", FLOAT, 0.1, "", g, False, 0.0, 0.9),
        _p("scale", "Scale gain", FLOAT, 0.5, "", g, False, 0.0, 0.9),
        _p("shear", "Shear (deg)", FLOAT, 0.0, "", g, False, 0.0, 45.0),
        _p("perspective", "Perspective", FLOAT, 0.0, "0-0.001 typical.", g, True, 0.0, 0.001, decimals=6),
        _p("flipud", "Vertical flip prob.", FLOAT, 0.0, "", g, False, 0.0, 1.0),
        _p("fliplr", "Horizontal flip prob.", FLOAT, 0.5, "", g, False, 0.0, 1.0),
        _p("bgr", "RGB/BGR swap prob.", FLOAT, 0.0, "", g, True, 0.0, 1.0),
        _p("mosaic", "Mosaic prob.", FLOAT, 1.0, "Combine 4 training images.", g, False, 0.0, 1.0),
        _p("mixup", "MixUp prob.", FLOAT, 0.0, "Blend two images and their labels.", g, False, 0.0, 1.0),
        _p("cutmix", "CutMix prob.", FLOAT, 0.0, "Paste a region of another image with its labels.", g, False,
           0.0, 1.0),
        _p("copy_paste", "Copy-Paste fraction", FLOAT, 0.0, "Copy object instances between images (masks).", g,
           False, 0.0, 1.0, tasks=seg),
        _p("copy_paste_mode", "Copy-Paste mode", CHOICE, "flip", "", g, True, choices=["flip", "mixup"], tasks=seg),
    ]


def resolve_device(device: str):
    d = str(device or "cpu").strip().lower()
    if d in ("cpu", "mps"):
        return d
    parts = [p for p in d.split(",") if p.strip()]
    if len(parts) > 1:
        return [int(p) for p in parts]
    return int(parts[0]) if parts and parts[0].isdigit() else d


def ensure_weights(name_or_path: str, weights_dir: Path) -> str:
    """Local path of pretrained weights: an existing path, weights/<name>, or an official download into weights/."""
    p = Path(name_or_path)
    if p.exists():
        return str(p)
    local = weights_dir / p.name
    if local.exists():
        return str(local)
    if p.suffix in (".yaml", ".yml"):
        return p.name  # architecture definition bundled with ultralytics
    from ultralytics.utils.downloads import attempt_download_asset
    weights_dir.mkdir(parents=True, exist_ok=True)
    got = attempt_download_asset(str(local))
    if not Path(got).exists():
        raise FileNotFoundError(f"Could not find or download {p.name}. Put it into {weights_dir} for offline use.")
    return str(got)


class YoloAdapter(ModelAdapter):
    id = "yolo"
    display_name = "Ultralytics YOLO"
    license = "AGPL-3.0"
    license_note = ("Ultralytics YOLO (code and weights) is AGPL-3.0. Commercial closed-source use or "
                    "redistribution needs an Ultralytics Enterprise licence.")
    model_class = "YOLO"
    families = ("yolo26", "yolo11", "yolov8")

    def capabilities(self) -> Capabilities:
        return Capabilities(
            tasks=["detect", "segment", "pose"],
            task_labels={"detect": "Object detection (boxes)", "segment": "Instance segmentation (masks)",
                         "pose": "Pose estimation (keypoints / landmarks)"},
            label_kinds={"detect": ["bbox", "polygon", "obb", "keypoints"], "segment": ["polygon", "obb"],
                         "pose": ["keypoints"]},
            aug_label_types={"detect": ["bbox"], "segment": ["bbox", "mask"], "pose": ["bbox", "keypoints"]},
            class_aware=True, prompt_conditioned=False, supports_resume=True, supports_multi_gpu=True,
            supports_scratch=True, supports_hpo=True,
            metrics={"detect": DET_METRICS, "segment": SEG_METRICS, "pose": POSE_METRICS},
            primary_metric={"detect": "mAP50_95", "segment": "mask_mAP50_95", "pose": "pose_mAP50_95"},
            description="Real-time class-aware detection, instance segmentation and pose estimation (Ultralytics).",
        )

    def variants(self, task: str) -> List[ModelVariant]:
        out = []
        suffix = TASK_SUFFIX[task]
        for fam in self.families:
            for size, label in SIZES:
                stem = f"{fam}{size}{suffix}"
                pm = (POSE_PARAMS_M.get(fam, {}).get(size, 0.0) if task == "pose"
                      else PARAMS_M[fam][size][0 if task == "detect" else 1])
                arch = f"{fam}{size}{suffix}.yaml"  # Ultralytics picks the scale from the name
                out.append(ModelVariant(id=stem, label=f"{FAMILY_LABEL[fam]} {label}", weights=f"{stem}.pt",
                                        config=arch, size=size, params_m=pm, family=FAMILY_LABEL[fam],
                                        recommended=(fam == "yolo26" and size == "n")))
        return out

    def variant(self, task: str, variant_id: str) -> ModelVariant:
        for v in self.variants(task):
            if v.id == variant_id:
                return v
        raise KeyError(f"Unknown {self.display_name} variant {variant_id} for {task}")

    def param_schema(self, task: str) -> ParamSchema:
        return ParamSchema(_yolo_params(task)).for_task(task)

    def native_aug_schema(self, task: str) -> ParamSchema:
        return ParamSchema(_native_aug_params(task)).for_task(task)

    def export_formats(self, task: str) -> List[ExportFormat]:
        return [
            ExportFormat("pt", "PyTorch (.pt)", ".pt"),
            ExportFormat("torchscript", "TorchScript", ".torchscript", supports_dynamic=True, supports_half=True),
            ExportFormat("onnx", "ONNX", ".onnx", ("onnx",), supports_half=True, supports_dynamic=True,
                         supports_opset=True),
            ExportFormat("openvino", "OpenVINO", "_openvino_model", ("openvino",), supports_half=True,
                         supports_int8=True, supports_dynamic=True),
            ExportFormat("engine", "TensorRT", ".engine", ("tensorrt",), supports_half=True, supports_int8=True,
                         supports_dynamic=True, platform_note="Needs an NVIDIA GPU and the TensorRT package."),
            ExportFormat("coreml", "Core ML", ".mlpackage", ("coremltools",), supports_half=True, supports_int8=True,
                         platform_note="Core ML export runs on macOS and Linux."),
            ExportFormat("tflite", "TensorFlow Lite", ".tflite", ("tensorflow",), supports_half=True,
                         supports_int8=True, platform_note="Needs TensorFlow."),
        ]

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def _resolve_start(self, ws, task: str, variant_id: str, pretrained: str) -> tuple:
        """(model source, origin) — origin: pretrained | scratch | custom."""
        if pretrained == "scratch":
            return self.variant(task, variant_id).config, "scratch"
        if pretrained and pretrained not in ("", "official"):
            if not Path(pretrained).exists():
                raise FileNotFoundError(f"Starting checkpoint not found: {pretrained}")
            return pretrained, "custom"
        return ensure_weights(self.variant(task, variant_id).weights, ws.weights_dir), "pretrained"

    def build_train_args(self, ctx, data_yaml: str) -> Dict[str, Any]:
        params = dict(ctx.params)
        native = dict((ctx.augment or {}).get("native") or {})
        args: Dict[str, Any] = {}
        passthrough = ("epochs", "imgsz", "multi_scale", "seed", "deterministic", "workers", "nbs", "save_period",
                       "patience", "rect", "close_mosaic", "fraction", "single_cls", "optimizer", "lr0", "lrf",
                       "momentum", "weight_decay", "warmup_epochs", "warmup_momentum", "warmup_bias_lr", "box",
                       "cls", "dfl", "cls_pw", "overlap_mask", "mask_ratio", "pose", "kobj", "rle")
        for k in passthrough:
            if k in params and params[k] is not None:
                args[k] = params[k]
        args["batch"] = params["batch_fraction"] if params.get("batch_fraction") else params.get("batch", 16)
        args["amp"] = {"fp16": True, "bf16": "bf16", "fp32": False}[params.get("amp", "fp16")]
        args["cache"] = {"off": False, "ram": "ram", "disk": "disk"}[params.get("cache", "off")]
        args["cos_lr"] = params.get("scheduler") == "cosine"
        if params.get("time"):
            args["time"] = params["time"]
        if params.get("freeze") is not None:
            args["freeze"] = params["freeze"]
        nat_schema = self.native_aug_schema(ctx.task)
        nat_clean, errs = nat_schema.validate(native)
        if errs:
            raise ValueError("Native augmentation: " + "; ".join(errs))
        args.update(nat_clean)
        if ctx.device == "cpu" and args["amp"]:
            args["amp"] = False
        args.update(data=data_yaml, device=resolve_device(ctx.device), project=str(ctx.run_dir), name="train",
                    exist_ok=True, plots=True, verbose=True, val=True)
        return args

    def train(self, ctx) -> TrainResult:
        from ultralytics import YOLO, RTDETR
        from ..augment import build_transforms
        from ..dataset.converters.yolo import ensure_materialized
        exp = ctx.experiment
        task = exp["task"]
        weights_dir = ctx.run_dir / "train" / "weights"
        last = weights_dir / "last.pt"
        cls = RTDETR if self.model_class == "RTDETR" else YOLO

        resumable = weights_dir / "resume.pt"
        if ctx.resume:
            # Ultralytics strips the optimizer from last.pt whenever a run ends (also on a graceful stop), so
            # the full per-epoch copy resume.pt is used. Pass data/save_dir/augmentations explicitly: otherwise
            # Ultralytics substitutes its default dataset and a new save directory.
            src = resumable if resumable.exists() else last
            if not src.exists() or not _has_optimizer(src):
                raise FileNotFoundError("No resumable checkpoint (with optimizer state) in this run; duplicate the "
                                        "experiment and start from its best.pt instead")
            ctx.log(f"Resuming from {src}")
            prev = json.loads((ctx.run_dir / "train_args.json").read_text(encoding="utf-8")) \
                if (ctx.run_dir / "train_args.json").exists() else {}
            data = prev.get("data") or ensure_materialized(ctx.ws, exp["dataset_version_id"], task,
                                                           ctx.params.get("box_policy", "skip_image")).data_yaml
            model = cls(str(src))
            train_args = {"resume": str(src), "data": data, "device": resolve_device(ctx.device),
                          "save_dir": str(ctx.run_dir / "train")}
            aug = build_transforms(ctx.augment or {}, imgsz=int(ctx.params.get("imgsz", 640)))
            if aug:
                train_args["augmentations"] = aug
        else:
            rep = ensure_materialized(ctx.ws, exp["dataset_version_id"], task,
                                      ctx.params.get("box_policy", "skip_image"))
            for w in rep.warnings[:20]:
                ctx.log("dataset: " + w)
            ctx.log(f"Dataset {rep.data_yaml}: {rep.counts}")
            source, origin = self._resolve_start(ctx.ws, task, exp["model_variant"], exp.get("pretrained", ""))
            ctx.log(f"Model source: {source} ({origin})")
            model = cls(source)  # for "scratch" the source is the architecture yaml (random init)
            train_args = self.build_train_args(ctx, rep.data_yaml)
            if origin == "scratch":
                train_args["pretrained"] = False
            aug = build_transforms(ctx.augment or {}, imgsz=int(train_args.get("imgsz", 640)))
            if aug:
                train_args["augmentations"] = aug
                ctx.log("Albumentations: " + ", ".join(type(t).__name__ for t in aug))
            (ctx.run_dir / "train_args.json").write_text(
                json.dumps({k: (v if k != "augmentations" else [type(t).__name__ for t in v])
                            for k, v in train_args.items()}, indent=2, default=str), encoding="utf-8")

        state = {"t_batch": time.time(), "imgs": 0, "throughput": 0.0, "epoch_start": time.time()}

        def on_train_epoch_start(trainer):
            state["epoch_start"] = time.time()
            state["imgs"] = 0
            state["t_batch"] = time.time()
            if ctx.should_stop():
                trainer.stop = True

        def on_train_batch_end(trainer):
            bs = int(getattr(trainer, "batch_size", 0) or 0)
            state["imgs"] += bs
            dt = time.time() - state["epoch_start"]
            if dt > 0:
                state["throughput"] = state["imgs"] / dt
            nb = max(1, len(trainer.train_loader))
            i = getattr(trainer, "_studio_batch", 0) + 1
            trainer._studio_batch = i
            total = max(1, trainer.epochs)
            frac = (trainer.epoch + min(1.0, (i % nb or nb) / nb)) / total
            ctx.progress(frac, trainer.epoch + 1, total,
                         f"epoch {trainer.epoch + 1}/{total}, batch {(i - 1) % nb + 1}/{nb}, "
                         f"{state['throughput']:.1f} img/s")
            if ctx.should_stop():
                trainer.stop = True  # Ultralytics validates, saves best/last and runs the final eval

        def on_train_epoch_end(trainer):
            state["train_epoch"] = trainer.epoch

        def on_fit_epoch_end(trainer):
            if trainer.epoch != state.get("train_epoch"):
                # Ultralytics' final_eval() fires this again (epoch + 1) after stripping last.pt: it is the
                # validation of best.pt, not a new epoch
                state["final_eval"] = dict(trainer.metrics or {})
                return
            state["train_epoch"] = None
            m = _epoch_metrics(trainer, task)
            m["epoch_time_s"] = time.time() - state["epoch_start"]
            m["throughput_img_s"] = state["throughput"]
            try:
                import torch
                if torch.cuda.is_available():
                    m["gpu_mem_gb"] = torch.cuda.max_memory_reserved() / 2 ** 30
            except Exception:
                pass
            ctx.report_epoch(trainer.epoch + 1, m)
            ctx.progress((trainer.epoch + 1) / max(1, trainer.epochs), trainer.epoch + 1, trainer.epochs,
                         f"epoch {trainer.epoch + 1}/{trainer.epochs} done", force=True)
            if Path(trainer.last).exists():
                # keep a full (optimizer + EMA) copy: last.pt gets stripped when the run ends
                tmp = Path(trainer.last).with_name("resume.pt.tmp")
                shutil.copy2(trainer.last, tmp)
                os.replace(tmp, Path(trainer.last).with_name("resume.pt"))
            ctx.set_checkpoints(str(Path(trainer.best)) if Path(trainer.best).exists() else "",
                                str(Path(trainer.last)) if Path(trainer.last).exists() else "")

        model.add_callback("on_train_epoch_start", on_train_epoch_start)
        model.add_callback("on_train_batch_end", on_train_batch_end)
        model.add_callback("on_train_epoch_end", on_train_epoch_end)
        model.add_callback("on_fit_epoch_end", on_fit_epoch_end)
        model.train(**train_args)

        trainer = model.trainer
        best = Path(trainer.best) if trainer and Path(trainer.best).exists() else (weights_dir / "best.pt")
        last = Path(trainer.last) if trainer and Path(trainer.last).exists() else (weights_dir / "last.pt")
        final = _final_metrics(trainer, task)
        fit = [(r["metrics"].get("fitness"), r["epoch"]) for r in ctx.db.query(
            "SELECT epoch, metrics_json FROM epoch_metrics WHERE experiment_id = ?", (exp["id"],))
            if r["metrics"].get("fitness") is not None]
        if fit:
            final["best_epoch"] = float(max(fit)[1])
        stopped = ctx.should_stop()
        return TrainResult(status="stopped" if stopped else "completed",
                           best_checkpoint=str(best) if best.exists() else "",
                           last_checkpoint=str(last) if last.exists() else "",
                           final_metrics=final, message="Stopped by user (checkpoints saved)" if stopped else "")

    # ------------------------------------------------------------------
    # Evaluation / inference / export
    # ------------------------------------------------------------------
    def evaluate(self, ws, model, version_id, split, options, out_dir, progress=None):
        from ..evaluation.service import evaluate_class_aware
        return evaluate_class_aware(self, ws, model, version_id, split, options, out_dir, progress)

    def official_val(self, ws, model, version_id: str, split: str, options: Dict[str, Any]) -> Dict[str, Any]:
        """Ultralytics' own validator on the frozen version (reference numbers next to ours)."""
        from ultralytics import YOLO, RTDETR
        from ..dataset.converters.yolo import ensure_materialized
        rep = ensure_materialized(ws, version_id, model["task"], options.get("box_policy", "skip_image"))
        if split == "test" and not rep.counts.get("test"):
            return {}
        cls = RTDETR if self.model_class == "RTDETR" else YOLO
        m = cls(model["checkpoint_path"])
        res = m.val(data=rep.data_yaml, split=split, imgsz=int(options.get("imgsz") or checkpoint_imgsz(m)),
                    device=resolve_device(options.get("device", "cpu")), plots=False, verbose=False,
                    project=str(ws.root / "cache" / "val"), name="val", exist_ok=True)
        out = {k.replace("metrics/", "official/"): float(v) for k, v in res.results_dict.items()}
        return out

    def load_predictor(self, model, options):
        return YoloPredictor(model["checkpoint_path"], options, self.model_class)

    def classes_of_checkpoint(self, path: str) -> List[str]:
        from ultralytics import YOLO
        m = YOLO(path)
        names = m.names
        return [names[k] for k in sorted(names)]

    def export(self, model, fmt, options, out_dir: Path) -> Dict[str, Any]:
        from ..export import yolo_export
        return yolo_export(self, model, fmt, options, out_dir)


def _epoch_metrics(trainer, task: str) -> Dict[str, float]:
    m: Dict[str, float] = {}
    try:
        m.update({k: float(v) for k, v in trainer.label_loss_items(trainer.tloss, prefix="train").items()})
    except Exception:
        pass
    for k, v in (trainer.metrics or {}).items():
        m[k] = float(v)
    for k, v in (trainer.lr or {}).items():
        m[k] = float(v)
    _normalise(m)
    if trainer.fitness is not None:
        m["fitness"] = float(trainer.fitness)
    return m


def _normalise(m: Dict[str, float]):
    """Stable metric names (box: precision...; mask: mask_*), F1 computed from P and R."""
    mapping = {"metrics/precision(B)": "precision", "metrics/recall(B)": "recall",
               "metrics/mAP50(B)": "mAP50", "metrics/mAP50-95(B)": "mAP50_95",
               "metrics/precision(M)": "mask_precision", "metrics/recall(M)": "mask_recall",
               "metrics/mAP50(M)": "mask_mAP50", "metrics/mAP50-95(M)": "mask_mAP50_95",
               "metrics/precision(P)": "pose_precision", "metrics/recall(P)": "pose_recall",
               "metrics/mAP50(P)": "pose_mAP50", "metrics/mAP50-95(P)": "pose_mAP50_95"}
    for src, dst in mapping.items():
        if src in m:
            m[dst] = m.pop(src)
    for pre in ("", "mask_", "pose_"):
        p, r = m.get(pre + "precision"), m.get(pre + "recall")
        if p is not None and r is not None:
            m[pre + "f1"] = 2 * p * r / (p + r) if (p + r) > 0 else 0.0


def _final_metrics(trainer, task: str) -> Dict[str, float]:
    if trainer is None:
        return {}
    m = {}
    try:
        m = {k: float(v) for k, v in (trainer.metrics or {}).items()}
    except Exception:
        pass
    _normalise(m)
    m["epochs_run"] = float(trainer.epoch + 1)
    return m


def _has_optimizer(path: Path) -> bool:
    """True if an Ultralytics checkpoint still holds optimizer state (i.e. can be resumed). Own run files only."""
    import torch
    try:
        ck = torch.load(str(path), map_location="cpu", weights_only=False)  # our own training output
        return ck.get("optimizer") is not None and int(ck.get("epoch", -1)) >= 0
    except Exception:
        return False


def checkpoint_imgsz(yolo_model, default: int = 640) -> int:
    """Training image size stored in an Ultralytics checkpoint (evaluate/predict at the trained resolution)."""
    try:
        v = (getattr(yolo_model, "overrides", None) or {}).get("imgsz") or \
            (getattr(yolo_model.model, "args", None) or {}).get("imgsz")
        v = v[0] if isinstance(v, (list, tuple)) else v
        return int(v) if v else default
    except Exception:
        return default


class YoloPredictor:
    """Ultralytics model wrapped to return the app's prediction dicts (pixel coordinates)."""

    def __init__(self, checkpoint: str, options: Dict[str, Any], model_class: str = "YOLO"):
        from ultralytics import YOLO, RTDETR
        self.model = (RTDETR if model_class == "RTDETR" else YOLO)(checkpoint)
        self.names = self.model.names
        self.options = options
        self.task = getattr(self.model, "task", "detect")
        self.train_imgsz = checkpoint_imgsz(self.model)

    def predict(self, image, conf: Optional[float] = None, iou: Optional[float] = None, max_det: Optional[int] = None,
                classes: Optional[List[int]] = None, imgsz: Optional[int] = None, return_masks: bool = False,
                **_prompts) -> List[Dict[str, Any]]:
        from ..dataset.masks import mask_to_polygon
        o = self.options
        res = self.model.predict(image, conf=conf if conf is not None else o.get("conf", 0.25),
                                 iou=iou if iou is not None else o.get("iou", 0.7),
                                 max_det=max_det or o.get("max_det", 300), classes=classes or o.get("classes"),
                                 imgsz=imgsz or o.get("imgsz") or self.train_imgsz,
                                 device=resolve_device(o.get("device", "cpu")), verbose=False, retina_masks=True)
        r = res[0]
        out = []
        boxes = r.boxes
        masks = r.masks.data.cpu().numpy() if getattr(r, "masks", None) is not None else None
        kpts = r.keypoints if getattr(r, "keypoints", None) is not None else None
        kxy = kpts.xy.cpu().numpy() if kpts is not None else None
        kconf = kpts.conf.cpu().numpy() if kpts is not None and kpts.conf is not None else None
        kp_thr = float(o.get("keypoint_conf", 0.5))
        if boxes is None:
            return out
        xyxy = boxes.xyxy.cpu().numpy()
        cls = boxes.cls.cpu().numpy().astype(int)
        confs = boxes.conf.cpu().numpy()
        for i in range(len(xyxy)):
            x0, y0, x1, y1 = (float(v) for v in xyxy[i])
            d = {"class_id": int(cls[i]), "class_name": self.names.get(int(cls[i]), str(cls[i])),
                 "confidence": float(confs[i]), "bbox": (x0, y0, x1 - x0, y1 - y0), "shape": "bbox",
                 "mask_area": None}
            if kxy is not None and i < len(kxy):
                raw = []
                for j, (kx, ky) in enumerate(kxy[i]):
                    c = float(kconf[i][j]) if kconf is not None else 1.0
                    raw.append([float(kx), float(ky), c])
                d["shape"] = "keypoints"
                d["keypoints_xy"] = raw  # every predicted location with its confidence (for evaluation)
                # The app's convention: visibility 2 = found, 0 = not found (below the keypoint threshold)
                d["keypoints"] = [[x, y, 2] if c >= kp_thr and (x > 0 or y > 0) else [0.0, 0.0, 0]
                                  for x, y, c in raw]
            if masks is not None and i < len(masks):
                m = (masks[i] > 0.5).astype("uint8")
                ring, rep = mask_to_polygon(m, epsilon=1.0)
                if len(ring) >= 3:
                    d["shape"] = "polygon"
                    d["points"] = ring
                    d["mask_area"] = int(rep.mask_pixels)
                if return_masks:
                    d["mask"] = m
            out.append(d)
        return out


class RtDetrAdapter(YoloAdapter):
    """RT-DETR (transformer detector) through the Ultralytics engine — detection only."""
    id = "rtdetr"
    display_name = "RT-DETR (Ultralytics)"
    model_class = "RTDETR"
    license = "AGPL-3.0 (Ultralytics implementation); Apache-2.0 (original Baidu RT-DETR)"
    license_note = "Uses the Ultralytics RT-DETR implementation and weights (AGPL-3.0)."

    def capabilities(self) -> Capabilities:
        c = super().capabilities()
        c.tasks = ["detect"]
        c.task_labels = {"detect": "Object detection (boxes)"}
        c.supports_scratch = False
        c.supports_multi_gpu = True
        c.description = "Real-time transformer detector (RT-DETR, NMS-free). Lightly validated: see the docs."
        return c

    def variants(self, task: str) -> List[ModelVariant]:
        return [ModelVariant("rtdetr-l", "RT-DETR Large", "rtdetr-l.pt", "rtdetr-l.yaml", "l", 32.0, "RT-DETR",
                             recommended=True),
                ModelVariant("rtdetr-x", "RT-DETR Extra-large", "rtdetr-x.pt", "rtdetr-x.yaml", "x", 67.0,
                             "RT-DETR")]

    def param_schema(self, task: str) -> ParamSchema:
        s = super().param_schema(task)
        for p in s.params:
            if p.name == "optimizer":
                p.default = "AdamW"
            if p.name == "lr0":
                p.default = 0.0001
            if p.name == "amp":
                p.default = "fp32"   # RT-DETR training is numerically sensitive to fp16
        return s
