"""
SAM 2 / SAM 2.1 adapter: prompt-conditioned segmentation fine-tuning.

SAM 2 is *prompt-conditioned*: given points, a box or a previous mask it
segments that one object. It is class-agnostic — it does not detect objects
or assign classes by itself, and it is not an automatic semantic segmenter.
The Studio keeps it separate from the class-aware YOLO models everywhere
(task "prompt_segment", own metrics, own evaluation protocols).

Training uses Meta's official components (sam2 package, training/ package):
SAM2Train (prompt sampling incl. box prompts and iterative correction
clicks), MultiStepMultiMasksAndIous (focal + dice + IoU-prediction + object
score losses, official weights 20 / 1 / 1 / 1) and the BatchedVideoDatapoint
data interface with images as single-frame videos (the way the official code
trains on SA-1B). It runs in a single process because the official launcher
(submitit + NCCL) does not run on Windows; see training/sam2_trainer.py.

Licence: SAM 2 code and checkpoints are Apache-2.0.
"""
from __future__ import annotations

from pathlib import Path
from src.io.image_io import imread as _imread  # unicode-safe, EXIF orientation applied
from typing import Any, Dict, List

import numpy as np

from ..params import Param, ParamSchema, INT, FLOAT, BOOL, CHOICE
from .base import Capabilities, ExportFormat, ModelAdapter, ModelVariant, TrainResult

TASK = "prompt_segment"
BASE_URL = "https://dl.fbaipublicfiles.com/segment_anything_2"

VARIANTS = [
    # id, label, file, config, size, params (M)
    ("sam2.1_hiera_tiny", "SAM 2.1 Hiera Tiny", "092824/sam2.1_hiera_tiny.pt", "configs/sam2.1/sam2.1_hiera_t.yaml", "t", 38.9),
    ("sam2.1_hiera_small", "SAM 2.1 Hiera Small", "092824/sam2.1_hiera_small.pt", "configs/sam2.1/sam2.1_hiera_s.yaml", "s", 46.0),
    ("sam2.1_hiera_base_plus", "SAM 2.1 Hiera Base+", "092824/sam2.1_hiera_base_plus.pt", "configs/sam2.1/sam2.1_hiera_b+.yaml", "b+", 80.8),
    ("sam2.1_hiera_large", "SAM 2.1 Hiera Large", "092824/sam2.1_hiera_large.pt", "configs/sam2.1/sam2.1_hiera_l.yaml", "l", 224.4),
    ("sam2_hiera_tiny", "SAM 2 Hiera Tiny", "072824/sam2_hiera_tiny.pt", "configs/sam2/sam2_hiera_t.yaml", "t", 38.9),
    ("sam2_hiera_small", "SAM 2 Hiera Small", "072824/sam2_hiera_small.pt", "configs/sam2/sam2_hiera_s.yaml", "s", 46.0),
    ("sam2_hiera_base_plus", "SAM 2 Hiera Base+", "072824/sam2_hiera_base_plus.pt", "configs/sam2/sam2_hiera_b+.yaml", "b+", 80.8),
    ("sam2_hiera_large", "SAM 2 Hiera Large", "072824/sam2_hiera_large.pt", "configs/sam2/sam2_hiera_l.yaml", "l", 224.4),
]
CONFIG_OF = {v[0]: v[3] for v in VARIANTS}
URL_OF = {v[0]: f"{BASE_URL}/{v[2]}" for v in VARIANTS}

SAM2_METRICS = ["train/loss", "train/loss_mask", "train/loss_dice", "train/loss_iou", "train/loss_class",
                "val/iou_point", "val/iou_box", "val/dice_point", "val/dice_box", "val/miou"]

STRATEGIES = ["decoder", "decoder_prompt", "encoder_tail", "full"]
STRATEGY_LABELS = ["Mask decoder only (parameter-efficient)", "Mask decoder + prompt encoder",
                   "Decoder + prompt encoder + last encoder blocks", "Full model (image encoder too)"]


def config_for_checkpoint(path: str, fallback_variant: str = "") -> str:
    stem = Path(path).stem.lower()
    for vid, cfg in sorted(CONFIG_OF.items(), key=lambda kv: -len(kv[0])):
        if vid in stem:
            return cfg
    if fallback_variant in CONFIG_OF:
        return CONFIG_OF[fallback_variant]
    raise ValueError(f"Cannot tell the SAM 2 architecture of {Path(path).name}; name it after the variant "
                     f"(e.g. sam2.1_hiera_tiny_*.pt)")


def ensure_sam2_weights(file_name: str, weights_dir: Path) -> str:
    """Local SAM 2 checkpoint: weights/<file> or the official download (once)."""
    name = Path(file_name).name
    local = weights_dir / name
    if local.exists():
        return str(local)
    if Path(file_name).exists():
        return str(file_name)
    vid = Path(name).stem
    if vid not in URL_OF:
        raise FileNotFoundError(f"{name} not found")
    import urllib.request
    weights_dir.mkdir(parents=True, exist_ok=True)
    tmp = local.with_suffix(".part")
    urllib.request.urlretrieve(URL_OF[vid], tmp)  # official Meta release URL (https)
    from ..safety import load_weights_only
    load_weights_only(tmp)  # refuse anything that isn't a plain tensor checkpoint
    tmp.replace(local)
    return str(local)


def _p(*a, **k) -> Param:
    return Param(*a, **k)


def _schema() -> List[Param]:
    g, o, l, s, pr = "general", "optimization", "loss", "sam2", "prompts"
    return [
        # General
        _p("epochs", "Epochs", INT, 20, "Passes over the training images.", g, False, 1, 2000),
        _p("batch_size", "Images per step", INT, 2, "Images per optimisation step (all their sampled objects are "
           "trained together).", g, False, 1, 64),
        _p("max_objects", "Objects per image", INT, 8, "Instances sampled per image and step (official: 3 per "
           "video for VOS fine-tuning).", g, False, 1, 64),
        _p("grad_accum", "Gradient accumulation steps", INT, 1, "Optimizer step every N batches.", g, True, 1, 256),
        _p("precision", "Precision", CHOICE, "bf16", "Mixed precision (official: bf16).", g, False,
           choices=["bf16", "fp16", "fp32"], compat="bf16 needs an Ampere or newer NVIDIA GPU; CPU runs in fp32."),
        _p("grad_checkpointing", "Activation checkpointing", BOOL, False, "Recompute image-encoder activations in "
           "the backward pass (less memory, slower). Only affects trainable encoder blocks.", g, True),
        _p("act_ckpt_iterative", "Checkpoint iterative clicks", BOOL, False, "Official option: activation "
           "checkpointing during iterative point sampling.", g, True),
        _p("seed", "Random seed", INT, 123, "Seed (official: 123).", g, True, 0, 2 ** 31 - 1),
        _p("workers", "Data loader workers", INT, 2, "", g, True, 0, 32),
        _p("val_every", "Validate every N epochs", INT, 1, "", g, True, 1, 1000),
        _p("patience", "Early stopping patience", INT, 0, "Stop after N validations without val mIoU improvement "
           "(0 = off).", g, True, 0, 1000),
        _p("save_every", "Extra checkpoint every N epochs", INT, 0, "0 = only last and best.", g, True, 0, 1000),
        _p("time", "Time limit", FLOAT, None, "Maximum hours.", g, True, 0.01, 1000, nullable=True, unit="h"),
        _p("max_val_instances", "Max validation instances", INT, 500, "Cap per validation pass (speed).", g, True,
           10, 100000),
        # Fine-tuning strategy / SAM 2 components
        _p("strategy", "Fine-tuning strategy", CHOICE, "decoder_prompt", "Which components are trained; the rest is "
           "frozen. Decoder-only is the parameter-efficient option.", s, False, choices=STRATEGIES,
           choice_labels=STRATEGY_LABELS),
        _p("unfreeze_blocks", "Trainable encoder blocks", INT, 2, "With 'encoder_tail': how many of the last "
           "Hiera blocks (plus the FPN neck) are trained.", s, True, 0, 48),
        _p("multimask_output", "Multi-mask output for 1 click", BOOL, True, "Predict 3 candidate masks for "
           "ambiguous single clicks (official).", s, True),
        # Optimization
        _p("optimizer", "Optimizer", CHOICE, "AdamW", "Official: AdamW.", o, True, choices=["AdamW", "Adam", "SGD"]),
        _p("lr_decoder", "Mask decoder LR", FLOAT, 1e-5, "Official base LR 5e-6 for full fine-tuning; small "
           "datasets with frozen encoders tolerate 1e-5..1e-4.", o, False, 1e-8, 1e-2, decimals=8),
        _p("lr_prompt_encoder", "Prompt encoder LR", FLOAT, 1e-5, "", o, True, 1e-8, 1e-2, decimals=8),
        _p("lr_image_encoder", "Image encoder LR", FLOAT, 3e-6, "Official vision LR: 3e-6.", o, True, 1e-9, 1e-2,
           decimals=9),
        _p("layer_decay", "Encoder layer-wise LR decay", FLOAT, 0.9, "Earlier Hiera blocks get LR x decay^depth "
           "(official: 0.9).", o, True, 0.1, 1.0),
        _p("weight_decay", "Weight decay", FLOAT, 0.1, "Official: 0.1 (0 for biases and LayerNorm).", o, True, 0.0,
           1.0),
        _p("scheduler", "LR schedule", CHOICE, "cosine", "Official: cosine to LR/10.", o, True,
           choices=["cosine", "constant"]),
        _p("warmup_epochs", "Warm-up epochs", FLOAT, 0.0, "Linear warm-up.", o, True, 0.0, 100.0),
        _p("grad_clip", "Gradient clipping (max norm)", FLOAT, 0.1, "Official: 0.1. 0 = off.", o, True, 0.0, 100.0),
        _p("momentum", "SGD momentum", FLOAT, 0.9, "", o, True, 0.0, 0.999, tasks=None),
        # Loss (official MultiStepMultiMasksAndIous)
        _p("loss_mask", "Focal mask loss weight", FLOAT, 20.0, "Official: 20.", l, True, 0.0, 1000.0),
        _p("loss_dice", "Dice loss weight", FLOAT, 1.0, "Official: 1.", l, True, 0.0, 1000.0),
        _p("loss_iou", "IoU prediction loss weight", FLOAT, 1.0, "Mask-quality (IoU) head. Official: 1.", l, True,
           0.0, 1000.0),
        _p("loss_class", "Object score loss weight", FLOAT, 1.0, "Official: 1.", l, True, 0.0, 1000.0),
        _p("focal_alpha", "Focal alpha", FLOAT, 0.25, "", l, True, 0.0, 1.0),
        _p("focal_gamma", "Focal gamma", FLOAT, 2.0, "", l, True, 0.0, 10.0),
        _p("iou_use_l1_loss", "L1 IoU loss", BOOL, True, "L1 instead of MSE for the IoU head (official: L1).", l,
           True),
        _p("supervise_all_iou", "Supervise all IoU outputs", BOOL, True, "Official: true.", l, True),
        # Prompt sampling (official SAM2Train semantics for single images)
        _p("prob_box_prompt", "Box prompt probability", FLOAT, 0.5, "Chance an object is prompted with its "
           "(perturbed) box instead of a click. Official: 0.5.", pr, False, 0.0, 1.0),
        _p("box_noise", "Box perturbation", FLOAT, 0.1, "Box corners jitter by this fraction of the box size "
           "(SAM default 0.1).", pr, True, 0.0, 1.0),
        _p("box_noise_bound", "Box perturbation bound (px)", INT, 20, "Maximum jitter in pixels (SAM default 20).",
           pr, True, 0, 500),
        _p("correction_points", "Correction clicks", INT, 7, "Iterative refinement: extra clicks sampled from the "
           "error regions of the previous prediction, each fed back with the previous mask. Official: 7.", pr,
           False, 0, 30),
        _p("prob_sample_from_gt", "Sample corrections from GT", FLOAT, 0.1, "Chance a correction click is drawn "
           "from the ground-truth mask instead of the error region. Official: 0.1.", pr, True, 0.0, 1.0),
    ]


class Sam2Adapter(ModelAdapter):
    id = "sam2"
    display_name = "SAM 2 / SAM 2.1 (Meta)"
    license = "Apache-2.0"
    license_note = "SAM 2 code and checkpoints are released by Meta under Apache-2.0."

    def capabilities(self) -> Capabilities:
        return Capabilities(
            tasks=[TASK],
            task_labels={TASK: "Prompt-conditioned segmentation (points / boxes)"},
            label_kinds={TASK: ["polygon", "obb"]},
            aug_label_types={TASK: ["bbox", "mask", "keypoints"]},
            class_aware=False, prompt_conditioned=True, supports_resume=True, supports_multi_gpu=False,
            supports_scratch=False, supports_hpo=True,
            metrics={TASK: SAM2_METRICS}, primary_metric={TASK: "val/miou"},
            description="Fine-tune SAM 2 for your domain. Needs a prompt (click / box) per object at inference; "
                        "it does not detect or classify objects by itself.",
        )

    def variants(self, task: str) -> List[ModelVariant]:
        return [ModelVariant(v[0], v[1], f"{v[0]}.pt", v[3], v[4], v[5], "SAM 2.1" if "2.1" in v[0] else "SAM 2",
                             recommended=v[0] == "sam2.1_hiera_tiny") for v in VARIANTS]

    def param_schema(self, task: str) -> ParamSchema:
        return ParamSchema(_schema())

    def export_formats(self, task: str) -> List[ExportFormat]:
        return [ExportFormat("pt", "PyTorch checkpoint (official SAM 2 format)", ".pt")]

    def dataset_compatibility(self, task, stats):
        issues = super().dataset_compatibility(task, stats)
        boxes = stats.get("kinds", {}).get("bbox", 0)
        if boxes:
            issues.append(("warning", f"{boxes} box-only annotation(s) have no mask and are not used by SAM 2"))
        return issues

    def train(self, ctx) -> TrainResult:
        from ..training.sam2_trainer import train_sam2
        return train_sam2(ctx, self)

    def evaluate(self, ws, model, version_id, split, options, out_dir, progress=None):
        from ..evaluation.sam2_eval import evaluate_sam2
        return evaluate_sam2(ws, model, version_id, split, options, out_dir, progress)

    def load_predictor(self, model, options):
        return Sam2Predictor(model["checkpoint_path"], model.get("architecture", ""), options.get("device", "cpu"))

    def export(self, model, fmt, options, out_dir: Path) -> Dict[str, Any]:
        from ..export import sam2_export
        return sam2_export(self, model, fmt, options, out_dir)


class Sam2Predictor:
    """SAM2ImagePredictor over a (fine-tuned) checkpoint, returning app prediction dicts."""

    names: Dict[int, str] = {0: "object"}

    def __init__(self, checkpoint: str, variant: str = "", device: str = "cpu"):
        import torch
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        dev = "cuda" if str(device).isdigit() and torch.cuda.is_available() else str(device)
        if str(device).isdigit():
            dev = f"cuda:{device}"
        self.device = dev
        cfg = config_for_checkpoint(checkpoint, variant)
        self.model = build_sam2(cfg, checkpoint, device=dev)
        self.predictor = SAM2ImagePredictor(self.model)
        self._image_key = None

    def set_image(self, image):
        import cv2
        if isinstance(image, (str, Path)):
            key = str(image)
            if key == self._image_key:
                return
            arr = cv2.cvtColor(_imread(key), cv2.COLOR_BGR2RGB)
        else:
            key = id(image)
            arr = image
        self.predictor.set_image(arr)
        self._image_key = key

    def predict_masks(self, image, points=None, labels=None, box=None, mask_input=None, multimask: bool = False):
        """(masks HxW bool [k], scores [k], low-res logits [k,256,256]) for one object's prompts."""
        import torch
        self.set_image(image)
        pc = np.asarray(points, dtype=np.float32) if points is not None and len(points) else None
        pl = np.asarray(labels, dtype=np.int32) if pc is not None else None
        bx = np.asarray(box, dtype=np.float32) if box is not None else None
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                                    enabled=self.device.startswith("cuda")):
            masks, scores, logits = self.predictor.predict(point_coords=pc, point_labels=pl, box=bx,
                                                           mask_input=mask_input, multimask_output=multimask)
        return masks.astype(bool), scores, logits

    def predict(self, image, points=None, labels=None, box=None, mask_input=None, multimask: bool = True,
                return_masks: bool = False, **_ignored) -> List[Dict[str, Any]]:
        """Best mask for the prompts as a prediction dict (class-agnostic)."""
        from ..dataset.masks import mask_to_polygon, bbox_of_mask
        if points is None and box is None and mask_input is None:
            raise ValueError("SAM 2 needs a prompt (points, a box or a mask)")
        masks, scores, logits = self.predict_masks(image, points, labels, box, mask_input, multimask)
        k = int(np.argmax(scores))
        m = masks[k].astype(np.uint8)
        ring, rep = mask_to_polygon(m, epsilon=1.0)
        bb = bbox_of_mask(m) or (0, 0, 0, 0)
        d = {"class_id": 0, "class_name": "object", "confidence": float(scores[k]), "bbox": bb,
             "shape": "polygon" if len(ring) >= 3 else "bbox", "points": ring, "mask_area": int(rep.mask_pixels),
             "low_res_logits": logits[k:k + 1]}
        if return_masks:
            d["mask"] = m
        return [d]
