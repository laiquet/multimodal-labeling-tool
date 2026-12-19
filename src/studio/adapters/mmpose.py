"""
MMPose adapter: RTMPose top-down pose estimation (OpenMMLab), trained in its
own environment (studio/envs.py, conda env annotator-mmpose).

Top-down: the model sees one object at a time, cropped by its box. Training
uses the labelled boxes; prediction crops with boxes from a detector (the
playground / evaluation option "detector": YOLO weights) or the whole image
when there is no detector (one animal per image).

Starting weights: the official RTMPose checkpoints (COCO body, or AP-10K
animals for the AP-10K variant). The keypoint head is re-initialised for the
dataset's own keypoints; backbone and neck weights are kept.

Licence: MMPose / MMCV / MMEngine are Apache-2.0.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any, Dict, List

from ..params import Param, ParamSchema, INT, FLOAT, BOOL, CHOICE
from .base import Capabilities, ModelVariant
from .external import ExternalPoseAdapter, keypoint_class

TASK = "pose"
METRICS = ["coco_AP", "coco_AP50", "coco_AP75", "coco_AR", "train_loss", "acc_pose"]

# CSPNeXt sizes (deepen, widen, output channels) as in the RTMPose configs
ARCH = {"t": (0.167, 0.375, 384), "s": (0.33, 0.5, 512), "m": (0.67, 0.75, 768), "l": (1.0, 1.0, 1024)}


def _p(*a, **k) -> Param:
    return Param(*a, **k)


class MMPoseAdapter(ExternalPoseAdapter):
    id = "mmpose"
    display_name = "MMPose (RTMPose)"
    framework = "mmpose"
    runner = "mmpose_runner.py"
    license = "Apache-2.0"
    license_note = "MMPose, MMCV and MMEngine are Apache-2.0; the RTMPose weights are released under Apache-2.0."

    def capabilities(self) -> Capabilities:
        return Capabilities(
            tasks=[TASK], task_labels={TASK: "Pose estimation (keypoints / landmarks)"},
            label_kinds={TASK: ["keypoints"]}, aug_label_types={TASK: []},
            class_aware=False, prompt_conditioned=False, supports_resume=True, supports_multi_gpu=False,
            supports_scratch=True, supports_hpo=False,
            metrics={TASK: METRICS}, primary_metric={TASK: "coco_AP"},
            description="RTMPose top-down pose estimation (OpenMMLab MMPose), in its own environment.",
        )

    def variants(self, task: str) -> List[ModelVariant]:
        return [
            ModelVariant("rtmpose-t", "RTMPose Tiny (256x192)", "coco", size="t", params_m=3.3, family="RTMPose"),
            ModelVariant("rtmpose-s", "RTMPose Small (256x192)", "coco", size="s", params_m=5.5, family="RTMPose"),
            ModelVariant("rtmpose-m", "RTMPose Medium (256x192)", "coco", size="m", params_m=13.6, family="RTMPose",
                         recommended=True),
            ModelVariant("rtmpose-l", "RTMPose Large (256x192)", "coco", size="l", params_m=27.7, family="RTMPose"),
            ModelVariant("rtmpose-m-ap10k", "RTMPose Medium, animal weights (AP-10K, 256x256)", "ap10k", size="m",
                         params_m=13.6, family="RTMPose",
                         notes="Starts from weights trained on 54 animal species (AP-10K): a good start for animals."),
        ]

    def param_schema(self, task: str) -> ParamSchema:
        return ParamSchema([
            _p("epochs", "Epochs", INT, 120, "Passes over the training set.", "general", False, 1, 5000),
            _p("batch", "Batch size", INT, 32, "Objects per batch (top-down: one crop per labelled object).",
               "general", False, 1, 512),
            _p("workers", "Data loader workers", INT, 2, "Parallel processes loading images (Windows: keep low).",
               "general", True, 0, 32),
            _p("seed", "Random seed", INT, 0, "", "general", True, 0, 2 ** 31 - 1),
            _p("val_interval", "Validate every N epochs", INT, 5, "", "general", True, 1, 1000),
            _p("lr", "Learning rate (AdamW)", FLOAT, 0.004, "Peak learning rate after warm-up.", "optimization",
               False, 1e-6, 0.1, decimals=6),
            _p("weight_decay", "Weight decay", FLOAT, 0.05, "", "optimization", True, 0.0, 1.0, decimals=4),
            _p("warmup_iters", "Warm-up iterations", INT, 500, "Linear warm-up from 1e-5 x lr.", "optimization", True,
               0, 100000),
            _p("amp", "Mixed precision (AMP)", BOOL, True, "Faster training with less memory on GPUs.",
               "optimization", True),
            _p("flip", "Horizontal flip augmentation", BOOL, True, "Needs left/right keypoint pairs (flip_idx in "
               "the class's keypoint schema); without them flipping is turned off.", "augment_native", False),
            _p("rotate", "Random rotation (deg)", FLOAT, 60.0, "", "augment_native", False, 0.0, 180.0),
            _p("scale_min", "Random scale min", FLOAT, 0.75, "Box scale jitter.", "augment_native", True, 0.3, 1.0),
            _p("scale_max", "Random scale max", FLOAT, 1.25, "", "augment_native", True, 1.0, 2.0),
            _p("whole_image", "Also train on whole images", BOOL, True, "Adds a whole-image copy of every training "
               "object, so the model also works without a detector (one animal per image): prediction looks at the "
               "whole image first, then crops around the keypoints it found. Turn off when a detector supplies "
               "the boxes.", "augment_native", False),
            _p("box_padding", "Box padding", FLOAT, 1.25, "Crop = box x padding (context around the object).",
               "augment_native", True, 1.0, 2.0),
            _p("input_size", "Input size", CHOICE, "auto", "Crop size W x H. auto: 192x256 (256x256 for the AP-10K "
               "variant).", "general", True, choices=["auto", "192x256", "256x256", "288x384"]),
        ])

    # -- data ------------------------------------------------------------------
    def prepare(self, ctx) -> Dict[str, Any]:
        from ..dataset import DatasetStore
        exp = ctx.experiment
        manifest = DatasetStore(ctx.ws).load_manifest(exp["dataset_version_id"])
        cls, kp_classes = keypoint_class(manifest)
        data_dir = Path(ctx.run_dir) / "mmpose_data"
        counts = write_coco_pose(manifest, kp_classes, cls, data_dir, ctx.ws.root,
                                 whole_image=bool(ctx.params.get("whole_image", True)))
        ctx.log(f"Dataset: {counts}")
        if counts["train"]["instances"] == 0:
            raise ValueError("No labelled keypoint objects in the training split")
        variant = self.variant(TASK, exp["model_variant"])
        p = dict(ctx.params)
        size = p.get("input_size", "auto")
        if size == "auto":
            size = "256x256" if variant.weights == "ap10k" else "192x256"
        w, h = (int(v) for v in size.split("x"))
        flip_idx = list(cls.flip_idx) if len(cls.flip_idx) == len(cls.keypoint_names) else []
        return {
            "framework": "mmpose", "work_dir": str(Path(ctx.run_dir) / "work"), "data_dir": str(data_dir),
            "train_json": str(data_dir / "train.json"),
            "val_json": str(data_dir / ("val.json" if counts["val"]["instances"] else "train.json")),
            "class_name": cls.name, "keypoint_names": list(cls.keypoint_names), "skeleton": list(cls.skeleton),
            "flip_idx": flip_idx, "arch": variant.size, "arch_params": ARCH[variant.size],
            "pretrained": exp.get("pretrained") or "official", "weights": variant.weights,
            "input_size": [w, h], "device": _device(ctx.device), "params": p,
            "bundle": str(Path(ctx.run_dir) / "model_bundle.zip"),
            "weights_dir": str(ctx.ws.weights_dir),
        }


def write_coco_pose(manifest, kp_classes, cls, out_dir: Path, workspace_root,
                    whole_image: bool = False) -> Dict[str, Dict[str, int]]:
    """
    train.json / val.json (/ test.json) for the keypoint class: one category,
    images hard-linked into out_dir/images (unique names), boxes as labelled.
    whole_image: training objects get a second copy whose box is the whole
    image (prediction without a detector starts from the whole image).
    """
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "images").mkdir(parents=True)
    k = len(cls.keypoint_names)
    cat = {"id": 1, "name": cls.name, "supercategory": "animal", "keypoints": list(cls.keypoint_names),
           "skeleton": [[a + 1, b + 1] for a, b in cls.skeleton]}
    split_data = {s: {"images": [], "annotations": [], "categories": [cat]} for s in ("train", "val", "test")}
    ann_id = 1
    for n, im in enumerate(manifest.images, start=1):
        if im.split not in split_data:
            continue
        insts = [i for i in im.instances if i.class_index in kp_classes and i.keypoints
                 and any(kp[2] > 0 for kp in i.keypoints)]
        src = Path(im.resolve_path(workspace_root))
        name = f"{n:06d}_{src.stem[:60]}{src.suffix.lower()}"
        dst = out_dir / "images" / name
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)
        d = split_data[im.split]
        d["images"].append({"id": n, "file_name": name, "width": im.width, "height": im.height})
        for inst in insts:
            kps = (list(inst.keypoints) + [[0, 0, 0]] * k)[:k]
            flat = []
            for x, y, v in kps:
                flat += [round(float(x), 2), round(float(y), 2), int(v)] if v > 0 else [0, 0, 0]
            x, y, bw, bh = inst.bbox
            boxes = [(x, y, bw, bh)]
            if whole_image and im.split == "train" and len(insts) == 1:
                boxes.append((0.0, 0.0, float(im.width), float(im.height)))
            for bx, by, bbw, bbh in boxes:
                d["annotations"].append({"id": ann_id, "image_id": n, "category_id": 1, "iscrowd": 0,
                                         "bbox": [round(bx, 2), round(by, 2), round(bbw, 2), round(bbh, 2)],
                                         "area": float(bbw * bbh), "keypoints": flat,
                                         "num_keypoints": sum(1 for kp in kps if kp[2] > 0)})
                ann_id += 1
    counts = {}
    for s, d in split_data.items():
        (out_dir / f"{s}.json").write_text(json.dumps(d), encoding="utf-8")
        counts[s] = {"images": len(d["images"]), "instances": len(d["annotations"])}
    return counts


def _device(device: str) -> str:
    from .external import _device as dev
    return dev(device)
