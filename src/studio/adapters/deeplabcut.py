"""
DeepLabCut adapter: single-animal pose estimation with DeepLabCut 3 (PyTorch
engine), trained in its own environment (studio/envs.py, conda env
annotator-dlc).

The frozen dataset version becomes a DeepLabCut project in the run folder
(config.yaml, labeled-data/studio/ with the images and CollectedData_studio.csv),
so the run can also be opened with DeepLabCut's own tools afterwards. The
Studio train / validation split is passed to DeepLabCut as explicit train and
test indices, so both tools score the same images.

Bottom-up single-animal models (ResNet / HRNet heatmaps) need no boxes:
the predicted box is fitted around the found keypoints.

Licence: DeepLabCut is LGPL-3.0.
"""
from __future__ import annotations

import csv
import os
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List

from ..params import Param, ParamSchema, INT, FLOAT, BOOL
from .base import Capabilities, ModelVariant
from .external import ExternalPoseAdapter, keypoint_class

TASK = "pose"
METRICS = ["test_mAP", "test_mAR", "test_rmse", "test_rmse_pcutoff", "train_loss", "val_loss"]
SCORER = "studio"
VIDEO = "studio"


def _p(*a, **k) -> Param:
    return Param(*a, **k)


class DeepLabCutAdapter(ExternalPoseAdapter):
    id = "deeplabcut"
    display_name = "DeepLabCut 3"
    framework = "deeplabcut"
    runner = "dlc_runner.py"
    license = "LGPL-3.0"
    license_note = "DeepLabCut is LGPL-3.0; pretrained backbones come from timm / torchvision (ImageNet)."

    def capabilities(self) -> Capabilities:
        return Capabilities(
            tasks=[TASK], task_labels={TASK: "Pose estimation (keypoints / landmarks)"},
            label_kinds={TASK: ["keypoints"]}, aug_label_types={TASK: []},
            class_aware=False, prompt_conditioned=False, supports_resume=True, supports_multi_gpu=False,
            supports_scratch=False, supports_hpo=False,
            metrics={TASK: METRICS}, primary_metric={TASK: "test_mAP"},
            description="DeepLabCut 3 single-animal pose estimation (PyTorch engine), in its own environment.",
        )

    def variants(self, task: str) -> List[ModelVariant]:
        return [
            ModelVariant("resnet_50", "ResNet-50", "imagenet", size="m", params_m=23.5, family="ResNet",
                         recommended=True, notes="DeepLabCut's default: a robust start for most datasets."),
            ModelVariant("resnet_101", "ResNet-101", "imagenet", size="l", params_m=42.5, family="ResNet"),
            ModelVariant("hrnet_w18", "HRNet-W18", "imagenet", size="s", params_m=9.6, family="HRNet",
                         notes="Keeps high resolution throughout: precise landmarks, smaller model."),
            ModelVariant("hrnet_w32", "HRNet-W32", "imagenet", size="m", params_m=29.3, family="HRNet"),
            ModelVariant("hrnet_w48", "HRNet-W48", "imagenet", size="l", params_m=63.6, family="HRNet"),
        ]

    def param_schema(self, task: str) -> ParamSchema:
        return ParamSchema([
            _p("epochs", "Epochs", INT, 200, "Passes over the training set.", "general", False, 1, 10000),
            _p("batch", "Batch size", INT, 8, "Images per batch.", "general", False, 1, 256),
            _p("save_epochs", "Snapshot every N epochs", INT, 25, "DeepLabCut also keeps the best snapshot "
               "(lowest validation error).", "general", True, 1, 10000),
            _p("eval_interval", "Validate every N epochs", INT, 5, "", "general", True, 1, 1000),
            _p("lr", "Learning rate", FLOAT, 0.0005, "AdamW learning rate.", "optimization", False, 1e-7, 0.1,
               decimals=7),
            _p("workers", "Data loader workers", INT, 0, "Parallel processes loading images (Windows: 0 is safest).",
               "general", True, 0, 32),
            _p("seed", "Random seed", INT, 0, "", "general", True, 0, 2 ** 31 - 1),
            _p("pcutoff", "Likelihood cut-off", FLOAT, 0.6, "Keypoints below this likelihood count as not found "
               "(DeepLabCut's pcutoff).", "general", True, 0.0, 1.0),
            _p("flip", "Horizontal flip augmentation", BOOL, False, "Only with left/right keypoint pairs "
               "(flip_idx) in the class's keypoint schema.", "augment_native", False),
            _p("rotate", "Random rotation (deg)", FLOAT, 30.0, "", "augment_native", False, 0.0, 180.0),
            _p("scale_min", "Random scale min", FLOAT, 0.75, "", "augment_native", True, 0.3, 1.0),
            _p("scale_max", "Random scale max", FLOAT, 1.25, "", "augment_native", True, 1.0, 2.0),
        ])

    def prepare(self, ctx) -> Dict[str, Any]:
        from ..dataset import DatasetStore
        exp = ctx.experiment
        manifest = DatasetStore(ctx.ws).load_manifest(exp["dataset_version_id"])
        cls, kp_classes = keypoint_class(manifest)
        project = Path(ctx.run_dir) / "dlc_project"
        info = write_dlc_project(manifest, kp_classes, cls, project, ctx.ws.root,
                                 resume=bool(ctx.resume))
        ctx.log(f"DeepLabCut project: {project} ({info['train']} train, {info['test']} validation images)")
        if info["train"] == 0:
            raise ValueError("No labelled images in the training split")
        p = dict(ctx.params)
        return {
            "framework": "deeplabcut", "config": str(project / "config.yaml"), "net_type": exp["model_variant"],
            "train_indices": info["train_indices"], "test_indices": info["test_indices"],
            "class_name": cls.name, "keypoint_names": list(cls.keypoint_names), "skeleton": list(cls.skeleton),
            "flip_idx": list(cls.flip_idx) if len(cls.flip_idx) == len(cls.keypoint_names) else [],
            "device": _device(ctx.device), "params": p, "pretrained": exp.get("pretrained") or "official",
            "bundle": str(Path(ctx.run_dir) / "model_bundle.zip"),
        }


def write_dlc_project(manifest, kp_classes, cls, project: Path, workspace_root, resume: bool = False) -> Dict[str, Any]:
    """
    A DeepLabCut project with every labelled image of the version in
    labeled-data/studio (training images first, then validation), and the
    row indices of each split. Test-split images are left out (they are only
    for Studio evaluation).
    """
    project = Path(project)
    names = list(cls.keypoint_names)
    k = len(names)
    rows = {"train": [], "val": []}
    for im in manifest.images:
        if im.split not in rows:
            continue
        insts = [i for i in im.instances if i.class_index in kp_classes and i.keypoints
                 and any(kp[2] > 0 for kp in i.keypoints)]
        if insts:
            rows[im.split].append((im, insts[0]))  # single animal: the first labelled instance
    ordered = rows["train"] + rows["val"]
    n_train = len(rows["train"])
    test = list(range(n_train, len(ordered)))
    split = {"train": n_train, "test": len(test), "train_indices": list(range(n_train)),
             # DeepLabCut needs a test set: without validation images it evaluates on the training images
             "test_indices": test or list(range(n_train))}
    # DeepLabCut names the shuffle's folder after this fraction (computed as it does) and train_network finds
    # it through config.yaml's TrainingFraction
    fraction = round(n_train / max(1, n_train + len(split["test_indices"])), 2)
    if resume and (project / "config.yaml").exists():
        return split
    if project.exists():
        shutil.rmtree(project)
    labeled = project / "labeled-data" / VIDEO
    labeled.mkdir(parents=True)
    (project / "videos").mkdir()
    max_w = max_h = 1
    header = [["scorer", "", ""] + [SCORER] * (2 * k),
              ["bodyparts", "", ""] + [n for n in names for _ in (0, 1)],
              ["coords", "", ""] + ["x", "y"] * k]
    body = []
    for n, (im, inst) in enumerate(ordered):
        src = Path(im.resolve_path(workspace_root))
        fname = f"img{n:05d}{src.suffix.lower()}"
        dst = labeled / fname
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)
        max_w, max_h = max(max_w, im.width), max(max_h, im.height)
        kps = (list(inst.keypoints) + [[0, 0, 0]] * k)[:k]
        vals = []
        for x, y, v in kps:
            vals += [f"{float(x):.3f}", f"{float(y):.3f}"] if v > 0 else ["", ""]
        body.append(["labeled-data", VIDEO, fname] + vals)
    with open(labeled / f"CollectedData_{SCORER}.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(header + body)
    # An empty list must stay on the key's line ("skeleton: []"): "[]" alone on the next line is invalid YAML
    edges = "".join(f"- - {_y(names[a])}\n  - {_y(names[b])}\n" for a, b in cls.skeleton)
    skeleton = f"skeleton:\n{edges}" if edges else "skeleton: []\n"
    task = "".join(ch for ch in cls.name if ch.isalnum()) or "animal"
    video_path = (project / "videos" / f"{VIDEO}.mp4").as_posix()
    config = f"""# Written by Image Annotator Training Studio
Task: {task}
scorer: {SCORER}
date: {time.strftime('%b%d')}
multianimalproject: false
identity:
project_path: {_y(project.resolve().as_posix())}
engine: pytorch
video_sets:
  {_y(video_path)}:
    crop: 0, {max_w}, 0, {max_h}
bodyparts:
{''.join(f'- {_y(n)}' + chr(10) for n in names)}start: 0
stop: 1
numframes2pick: 20
{skeleton}skeleton_color: black
pcutoff: 0.6
dotsize: 12
alphavalue: 0.7
colormap: rainbow
TrainingFraction:
- {fraction}
iteration: 0
default_net_type: resnet_50
default_augmenter: default
snapshotindex: -1
detector_snapshotindex: -1
batch_size: 8
cropping: false
x1: 0
x2: 640
y1: 277
y2: 624
corner2move2:
- 50
- 50
move2corner: true
SuperAnimalConversionTables:
"""
    (project / "config.yaml").write_text(config, encoding="utf-8")
    return split


def _y(text: str) -> str:
    """A YAML scalar, quoted when needed."""
    import json
    s = str(text)
    return json.dumps(s) if (not s or any(c in s for c in ":#{}[],&*!|>'\"%@`") or s.strip() != s) else s


def _device(device: str) -> str:
    from .external import _device as dev
    return dev(device)
