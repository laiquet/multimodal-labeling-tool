"""
Image classification from image-level tags (YOLO-cls).

Images carrying exactly one of the chosen tags become the training set: the
dataset is exported as Ultralytics' folder layout

    <out>/train/<tag>/<image>      <out>/val/<tag>/<image>

which `YOLO("yolo11n-cls.pt").train(data=<out>)` reads directly. A trained
classifier then predicts a tag for the other images (predict_tags); the
dialog lets the user review the suggestions before they become tags.
"""
import logging
import os
import random
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

log = logging.getLogger(__name__)


class ExportCancelled(Exception):
    pass


def _safe(name: str) -> str:
    """Folder name for a tag (the folder name is the class name Ultralytics reports)."""
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip(" .")
    return cleaned or "_"


def classification_images(project, tags: Optional[Sequence[str]] = None) -> List[Tuple[int, str]]:
    """(image index, tag) for images with exactly one of `tags` (default: every defined tag)."""
    wanted = list(tags) if tags is not None else list(getattr(project, "tag_definitions", []) or [])
    wanted_set = set(wanted)
    out = []
    for i, img in enumerate(project.images):
        hits = [t for t in img.tags if t in wanted_set]
        if len(set(hits)) == 1 and Path(img.path).exists():
            out.append((i, hits[0]))
    return out


@dataclass
class ClassificationExport:
    root: str
    classes: List[str]
    counts: Dict[str, Dict[str, int]] = field(default_factory=dict)  # split -> tag -> n (originals)
    augmented: int = 0  # Augmented copies added to train

    @property
    def train(self) -> int:
        return sum(self.counts.get("train", {}).values()) + self.augmented

    @property
    def val(self) -> int:
        return sum(self.counts.get("val", {}).values())


def _augment_copies(src: Path, index: int, folder: Path, augment) -> int:
    from dataclasses import replace
    from .augmentation import augment as augment_one, rng_for
    from .image_io import imread
    from .label_plotter import save_image
    pixels = imread(str(src))
    if pixels is None:
        return 0
    settings = replace(augment, mosaic=0.0)
    suffix = src.suffix.lower() if src.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp") else ".jpg"
    written = 0
    for k in range(settings.copies):
        sample = augment_one(pixels, [], settings, rng_for(settings, index, k))
        if save_image(sample.image, str(folder / f"{index:06d}_{src.stem}_aug{k + 1}{suffix}")):
            written += 1
    return written


def _link_or_copy(src: Path, dst: Path):
    try:
        os.link(src, dst)  # Same drive: no extra disk space
    except OSError:
        shutil.copy2(src, dst)


def export_classification(project, out_dir: str, tags: Optional[Sequence[str]] = None,
                          val_fraction: float = 0.2, seed: int = 0,
                          on_progress: Optional[Callable[[int, int], bool]] = None,
                          augment=None) -> ClassificationExport:
    """
    Write the folder dataset. The split is stratified per tag, and each tag with
    at least two images keeps one in val, so every class is validated.
    Raises ValueError when fewer than two tags have images.
    augment (augmentation.AugmentSettings): extra transformed copies of the
    training images (no mosaic: it would mix classes in one image).
    """
    items = classification_images(project, tags)
    by_tag: Dict[str, List[int]] = {}
    for index, tag in items:
        by_tag.setdefault(tag, []).append(index)
    if len(by_tag) < 2:
        raise ValueError("Classification needs at least two tags, each on at least one image "
                         "(images with exactly one tag are used).")
    folders = {}
    for tag in sorted(by_tag):
        folder = _safe(tag)
        if folder in folders.values():
            folder = f"{folder}_{len(folders)}"
        folders[tag] = folder

    root = Path(out_dir)
    rng = random.Random(seed)
    result = ClassificationExport(str(root), [folders[t] for t in sorted(by_tag)])
    done, total = 0, len(items)
    for tag in sorted(by_tag):
        indices = sorted(by_tag[tag])
        rng.shuffle(indices)
        n_val = int(round(len(indices) * val_fraction))
        if len(indices) >= 2:
            n_val = min(max(n_val, 1), len(indices) - 1)
        else:
            n_val = 0
        for split, chunk in (("val", indices[:n_val]), ("train", indices[n_val:])):
            if not chunk:
                continue
            folder = root / split / folders[tag]
            folder.mkdir(parents=True, exist_ok=True)
            for index in chunk:
                src = Path(project.images[index].path)
                # Prefix with the index: two folders may hold images with the same name
                _link_or_copy(src, folder / f"{index:06d}_{src.name}")
                result.counts.setdefault(split, {}).setdefault(folders[tag], 0)
                result.counts[split][folders[tag]] += 1
                if split == "train" and augment is not None and augment.active:
                    result.augmented += _augment_copies(src, index, folder, augment)
                done += 1
                if on_progress and on_progress(done, total) is False:
                    raise ExportCancelled()
    # Ultralytics wants a val folder with every class; a class with one image goes in both
    for tag in sorted(by_tag):
        val_folder = root / "val" / folders[tag]
        if not val_folder.exists():
            val_folder.mkdir(parents=True, exist_ok=True)
            originals = sorted(f for f in (root / "train" / folders[tag]).iterdir() if "_aug" not in f.stem)
            first = originals[0]
            _link_or_copy(first, val_folder / first.name)
            result.counts.setdefault("val", {})[folders[tag]] = 1
    (root / "tags.txt").write_text("\n".join(f"{folders[t]}\t{t}" for t in sorted(by_tag)), encoding="utf-8")
    return result


@dataclass
class TagPrediction:
    index: int
    tag: str
    confidence: float
    top: List[Tuple[str, float]] = field(default_factory=list)


def is_classifier(weights: str) -> bool:
    """True when the .pt is an Ultralytics classification model."""
    try:
        from ultralytics import YOLO
        return YOLO(weights).task == "classify"
    except Exception:
        return False


def predict_tags(weights: str, items: Sequence[Tuple[int, str]], device: str = "",
                 known_tags: Sequence[str] = (), imgsz: int = 224,
                 should_stop: Callable[[], bool] = lambda: False,
                 on_progress: Optional[Callable[[int, int], None]] = None) -> List[TagPrediction]:
    """
    Classify (index, path) images. Class names that were made filesystem-safe at
    export are mapped back to the project's tag where it matches.
    """
    from ultralytics import YOLO
    model = YOLO(weights)
    if model.task != "classify":
        raise ValueError(f"{Path(weights).name} is a {model.task} model, not a classifier.")
    back = {_safe(t): t for t in known_tags}
    names = model.names
    out = []
    for n, (index, path) in enumerate(items):
        if should_stop():
            break
        kwargs = {"imgsz": imgsz, "verbose": False}
        if device:
            kwargs["device"] = device
        result = model.predict(path, **kwargs)[0]
        probs = result.probs
        if probs is None:
            continue
        order = list(probs.top5)
        conf = [float(c) for c in probs.top5conf.tolist()]
        top = [(back.get(names[k], names[k]), c) for k, c in zip(order, conf)]
        out.append(TagPrediction(index, top[0][0], top[0][1], top))
        if on_progress:
            on_progress(n + 1, len(items))
    return out
