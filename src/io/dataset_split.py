"""
Train / validation / test split export.

YOLO layout (standard Roboflow/Ultralytics style):
    <out>/train/images/<image>   <out>/train/labels/<image stem>.txt
    <out>/valid/images/...       <out>/valid/labels/...
    <out>/test/images/...        <out>/test/labels/...
    <out>/data.yaml, classes.txt

SAM 2 layout (image and JSON side by side, per split):
    <out>/{train,valid,test}/<image> + <image stem>.json

With SplitSettings.augment, each training image also gets augmented copies
(<stem>_aug1, <stem>_aug2, ...; see augmentation.py). Validation and test
images are never augmented.
"""
import json
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

from ..models import Project, ImageEntry
from .exporters import YOLOExporter, SAM2Exporter

SPLIT_NAMES = ("train", "val", "test")
# Folder name on disk for each split
SPLIT_DIRS = {"train": "train", "val": "valid", "test": "test"}
DEFAULT_RATIOS = (70, 20, 10)

# progress(done, total) -> False to cancel
ProgressCallback = Callable[[int, int], bool]


class ExportCancelled(Exception):
    pass


@dataclass
class SplitSettings:
    ratios: Sequence[int] = DEFAULT_RATIOS  # percentages for train/val/test
    seed: int = 42
    include_unlabeled: bool = False
    augment: Optional[object] = None  # augmentation.AugmentSettings: extra copies of the training images


def split_counts(n: int, ratios: Sequence[int]) -> List[int]:
    """
    Number of images per split. Uses largest-remainder rounding so the
    counts always add up to n, and gives every split with a non-zero ratio
    at least one image when there are enough images.
    """
    total = sum(ratios)
    if n <= 0 or total <= 0:
        return [0] * len(ratios)
    exact = [n * r / total for r in ratios]
    counts = [int(e) for e in exact]
    leftover = n - sum(counts)
    by_remainder = sorted(range(len(ratios)), key=lambda i: exact[i] - counts[i], reverse=True)
    for i in by_remainder[:leftover]:
        counts[i] += 1
    for i, r in enumerate(ratios):
        if r > 0 and counts[i] == 0:
            donor = max(range(len(ratios)), key=lambda k: counts[k])
            if counts[donor] > 1:
                counts[donor] -= 1
                counts[i] += 1
    return counts


def assign_splits(images: Sequence[ImageEntry], ratios: Sequence[int],
                  seed: int) -> Dict[str, List[ImageEntry]]:
    """Shuffle reproducibly (same seed -> same split) and cut into splits."""
    shuffled = list(images)
    random.Random(seed).shuffle(shuffled)
    result, start = {}, 0
    for name, count in zip(SPLIT_NAMES, split_counts(len(shuffled), ratios)):
        result[name] = shuffled[start:start + count]
        start += count
    return result


def exportable_images(project: Project, include_unlabeled: bool, fmt: str = "") -> List[ImageEntry]:
    """Images to export: those with labels (keypoint instances for 'pose'), or all."""
    if fmt == "pose":
        from .keypoint_io import keypoint_instances
        return [img for img in project.images if include_unlabeled or keypoint_instances(img)]
    return [img for img in project.images
            if include_unlabeled or img.labels]


def proposal_only_images(project: Project):
    """(images whose shapes are all unaccepted proposals, number of such proposals): left out of exports."""
    images = [img for img in project.images if img.annotations and not img.labels]
    return len(images), sum(len(img.annotations) for img in images)


def proposals_hint(project: Project) -> str:
    """Why images with shapes aren't exported, and what to do; '' when nothing is waiting."""
    n_images, n_props = proposal_only_images(project)
    if not n_images:
        return ""
    return (f"{n_images} image(s) have only model proposals ({n_props}) that haven't been accepted, so "
            "they are left out. Accept them first: Review → Accept Proposals & Next (Y) image by image, or "
            "Review → Accept All Proposals in Project.")


def _ensure_size(image: ImageEntry):
    """Images never opened in the viewer have no size yet; read it from the file."""
    if image.width > 0 and image.height > 0:
        return
    from .image_io import image_size
    image.width, image.height = image_size(image.path)


def _unique_stems(images: Sequence[ImageEntry]) -> Dict[int, str]:
    """Output file stem per image; images with the same name get _1, _2, ..."""
    used = set()
    result = {}
    for img in images:
        base = Path(img.filename).stem
        stem, n = base, 0
        while stem.lower() in used:
            n += 1
            stem = f"{base}_{n}"
        used.add(stem.lower())
        result[id(img)] = stem
    return result


def existing_dataset_dirs(output_dir: str, fmt: str) -> List[str]:
    """Non-empty split folders already present in output_dir."""
    out = Path(output_dir)
    if fmt == "sam2":
        candidates = [out / SPLIT_DIRS[s] for s in SPLIT_NAMES]
    else:
        candidates = [out / SPLIT_DIRS[s] / sub for s in SPLIT_NAMES for sub in ("images", "labels")]
    return [str(d) for d in candidates if d.is_dir() and any(d.iterdir())]


def export_split(project: Project, output_dir: str, fmt: str,
                 settings: SplitSettings,
                 progress: Optional[ProgressCallback] = None,
                 pose_options=None) -> Dict[str, int]:
    """
    Copy images and write labels into train/val/test folders.

    fmt: 'detect', 'segment', 'obb', 'pose' (YOLO) or 'sam2'.
    pose_options: keypoint_io.PoseExportOptions for 'pose' (default x, y, visibility).
    Returns the number of images written per split.
    Raises ExportCancelled if progress() returns False, ValueError when the
    keypoint schemas can't form one pose dataset.
    """
    pose = None
    if fmt == "pose":
        from .keypoint_io import YoloPoseConfig, PoseExportOptions
        pose = YoloPoseConfig.build(project, pose_options or PoseExportOptions())
    images = exportable_images(project, settings.include_unlabeled, fmt)
    splits = assign_splits(images, settings.ratios, settings.seed)
    stems = _unique_stems(images)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    augment = settings.augment if settings.augment is not None and settings.augment.active else None
    copies = augment.copies if augment else 0
    total = len(images) + copies * len(splits["train"])
    done = 0
    augmented = []  # (stem, source image) of every augmented copy
    used_stems = {v.lower() for v in stems.values()}
    classes_by_id = {c.id: c for c in project.classes}
    if progress and progress(done, total) is False:
        raise ExportCancelled()

    for split_name, split_images in splits.items():
        if not split_images:
            continue
        split_dir = out / SPLIT_DIRS[split_name]
        if fmt == "sam2":
            image_dir = label_dir = split_dir
        else:
            image_dir = split_dir / "images"
            label_dir = split_dir / "labels"
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)

        for image in split_images:
            _ensure_size(image)
            stem = stems[id(image)]
            image_name = stem + Path(image.filename).suffix
            shutil.copy2(image.path, image_dir / image_name)

            _write_labels(image, fmt, pose, label_dir, stem, image_name, done + 1)

            done += 1
            if progress and progress(done, total) is False:
                raise ExportCancelled()

            if split_name == "train" and augment:
                for aug_stem, entry in _augmented_copies(image, split_images, augment, stem, used_stems,
                                                         classes_by_id, image_dir):
                    _write_labels(entry, fmt, pose, label_dir, aug_stem, Path(entry.path).name, done + 1)
                    augmented.append((aug_stem, image))
                    done += 1
                    if progress and progress(done, total) is False:
                        raise ExportCancelled()

    counts = {name: len(imgs) for name, imgs in splits.items()}
    if augment:
        counts["train"] += len(augmented)
        counts["augmented"] = len(augmented)
    if fmt != "sam2":
        yaml_splits = {name: f"{SPLIT_DIRS[name]}/images" for name, c in counts.items()
                       if c and name in SPLIT_DIRS}
        # YOLO training requires a val set; fall back to train if it is empty
        yaml_splits.setdefault("val", yaml_splits.get("train", "train/images"))
        if pose:
            pose.write_yaml(out / "data.yaml", yaml_splits)
            (out / "classes.txt").write_text("".join(f"{n}\n" for n in pose.names), encoding="utf-8")
        else:
            YOLOExporter._write_classes(project, out, yaml_splits)
    _write_split_lists(out, splits, stems, augmented)
    if augment:
        (out / "augmentation.json").write_text(json.dumps(augment.to_dict(), indent=2), encoding="utf-8")
    return counts


def _write_labels(image: ImageEntry, fmt: str, pose, label_dir: Path, stem: str, image_name: str, number: int):
    if fmt == "sam2":
        data = SAM2Exporter.build_image_data(image, number, image_name)
        with open(label_dir / (stem + ".json"), "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
    else:
        # Images without annotations get an empty label file (background)
        lines = pose.label_lines(image) if pose else YOLOExporter.label_lines(image, fmt)
        YOLOExporter.write_label_file(label_dir / (stem + ".txt"), lines)


def _augmented_copies(image: ImageEntry, pool: Sequence[ImageEntry], augment, stem: str, used_stems: set,
                      classes_by_id: dict, image_dir: Path):
    """Yield (stem, ImageEntry of the written copy) for each augmented output of `image`."""
    from .augmentation import augment as augment_one, rng_for
    from .image_io import imread
    from .label_plotter import save_image
    pixels = imread(image.path)
    if pixels is None:
        return
    index = next(i for i, img in enumerate(pool) if img is image)
    suffix = Path(image.filename).suffix.lower()
    if suffix not in (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"):
        suffix = ".jpg"
    for k in range(augment.copies):
        rng = rng_for(augment, index, k)

        def others(rng=rng):
            if len(pool) < 2:
                return None
            other = pool[int(rng.integers(0, len(pool)))]
            while other is image:
                other = pool[int(rng.integers(0, len(pool)))]
            data = imread(other.path)
            return None if data is None else (data, list(other.labels))

        sample = augment_one(pixels, image.labels, augment, rng, classes_by_id, others)
        aug_stem, n = f"{stem}_aug{k + 1}", 0
        while aug_stem.lower() in used_stems:
            n += 1
            aug_stem = f"{stem}_aug{k + 1}_{n}"
        used_stems.add(aug_stem.lower())
        path = image_dir / (aug_stem + suffix)
        if not save_image(sample.image, str(path)):
            raise OSError(f"Could not write {path}")
        h, w = sample.image.shape[:2]
        yield aug_stem, ImageEntry(path=str(path), filename=path.name, width=w, height=h,
                                   annotations=sample.annotations)


def _write_split_lists(out: Path, splits: Dict[str, List[ImageEntry]],
                       stems: Dict[int, str], augmented=()):
    """Record which source image went where (useful for reproducibility)."""
    with open(out / "splits.txt", "w", encoding="utf-8") as f:
        for split_name, split_images in splits.items():
            for img in split_images:
                f.write(f"{SPLIT_DIRS[split_name]}\t{stems[id(img)]}\t{img.path}\n")
        for aug_stem, img in augmented:
            f.write(f"{SPLIT_DIRS['train']}\t{aug_stem}\t{img.path}\taugmented\n")
