"""
Train / validation / test split export.

YOLO layout (standard Roboflow/Ultralytics style):
    <out>/train/images/<image>   <out>/train/labels/<image stem>.txt
    <out>/valid/images/...       <out>/valid/labels/...
    <out>/test/images/...        <out>/test/labels/...
    <out>/data.yaml, classes.txt

SAM 2 layout (image and JSON side by side, per split):
    <out>/{train,valid,test}/<image> + <image stem>.json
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

    total = len(images)
    done = 0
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

            if fmt == "sam2":
                data = SAM2Exporter.build_image_data(image, done + 1, image_name)
                with open(label_dir / (stem + ".json"), "w", encoding="utf-8") as f:
                    json.dump(data, f, indent=2)
            else:
                # Images without annotations get an empty label file (background)
                lines = pose.label_lines(image) if pose else YOLOExporter.label_lines(image, fmt)
                YOLOExporter.write_label_file(label_dir / (stem + ".txt"), lines)

            done += 1
            if progress and progress(done, total) is False:
                raise ExportCancelled()

    counts = {name: len(imgs) for name, imgs in splits.items()}
    if fmt != "sam2":
        yaml_splits = {name: f"{SPLIT_DIRS[name]}/images" for name, c in counts.items() if c}
        # YOLO training requires a val set; fall back to train if it is empty
        yaml_splits.setdefault("val", yaml_splits.get("train", "train/images"))
        if pose:
            pose.write_yaml(out / "data.yaml", yaml_splits)
            (out / "classes.txt").write_text("".join(f"{n}\n" for n in pose.names), encoding="utf-8")
        else:
            YOLOExporter._write_classes(project, out, yaml_splits)
    _write_split_lists(out, splits, stems)
    return counts


def _write_split_lists(out: Path, splits: Dict[str, List[ImageEntry]],
                       stems: Dict[int, str]):
    """Record which source image went where (useful for reproducibility)."""
    with open(out / "splits.txt", "w", encoding="utf-8") as f:
        for split_name, split_images in splits.items():
            for img in split_images:
                f.write(f"{SPLIT_DIRS[split_name]}\t{stems[id(img)]}\t{img.path}\n")
