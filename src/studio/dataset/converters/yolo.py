"""
YOLO formats.

materialize_yolo(): write a frozen manifest as an Ultralytics dataset
(images/<split>, labels/<split>, data.yaml). Images are hard-linked from the
blob store when possible. Class indices are the manifest's contiguous indices.

import_yolo(): read a YOLO dataset folder (data.yaml or images/labels folders,
detection / segmentation / OBB / pose lines, prediction files with a trailing
confidence) into a manifest.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from ..manifest import (DatasetManifest, ImageRecord, Instance, KIND_BBOX, KIND_POLYGON, KIND_OBB,
                        KIND_KEYPOINTS, SPLITS)
from .common import ClassTable, ImportReport, find_images, new_record, stable_instance_id, finish

YOLO_TASKS = ("detect", "segment", "obb", "pose")


@dataclass
class MaterializeReport:
    root: str = ""
    data_yaml: str = ""
    counts: Dict[str, int] = field(default_factory=dict)
    instances: Dict[str, int] = field(default_factory=dict)
    skipped_instances: int = 0
    skipped_images: int = 0
    converted_boxes: int = 0
    warnings: List[str] = field(default_factory=list)

    def to_dict(self):
        return dict(self.__dict__)


def _clip01(v: float) -> float:
    return 0.0 if v < 0 else 1.0 if v > 1 else v


def _norm(points, w, h) -> str:
    return " ".join(f"{_clip01(x / w):.6f} {_clip01(y / h):.6f}" for x, y in points)


def _box_line(ci: int, bbox, w, h) -> Optional[str]:
    x, y, bw, bh = bbox
    x0, y0 = max(0.0, x), max(0.0, y)
    x1, y1 = min(float(w), x + bw), min(float(h), y + bh)
    if x1 - x0 <= 0 or y1 - y0 <= 0:
        return None
    return f"{ci} {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}"


def instance_lines(im: ImageRecord, task: str, box_policy: str, report: MaterializeReport,
                   kpt_count: int = 0) -> Optional[List[str]]:
    """Label lines for one image, or None when the image must be left out."""
    w, h = im.width, im.height
    lines = []
    for inst in im.instances:
        ci = inst.class_index
        if task == "detect":
            line = _box_line(ci, inst.bbox, w, h)
        elif task == "segment":
            if inst.kind in (KIND_POLYGON, KIND_OBB) and inst.polygon:
                line = f"{ci} " + _norm(inst.polygon, w, h)
            elif box_policy == "as_polygon" and inst.kind in (KIND_BBOX, KIND_KEYPOINTS):
                x, y, bw, bh = inst.bbox
                line = f"{ci} " + _norm([(x, y), (x + bw, y), (x + bw, y + bh), (x, y + bh)], w, h)
                report.converted_boxes += 1
            else:
                # A box can't be a mask: training on this image without it would teach
                # the model that the object is background, so drop the whole image.
                report.skipped_images += 1
                report.skipped_instances += len(im.instances)
                if len(report.warnings) < 100:
                    report.warnings.append(f"{im.file_name}: has box-only labels, left out of segmentation data")
                return None
        elif task == "obb":
            if inst.kind == KIND_OBB and inst.polygon:
                pts = inst.polygon
            else:
                x, y, bw, bh = inst.bbox
                pts = [(x, y), (x + bw, y), (x + bw, y + bh), (x, y + bh)]
            line = f"{ci} " + _norm(pts, w, h)
        elif task == "pose":
            if inst.kind != KIND_KEYPOINTS:
                report.skipped_instances += 1
                continue
            box = _box_line(ci, inst.bbox, w, h)
            if box is None:
                report.skipped_instances += 1
                continue
            kps = list(inst.keypoints or [])
            kps = (kps + [[0, 0, 0]] * kpt_count)[:kpt_count]
            parts = []
            for x, y, v in kps:
                if v <= 0:
                    parts.append("0.000000 0.000000 0")
                else:
                    parts.append(f"{_clip01(x / w):.6f} {_clip01(y / h):.6f} {int(v)}")
            line = box + " " + " ".join(parts)
        else:
            raise ValueError(f"Unknown YOLO task {task}")
        if line is None:
            report.skipped_instances += 1
            continue
        lines.append(line)
    return lines


def materialize_yolo(manifest: DatasetManifest, out_dir: Path, task: str, workspace_root: Optional[Path] = None,
                     box_policy: str = "skip_image", link: bool = True) -> MaterializeReport:
    """
    Write manifest as a YOLO dataset under out_dir.

    box_policy (segment only): "skip_image" leaves images with box-only labels
    out (default, nothing wrong is learnt), "as_polygon" turns boxes into
    rectangles (reported as converted_boxes, lossy).
    """
    if task not in YOLO_TASKS:
        raise ValueError(f"task must be one of {YOLO_TASKS}")
    out_dir = Path(out_dir)
    report = MaterializeReport(root=str(out_dir))
    kpt_count = 0
    flip_idx: List[int] = []
    if task == "pose":
        counts = {len(c.keypoint_names) for c in manifest.classes if c.keypoint_names}
        if len(counts) != 1:
            raise ValueError("Pose training needs every keypoint class to have the same number of keypoints")
        kpt_count = counts.pop()
        flip = [c.flip_idx for c in manifest.classes if c.keypoint_names and c.flip_idx]
        flip_idx = flip[0] if flip and len(flip[0]) == kpt_count else []

    for split in SPLITS:
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
        report.counts[split] = 0
        report.instances[split] = 0

    index_rows = []
    for im in manifest.images:
        if im.split not in SPLITS:
            continue
        lines = instance_lines(im, task, box_policy, report, kpt_count)
        if lines is None:
            continue
        src = Path(im.resolve_path(workspace_root))
        stem = f"{im.image_id[:12]}_{Path(im.file_name).stem}"[:120]
        dst = out_dir / "images" / im.split / (stem + src.suffix.lower())
        if not dst.exists():
            if link:
                try:
                    os.link(src, dst)
                except OSError:
                    shutil.copy2(src, dst)
            else:
                shutil.copy2(src, dst)
        (out_dir / "labels" / im.split / (stem + ".txt")).write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        report.counts[im.split] += 1
        report.instances[im.split] += len(lines)
        index_rows.append({"image_id": im.image_id, "split": im.split, "file": dst.name,
                           "source": im.source_path, "project_index": im.project_index})

    if report.counts["train"] == 0:
        raise ValueError("No training images after conversion (check the task and the labels)")
    val_dir = "images/val" if report.counts["val"] else "images/train"
    if not report.counts["val"]:
        report.warnings.append("Validation split is empty: validating on the training images "
                               "(metrics will be optimistic)")
    names = {c.index: c.name for c in manifest.classes}
    lines = [f"path: {out_dir.resolve().as_posix()}", "train: images/train", f"val: {val_dir}"]
    if report.counts["test"]:
        lines.append("test: images/test")
    if task == "pose":
        lines.append(f"kpt_shape: [{kpt_count}, 3]")
        if flip_idx:
            lines.append(f"flip_idx: {json.dumps(flip_idx)}")
    lines.append("names:")
    for i in sorted(names):
        lines.append(f"  {i}: {json.dumps(names[i])}")
    (out_dir / "data.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_dir / "index.json").write_text(json.dumps(index_rows), encoding="utf-8")
    report.data_yaml = str(out_dir / "data.yaml")
    (out_dir / "materialize_report.json").write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    return report


def materialized_dir(workspace, version_id: str, task: str, box_policy: str) -> Path:
    key = hashlib.sha1(f"{version_id}|{task}|{box_policy}".encode()).hexdigest()[:10]
    return workspace.root / "cache" / "yolo" / f"{version_id}_{task}_{key}"


def ensure_materialized(workspace, version_id: str, task: str, box_policy: str = "skip_image") -> MaterializeReport:
    """Materialise once per (version, task, policy); versions are immutable so the cache never goes stale."""
    out = materialized_dir(workspace, version_id, task, box_policy)
    rep_file = out / "materialize_report.json"
    if rep_file.exists() and (out / "data.yaml").exists():
        data = json.loads(rep_file.read_text(encoding="utf-8"))
        return MaterializeReport(**data)
    if out.exists():
        shutil.rmtree(out)
    from ..versioning import DatasetStore
    manifest = DatasetStore(workspace).load_manifest(version_id)
    tmp = out.with_name(out.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    report = materialize_yolo(manifest, tmp, task, workspace.root, box_policy)
    from ...safety import replace_with_retry
    replace_with_retry(tmp, out)
    # Paths inside data.yaml / report must point at the final folder
    text = (out / "data.yaml").read_text(encoding="utf-8").replace(tmp.resolve().as_posix(), out.resolve().as_posix())
    (out / "data.yaml").write_text(text, encoding="utf-8")
    report.root = str(out)
    report.data_yaml = str(out / "data.yaml")
    (out / "materialize_report.json").write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    return report


# ---------------------------------------------------------------------------
# Import
# ---------------------------------------------------------------------------

def _read_names(root: Path) -> Optional[List[str]]:
    from ...safety import load_yaml
    for name in ("data.yaml", "dataset.yaml"):
        p = root / name
        if p.exists():
            data = load_yaml(p) or {}
            names = data.get("names")
            if isinstance(names, dict):
                return [str(names[k]) for k in sorted(names, key=int)]
            if isinstance(names, list):
                return [str(n) for n in names]
    for name in ("classes.txt", "labelmap.txt", "obj.names"):
        p = root / name
        if p.exists():
            return [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return None


def _label_for(image: Path, root: Path) -> Optional[Path]:
    parts = list(image.parts)
    # images/<split>/x.jpg -> labels/<split>/x.txt ; <split>/images/x.jpg -> <split>/labels/x.txt
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            cand = Path(*parts[:i], "labels", *parts[i + 1:]).with_suffix(".txt")
            if cand.exists():
                return cand
    for cand in (image.with_suffix(".txt"), image.parent.parent / "labels" / (image.stem + ".txt"),
                 root / "labels" / (image.stem + ".txt")):
        if cand.exists():
            return cand
    return None


def _split_of(image: Path) -> Optional[str]:
    for part in reversed(image.parts):
        p = part.lower()
        if p in ("train", "training"):
            return "train"
        if p in ("val", "valid", "validation"):
            return "val"
        if p in ("test", "testing"):
            return "test"
    return None


def import_yolo(root: Path, class_names: Optional[Sequence[str]] = None,
                keep_splits: bool = True) -> tuple:
    """Read a YOLO dataset folder. Line type is inferred per line (5 = box, 5+3k/5+2k pose, else polygon)."""
    root = Path(root)
    names = list(class_names) if class_names else (_read_names(root) or [])
    from ...safety import load_yaml
    kpt_shape = None
    data_cfg = {}
    if (root / "data.yaml").exists():
        data_cfg = load_yaml(root / "data.yaml") or {}
        kpt_shape = data_cfg.get("kpt_shape")
    classes = ClassTable(names)
    report = ImportReport()
    manifest = DatasetManifest(name=root.name)
    for img_path in find_images(root):
        try:
            rec = new_record(img_path)
        except Exception as e:
            report.skipped_images += 1
            report.warn(f"{img_path.name}: unreadable ({e})")
            continue
        if keep_splits:
            rec.split = _split_of(img_path.relative_to(root))
        label = _label_for(img_path, root)
        W, H = rec.width, rec.height
        if label is not None:
            for n, line in enumerate(label.read_text(encoding="utf-8", errors="replace").splitlines()):
                vals = line.split()
                if len(vals) < 5:
                    continue
                try:
                    cid = int(float(vals[0]))
                    nums = [float(v) for v in vals[1:]]
                except ValueError:
                    report.skipped_instances += 1
                    continue
                while cid >= len(classes.classes):
                    classes.index(f"class_{len(classes.classes)}")
                iid = stable_instance_id(rec.image_id, label.name, n)
                if kpt_shape and len(nums) == 4 + kpt_shape[0] * kpt_shape[1]:
                    cx, cy, bw, bh = nums[:4]
                    k = nums[4:]
                    dims = kpt_shape[1]
                    kps = []
                    for j in range(kpt_shape[0]):
                        x, y = k[j * dims] * W, k[j * dims + 1] * H
                        v = int(k[j * dims + 2]) if dims == 3 else (2 if (x or y) else 0)
                        kps.append([x, y, v])
                    inst = Instance(iid, cid, KIND_KEYPOINTS, [(cx - bw / 2) * W, (cy - bh / 2) * H, bw * W, bh * H],
                                    keypoints=kps, area=bw * bh * W * H)
                elif len(nums) in (4, 5):  # box (+ confidence)
                    cx, cy, bw, bh = nums[:4]
                    inst = Instance(iid, cid, KIND_BBOX, [(cx - bw / 2) * W, (cy - bh / 2) * H, bw * W, bh * H],
                                    area=bw * bh * W * H,
                                    confidence=nums[4] if len(nums) == 5 else None)
                else:
                    coords = nums[: len(nums) - (len(nums) % 2)]
                    pts = [[coords[j] * W, coords[j + 1] * H] for j in range(0, len(coords), 2)]
                    if len(pts) < 3:
                        report.skipped_instances += 1
                        continue
                    xs = [p[0] for p in pts]
                    ys = [p[1] for p in pts]
                    kind = KIND_OBB if len(pts) == 4 and len(nums) == 8 else KIND_POLYGON
                    import numpy as np
                    a = np.asarray(pts)
                    area = 0.5 * abs(np.dot(a[:, 0], np.roll(a[:, 1], 1)) - np.dot(a[:, 1], np.roll(a[:, 0], 1)))
                    inst = Instance(iid, cid, kind, [min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)],
                                    polygon=pts, area=float(area))
                rec.instances.append(inst)
                report.instances += 1
        manifest.images.append(rec)
        report.images += 1
    if kpt_shape:
        k = int(kpt_shape[0])
        names_cfg = data_cfg.get("kpt_names") or {}
        flip = [int(i) for i in data_cfg.get("flip_idx") or []]
        from ....io.keypoint_io import parse_skeleton
        skeleton = parse_skeleton(data_cfg.get("skeleton"), k)
        for ci, c in enumerate(classes.classes):
            own = names_cfg.get(ci, names_cfg.get(str(ci))) if isinstance(names_cfg, dict) else names_cfg
            c.keypoint_names = [str(n) for n in own] if own and len(own) == k else [f"kp{j}" for j in range(k)]
            c.flip_idx = flip if len(flip) == k else []
            c.skeleton = skeleton
    return finish(manifest, classes), report

