"""
Dataset integrity checks: corrupted / unreadable images, exact and
near-duplicate images, and invalid annotations.

Issues reference images by manifest image_id and (when the manifest came from
a project) the project image index, so the UI can open the image in the
Annotation Studio.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from src.io.image_io import imread as _imread  # unicode-safe, EXIF orientation applied

from .manifest import DatasetManifest, ImageRecord, KIND_POLYGON, KIND_OBB, KIND_KEYPOINTS

ERROR = "error"
WARNING = "warning"


@dataclass
class ValidationIssue:
    severity: str
    code: str
    message: str
    image_id: str = ""
    file_name: str = ""
    instance_id: str = ""
    project_index: Optional[int] = None


@dataclass
class ValidationReport:
    issues: List[ValidationIssue] = field(default_factory=list)
    duplicate_groups: List[List[str]] = field(default_factory=list)       # exact (same bytes)
    near_duplicate_groups: List[List[str]] = field(default_factory=list)  # perceptual hash
    corrupted: List[str] = field(default_factory=list)

    @property
    def errors(self) -> List[ValidationIssue]:
        return [i for i in self.issues if i.severity == ERROR]

    @property
    def warnings(self) -> List[ValidationIssue]:
        return [i for i in self.issues if i.severity == WARNING]

    def summary(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for i in self.issues:
            out[i.code] = out.get(i.code, 0) + 1
        return out


def dhash(path: str, size: int = 8) -> Optional[int]:
    """64-bit difference hash; robust to re-encoding and resizing."""
    import cv2
    img = _imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    small = cv2.resize(img, (size + 1, size), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int(sum(1 << i for i, b in enumerate(bits) if b))


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def check_image_readable(path: str) -> Optional[str]:
    """None if the image decodes fully, otherwise a reason."""
    try:
        from PIL import Image
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            im.load()  # verify() doesn't decode pixel data; load() catches truncation
        return None
    except FileNotFoundError:
        return "file not found"
    except Exception as e:  # PIL raises many types for corrupt data
        return f"cannot decode ({type(e).__name__}: {e})"


def _instance_issues(im: ImageRecord, num_classes: int, keypoint_counts: Dict[int, int]) -> List[ValidationIssue]:
    issues = []
    W, H = im.width, im.height

    def add(sev, code, msg, inst):
        issues.append(ValidationIssue(sev, code, msg, im.image_id, im.file_name, inst.instance_id, im.project_index))

    seen = set()
    for inst in im.instances:
        if not (0 <= inst.class_index < num_classes):
            add(ERROR, "unknown_class", f"class index {inst.class_index} not in class list", inst)
        x, y, w, h = inst.bbox
        if w <= 0 or h <= 0:
            add(ERROR, "degenerate_box", "box has zero or negative size", inst)
        elif W and H and (x + w <= 0 or y + h <= 0 or x >= W or y >= H):
            add(ERROR, "outside_image", "shape lies completely outside the image", inst)
        elif W and H and (x < -1 or y < -1 or x + w > W + 1 or y + h > H + 1):
            add(WARNING, "partly_outside", "shape extends past the image border (will be clipped)", inst)
        elif w * h < 4:
            add(WARNING, "tiny", f"very small shape ({w:.1f} x {h:.1f} px)", inst)
        if inst.kind in (KIND_POLYGON, KIND_OBB):
            pts = np.asarray(inst.polygon or [], dtype=float)
            if len(pts) < 3:
                add(ERROR, "invalid_polygon", "polygon has fewer than 3 vertices", inst)
            elif inst.kind == KIND_OBB and len(pts) != 4:
                add(ERROR, "invalid_obb", "oriented box must have 4 corners", inst)
            elif not np.isfinite(pts).all():
                add(ERROR, "invalid_polygon", "polygon has non-finite coordinates", inst)
            else:
                x_, y_ = pts[:, 0], pts[:, 1]
                area = 0.5 * abs(np.dot(x_, np.roll(y_, 1)) - np.dot(y_, np.roll(x_, 1)))
                if area < 1.0:
                    add(ERROR, "zero_area_polygon", "polygon encloses (almost) no area", inst)
        if inst.kind == KIND_KEYPOINTS:
            expected = keypoint_counts.get(inst.class_index, 0)
            n = len(inst.keypoints or [])
            if expected and n != expected:
                add(ERROR, "keypoint_count", f"{n} keypoints, class schema has {expected}", inst)
            if not any(k[2] > 0 for k in (inst.keypoints or [])):
                add(WARNING, "no_keypoints", "instance has no labelled keypoints", inst)
        key = (inst.class_index, inst.kind, tuple(round(v, 1) for v in inst.bbox))
        if key in seen:
            add(WARNING, "duplicate_shape", "identical shape of the same class appears twice", inst)
        seen.add(key)
    return issues


def validate_manifest(manifest: DatasetManifest, workspace_root=None, check_decode: bool = True,
                      near_duplicates: bool = True, near_threshold: int = 4,
                      progress: Optional[Callable[[int, int], bool]] = None) -> ValidationReport:
    report = ValidationReport()
    n_cls = len(manifest.classes)
    kp_counts = {c.index: len(c.keypoint_names) for c in manifest.classes if c.keypoint_names}

    by_id: Dict[str, List[ImageRecord]] = {}
    hashes: List[Tuple[int, ImageRecord]] = []
    total = len(manifest.images)
    for done, im in enumerate(manifest.images):
        by_id.setdefault(im.image_id, []).append(im)
        path = im.resolve_path(workspace_root)
        if check_decode:
            reason = check_image_readable(path)
            if reason:
                report.corrupted.append(im.image_id)
                report.issues.append(ValidationIssue(ERROR, "corrupted_image", reason, im.image_id,
                                                     im.file_name, project_index=im.project_index))
                continue
        if im.width <= 0 or im.height <= 0:
            report.issues.append(ValidationIssue(ERROR, "unknown_size", "image size unknown", im.image_id,
                                                 im.file_name, project_index=im.project_index))
        report.issues.extend(_instance_issues(im, n_cls, kp_counts))
        if not im.instances:
            report.issues.append(ValidationIssue(WARNING, "no_labels", "image has no accepted labels "
                                                 "(used as a background image)", im.image_id, im.file_name,
                                                 project_index=im.project_index))
        if im.excluded_proposals:
            report.issues.append(ValidationIssue(
                WARNING, "unreviewed_proposals",
                f"{im.excluded_proposals} unreviewed proposal(s) excluded from ground truth",
                im.image_id, im.file_name, project_index=im.project_index))
        if near_duplicates:
            h = dhash(path)
            if h is not None:
                hashes.append((h, im))
        if progress and progress(done + 1, total) is False:
            raise InterruptedError()

    for image_id, ims in by_id.items():
        if len(ims) > 1:
            report.duplicate_groups.append([image_id])
            for im in ims[1:]:
                report.issues.append(ValidationIssue(
                    WARNING, "duplicate_image", f"same image content as {ims[0].file_name}",
                    im.image_id, im.file_name, project_index=im.project_index))

    if near_duplicates and hashes:
        report.near_duplicate_groups = _cluster_near(hashes, near_threshold)
        for group in report.near_duplicate_groups:
            if len(group) > 1:
                names = [manifest.image_by_id(g).file_name for g in group[:4]]
                for gid in group[1:]:
                    im = manifest.image_by_id(gid)
                    report.issues.append(ValidationIssue(
                        WARNING, "near_duplicate", f"looks like {names[0]} (group of {len(group)})",
                        gid, im.file_name if im else "", project_index=im.project_index if im else None))
    return report


def _cluster_near(hashes: Sequence[Tuple[int, ImageRecord]], threshold: int) -> List[List[str]]:
    """Union-find over pairs closer than threshold bits (distinct image ids only)."""
    ids = []
    seen = set()
    hs = []
    for h, im in hashes:
        if im.image_id in seen:
            continue
        seen.add(im.image_id)
        ids.append(im.image_id)
        hs.append(h)
    parent = list(range(len(ids)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    arr = np.array(hs, dtype=np.uint64)
    for i in range(len(ids)):
        if i + 1 >= len(ids):
            break
        x = np.bitwise_xor(arr[i + 1:], arr[i])
        # popcount on uint64
        d = np.array([bin(int(v)).count("1") for v in x]) if len(x) < 2000 else _popcount(x)
        for j in np.flatnonzero(d <= threshold):
            a, b = find(i), find(i + 1 + int(j))
            if a != b:
                parent[b] = a
    groups: Dict[int, List[str]] = {}
    for i, image_id in enumerate(ids):
        groups.setdefault(find(i), []).append(image_id)
    return [g for g in groups.values() if len(g) > 1]


def _popcount(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.uint64)
    c = np.zeros(x.shape, dtype=np.int64)
    for shift in range(0, 64, 8):
        c += np.array([bin(b).count("1") for b in range(256)])[((x >> np.uint64(shift)) & np.uint64(0xFF)).astype(int)]
    return c
