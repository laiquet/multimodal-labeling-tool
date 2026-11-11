"""
Keypoint (landmark / pose) annotations - pure Python, no Qt dependencies.

A keypoint instance is one object: a bounding box, a class, and one point per
keypoint of its class's schema, in schema order. Every point has a visibility:

    0 = not labeled (missing; coordinates are meaningless)
    1 = labeled but occluded (position estimated)
    2 = labeled and visible

These are the COCO / Ultralytics values, so exports need no translation.
Coordinates are image pixels (continuous; pixel (i, j) covers [i, i+1) x [j, j+1)).
"""
import colorsys
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .annotation import BBoxAnnotation

NOT_LABELED = 0
OCCLUDED = 1
VISIBLE = 2
VISIBILITY_NAMES = {NOT_LABELED: "not labeled", OCCLUDED: "occluded", VISIBLE: "visible"}


def keypoint_color(index: int) -> str:
    """Distinct, stable colour per keypoint index (the same point looks the same in every instance)."""
    hue = (index * 0.618033988749895 + 0.08) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.85, 1.0)
    return f"#{int(r * 255):02x}{int(g * 255):02x}{int(b * 255):02x}"


@dataclass
class Keypoint:
    x: float = 0.0
    y: float = 0.0
    visibility: int = NOT_LABELED

    @property
    def labeled(self) -> bool:
        return self.visibility > NOT_LABELED

    def as_tuple(self) -> Tuple[float, float, int]:
        return (self.x, self.y, self.visibility)


@dataclass
class KeypointSchema:
    """
    The keypoints an object class has, in order.

    skeleton: pairs of 0-based keypoint indices drawn as lines.
    flip_idx: for each keypoint, the index it becomes when the image is
        mirrored left-right (left_eye <-> right_eye). Empty = not defined;
        Ultralytics then disables left-right flip augmentation.
    """
    names: List[str] = field(default_factory=list)
    skeleton: List[Tuple[int, int]] = field(default_factory=list)
    flip_idx: List[int] = field(default_factory=list)
    # Template: where each keypoint sits on a typical object, scaled so the
    # larger side is 1 (aspect kept). Empty = no template. Dropped into a
    # drawn box by the Keypoints tool.
    layout: List[Tuple[float, float]] = field(default_factory=list)

    @property
    def num_keypoints(self) -> int:
        return len(self.names)

    @property
    def has_template(self) -> bool:
        return bool(self.layout) and len(self.layout) == len(self.names)

    def copy(self) -> "KeypointSchema":
        return KeypointSchema(list(self.names), [tuple(e) for e in self.skeleton], list(self.flip_idx),
                              [tuple(p) for p in self.layout])

    def template_keypoints(self, x: float, y: float, width: float, height: float,
                           mirror: bool = False) -> List["Keypoint"]:
        """
        The template stretched into the box (x, y, width, height), every point
        visible. mirror: flipped left-right, with left/right keypoints swapped
        through flip_idx (as YOLO's flip augmentation does).
        """
        if not self.has_template:
            return [Keypoint() for _ in self.names]
        xs = [p[0] for p in self.layout]
        ys = [p[1] for p in self.layout]
        x0, y0 = min(xs), min(ys)
        sx, sy = max(xs) - x0, max(ys) - y0
        inset = 0.04  # Keep points off the box edge
        bx, by = x + width * inset, y + height * inset
        bw, bh = width * (1 - 2 * inset), height * (1 - 2 * inset)
        points = []
        for px, py in self.layout:
            u = (px - x0) / sx if sx > 1e-9 else 0.5
            v = (py - y0) / sy if sy > 1e-9 else 0.5
            if mirror:
                u = 1.0 - u
            points.append((bx + u * bw, by + v * bh))
        if mirror and len(self.flip_idx) == len(points):
            points = [points[self.flip_idx[i]] for i in range(len(points))]
        return [Keypoint(px, py, VISIBLE) for px, py in points]

    def validate(self) -> List[str]:
        """Problems that make the schema unusable; empty when it is fine."""
        errors = []
        if not self.names:
            errors.append("The schema needs at least one keypoint.")
        stripped = [n.strip() for n in self.names]
        if any(not n for n in stripped):
            errors.append("Every keypoint needs a name.")
        seen, dupes = set(), set()
        for n in stripped:
            (dupes if n.lower() in seen else seen).add(n.lower())
        if dupes:
            errors.append(f"Keypoint names must be unique: {', '.join(sorted(dupes))}")
        k = len(self.names)
        for a, b in self.skeleton:
            if not (0 <= a < k and 0 <= b < k) or a == b:
                errors.append(f"Skeleton line {a + 1}-{b + 1} doesn't connect two different keypoints.")
                break
        if self.flip_idx:
            errors.extend(flip_idx_errors(self.flip_idx, k))
        if self.layout and len(self.layout) != k:
            errors.append("The template has a different number of points than the schema.")
        return errors

    def to_dict(self) -> dict:
        data = {"names": list(self.names), "skeleton": [list(e) for e in self.skeleton],
                "flip_idx": list(self.flip_idx)}
        if self.layout:
            data["layout"] = [[round(x, 4), round(y, 4)] for x, y in self.layout]
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "KeypointSchema":
        return cls(names=[str(n) for n in data.get("names", [])],
                   skeleton=[(int(a), int(b)) for a, b in data.get("skeleton", [])],
                   flip_idx=[int(i) for i in data.get("flip_idx", [])],
                   layout=[(float(x), float(y)) for x, y in data.get("layout", [])])


def normalize_layout(points: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """Shift to the origin and scale so the larger side of the points' extent is 1 (aspect kept)."""
    if not points:
        return []
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x0, y0 = min(xs), min(ys)
    size = max(max(xs) - x0, max(ys) - y0) or 1.0
    return [((x - x0) / size, (y - y0) / size) for x, y in points]


def mirror_keypoints(keypoints: List["Keypoint"], box: Tuple[float, float, float, float],
                     flip_idx: Sequence[int]) -> List["Keypoint"]:
    """Flip an instance left-right inside its box; left/right twins swap through flip_idx."""
    x, _, w, _ = box
    flipped = [Keypoint(2 * x + w - k.x, k.y, k.visibility) if k.labeled else Keypoint() for k in keypoints]
    if len(flip_idx) == len(flipped):
        flipped = [flipped[flip_idx[i]] for i in range(len(flipped))]
    return flipped


def flip_idx_errors(flip_idx: Sequence[int], k: int) -> List[str]:
    """flip_idx must be a permutation of 0..k-1 that undoes itself (a pairing)."""
    if len(flip_idx) != k:
        return [f"flip_idx has {len(flip_idx)} entries but there are {k} keypoints."]
    if sorted(flip_idx) != list(range(k)):
        return ["flip_idx must list every keypoint exactly once."]
    if any(flip_idx[flip_idx[i]] != i for i in range(k)):
        return ["flip_idx pairs must be mutual (if A flips to B, B must flip to A)."]
    return []


_SIDE_TOKENS = {"left": "right", "right": "left", "l": "r", "r": "l"}


def _mirror_name(name: str) -> Optional[str]:
    """'left_eye' -> 'right_eye', 'L-wing' -> 'R-wing'; None when the name has no side."""
    parts = re.split(r"([_\-\s.]+)", name)
    changed = False
    for i, part in enumerate(parts):
        swap = _SIDE_TOKENS.get(part.lower())
        if swap is None:
            # Also camelCase / glued prefixes: leftEye, rightEye
            m = re.match(r"^(left|right)(?=[A-Z0-9])", part, re.IGNORECASE)
            if not m:
                continue
            head = m.group(1)
            swap = _SIDE_TOKENS[head.lower()]
            tail = part[len(head):]
        else:
            head, tail = part, ""
        if head.isupper():
            swap = swap.upper()
        elif head[:1].isupper():
            swap = swap.capitalize()
        parts[i] = swap + tail
        changed = True
    return "".join(parts) if changed else None


def auto_flip_idx(names: Sequence[str]) -> List[int]:
    """Pair keypoints whose names differ only by left/right (l/r); others map to themselves."""
    lookup = {n.lower(): i for i, n in enumerate(names)}
    result = list(range(len(names)))
    for i, name in enumerate(names):
        mirror = _mirror_name(name)
        j = lookup.get(mirror.lower()) if mirror else None
        if j is not None and j != i:
            result[i] = j
    # Keep only mutual pairs
    return [j if result[j] == i else i for i, j in enumerate(result)]


@dataclass
class KeypointAnnotation(BBoxAnnotation):
    """
    One object with keypoints. It is a bounding box too (x, y, width, height),
    so everything that works with boxes - exports, measurements, matching,
    copying - works with keypoint instances.

    auto_box: the box follows the labeled keypoints (plus a margin) until the
    user draws or resizes it.
    """
    keypoints: List[Keypoint] = field(default_factory=list)
    auto_box: bool = True

    @property
    def num_labeled(self) -> int:
        return sum(1 for k in self.keypoints if k.labeled)

    @property
    def num_occluded(self) -> int:
        return sum(1 for k in self.keypoints if k.visibility == OCCLUDED)

    def resize_keypoints(self, count: int):
        """Pad with not-labeled points or drop extra ones so there are `count`."""
        if len(self.keypoints) < count:
            self.keypoints.extend(Keypoint() for _ in range(count - len(self.keypoints)))
        else:
            del self.keypoints[count:]

    def remap_keypoints(self, mapping: Sequence[Optional[int]]):
        """mapping[new_index] = old index to keep there, or None for a new (not labeled) point."""
        old = self.keypoints
        self.keypoints = [
            Keypoint(old[m].x, old[m].y, old[m].visibility) if m is not None and 0 <= m < len(old) else Keypoint()
            for m in mapping
        ]

    def keypoint_bounds(self) -> Optional[Tuple[float, float, float, float]]:
        pts = [(k.x, k.y) for k in self.keypoints if k.labeled]
        if not pts:
            return None
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        return min(xs), min(ys), max(xs), max(ys)

    def fit_box(self, image_width: int = 0, image_height: int = 0,
                margin: float = 0.1, min_pad: float = 4.0) -> bool:
        """
        Set the box around the labeled keypoints with a margin (fraction of
        their extent, at least `min_pad` px), clipped to the image when its
        size is given. Returns False (box unchanged) without labeled points.
        """
        bounds = self.keypoint_bounds()
        if bounds is None:
            return False
        x0, y0, x1, y1 = bounds
        pad_x = max(min_pad, (x1 - x0) * margin)
        pad_y = max(min_pad, (y1 - y0) * margin)
        x0, y0, x1, y1 = x0 - pad_x, y0 - pad_y, x1 + pad_x, y1 + pad_y
        if image_width > 0 and image_height > 0:
            x0, y0 = max(0.0, x0), max(0.0, y0)
            x1, y1 = min(float(image_width), x1), min(float(image_height), y1)
        self.x, self.y, self.width, self.height = x0, y0, max(0.0, x1 - x0), max(0.0, y1 - y0)
        return True

    def keypoints_snapshot(self) -> Tuple[Tuple[float, float, int], ...]:
        return tuple(k.as_tuple() for k in self.keypoints)

    def restore_keypoints(self, snapshot) -> None:
        self.keypoints = [Keypoint(x, y, v) for x, y, v in snapshot]


def schema_mapping_by_name(old: Optional[KeypointSchema], new: KeypointSchema) -> List[Optional[int]]:
    """For changing an instance's class: keep points whose names exist in both schemas."""
    if old is None:
        return [None] * new.num_keypoints
    lookup: Dict[str, int] = {n.lower(): i for i, n in enumerate(old.names)}
    return [lookup.get(n.lower()) for n in new.names]


# The standard COCO person schema (17 keypoints), a common starting point
COCO_PERSON = KeypointSchema(
    names=["nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder",
           "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
           "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle"],
    skeleton=[(a - 1, b - 1) for a, b in [
        (16, 14), (14, 12), (17, 15), (15, 13), (12, 13), (6, 12), (7, 13), (6, 7), (6, 8),
        (7, 9), (8, 10), (9, 11), (2, 3), (1, 2), (1, 3), (2, 4), (3, 5), (4, 6), (5, 7)]],
    flip_idx=[0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15],
    # A person facing the camera: their left side is on the image's right
    layout=normalize_layout([
        (0.50, 0.08), (0.54, 0.05), (0.46, 0.05), (0.58, 0.07), (0.42, 0.07),
        (0.68, 0.24), (0.32, 0.24), (0.76, 0.40), (0.24, 0.40), (0.80, 0.55), (0.20, 0.55),
        (0.61, 0.55), (0.39, 0.55), (0.62, 0.76), (0.38, 0.76), (0.62, 0.96), (0.38, 0.96),
    ]),
)
