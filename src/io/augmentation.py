"""
Offline augmentation: extend the training set with transformed copies of
each training image (Roboflow's "outputs per training example").

Geometric (labels move with the image)
    flip (horizontal / vertical), 90° rotations, crop (random zoom in),
    rotation (± degrees), shear (± degrees, horizontal / vertical), mosaic
Photometric (image only)
    grayscale (share of outputs), hue (± degrees), saturation, brightness and
    exposure (± %), blur and motion blur (up to px), noise (up to % of
    pixels), cutout (rectangles blanked out)

Each output draws its own random values within the chosen ranges, the way
Roboflow does. All geometric steps are combined into one affine matrix: the
image is warped once (one interpolation) and every label goes through
image_transform.transform_annotation, so polygons (with holes), boxes,
oriented boxes, keypoints, lines and points stay exact vectors, clipped to
the image; objects pushed out of the image are dropped. A mirroring
transform swaps left/right keypoints using the class's flip_idx.

Only the training split is augmented (dataset_split.export_split): validation
and test images stay real, so the metrics measure real images.
"""
from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass, field, fields
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from ..models import KeypointAnnotation, OBBAnnotation
from .image_transform import transform_annotations

ROT90_OPTIONS = ("cw", "ccw", "180")
FILL = (0, 0, 0)  # Border fill for rotation / shear (Roboflow fills black)


@dataclass
class AugmentSettings:
    copies: int = 2              # Augmented outputs per training image (the original is kept too)
    # Geometric
    flip_h: bool = False
    flip_v: bool = False
    rot90: List[str] = field(default_factory=list)   # any of ROT90_OPTIONS
    crop: float = 0.0            # Max zoom in, % of the image cut away (0-90)
    rotation: float = 0.0        # ± degrees
    shear_h: float = 0.0         # ± degrees
    shear_v: float = 0.0         # ± degrees
    mosaic: float = 0.0          # % of outputs made as a 2x2 mosaic with three other training images
    # Photometric
    grayscale: float = 0.0       # % of outputs
    hue: float = 0.0             # ± degrees
    saturation: float = 0.0      # ± %
    brightness: float = 0.0      # ± %
    exposure: float = 0.0        # ± %
    blur: float = 0.0            # Up to px (Gaussian)
    motion_blur: float = 0.0     # Up to px (streak length)
    noise: float = 0.0           # Up to % of pixels
    cutout_count: int = 0        # Rectangles per output
    cutout_size: float = 10.0    # Rectangle size, % of the image side
    seed: int = 0

    # -- (de)serialisation (QSettings / JSON) --------------------------------------
    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data) -> "AugmentSettings":
        out = cls()
        if not isinstance(data, dict):
            return out
        for f in fields(cls):
            if f.name in data:
                value = data[f.name]
                try:
                    if f.name == "rot90":
                        value = [v for v in value if v in ROT90_OPTIONS]
                    elif isinstance(getattr(out, f.name), bool):
                        value = bool(value)
                    elif isinstance(getattr(out, f.name), int):
                        value = int(value)
                    else:
                        value = float(value)
                except (TypeError, ValueError):
                    continue
                setattr(out, f.name, value)
        return out

    # -- summary --------------------------------------------------------------------
    @property
    def geometric(self) -> bool:
        return bool(self.flip_h or self.flip_v or self.rot90 or self.crop > 0 or self.rotation > 0
                    or self.shear_h > 0 or self.shear_v > 0 or self.mosaic > 0)

    @property
    def active(self) -> bool:
        return self.copies > 0 and bool(self.steps())

    def steps(self) -> List[str]:
        s = []
        if self.flip_h or self.flip_v:
            s.append("Flip " + " / ".join(n for n, on in (("horizontal", self.flip_h), ("vertical", self.flip_v)) if on))
        if self.rot90:
            s.append("90° rotate (" + ", ".join(self.rot90) + ")")
        if self.crop > 0:
            s.append(f"Crop 0–{self.crop:g}%")
        if self.rotation > 0:
            s.append(f"Rotation ±{self.rotation:g}°")
        if self.shear_h > 0 or self.shear_v > 0:
            s.append(f"Shear ±{self.shear_h:g}° h, ±{self.shear_v:g}° v")
        if self.mosaic > 0:
            s.append(f"Mosaic {self.mosaic:g}%")
        for name, value, unit in (("Grayscale", self.grayscale, "% of outputs"), ("Hue", self.hue, "°"),
                                  ("Saturation", self.saturation, "%"), ("Brightness", self.brightness, "%"),
                                  ("Exposure", self.exposure, "%")):
            if value > 0:
                s.append(f"{name} {'' if name == 'Grayscale' else '±'}{value:g}{unit}")
        if self.blur > 0:
            s.append(f"Blur up to {self.blur:g}px")
        if self.motion_blur > 0:
            s.append(f"Motion blur up to {self.motion_blur:g}px")
        if self.noise > 0:
            s.append(f"Noise up to {self.noise:g}% of pixels")
        if self.cutout_count > 0:
            s.append(f"Cutout {self.cutout_count} × {self.cutout_size:g}%")
        return s

    def summary(self) -> str:
        steps = self.steps()
        if not steps or self.copies <= 0:
            return "No augmentation"
        return f"{self.copies} output(s) per training image: " + "; ".join(steps)


PRESETS: Dict[str, AugmentSettings] = {
    "Light (photos)": AugmentSettings(copies=2, flip_h=True, crop=15, rotation=10, brightness=15, exposure=10,
                                      blur=1),
    "Medium": AugmentSettings(copies=3, flip_h=True, crop=20, rotation=15, shear_h=8, shear_v=8, hue=10,
                              saturation=20, brightness=20, exposure=15, blur=1.5, noise=1),
    "Top-down / microscopy (orientation free)": AugmentSettings(
        copies=3, flip_h=True, flip_v=True, rot90=["cw", "ccw", "180"], rotation=20, brightness=15,
        exposure=10, blur=1, noise=1),
    "Small objects (mosaic)": AugmentSettings(copies=3, flip_h=True, crop=25, mosaic=50, brightness=15,
                                              exposure=10),
}


@dataclass
class AugmentedSample:
    image: np.ndarray                 # 8-bit BGR
    annotations: list
    dropped: int = 0                  # Objects that left the image
    steps: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

def _t(dx: float, dy: float) -> np.ndarray:
    return np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1]], dtype=float)


def _geometry(w: int, h: int, s: AugmentSettings, rng: np.random.Generator) -> Tuple[np.ndarray, int, int, List[str]]:
    """3x3 matrix (continuous pixel coordinates: pixel i covers [i, i+1)), output size, step names."""
    m = np.eye(3)
    steps = []
    # Flip: each output picks one of the chosen flips or none (as Roboflow does)
    flips = [k for k, on in (("h", s.flip_h), ("v", s.flip_v)) if on]
    if flips:
        choice = rng.choice(flips + ["none"])
        if choice == "h":
            m = np.array([[-1, 0, w], [0, 1, 0], [0, 0, 1]], float) @ m
            steps.append("flip h")
        elif choice == "v":
            m = np.array([[1, 0, 0], [0, -1, h], [0, 0, 1]], float) @ m
            steps.append("flip v")
    if s.rot90:
        choice = rng.choice(list(s.rot90) + ["none"])
        if choice == "cw":      # (x, y) -> (h - y, x)
            m = np.array([[0, -1, h], [1, 0, 0], [0, 0, 1]], float) @ m
            w, h = h, w
        elif choice == "ccw":   # (x, y) -> (y, w - x)
            m = np.array([[0, 1, 0], [-1, 0, w], [0, 0, 1]], float) @ m
            w, h = h, w
        elif choice == "180":
            m = np.array([[-1, 0, w], [0, -1, h], [0, 0, 1]], float) @ m
        if choice != "none":
            steps.append(f"rot90 {choice}")
    if s.crop > 0:
        cut = rng.uniform(0, min(s.crop, 90.0)) / 100.0
        if cut > 0.005:
            keep = 1.0 - cut
            ox, oy = rng.uniform(0, w * cut), rng.uniform(0, h * cut)
            scale = 1.0 / keep
            m = np.array([[scale, 0, -ox * scale], [0, scale, -oy * scale], [0, 0, 1]], float) @ m
            steps.append(f"crop {cut * 100:.0f}%")
    cx, cy = w / 2.0, h / 2.0
    if s.rotation > 0:
        angle = rng.uniform(-s.rotation, s.rotation)
        a = math.radians(angle)
        rot = np.array([[math.cos(a), math.sin(a), 0], [-math.sin(a), math.cos(a), 0], [0, 0, 1]], float)
        m = _t(cx, cy) @ rot @ _t(-cx, -cy) @ m
        steps.append(f"rotate {angle:+.1f}°")
    if s.shear_h > 0 or s.shear_v > 0:
        sh = rng.uniform(-s.shear_h, s.shear_h) if s.shear_h > 0 else 0.0
        sv = rng.uniform(-s.shear_v, s.shear_v) if s.shear_v > 0 else 0.0
        shear = np.array([[1, math.tan(math.radians(sh)), 0], [math.tan(math.radians(sv)), 1, 0], [0, 0, 1]], float)
        m = _t(cx, cy) @ shear @ _t(-cx, -cy) @ m
        steps.append(f"shear {sh:+.1f}°/{sv:+.1f}°")
    return m, w, h, steps


def warp_image(image: np.ndarray, m: np.ndarray, w: int, h: int) -> np.ndarray:
    if np.allclose(m, np.eye(3)) and image.shape[1] == w and image.shape[0] == h:
        return image.copy()
    # OpenCV puts pixel centres at integers; the matrix uses continuous coordinates (centre = i + 0.5)
    cv_m = _t(-0.5, -0.5) @ m @ _t(0.5, 0.5)
    exact = np.allclose(m[:2, :2], np.round(m[:2, :2]))  # flips / 90° turns: no resampling
    return cv2.warpAffine(image, cv_m[:2], (w, h), flags=cv2.INTER_NEAREST if exact else cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=FILL)


def _flip_keypoints(annotations, classes_by_id: Dict[int, object]):
    """After a mirroring transform, left/right keypoints trade places (class flip_idx)."""
    for ann in annotations:
        if not isinstance(ann, KeypointAnnotation):
            continue
        cls = classes_by_id.get(ann.class_id)
        flip = getattr(getattr(cls, "keypoints", None), "flip_idx", None)
        if flip and len(flip) == len(ann.keypoints):
            ann.keypoints = [ann.keypoints[j] for j in flip]


def _refit_obbs(annotations):
    """Shear turns an oriented box into a parallelogram: fit the tightest rectangle again."""
    for ann in annotations:
        if isinstance(ann, OBBAnnotation) and len(ann.points) == 4:
            rect = cv2.minAreaRect(np.array(ann.points, dtype=np.float32))
            ann.points = [(float(x), float(y)) for x, y in cv2.boxPoints(rect)]


def apply_geometry(image: np.ndarray, annotations, m: np.ndarray, w: int, h: int,
                   classes_by_id: Optional[Dict[int, object]] = None) -> Tuple[np.ndarray, list, int]:
    out_image = warp_image(image, m, w, h)
    anns, dropped = transform_annotations(annotations, m, w, h)
    a = m[:2, :2]
    if np.linalg.det(a) < 0:
        _flip_keypoints(anns, classes_by_id or {})
    # Angles not preserved (shear): oriented boxes need refitting
    c0, c1 = a[:, 0], a[:, 1]
    if abs(float(c0 @ c1)) > 1e-6 * (np.linalg.norm(c0) * np.linalg.norm(c1)) or \
            not np.isclose(np.linalg.norm(c0), np.linalg.norm(c1)):
        _refit_obbs(anns)
    return out_image, anns, dropped


# ---------------------------------------------------------------------------
# Mosaic
# ---------------------------------------------------------------------------

def mosaic(parts: Sequence[Tuple[np.ndarray, list]], w: int, h: int,
           classes_by_id: Optional[Dict[int, object]] = None) -> Tuple[np.ndarray, list, int]:
    """
    2x2 grid at w x h around a random-free centre (the middle): each of the
    four (image, annotations) fills its quadrant (scaled to cover it, centre
    cropped), labels clipped to the quadrant.
    """
    canvas = np.zeros((h, w, 3), np.uint8)
    canvas[:] = FILL
    qx, qy = w // 2, h // 2
    quads = [(0, 0, qx, qy), (qx, 0, w - qx, qy), (0, qy, qx, h - qy), (qx, qy, w - qx, h - qy)]
    out, dropped = [], 0
    for (img, anns), (x0, y0, qw, qh) in zip(parts, quads):
        ih, iw = img.shape[:2]
        scale = max(qw / iw, qh / ih)
        ox, oy = (iw * scale - qw) / 2.0, (ih * scale - qh) / 2.0
        local = np.array([[scale, 0, -ox], [0, scale, -oy], [0, 0, 1]], float)
        piece, local_anns, d = apply_geometry(img, anns, local, qw, qh, classes_by_id)
        canvas[y0:y0 + qh, x0:x0 + qw] = piece
        moved, _ = transform_annotations(local_anns, _t(x0, y0), w, h)
        out += moved
        dropped += d
    return canvas, out, dropped


# ---------------------------------------------------------------------------
# Photometric
# ---------------------------------------------------------------------------

def photometric(image: np.ndarray, s: AugmentSettings, rng: np.random.Generator) -> Tuple[np.ndarray, List[str]]:
    img = image
    steps = []
    if s.grayscale > 0 and rng.uniform(0, 100) < s.grayscale:
        img = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        steps.append("grayscale")
    if s.hue > 0 or s.saturation > 0:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
        if s.hue > 0:
            dh = rng.uniform(-s.hue, s.hue)
            hsv[..., 0] = (hsv[..., 0] + dh / 2.0) % 180.0  # OpenCV hue is degrees / 2
            steps.append(f"hue {dh:+.0f}°")
        if s.saturation > 0:
            ds = rng.uniform(-s.saturation, s.saturation)
            hsv[..., 1] = np.clip(hsv[..., 1] * (1 + ds / 100.0), 0, 255)
            steps.append(f"saturation {ds:+.0f}%")
        img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    if s.brightness > 0:
        db = rng.uniform(-s.brightness, s.brightness)
        img = np.clip(img.astype(np.float32) * (1 + db / 100.0), 0, 255).astype(np.uint8)
        steps.append(f"brightness {db:+.0f}%")
    if s.exposure > 0:
        # In linear light: like opening or closing the aperture (highlights saturate, shadows lift)
        de = rng.uniform(-s.exposure, s.exposure)
        lut = np.clip(((np.arange(256) / 255.0) ** 2.2 * (1 + de / 100.0)) ** (1 / 2.2) * 255, 0, 255)
        img = cv2.LUT(img, lut.astype(np.uint8))
        steps.append(f"exposure {de:+.0f}%")
    if s.blur > 0:
        r = rng.uniform(0, s.blur)
        if r >= 0.25:
            img = cv2.GaussianBlur(img, (0, 0), sigmaX=r)
            steps.append(f"blur {r:.1f}px")
    if s.motion_blur > 0:
        length = int(round(rng.uniform(0, s.motion_blur)))
        if length >= 2:
            k = np.zeros((length, length), np.float32)
            k[length // 2, :] = 1.0 / length
            angle = rng.uniform(0, 180)
            k = cv2.warpAffine(k, cv2.getRotationMatrix2D(((length - 1) / 2, (length - 1) / 2), angle, 1.0),
                               (length, length))
            k /= max(float(k.sum()), 1e-6)
            img = cv2.filter2D(img, -1, k)
            steps.append(f"motion blur {length}px")
    if s.noise > 0:
        share = rng.uniform(0, s.noise) / 100.0
        if share > 0:
            img = img.copy()
            hit = rng.random(img.shape[:2]) < share
            n = int(hit.sum())
            img[hit] = rng.integers(0, 256, size=(n, img.shape[2]), dtype=np.uint8)
            steps.append(f"noise {share * 100:.1f}%")
    if s.cutout_count > 0:
        img = img.copy()
        h, w = img.shape[:2]
        cw, ch = max(1, int(w * s.cutout_size / 100)), max(1, int(h * s.cutout_size / 100))
        for _ in range(s.cutout_count):
            x, y = int(rng.integers(0, max(1, w - cw + 1))), int(rng.integers(0, max(1, h - ch + 1)))
            img[y:y + ch, x:x + cw] = 0
        steps.append(f"cutout {s.cutout_count}")
    return img, steps


# ---------------------------------------------------------------------------
# One output
# ---------------------------------------------------------------------------

def augment(image: np.ndarray, annotations, settings: AugmentSettings, rng: np.random.Generator,
            classes_by_id: Optional[Dict[int, object]] = None,
            others: Optional[Callable[[], Optional[Tuple[np.ndarray, list]]]] = None) -> AugmentedSample:
    """
    One augmented copy of an 8-bit BGR image and its annotations (not modified).
    `others()` returns another random training image + annotations, for mosaic.
    """
    from .label_plotter import to_bgr8
    img = to_bgr8(image)
    anns = [copy.deepcopy(a) for a in annotations]
    steps, dropped = [], 0
    if settings.mosaic > 0 and others is not None and rng.uniform(0, 100) < settings.mosaic:
        parts = [(img, anns)]
        for _ in range(3):
            other = others()
            if other is None:
                break
            parts.append((to_bgr8(other[0]), other[1]))
        if len(parts) == 4:
            h, w = img.shape[:2]
            order = list(rng.permutation(4))
            img, anns, d = mosaic([parts[i] for i in order], w, h, classes_by_id)
            dropped += d
            steps.append("mosaic")
    h, w = img.shape[:2]
    m, nw, nh, geo_steps = _geometry(w, h, settings, rng)
    if geo_steps:
        img, anns, d = apply_geometry(img, anns, m, nw, nh, classes_by_id)
        dropped += d
        steps += geo_steps
    img, photo_steps = photometric(img, settings, rng)
    return AugmentedSample(img, anns, dropped, steps + photo_steps)


def rng_for(settings: AugmentSettings, image_index: int, copy_index: int) -> np.random.Generator:
    """Same settings + seed -> same augmented dataset."""
    return np.random.default_rng([int(settings.seed), int(image_index), int(copy_index)])
