"""
Display-only image adjustments: brightness, contrast, gamma, CLAHE, invert,
and a display window for 16-bit images (microscopy TIFF/PNG).

Nothing here changes the image file, SAM input or exports: it only decides
what the canvas shows. Pure numpy/OpenCV so it can be tested without Qt.
"""
from dataclasses import dataclass, asdict
from typing import Optional, Tuple

import numpy as np


@dataclass
class DisplaySettings:
    brightness: float = 0.0      # -1..1, added after contrast (fraction of full range)
    contrast: float = 1.0        # 0.1..4, around mid-grey
    gamma: float = 1.0           # 0.1..5, >1 brightens shadows
    clahe: bool = False          # local contrast (Contrast Limited Adaptive Histogram Equalization)
    clahe_clip: float = 2.0
    invert: bool = False
    # Display window for >8-bit images, as fractions of the full range; None = automatic (percentiles)
    window: Optional[Tuple[float, float]] = None

    @property
    def is_identity(self) -> bool:
        return (self.brightness == 0.0 and self.contrast == 1.0 and self.gamma == 1.0
                and not self.clahe and not self.invert)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "DisplaySettings":
        known = {k: v for k, v in (data or {}).items() if k in cls.__dataclass_fields__}
        if known.get("window") is not None:
            known["window"] = tuple(known["window"])
        return cls(**known)


def needs_window(image: np.ndarray) -> bool:
    """True for images with more than 8 bits per channel (or float data)."""
    return image.dtype != np.uint8


def auto_window(image: np.ndarray, low_pct: float = 0.5, high_pct: float = 99.5) -> Tuple[float, float]:
    """Display window (low, high) in the image's own units from percentiles."""
    sample = image if image.size <= 4_000_000 else image.reshape(-1)[:: max(1, image.size // 4_000_000)]
    low, high = np.percentile(sample, [low_pct, high_pct])
    if high <= low:
        high = low + 1
    return float(low), float(high)


def full_range(image: np.ndarray) -> Tuple[float, float]:
    if np.issubdtype(image.dtype, np.integer):
        info = np.iinfo(image.dtype)
        return float(info.min), float(info.max)
    return float(np.nanmin(image)), float(np.nanmax(image))


def to_8bit(image: np.ndarray, settings: DisplaySettings) -> np.ndarray:
    """Map any bit depth to uint8 using the settings' window (automatic when None)."""
    if image.dtype == np.uint8:
        return image
    if settings.window is None:
        low, high = auto_window(image)
    else:
        lo, hi = full_range(image)
        low = lo + settings.window[0] * (hi - lo)
        high = lo + settings.window[1] * (hi - lo)
        if high <= low:
            high = low + 1
    scaled = (image.astype(np.float32) - low) * (255.0 / (high - low))
    return np.clip(scaled, 0, 255).astype(np.uint8)


def _lut(settings: DisplaySettings) -> np.ndarray:
    x = np.arange(256, dtype=np.float32) / 255.0
    x = (x - 0.5) * settings.contrast + 0.5 + settings.brightness
    x = np.clip(x, 0.0, 1.0)
    if settings.gamma != 1.0:
        x = np.power(x, 1.0 / max(settings.gamma, 1e-3))
    if settings.invert:
        x = 1.0 - x
    return np.clip(x * 255.0 + 0.5, 0, 255).astype(np.uint8)


def apply(image: np.ndarray, settings: DisplaySettings) -> np.ndarray:
    """
    Return the uint8 image to display (same channel layout as the input:
    grey, BGR or BGRA). Alpha is left alone.
    """
    import cv2
    img = to_8bit(image, settings)
    alpha = None
    if img.ndim == 3 and img.shape[2] == 4:
        img, alpha = img[:, :, :3], img[:, :, 3]
    if settings.clahe:
        clahe = cv2.createCLAHE(clipLimit=max(0.1, settings.clahe_clip), tileGridSize=(8, 8))
        if img.ndim == 2:
            img = clahe.apply(img)
        else:
            lab = cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_BGR2LAB)
            lab[:, :, 0] = clahe.apply(lab[:, :, 0])
            img = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    if not (settings.brightness == 0.0 and settings.contrast == 1.0 and settings.gamma == 1.0
            and not settings.invert):
        img = cv2.LUT(np.ascontiguousarray(img), _lut(settings))
    if alpha is not None:
        img = np.dstack([img, alpha])
    return np.ascontiguousarray(img)


def to_qimage(img: np.ndarray):
    """uint8 grey/BGR/BGRA array to a QImage (copied, so the array can be freed)."""
    from PySide6.QtGui import QImage
    img = np.ascontiguousarray(img)
    h, w = img.shape[:2]
    if img.ndim == 2:
        q = QImage(img.data, w, h, img.strides[0], QImage.Format_Grayscale8)
    elif img.shape[2] == 4:
        q = QImage(img.data, w, h, img.strides[0], QImage.Format_ARGB32)  # BGRA in memory
    else:
        q = QImage(img.data, w, h, img.strides[0], QImage.Format_BGR888)
    return q.copy()
