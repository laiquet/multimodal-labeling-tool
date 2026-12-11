"""
Image reading that agrees everywhere in the app.

- EXIF orientation is applied, as OpenCV, SAM and Ultralytics do, so a phone
  photo has the same width/height (and pixels) on the canvas, in SAM, in
  exported labels and in training.
- Paths with non-ASCII characters work on Windows (cv2.imread fails on them).
"""
from typing import Optional, Tuple

import numpy as np

EXIF_ORIENTATION_TAG = 0x0112
# Orientations that swap width and height
_TRANSPOSED = (5, 6, 7, 8)


def exif_orientation(path: str) -> int:
    """EXIF orientation (1-8) of an image file; 1 when absent or unreadable."""
    try:
        from PIL import Image
        with Image.open(path) as im:
            value = im.getexif().get(EXIF_ORIENTATION_TAG, 1)
        return int(value) if value in range(1, 9) else 1
    except Exception:
        return 1


def image_size(path: str) -> Tuple[int, int]:
    """(width, height) as displayed, i.e. after EXIF orientation. Reads the header only."""
    from PIL import Image
    with Image.open(path) as im:
        w, h = im.size
        orientation = im.getexif().get(EXIF_ORIENTATION_TAG, 1)
    return (h, w) if orientation in _TRANSPOSED else (w, h)


def apply_orientation(image: np.ndarray, orientation: int) -> np.ndarray:
    """Turn raw decoded pixels the way EXIF orientation says they are displayed."""
    if orientation == 2:
        return image[:, ::-1].copy()
    if orientation == 3:
        return image[::-1, ::-1].copy()
    if orientation == 4:
        return image[::-1].copy()
    if orientation == 5:
        return np.swapaxes(image, 0, 1).copy()
    if orientation == 6:
        return np.swapaxes(image, 0, 1)[:, ::-1].copy()
    if orientation == 7:
        return np.swapaxes(image, 0, 1)[::-1, ::-1].copy()
    if orientation == 8:
        return np.swapaxes(image, 0, 1)[::-1].copy()
    return image


def raw_size(path: str) -> Tuple[int, int]:
    """(width, height) of the stored pixels, before EXIF orientation."""
    from PIL import Image
    with Image.open(path) as im:
        return im.size


def orientation_matrix(orientation: int, raw_w: float, raw_h: float) -> np.ndarray:
    """2x3 affine matrix taking raw pixel coordinates to displayed (oriented) ones."""
    W, H = float(raw_w), float(raw_h)
    rows = {
        1: [[1, 0, 0], [0, 1, 0]],
        2: [[-1, 0, W], [0, 1, 0]],     # mirrored horizontally
        3: [[-1, 0, W], [0, -1, H]],    # rotated 180
        4: [[1, 0, 0], [0, -1, H]],     # mirrored vertically
        5: [[0, 1, 0], [1, 0, 0]],      # transposed
        6: [[0, -1, H], [1, 0, 0]],     # rotated 90 clockwise
        7: [[0, -1, H], [-1, 0, W]],    # transversed
        8: [[0, 1, 0], [-1, 0, W]],     # rotated 90 counter-clockwise
    }
    return np.array(rows.get(orientation, rows[1]), dtype=float)


def imread(path: str, flags: Optional[int] = None) -> Optional[np.ndarray]:
    """
    cv2.imread replacement: unicode-path safe, EXIF orientation applied for
    every flag (cv2 skips it for IMREAD_UNCHANGED). Returns None on failure.
    """
    import cv2
    if flags is None:
        flags = cv2.IMREAD_COLOR
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    image = cv2.imdecode(data, flags)
    if image is not None and flags == cv2.IMREAD_UNCHANGED:
        image = apply_orientation(image, exif_orientation(str(path)))
    return image
