import cv2
import numpy as np
import pytest
from PIL import Image, ImageOps

from src.io.image_io import imread, image_size, raw_size, orientation_matrix, apply_orientation
from src.io.image_transform import read_image


def _write(path, orientation, rng):
    pixels = rng.randint(0, 255, (30, 50, 3), np.uint8)
    im = Image.fromarray(pixels)
    exif = im.getexif()
    exif[0x0112] = orientation
    im.save(path, exif=exif)  # PNG: lossless, so pixels can be compared exactly


@pytest.mark.parametrize("orientation", range(1, 9))
def test_imread_matches_pil_exif_transpose(tmp_path, rng, orientation):
    path = tmp_path / f"ü_{orientation}.png"  # Non-ASCII path on purpose (cv2.imread fails on Windows)
    _write(path, orientation, rng)
    expected = np.asarray(ImageOps.exif_transpose(Image.open(path)).convert("RGB"))[:, :, ::-1]
    for flags in (cv2.IMREAD_COLOR, cv2.IMREAD_UNCHANGED):
        got = imread(str(path), flags)
        assert got is not None and got.shape == expected.shape and (got == expected).all()
    assert image_size(str(path)) == (expected.shape[1], expected.shape[0])
    rotated = read_image(str(path))
    assert rotated.shape[:2] == expected.shape[:2]


@pytest.mark.parametrize("orientation", range(1, 9))
def test_orientation_matrix_moves_pixels_like_apply_orientation(orientation):
    raw = np.zeros((30, 50), np.uint8)
    raw[5, 7] = 255  # Pixel at x=7, y=5 (its center is 7.5, 5.5)
    shown = apply_orientation(raw, orientation)
    ys, xs = np.nonzero(shown)
    m = orientation_matrix(orientation, 50, 30)
    x, y = m @ np.array([7.5, 5.5, 1.0])
    assert (x - 0.5, y - 0.5) == pytest.approx((xs[0], ys[0]))


def test_raw_and_displayed_size(tmp_path, rng):
    path = tmp_path / "r.png"
    _write(path, 6, rng)
    assert raw_size(str(path)) == (50, 30)
    assert image_size(str(path)) == (30, 50)


def test_imread_missing_file_returns_none(tmp_path):
    assert imread(str(tmp_path / "missing.png")) is None
