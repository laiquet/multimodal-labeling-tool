import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def write_image(path: Path, width: int, height: int, orientation: int = 1, color=(200, 30, 30)) -> Path:
    """Write a solid-colour test image, optionally with an EXIF orientation tag."""
    from PIL import Image
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", (width, height), color)
    if orientation != 1:
        exif = im.getexif()
        exif[0x0112] = orientation
        im.save(path, exif=exif)
    else:
        im.save(path)
    return path


@pytest.fixture
def make_image(tmp_path):
    def _make(name="img.png", width=100, height=60, orientation=1, folder=None):
        return write_image((folder or tmp_path) / name, width, height, orientation)
    return _make


@pytest.fixture
def rng():
    return np.random.RandomState(0)
