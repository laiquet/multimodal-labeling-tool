"""
Synthetic sample dataset: textured backgrounds with circles, squares and
triangles (optionally with holes) and exact polygon labels. Small enough to
train on in seconds, learnable enough that metrics are meaningful. Used by
the tests and by "Create sample dataset" in the Studio for trying workflows.
"""
from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Optional

import numpy as np

CLASSES = ("circle", "square", "triangle")
COLORS = ("#FF6B6B", "#4ECDC4", "#FFD700")


def _shape_points(kind: str, cx: float, cy: float, r: float, angle: float):
    if kind == "circle":
        n = 32
        return [(cx + r * math.cos(2 * math.pi * k / n), cy + r * math.sin(2 * math.pi * k / n)) for k in range(n)]
    sides = 4 if kind == "square" else 3
    return [(cx + r * math.cos(angle + 2 * math.pi * k / sides), cy + r * math.sin(angle + 2 * math.pi * k / sides))
            for k in range(sides)]


def generate_sample_images(out_dir: Path, n_images: int = 24, size: int = 256, seed: int = 0,
                           max_objects: int = 4):
    """Write images and return [(path, [(class_index, polygon points), ...]), ...]."""
    import cv2
    rng = random.Random(seed)
    nrng = np.random.default_rng(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result = []
    for i in range(n_images):
        bg = nrng.integers(30, 90, size=3)
        img = np.full((size, size, 3), bg, dtype=np.uint8)
        img = np.clip(img.astype(np.int16) + nrng.integers(-20, 20, size=(size, size, 3)), 0, 255).astype(np.uint8)
        objects = []
        placed = []
        for _ in range(rng.randint(1, max_objects)):
            for _attempt in range(20):
                r = rng.uniform(size * 0.07, size * 0.16)
                cx, cy = rng.uniform(r + 2, size - r - 2), rng.uniform(r + 2, size - r - 2)
                if all(math.hypot(cx - px, cy - py) > r + pr + 4 for px, py, pr in placed):
                    break
            else:
                continue
            placed.append((cx, cy, r))
            k = rng.randrange(len(CLASSES))
            pts = _shape_points(CLASSES[k], cx, cy, r, rng.uniform(0, math.pi))
            color = tuple(int(c) for c in nrng.integers(140, 255, size=3))
            cv2.fillPoly(img, [np.round(np.array(pts) - 0.5).astype(np.int32)], color, lineType=cv2.LINE_AA)
            objects.append((k, pts))
        path = out_dir / f"sample_{i:03d}.png"
        cv2.imwrite(str(path), img)
        result.append((path, objects))
    return result


def build_sample_project(out_dir: Path, n_images: int = 24, size: int = 256, seed: int = 0,
                         as_boxes: bool = False, name: str = "Sample shapes"):
    """An annotation Project (polygons, or boxes when as_boxes) over generated images."""
    from ..models import Project, ImageEntry, ClassDefinition, PolygonAnnotation, BBoxAnnotation
    project = Project(name=name)
    project.classes = [ClassDefinition(i, n, COLORS[i]) for i, n in enumerate(CLASSES)]
    for path, objects in generate_sample_images(Path(out_dir) / "images", n_images, size, seed):
        entry = ImageEntry(path=str(path), width=size, height=size)
        for k, pts in objects:
            if as_boxes:
                xs, ys = [p[0] for p in pts], [p[1] for p in pts]
                ann = BBoxAnnotation(x=min(xs), y=min(ys), width=max(xs) - min(xs), height=max(ys) - min(ys),
                                     class_id=k, class_name=CLASSES[k], color=COLORS[k])
            else:
                ann = PolygonAnnotation(points=list(pts), class_id=k, class_name=CLASSES[k], color=COLORS[k])
            entry.annotations.append(ann)
        entry.labeled = bool(entry.annotations)
        project.images.append(entry)
    project.root_path = str(out_dir)
    return project


def save_sample_project(out_dir: Path, n_images: int = 24, size: int = 256, seed: int = 0,
                        as_boxes: bool = False) -> Optional[Path]:
    from ..io.project_io import ProjectIO
    project = build_sample_project(out_dir, n_images, size, seed, as_boxes)
    path = Path(out_dir) / "sample_project.json"
    return path if ProjectIO.save_to_file(project, str(path)) else None
