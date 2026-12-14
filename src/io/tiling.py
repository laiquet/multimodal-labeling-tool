"""
Tiles for large images with small objects (SAHI-style).

- tile_grid: overlapping tiles covering an image
- merge_predictions: join detections from overlapping tiles (the same object
  seen in two tiles, or cut in two by a tile edge, becomes one detection)
- export_tiles: write a YOLO dataset of tiles with the labels clipped to
  each tile, for training a model on small objects
"""
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

log = logging.getLogger(__name__)

Box = Tuple[float, float, float, float]  # x, y, w, h


def tile_grid(width: int, height: int, tile: int, overlap: float = 0.2) -> List[Tuple[int, int, int, int]]:
    """
    (x0, y0, x1, y1) tiles of at most `tile` px, overlapping by `overlap`
    (fraction of the tile), covering the whole image. The last tile in each
    row/column is moved back to end at the image edge, so tiles keep their size.
    """
    if tile <= 0 or (width <= tile and height <= tile):
        return [(0, 0, width, height)]
    step = max(1, int(round(tile * (1 - min(max(overlap, 0.0), 0.9)))))

    def starts(size):
        if size <= tile:
            return [0]
        out = list(range(0, size - tile, step))
        out.append(size - tile)
        return sorted(set(out))

    return [(x, y, min(x + tile, width), min(y + tile, height))
            for y in starts(height) for x in starts(width)]


def _ios(a: Box, b: Box) -> float:
    """Intersection over the smaller box."""
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    iw = min(ax0 + aw, bx0 + bw) - max(ax0, bx0)
    ih = min(ay0 + ah, by0 + bh) - max(ay0, by0)
    if iw <= 0 or ih <= 0:
        return 0.0
    smaller = min(aw * ah, bw * bh)
    return iw * ih / smaller if smaller > 0 else 0.0


def _union_box(a: Box, b: Box) -> Box:
    x0, y0 = min(a[0], b[0]), min(a[1], b[1])
    x1, y1 = max(a[0] + a[2], b[0] + b[2]), max(a[1] + a[3], b[1] + b[3])
    return x0, y0, x1 - x0, y1 - y0


@dataclass
class TiledPrediction:
    """Minimal fields shared by the predictors (YoloPrediction has the same names)."""
    class_id: int
    confidence: float
    bbox: Box
    polygon: Optional[List[Tuple[float, float]]] = None
    keypoints: Optional[List[Tuple[float, float, int]]] = None
    class_name: str = ""


def shift_prediction(pred, dx: float, dy: float):
    """Move a prediction from tile to image coordinates (in place)."""
    x, y, w, h = pred.bbox
    pred.bbox = (x + dx, y + dy, w, h)
    if getattr(pred, "polygon", None):
        pred.polygon = [(px + dx, py + dy) for px, py in pred.polygon]
    if getattr(pred, "keypoints", None):
        pred.keypoints = [(px + dx, py + dy, v) if v else (px, py, v) for px, py, v in pred.keypoints]
    return pred


def merge_predictions(preds: Sequence, match: float = 0.6, merge_parts: bool = True) -> list:
    """
    Greedy, class-wise: by confidence, a prediction whose box overlaps a kept
    one of the same class by `match` (intersection over the smaller box) is
    the same object. With merge_parts the kept box (and polygon) grows to
    cover both, which joins objects cut by a tile edge; otherwise the weaker
    one is just dropped (plain NMS).
    """
    kept: list = []
    for pred in sorted(preds, key=lambda p: -p.confidence):
        same = next((k for k in kept if k.class_id == pred.class_id and _ios(k.bbox, pred.bbox) >= match), None)
        if same is None:
            kept.append(pred)
            continue
        if not merge_parts:
            continue
        # Only grow when the two are parts (the union is noticeably larger)
        union = _union_box(same.bbox, pred.bbox)
        if union[2] * union[3] > same.bbox[2] * same.bbox[3] * 1.05:
            same.bbox = union
            if getattr(same, "polygon", None) and getattr(pred, "polygon", None):
                same.polygon = _merge_polygons(same.polygon, pred.polygon)
    return kept


def _merge_polygons(a, b):
    from ..models import PolygonAnnotation
    from .shape_ops import merge
    parts = merge([PolygonAnnotation(class_id=0, class_name="", points=list(a)),
                   PolygonAnnotation(class_id=0, class_name="", points=list(b))])
    return parts[0].points if parts else a


def predict_tiled(image: np.ndarray, predict: Callable[[np.ndarray], list], tile: int, overlap: float = 0.2,
                  full_image: bool = True, match: float = 0.6) -> list:
    """
    Run `predict(crop)` on every tile (and the full image when `full_image`,
    for large objects), move the results to image coordinates and merge them.
    Predictions touching an inner tile edge are kept (they are joined with
    the neighbouring tile's part by merge_predictions).
    """
    h, w = image.shape[:2]
    preds = []
    tiles = tile_grid(w, h, tile, overlap)
    for x0, y0, x1, y1 in tiles:
        for pred in predict(image[y0:y1, x0:x1]):
            preds.append(shift_prediction(pred, x0, y0))
    if full_image and len(tiles) > 1:
        preds.extend(predict(image))
    return merge_predictions(preds, match=match)


# Tiled dataset export --------------------------------------------------------------

@dataclass
class TileExportReport:
    images: int = 0
    tiles: int = 0
    labels: int = 0
    dropped_cut: int = 0      # Labels with too little left inside the tile
    empty_tiles_skipped: int = 0


def _visible_fraction(ann, clipped) -> float:
    full = ann.area or 0.0
    if full <= 0:
        return 1.0
    return (clipped.area or 0.0) / full


def export_tiles(project, out_dir: str, tile: int = 640, overlap: float = 0.2, task: str = "detect",
                 min_visible: float = 0.3, keep_empty: float = 0.1,
                 progress: Optional[Callable[[int, int], bool]] = None) -> TileExportReport:
    """
    YOLO dataset of tiles: images/<stem>_<x0>_<y0>.png and labels/ with the
    labels clipped to each tile. Labels with less than `min_visible` of
    their area inside a tile are left out there. `keep_empty` is the share of
    tiles without labels that is kept (as background examples).
    task: 'detect', 'segment' or 'obb'.
    """
    import cv2
    from ..models import ImageEntry, KeypointAnnotation, PointAnnotation, PolylineAnnotation
    from .exporters import YOLOExporter
    from .image_io import imread
    from .image_transform import transform_annotation

    out = Path(out_dir)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    report = TileExportReport()
    rng = np.random.RandomState(0)
    images = [img for img in project.images if img.labels]
    for index, image in enumerate(images):
        if progress and not progress(index, len(images)):
            break
        pixels = imread(image.path)
        if pixels is None:
            log.warning("Tiled export: could not read %s", image.path)
            continue
        h, w = pixels.shape[:2]
        report.images += 1
        stem = Path(image.filename).stem
        for x0, y0, x1, y1 in tile_grid(w, h, tile, overlap):
            matrix = np.array([[1, 0, -x0], [0, 1, -y0]], dtype=float)
            tw, th = x1 - x0, y1 - y0
            labels = []
            for ann in image.labels:
                if isinstance(ann, (KeypointAnnotation, PointAnnotation, PolylineAnnotation)):
                    continue  # Not in YOLO detect/segment/obb labels
                clipped = transform_annotation(ann, matrix, tw, th)
                if clipped is None:
                    continue
                if _visible_fraction(ann, clipped) < min_visible:
                    report.dropped_cut += 1
                    continue
                labels.append(clipped)
            if not labels and rng.rand() >= keep_empty:
                report.empty_tiles_skipped += 1
                continue
            name = f"{stem}_{x0}_{y0}"
            crop = pixels[y0:y1, x0:x1]
            cv2.imwrite(str(out / "images" / f"{name}.png"), crop)
            entry = ImageEntry(path=str(out / "images" / f"{name}.png"), width=tw, height=th, annotations=labels)
            YOLOExporter.write_label_file(out / "labels" / f"{name}.txt", YOLOExporter.label_lines(entry, task))
            report.tiles += 1
            report.labels += len(labels)
    YOLOExporter._write_classes(project, out)
    return report


def tile_count(width: int, height: int, tile: int, overlap: float) -> int:
    return len(tile_grid(width, height, tile, overlap))


def suggested_tile(width: int, height: int, model_size: int = 640) -> int:
    """A tile size: the model's input size, or the image when it is small already."""
    return 0 if max(width, height) <= model_size * 1.5 else model_size


__all__ = ["tile_grid", "merge_predictions", "predict_tiled", "export_tiles", "TileExportReport",
           "shift_prediction", "TiledPrediction", "tile_count", "suggested_tile"]
