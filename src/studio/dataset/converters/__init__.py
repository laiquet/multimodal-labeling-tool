"""
Converters between the unified DatasetManifest and external formats.

    yolo      YOLO detection / segmentation / OBB / pose (import + materialise for training)
    coco      COCO JSON (boxes, polygons, RLE masks, keypoints)
    voc       Pascal VOC XML (boxes)
    masks     binary masks and indexed instance masks (PNG)
    sam2      SA-1B style per-image JSON with RLE masks (SAM 2 data interface)
    dlc       DeepLabCut project labels (keypoints, bodyparts + skeleton; import)

Each importer returns (DatasetManifest, ImportReport); masks are converted to
polygons with a measured information-loss report (see dataset.masks).
"""
from .common import ImportReport, IMAGE_EXTENSIONS

__all__ = ["ImportReport", "IMAGE_EXTENSIONS"]
