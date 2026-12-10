"""
Mask <-> polygon conversion with an information-loss report.

Coordinate convention (same as the annotation canvas): pixel (col i, row j)
covers [i, i+1) x [j, j+1); contour points go through pixel centres (+0.5).

YOLO segmentation labels and the project's PolygonAnnotation hold ONE simple
ring per instance. A mask with holes or several disconnected parts is encoded
losslessly (up to zero-width seams) as a single "keyhole" ring: each hole and
each extra part is joined to the main ring by a bridge that goes there and
comes back along the same line. Rasterising that ring reproduces the holes
and parts. Every conversion returns a ConversionReport with the pixel IoU
between the source mask and the re-rasterised polygon, so loss is measured,
not assumed.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import List, Optional, Sequence, Tuple

import numpy as np

Point = Tuple[float, float]
Ring = List[Point]


@dataclass
class ConversionReport:
    mask_pixels: int = 0
    polygon_pixels: int = 0
    iou: float = 1.0
    components: int = 0           # connected parts in the source mask
    holes: int = 0                # holes in the source mask
    kept_components: int = 0
    dropped_components: int = 0   # parts below min_area (removed)
    dropped_holes: int = 0        # holes below min_hole_area (filled)
    bridged: bool = False         # holes / parts encoded with keyhole bridges
    vertices: int = 0
    warnings: List[str] = field(default_factory=list)

    @property
    def lossy(self) -> bool:
        return self.iou < 0.98 or self.dropped_components > 0 or self.dropped_holes > 0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["lossy"] = self.lossy
        return d


# ---------------------------------------------------------------------------
# Rasterisation
# ---------------------------------------------------------------------------

_SHIFT = 4  # cv2 fixed-point sub-pixel bits


def polygon_to_mask(points: Sequence[Sequence[float]], height: int, width: int) -> np.ndarray:
    """Fill a polygon (pixel-centre coordinates) into a uint8 {0,1} mask."""
    import cv2
    mask = np.zeros((height, width), dtype=np.uint8)
    if len(points) < 3:
        return mask
    pts = (np.asarray(points, dtype=np.float64) - 0.5) * (1 << _SHIFT)
    cv2.fillPoly(mask, [np.round(pts).astype(np.int32).reshape(-1, 1, 2)], 1, lineType=cv2.LINE_8, shift=_SHIFT)
    return mask


def polygons_to_mask(rings: Sequence[Sequence[Sequence[float]]], height: int, width: int) -> np.ndarray:
    """Union of several polygons."""
    mask = np.zeros((height, width), dtype=np.uint8)
    for r in rings:
        mask |= polygon_to_mask(r, height, width)
    return mask


def bbox_to_mask(bbox: Sequence[float], height: int, width: int) -> np.ndarray:
    x, y, w, h = bbox
    mask = np.zeros((height, width), dtype=np.uint8)
    x0, y0 = int(np.floor(max(0, x))), int(np.floor(max(0, y)))
    x1, y1 = int(np.ceil(min(width, x + w))), int(np.ceil(min(height, y + h)))
    mask[y0:y1, x0:x1] = 1
    return mask


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(bool)
    b = b.astype(bool)
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 1.0
    return float(np.logical_and(a, b).sum() / union)


def mask_dice(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(bool)
    b = b.astype(bool)
    s = a.sum() + b.sum()
    if s == 0:
        return 1.0
    return float(2 * np.logical_and(a, b).sum() / s)


# ---------------------------------------------------------------------------
# Mask -> polygon
# ---------------------------------------------------------------------------

def _ring_from_contour(contour: np.ndarray) -> Ring:
    return [(float(p[0][0]) + 0.5, float(p[0][1]) + 0.5) for p in contour]


def _nearest_pair(a: np.ndarray, b: np.ndarray) -> Tuple[int, int]:
    """Indices (i in a, j in b) of the closest pair of vertices."""
    d = ((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)
    i, j = np.unravel_index(np.argmin(d), d.shape)
    return int(i), int(j)


def keyhole_merge(rings: Sequence[Ring]) -> Ring:
    """
    Join several rings into one by zero-width bridges: the main ring walks to
    the nearest vertex of the next ring, goes round it and comes back.
    Works for holes (inner rings) and separate parts alike, since a closed
    path that retraces its bridge has the same filled area under the even-odd
    and non-zero rules as the rings it joins (when holes wind opposite to
    their outer ring, as cv2.findContours returns them).
    """
    rings = [list(r) for r in rings if len(r) >= 3]
    if not rings:
        return []
    merged = rings[0]
    for ring in rings[1:]:
        a = np.asarray(merged, dtype=np.float64)
        b = np.asarray(ring, dtype=np.float64)
        i, j = _nearest_pair(a, b)
        rotated = ring[j:] + ring[:j]
        merged = merged[: i + 1] + rotated + [rotated[0]] + merged[i:]
    return merged


def mask_to_polygon(mask: np.ndarray, epsilon: float = 0.0, min_area: int = 1,
                    min_hole_area: int = 1, keep_holes: bool = True,
                    keep_all_parts: bool = True) -> Tuple[Ring, ConversionReport]:
    """
    Convert a binary instance mask to a single ring plus a loss report.

    epsilon: cv2.approxPolyDP tolerance in pixels (0 = exact pixel contour).
    min_area / min_hole_area: parts / holes smaller than this are dropped / filled.
    keep_holes, keep_all_parts: False = outer contour of the largest part only.
    """
    import cv2
    m = (np.asarray(mask) > 0).astype(np.uint8)
    report = ConversionReport(mask_pixels=int(m.sum()))
    h, w = m.shape[:2]
    if report.mask_pixels == 0:
        report.iou = 0.0
        report.warnings.append("empty mask")
        return [], report

    contours, hierarchy = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    hierarchy = hierarchy[0] if hierarchy is not None else np.zeros((0, 4), int)
    outers = [k for k in range(len(contours)) if hierarchy[k][3] < 0]
    holes_of = {k: [c for c in range(len(contours)) if hierarchy[c][3] == k] for k in outers}
    report.components = len(outers)
    report.holes = sum(len(v) for v in holes_of.values())

    def approx(c):
        return cv2.approxPolyDP(c, epsilon, True) if epsilon > 0 else c

    def area(c):
        return cv2.contourArea(c)

    outers.sort(key=lambda k: area(contours[k]), reverse=True)
    rings: List[Ring] = []
    for rank, k in enumerate(outers):
        if rank > 0 and not keep_all_parts:
            report.dropped_components += 1
            continue
        if rank > 0 and area(contours[k]) < min_area:
            report.dropped_components += 1
            continue
        c = approx(contours[k])
        if len(c) < 3:
            # 1-2 pixel parts: use the pixel square so they survive
            x, y, cw, ch = cv2.boundingRect(contours[k])
            ring = [(x, y), (x + cw, y), (x + cw, y + ch), (x, y + ch)]
        else:
            ring = _ring_from_contour(c)
        rings.append(ring)
        report.kept_components += 1
        for hk in holes_of[k]:
            if not keep_holes or area(contours[hk]) < min_hole_area:
                report.dropped_holes += 1
                continue
            hc = approx(contours[hk])
            if len(hc) >= 3:
                rings.append(_ring_from_contour(hc))
            else:
                report.dropped_holes += 1

    if len(rings) > 1:
        report.bridged = True
    ring = keyhole_merge(rings) if len(rings) > 1 else (rings[0] if rings else [])
    report.vertices = len(ring)
    back = polygon_to_mask(ring, h, w) if ring else np.zeros_like(m)
    report.polygon_pixels = int(back.sum())
    report.iou = mask_iou(m, back)
    if report.dropped_components:
        report.warnings.append(f"{report.dropped_components} disconnected part(s) dropped")
    if report.dropped_holes:
        report.warnings.append(f"{report.dropped_holes} hole(s) filled")
    if report.iou < 0.98:
        report.warnings.append(f"polygon covers the mask with IoU {report.iou:.3f}")
    return ring, report


def split_rings(points: Sequence[Point]) -> List[Ring]:
    """Inverse helper for display/statistics: a simple ring stays one ring."""
    return [list(points)] if len(points) >= 3 else []


# ---------------------------------------------------------------------------
# Instance masks
# ---------------------------------------------------------------------------

def indexed_mask_to_instances(index_mask: np.ndarray, ignore: Sequence[int] = (0,)) -> List[Tuple[int, np.ndarray]]:
    """(instance value, binary mask) for every value in an indexed instance mask."""
    values = [int(v) for v in np.unique(index_mask) if int(v) not in set(ignore)]
    return [(v, (index_mask == v).astype(np.uint8)) for v in values]


def instances_to_indexed_mask(masks: Sequence[np.ndarray], height: int, width: int) -> np.ndarray:
    """Stack binary masks into an indexed mask (later instances on top). Values 1..N, uint16."""
    out = np.zeros((height, width), dtype=np.uint16)
    for i, m in enumerate(masks, start=1):
        out[np.asarray(m) > 0] = i
    return out


# ---------------------------------------------------------------------------
# COCO run-length encoding (uncompressed counts and compressed strings)
# ---------------------------------------------------------------------------

def rle_encode(mask: np.ndarray) -> dict:
    """COCO uncompressed RLE: column-major runs starting with background."""
    pixels = np.asarray(mask, dtype=np.uint8).flatten(order="F")
    if pixels.size == 0:
        return {"counts": [], "size": list(mask.shape[:2])}
    change = np.flatnonzero(np.diff(pixels)) + 1
    bounds = np.concatenate(([0], change, [pixels.size]))
    runs = np.diff(bounds).tolist()
    if pixels[0] == 1:
        runs = [0] + runs
    return {"counts": runs, "size": [int(mask.shape[0]), int(mask.shape[1])]}


def rle_decode(rle: dict) -> np.ndarray:
    """Decode COCO RLE (list counts, compressed string, or the space-separated string used by SAM2Exporter)."""
    h, w = int(rle["size"][0]), int(rle["size"][1])
    counts = rle["counts"]
    if isinstance(counts, str):
        if counts and all(ch.isdigit() or ch.isspace() for ch in counts):
            counts = [int(c) for c in counts.split()]
        else:
            counts = _decode_coco_string(counts)
    pixels = np.zeros(h * w, dtype=np.uint8)
    pos, val = 0, 0
    for c in counts:
        if val:
            pixels[pos:pos + c] = 1
        pos += c
        val ^= 1
    return pixels.reshape((h, w), order="F")


def _decode_coco_string(s: str) -> List[int]:
    """COCO compressed RLE string (LEB128-like, see pycocotools maskApi.c rleFrString)."""
    counts: List[int] = []
    p = 0
    m = 0
    while p < len(s):
        x = 0
        k = 0
        more = 1
        while more:
            c = ord(s[p]) - 48
            x |= (c & 0x1F) << (5 * k)
            more = c & 0x20
            p += 1
            k += 1
            if not more and (c & 0x10):
                x |= -1 << (5 * k)
        if m > 2:
            x += counts[m - 2]
        counts.append(x)
        m += 1
    return counts


def encode_coco_string(counts: Sequence[int]) -> str:
    """Inverse of _decode_coco_string (pycocotools rleToString)."""
    out = []
    for i, c in enumerate(counts):
        x = int(c)
        if i > 2:
            x -= int(counts[i - 2])
        more = True
        while more:
            ch = x & 0x1F
            x >>= 5
            more = not ((ch & 0x10 == 0 and x == 0) or (ch & 0x10 and x == -1))
            if more:
                ch |= 0x20
            out.append(chr(ch + 48))
    return "".join(out)


def bbox_of_mask(mask: np.ndarray) -> Optional[Tuple[float, float, float, float]]:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return float(xs.min()), float(ys.min()), float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1)
