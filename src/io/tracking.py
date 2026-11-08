"""
Link the same physical object (e.g. one fish) across images with a track id.
"""
import math
from typing import List

from .shape_ops import iou, center, diagonal, greedy_match
from .measure import is_plotted


def next_track_id(images) -> int:
    """One more than the highest track id used anywhere in the project."""
    ids = [a.track_id for img in images for a in img.annotations if a.track_id is not None]
    return max(ids, default=0) + 1


def link_score(prev, cur) -> float:
    """
    Overlap when the shapes overlap; otherwise closeness of centers relative
    to object size (objects that moved between frames), weighted lower.
    Objects more than two body lengths apart are not linked.
    """
    overlap = iou(prev, cur)
    if overlap > 0:
        return 0.5 + overlap / 2  # 0.5..1: always beats non-overlapping candidates
    (px, py), (cx, cy) = center(prev), center(cur)
    size = max(diagonal(prev), diagonal(cur), 1.0)
    return max(0.0, 1.0 - math.hypot(cx - px, cy - py) / (2 * size)) * 0.5  # 0..0.5


def link_ids(previous: List, current: List, images_for_new_ids) -> dict:
    """
    Give objects on the current image the track id of the matching object on
    the previous image (same class). Previous objects without an id get a new
    one first; unmatched current objects get new ids too.

    Returns {"linked": n, "new": n}.
    """
    previous = [a for a in previous if is_plotted(a)]
    current = [a for a in current if is_plotted(a)]
    next_id = next_track_id(images_for_new_ids)
    for ann in previous:
        if ann.track_id is None:
            ann.track_id = next_id
            next_id += 1

    pairs = greedy_match(previous, current, link_score, min_score=0.05)
    matched = set()
    for i, j, _ in pairs:
        current[j].track_id = previous[i].track_id
        matched.add(j)

    new = 0
    for j, ann in enumerate(current):
        if j not in matched:
            ann.track_id = next_id
            next_id += 1
            new += 1
    return {"linked": len(pairs), "new": new}
