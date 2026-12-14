"""
Team labelling: share images between annotators, and merge two annotators'
labels into one consensus set with the disagreements left for review.

Assignment
    assign(indices, annotators, mode) -> {image index: annotator}
      "round_robin": 1, 2, 3, 1, 2, 3, ... (mixes the data evenly)
      "blocks":      contiguous runs (keeps a video or a site with one person)
    workload(images) -> per annotator: assigned, labelled, reviewed

Consensus (A = the project, the reference; B = another annotator)
    plan_consensus(labels_a, labels_b) matches objects by overlap regardless
    of class, then sorts B's objects into
      agreed          same object, same class, outlines close  -> nothing to do
      outline         same object and class, outlines differ   -> B's outline proposed
      class_conflict  same object, different class             -> B's version proposed
      only_b          A doesn't have it                        -> proposed
    and A's unmatched objects into only_a (kept; the image is flagged).
"""
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

from .measure import is_plotted
from .shape_ops import greedy_match, similarity

ROUND_ROBIN, BLOCKS = "round_robin", "blocks"
ASSIGN_MODES = {ROUND_ROBIN: "Round robin (1, 2, 3, 1, 2, 3...)", BLOCKS: "Blocks (consecutive images together)"}


def assign(indices: Sequence[int], annotators: Sequence[str], mode: str = ROUND_ROBIN) -> Dict[int, str]:
    names = [a.strip() for a in annotators if a and a.strip()]
    if not names:
        raise ValueError("No annotators given")
    indices = list(indices)
    if mode == BLOCKS:
        out, start = {}, 0
        for k, name in enumerate(names):
            # Spread the remainder over the first annotators: sizes differ by at most one
            size = len(indices) // len(names) + (1 if k < len(indices) % len(names) else 0)
            for i in indices[start:start + size]:
                out[i] = name
            start += size
        return out
    return {i: names[k % len(names)] for k, i in enumerate(indices)}


def workload(images) -> Dict[str, Dict[str, int]]:
    out: Dict[str, Dict[str, int]] = {}
    for img in images:
        who = getattr(img, "assigned_to", "") or ""
        row = out.setdefault(who, {"assigned": 0, "labelled": 0, "reviewed": 0})
        row["assigned"] += 1
        row["labelled"] += int(bool(img.annotations))
        row["reviewed"] += int(bool(img.reviewed))
    return out


AGREED, OUTLINE, CLASS_CONFLICT, ONLY_A, ONLY_B = "agreed", "outline", "class_conflict", "only_a", "only_b"


@dataclass
class ImageConsensus:
    image: str
    agreed: int = 0
    outline: List[Tuple[object, object, float]] = field(default_factory=list)         # (a, b, overlap)
    class_conflict: List[Tuple[object, object, float]] = field(default_factory=list)  # (a, b, overlap)
    only_a: List[object] = field(default_factory=list)
    only_b: List[object] = field(default_factory=list)

    @property
    def disagreements(self) -> int:
        return len(self.outline) + len(self.class_conflict) + len(self.only_a) + len(self.only_b)


def consensus_image(name: str, labels_a: list, labels_b: list, match_iou: float = 0.5,
                    outline_iou: float = 0.8) -> ImageConsensus:
    a = [x for x in labels_a if is_plotted(x)]
    b = [x for x in labels_b if is_plotted(x)]
    out = ImageConsensus(name)
    pairs = greedy_match(a, b, similarity, match_iou, same_class=False)
    for i, j, overlap in pairs:
        if (a[i].class_name or a[i].class_id) != (b[j].class_name or b[j].class_id):
            out.class_conflict.append((a[i], b[j], overlap))
        elif overlap < outline_iou:
            out.outline.append((a[i], b[j], overlap))
        else:
            out.agreed += 1
    matched_a = {i for i, _, _ in pairs}
    matched_b = {j for _, j, _ in pairs}
    out.only_a = [x for i, x in enumerate(a) if i not in matched_a]
    out.only_b = [x for j, x in enumerate(b) if j not in matched_b]
    return out


def plan_consensus(labels_a: Dict[str, list], labels_b: Dict[str, list], match_iou: float = 0.5,
                   outline_iou: float = 0.8) -> List[ImageConsensus]:
    """Per image name (union of both sides); a side without the image counts as empty."""
    return [consensus_image(n, labels_a.get(n, []), labels_b.get(n, []), match_iou, outline_iou)
            for n in sorted(set(labels_a) | set(labels_b))]
