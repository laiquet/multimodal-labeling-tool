"""
Compare two sets of labels for the same images (two annotators, or a model
against a reference): matched objects, misses, extras, class disagreements
and mean overlap.
"""
from dataclasses import dataclass, field
from typing import Dict, List

from .measure import is_plotted
from .shape_ops import similarity, greedy_match


@dataclass
class ImageAgreement:
    image: str
    matched: int = 0  # Same object, same class
    class_mismatch: int = 0  # Same object, different class
    only_a: int = 0  # In A, missing from B
    only_b: int = 0  # In B, missing from A
    ious: List[float] = field(default_factory=list)

    @property
    def mean_iou(self) -> float:
        return sum(self.ious) / len(self.ious) if self.ious else 0.0

    @property
    def disagreements(self) -> int:
        return self.class_mismatch + self.only_a + self.only_b


@dataclass
class AgreementReport:
    images: List[ImageAgreement]

    def _total(self, attr):
        return sum(getattr(i, attr) for i in self.images)

    @property
    def matched(self) -> int:
        return self._total("matched")

    @property
    def class_mismatch(self) -> int:
        return self._total("class_mismatch")

    @property
    def only_a(self) -> int:
        return self._total("only_a")

    @property
    def only_b(self) -> int:
        return self._total("only_b")

    @property
    def precision(self) -> float:
        """Share of B's objects that A agrees with (A taken as the reference)."""
        found = self.matched + self.class_mismatch + self.only_b
        return self.matched / found if found else 0.0

    @property
    def recall(self) -> float:
        """Share of A's objects that B found with the same class."""
        ref = self.matched + self.class_mismatch + self.only_a
        return self.matched / ref if ref else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    @property
    def mean_iou(self) -> float:
        ious = [v for i in self.images for v in i.ious]
        return sum(ious) / len(ious) if ious else 0.0


def compare_image(name: str, labels_a: list, labels_b: list, iou_threshold: float = 0.5) -> ImageAgreement:
    a = [x for x in labels_a if is_plotted(x)]
    b = [x for x in labels_b if is_plotted(x)]
    result = ImageAgreement(image=name)

    # Match geometry first, regardless of class, so class disagreements are visible
    pairs = greedy_match(a, b, similarity, iou_threshold, same_class=False)
    for i, j, overlap in pairs:
        result.ious.append(overlap)
        if a[i].class_id == b[j].class_id:
            result.matched += 1
        else:
            result.class_mismatch += 1
    result.only_a = len(a) - len(pairs)
    result.only_b = len(b) - len(pairs)
    return result


def compare(labels_a: Dict[str, list], labels_b: Dict[str, list], iou_threshold: float = 0.5) -> AgreementReport:
    """labels_a / labels_b: image name -> annotations. Images missing on one side count as empty."""
    names = sorted(set(labels_a) | set(labels_b))
    return AgreementReport([compare_image(n, labels_a.get(n, []), labels_b.get(n, []), iou_threshold)
                            for n in names])


REPORT_COLUMNS = ["image", "matched", "class_mismatch", "only_a", "only_b", "mean_iou"]


def report_rows(report: AgreementReport) -> List[dict]:
    return [{"image": i.image, "matched": i.matched, "class_mismatch": i.class_mismatch,
             "only_a": i.only_a, "only_b": i.only_b, "mean_iou": round(i.mean_iou, 4)}
            for i in report.images]
