"""
Model-assisted label review: compare a model's predictions with the accepted
labels of each image and list the places a person should look at.

Kinds (most useful first):
    Possibly missed      a confident prediction no label covers
    Class disagreement   prediction and label overlap well but name different classes
    Outline differs      same class, but the shapes overlap only partly
    Not found by model   a label no prediction overlaps (a possible false label,
                         or something the model is bad at)

Predictions are the dicts the batch predictors return (see workers/batch_worker).
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from ..models import BBoxAnnotation, PolygonAnnotation
from .measure import is_plotted
from .shape_ops import similarity

MISSED = "Possibly missed"
CLASS = "Class disagreement"
OUTLINE = "Outline differs"
UNSUPPORTED = "Not found by model"
KINDS = (MISSED, CLASS, OUTLINE, UNSUPPORTED)


@dataclass
class ReviewSettings:
    match_iou: float = 0.5       # Same object above this overlap
    touch_iou: float = 0.1       # Below this, the shapes are unrelated
    missed_conf: float = 0.5     # Predictions at least this confident count as missed labels
    class_conf: float = 0.4      # ... as class disagreements
    report_unsupported: bool = True


@dataclass
class LabelIssue:
    kind: str
    image_index: int
    image_name: str
    class_name: str = ""            # The label's class (or the prediction's for missed objects)
    model_class: str = ""
    confidence: Optional[float] = None
    iou: Optional[float] = None
    annotation_id: Optional[str] = None
    prediction: Optional[dict] = field(default=None, repr=False)  # For "add as proposal"

    @property
    def score(self) -> float:
        """Sort key: how likely this is worth a look."""
        base = {MISSED: 3, CLASS: 2.5, OUTLINE: 1.5, UNSUPPORTED: 1}[self.kind]
        conf = self.confidence if self.confidence is not None else 0.5
        return base + conf


def prediction_shape(p: dict):
    """A prediction dict as an annotation, for overlap computations."""
    fields = dict(class_id=p.get("class_id", -1) if p.get("class_id") is not None else -1,
                  class_name=p.get("class_name") or "")
    if p.get("shape") == "polygon" and p.get("points") and len(p["points"]) >= 3:
        return PolygonAnnotation(points=list(p["points"]), **fields)
    x, y, w, h = p["bbox"]
    return BBoxAnnotation(x=x, y=y, width=w, height=h, **fields)


def review_image(index: int, image, predictions: List[dict], class_of: Dict[str, int],
                 settings: ReviewSettings = ReviewSettings()) -> List[LabelIssue]:
    """
    Issues for one image. `class_of` maps a prediction's class name (lower
    case) to the project class id; unknown names never match a label's class.
    """
    labels = [a for a in image.annotations if is_plotted(a) and len(a.outline()) >= 1]
    preds = [(p, prediction_shape(p)) for p in predictions]
    issues: List[LabelIssue] = []

    def project_class(p):
        return class_of.get((p.get("class_name") or "").lower(), -1)

    # Best label for each prediction
    for p, shape in preds:
        conf = p.get("confidence") or 0.0
        best, best_iou = None, 0.0
        for label in labels:
            s = similarity(label, shape)
            if s > best_iou:
                best, best_iou = label, s
        if best is None or best_iou < settings.touch_iou:
            if conf >= settings.missed_conf:
                issues.append(LabelIssue(MISSED, index, image.filename, class_name=p.get("class_name") or "",
                                         model_class=p.get("class_name") or "", confidence=conf,
                                         iou=best_iou, prediction=p))
        elif best_iou >= settings.match_iou and project_class(p) != best.class_id and conf >= settings.class_conf:
            issues.append(LabelIssue(CLASS, index, image.filename, class_name=best.class_name,
                                     model_class=p.get("class_name") or "", confidence=conf, iou=best_iou,
                                     annotation_id=best.id, prediction=p))

    # Best same-class prediction for each label
    for label in labels:
        best_iou, best_conf, any_overlap = 0.0, None, 0.0
        for p, shape in preds:
            s = similarity(label, shape)
            any_overlap = max(any_overlap, s)
            if project_class(p) == label.class_id and s > best_iou:
                best_iou, best_conf = s, p.get("confidence")
        if any_overlap < settings.touch_iou:
            if settings.report_unsupported:
                issues.append(LabelIssue(UNSUPPORTED, index, image.filename, class_name=label.class_name,
                                         iou=any_overlap, annotation_id=label.id))
        elif settings.touch_iou <= best_iou < settings.match_iou:
            issues.append(LabelIssue(OUTLINE, index, image.filename, class_name=label.class_name,
                                     model_class=label.class_name, confidence=best_conf, iou=best_iou,
                                     annotation_id=label.id))
    return issues


def summarize(issues: List[LabelIssue]) -> Dict[str, int]:
    out = {k: 0 for k in KINDS}
    for issue in issues:
        out[issue.kind] += 1
    return out
