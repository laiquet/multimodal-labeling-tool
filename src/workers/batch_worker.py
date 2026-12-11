"""
Background prediction over many images (batch auto-labelling, propagating a
shape to the next images). Results are plain dicts; the main window turns
them into proposal annotations on the GUI thread.

Prediction dict keys:
    shape: "polygon" | "bbox" | "keypoints"
    points: [(x, y), ...]        (polygon)
    bbox: (x, y, w, h)           (bbox, keypoints)
    keypoints: [(x, y, v), ...]  (keypoints; keypoint_names: model's names or None)
    class_id, class_name, confidence, mask_area (or None)
"""
import logging
from typing import Callable, List, Optional, Tuple

from PySide6.QtCore import QThread, Signal

log = logging.getLogger(__name__)


class BatchPredictWorker(QThread):
    image_done = Signal(int, list)  # project image index, predictions
    progress = Signal(int, int, str)  # done, total, file name
    failed = Signal(str)

    def __init__(self, items: List[Tuple[int, str]], predict: Callable[[str], list],
                 setup: Optional[Callable[[], Optional[str]]] = None,
                 stop_when_empty: bool = False, parent=None):
        """
        items: (project index, image path) in processing order.
        predict(path) -> predictions. setup() -> error message or None (e.g. loads a model).
        stop_when_empty: stop at the first image without predictions (propagation).
        """
        super().__init__(parent)
        self._items = items
        self._predict = predict
        self._setup = setup
        self._stop_when_empty = stop_when_empty

    def run(self):
        try:
            if self._setup:
                error = self._setup()
                if error:
                    self.failed.emit(error)
                    return
            total = len(self._items)
            for done, (index, path) in enumerate(self._items):
                if self.isInterruptionRequested():
                    break
                self.progress.emit(done, total, path)
                predictions = self._predict(path)
                self.image_done.emit(index, predictions)
                if self._stop_when_empty and not predictions:
                    break
            self.progress.emit(total, total, "")
        except Exception as e:  # Never let an exception kill the thread silently
            log.exception("Batch prediction failed")
            self.failed.emit(str(e))


# Predictors -----------------------------------------------------------------

def yolo_predictor(yolo_service):
    """(setup, predict) for a YoloService."""
    def setup():
        return None if yolo_service.load_model() else "Could not load the YOLO weights (see console)."

    def predict(path: str) -> list:
        result = yolo_service.predict(path)
        if result is None:
            return []
        out = []
        for p in result.predictions:
            base = dict(class_id=p.class_id, class_name=p.class_name, confidence=p.confidence, mask_area=None)
            if p.keypoints is not None:  # Pose model
                out.append(dict(shape="keypoints", bbox=p.bbox, keypoints=p.keypoints,
                                keypoint_names=yolo_service.keypoint_names.get(p.class_id), **base))
            elif p.polygon and yolo_service.settings.output_type in ("polygon", "both"):
                out.append(dict(shape="polygon", points=p.polygon, **base))
            elif yolo_service.settings.output_type in ("bbox", "both"):
                out.append(dict(shape="bbox", bbox=p.bbox, **base))
        return out

    return setup, predict


def sam3_text_predictor(sam3_service, prompts: List[str]):
    """(setup, predict) for SAM 3 text prompts; class names are the prompts."""
    def setup():
        if sam3_service.is_loaded or sam3_service.load_model():
            return None
        return f"Could not load SAM 3 from {sam3_service.settings.checkpoint_path}"

    def predict(path: str) -> list:
        if not sam3_service.set_image(path):
            return []
        masks, _, labels, scores = sam3_service.predict_text_scored(prompts)
        if masks is None:
            return []
        out = []
        for i, mask in enumerate(masks):
            polygons = sam3_service.mask_to_polygons_with_area(mask)
            if not polygons:
                continue
            points, pixels = max(polygons, key=lambda p: p[1])
            out.append(dict(
                shape="polygon", points=points, mask_area=pixels,
                class_id=-1, class_name=labels[i] if i < len(labels) else prompts[0],
                confidence=float(scores[i]) if scores is not None and i < len(scores) else None,
            ))
        return out

    return setup, predict


def propagate_predictor(sam_service, start_box: Tuple[float, float, float, float],
                        margin: float = 0.1, max_area_change: float = 3.0):
    """
    Follow one object through the next images: each image is prompted with the
    box of the object found on the previous one (grown by `margin`). Returns
    nothing (which stops propagation) when the object is lost or its size
    jumps by more than `max_area_change` times.
    """
    state = {"box": start_box, "area": None}

    def predict(path: str) -> list:
        x, y, w, h = state["box"]
        grow_w, grow_h = w * margin, h * margin
        box = (x - grow_w, y - grow_h, w + 2 * grow_w, h + 2 * grow_h)
        with sam_service.request_lock:  # Interactive SAM requests share the model
            if not sam_service.set_image(path):
                return []
            results = sam_service.predict([], [], box)
        if not results:
            return []
        mask, score = results[0]
        polygons = sam_service.mask_to_polygons_with_area(mask)
        if not polygons:
            return []
        points, pixels = max(polygons, key=lambda p: p[1])
        if state["area"] and not (1 / max_area_change <= pixels / state["area"] <= max_area_change):
            return []
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        state["box"] = (min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))
        state["area"] = pixels
        return [dict(shape="polygon", points=points, mask_area=pixels, confidence=float(score),
                     class_id=None, class_name=None)]

    def seed_area(pixels: int):
        state["area"] = pixels

    predict.seed_area = seed_area
    return predict
