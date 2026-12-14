"""
SAM3 Text Prompt Segmentation Service using Ultralytics.
"""
import numpy as np
import logging
log = logging.getLogger(__name__)
from pathlib import Path
from typing import List, Tuple, Optional
from dataclasses import dataclass

# Try to import ultralytics SAM3
SAM3_AVAILABLE = False
try:
    from ultralytics.models.sam import SAM3SemanticPredictor
    SAM3_AVAILABLE = True
except ImportError as e:
    log.warning(f"SAM3 import failed: {e}")
except Exception as e:
    log.warning(f"SAM3 import error: {e}")


@dataclass
class Sam3TextSettings:
    """SAM3 text segmentation settings."""
    # Default: <project>/weights/sam3.pt, independent of the working directory
    checkpoint_path: str = str(Path(__file__).resolve().parents[2] / "weights" / "sam3.pt")
    device: str = "cuda"
    confidence: float = 0.25
    half: bool = True  # FP16 for faster inference
    mask_threshold: float = 0.5
    min_area: int = 100
    simplification_epsilon: float = 2.0
    max_vertices: int = 100
    keep_holes: bool = True
    top_k_candidates: int = 3  # Candidates shown by the Smart (SAM 3) point/box tool
    # Text prompts on large images: run on overlapping tiles of this size (0 = whole image)
    tile_size: int = 0
    tile_overlap: float = 0.2


class Sam3TextService:
    """
    Service for SAM3 text-prompted segmentation using Ultralytics.
    """
    
    def __init__(self, settings: Optional[Sam3TextSettings] = None):
        self.settings = settings or Sam3TextSettings()
        self._predictor     = None
        self._current_image_path = None
    
    @property
    def is_available(self) -> bool:
        return SAM3_AVAILABLE
    
    @property
    def is_loaded(self) -> bool:
        return self._predictor is not None
    
    def load_model(self) -> bool:
        """Load SAM3 model from checkpoint."""
        if not SAM3_AVAILABLE:
            log.warning("SAM3 not available. Install ultralytics with SAM3 support.")
            return False
        
        if not self.settings.checkpoint_path:
            log.warning("No SAM3 checkpoint path configured.")
            return False
        
        try:
            checkpoint_path = Path(self.settings.checkpoint_path)
            if not checkpoint_path.exists():
                log.warning(f"SAM3 checkpoint not found: {checkpoint_path}")
                return False
            
            # Determine device
            device = self.settings.device
            try:
                import torch
                if device == "cuda" and not torch.cuda.is_available():
                    log.warning("CUDA not available, falling back to CPU")
                    device = "cpu"
                    self.settings.device = device
            except ImportError:
                device = "cpu"
                self.settings.device = device
            
            log.info(f"Loading SAM3 model on {device}...")
            
            # Initialize SAM3SemanticPredictor with overrides
            overrides = dict(
                conf=self.settings.confidence,
                task="segment",
                mode="predict",
                model=str(checkpoint_path),
                half=self.settings.half and device == "cuda",
                save=False,
                verbose=False,
            )
            log.debug(f'SAM3 Condidence:{self.settings.confidence}')
            
            self._predictor = SAM3SemanticPredictor(overrides=overrides)
            log.info(f"SAM3 model loaded successfully on {device}")
            return True
            
        except Exception as e:
            import traceback
            log.warning(f"Failed to load SAM3 model: {e}")
            traceback.print_exc()
            return False
    
    def unload_model(self):
        """Unload model to free memory."""
        self._predictor = None
        self._current_image_path = None
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass
    
    def set_image(self, image_path: str) -> bool:
        """Set the current image for prediction."""
        if not self.is_loaded:
            return False
        
        try:
            if not Path(image_path).exists():
                log.warning(f"Image not found: {image_path}")
                return False
            
            self._predictor.set_image(image_path)
            self._current_image_path = image_path
            return True
            
        except Exception as e:
            log.warning(f"Failed to set image: {e}")
            return False
    
    def predict_text(self, text_prompts: List[str]) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[List[str]]]:
        """
        Run SAM3 text-prompted segmentation.
        
        Args:
            text_prompts: List of text prompts (e.g., ["person", "car"])
        
        Returns:
            Tuple of (masks, boxes, labels) or (None, None, None) on failure.
            - masks: np.ndarray of shape (N, H, W) with binary masks
            - boxes: np.ndarray of shape (N, 4) with bounding boxes
            - labels: List of text labels corresponding to each mask
        """
        masks, boxes, labels, _ = self.predict_text_scored(text_prompts)
        return masks, boxes, labels

    def predict_text_scored(self, text_prompts: List[str]):
        """Like predict_text, plus each mask's confidence score (or None)."""
        if not self.is_loaded:
            return None, None, None, None

        if not self._current_image_path:
            log.warning("No image set. Call set_image() first.")
            return None, None, None, None

        if not text_prompts:
            return None, None, None, None

        try:
            # Update confidence in predictor args in case it changed since load
            self._predictor.args.conf = self.settings.confidence
            
            # Run prediction with text prompts
            results = self._predictor(text=text_prompts)
            
            if not results or len(results) == 0:
                return None, None, None, None

            result = results[0]

            # Extract masks and boxes
            masks = None
            boxes = None
            scores = None
            labels = []

            if hasattr(result, 'masks') and result.masks is not None:
                masks = result.masks.data.cpu().numpy()

            if hasattr(result, 'boxes') and result.boxes is not None:
                boxes = result.boxes.xyxy.cpu().numpy()
                if hasattr(result.boxes, 'conf') and result.boxes.conf is not None:
                    scores = result.boxes.conf.cpu().numpy()

            # Generate labels for each mask based on prompts
            # SAM3 returns masks for all instances of each concept
            if masks is not None:
                # Assign labels based on which prompt matched
                # For simplicity, we'll use the first prompt as the label
                # In practice, SAM3 may return class indices
                num_masks = masks.shape[0]
                if len(text_prompts) == 1:
                    labels = [text_prompts[0]] * num_masks
                else:
                    # If multiple prompts, try to extract class info from result
                    if hasattr(result, 'boxes') and hasattr(result.boxes, 'cls'):
                        cls_indices = result.boxes.cls.cpu().numpy().astype(int)
                        labels = [text_prompts[min(i, len(text_prompts)-1)] for i in cls_indices]
                    else:
                        labels = [text_prompts[0]] * num_masks

            return masks, boxes, labels, scores

        except Exception as e:
            import traceback
            log.warning(f"SAM3 text prediction failed: {e}")
            traceback.print_exc()
            return None, None, None, None
    
    def predict_polygons(self, image_path: str, text_prompts: List[str]) -> list:
        """
        Text-prompted objects as prediction dicts (shape "polygon", points with
        .holes, mask_area, class_name = the prompt, confidence). With
        settings.tile_size the image is cut into overlapping tiles (plus one
        pass on the whole image for large objects) and the parts are merged,
        which finds small objects in large images.
        """
        s = self.settings
        if s.tile_size > 0:
            from ..io.image_io import imread
            from ..io.tiling import tile_grid
            image = imread(image_path)
            if image is not None:
                image = _as_bgr8(image)
                h, w = image.shape[:2]
                if len(tile_grid(w, h, s.tile_size, s.tile_overlap)) > 1:
                    return self._predict_polygons_tiled(image, image_path, text_prompts)
        if not self.set_image(image_path):
            return []
        return [_as_dict(p) for p in self._current_predictions(text_prompts)]

    def _current_predictions(self, text_prompts: List[str]) -> list:
        """TiledPrediction per mask of the image set in the predictor (largest part of each mask)."""
        from ..io.tiling import TiledPrediction
        masks, _, labels, scores = self.predict_text_scored(text_prompts)
        if masks is None:
            return []
        out = []
        for i, mask in enumerate(masks):
            polygons = self.mask_to_polygons_with_area(mask)
            if not polygons:
                continue
            points, pixels = max(polygons, key=lambda p: p[1])
            xs, ys = [p[0] for p in points], [p[1] for p in points]
            label = labels[i] if labels and i < len(labels) else text_prompts[0]
            pred = TiledPrediction(
                class_id=text_prompts.index(label) if label in text_prompts else 0,
                confidence=float(scores[i]) if scores is not None and i < len(scores) else 1.0,
                bbox=(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)),
                polygon=points, class_name=label)
            pred.mask_area = pixels
            pred.holes = [list(h) for h in getattr(points, "holes", None) or []]
            pred.had_score = scores is not None and i < len(scores)
            out.append(pred)
        return out

    def _predict_polygons_tiled(self, image: np.ndarray, image_path: str, text_prompts: List[str]) -> list:
        from ..io.tiling import merge_predictions, shift_prediction, tile_grid
        if not self.is_loaded:
            return []
        s = self.settings
        h, w = image.shape[:2]
        preds = []
        try:
            for x0, y0, x1, y1 in tile_grid(w, h, s.tile_size, s.tile_overlap):
                self._predictor.set_image(np.ascontiguousarray(image[y0:y1, x0:x1]))
                self._current_image_path = image_path
                for pred in self._current_predictions(text_prompts):
                    shift_prediction(pred, x0, y0)
                    pred.holes = [[(x + x0, y + y0) for x, y in hole] for hole in pred.holes]
                    preds.append(pred)
            # Whole image too, for objects larger than a tile
            self._predictor.set_image(image)
            preds.extend(self._current_predictions(text_prompts))
        finally:
            self._current_image_path = None  # The predictor holds a tile now: set the image again before reuse
        before = {id(p): p.bbox for p in preds}
        whole = list(preds)  # merge_predictions grows boxes in place; `before` keeps the originals
        merged = merge_predictions(preds, match=0.6)
        out = []
        for p in merged:
            if p.bbox != before[id(p)]:
                # Grown from parts cut by tile edges. If some tile (or the whole-image pass) saw the
                # complete object, use that: its outline, holes and pixel count are exact.
                full = max((q for q in whole if q.class_id == p.class_id and q.bbox == before[id(q)]
                            and _box_iou(q.bbox, p.bbox) >= 0.9),
                           key=lambda q: _box_iou(q.bbox, p.bbox), default=None)
                if full is not None:
                    p = full
                else:
                    p.mask_area, p.holes = None, []
            out.append(_as_dict(p))
        return out

    def mask_to_polygons(self, mask: np.ndarray) -> List[List[Tuple[float, float]]]:
        """
        Convert binary mask to polygon(s).
        Handles multiple components and applies simplification.
        """
        return [points for points, _ in self.mask_to_polygons_with_area(mask)]

    def mask_to_polygons_with_area(self, mask: np.ndarray) -> List[Tuple[List[Tuple[float, float]], int]]:
        """Like mask_to_polygons, with each polygon's exact mask pixel count."""
        from .sam_service import mask_to_polygons_with_area
        return mask_to_polygons_with_area(mask, self.settings)
    
    def get_device_info(self) -> str:
        """Get current device info string."""
        if not SAM3_AVAILABLE:
            return "SAM3 not installed"
        if not self.is_loaded:
            return "Model not loaded"
        
        device = self.settings.device
        try:
            import torch
            if device == "cuda" and torch.cuda.is_available():
                name = torch.cuda.get_device_name(0)
                return f"GPU: {name}"
        except Exception:
            pass
        return "CPU"


def _as_bgr8(image: np.ndarray) -> np.ndarray:
    import cv2
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    if image.dtype != np.uint8:
        image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return np.ascontiguousarray(image)


def _box_iou(a, b) -> float:
    ax1, ay1, bx1, by1 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax1, bx1) - max(a[0], b[0]))
    ih = max(0.0, min(ay1, by1) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def _as_dict(pred) -> dict:
    from .sam_service import Outline
    points = Outline([tuple(p) for p in pred.polygon])
    points.holes = list(getattr(pred, "holes", None) or [])
    return dict(shape="polygon", points=points, holes=points.holes, mask_area=getattr(pred, "mask_area", None),
                bbox=tuple(pred.bbox), class_id=-1, class_name=pred.class_name,
                confidence=pred.confidence if getattr(pred, "had_score", True) else None)
