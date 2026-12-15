"""
YOLO model service for inference.
"""
import numpy as np
import logging
log = logging.getLogger(__name__)
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass
import hashlib
import cv2
from enum import Enum

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except Exception as e:  # ImportError, or OSError when torch's DLLs are blocked/broken
    YOLO_AVAILABLE = False
    YOLO = None
    log.warning(f"YOLO import failed: {e}")


class OutputType(Enum):
    """Output type for predictions."""
    BBOX = "bbox"
    POLYGON = "polygon"
    BOTH = "both"


@dataclass
class YoloSettings:
    """YOLO configuration settings."""
    weights_path: str = ""
    device: str = "cuda"  # cuda, cpu
    half_precision: bool = False  # FP16
    confidence_threshold: float = 0.25
    iou_threshold: float = 0.45
    max_detections: int = 300
    output_type: str = "both"  # bbox, polygon, both
    
    # Polygon conversion settings
    simplification_epsilon: float = 0.2  # Lower = more detail (was 0.5)
    max_vertices: int = 1000  # Higher = finer polygons (was 500)
    min_area: int = 100

    # Pose models: keypoints below this confidence count as not found
    keypoint_confidence: float = 0.5
    # Tiled (SAHI-style) inference for large images with small objects: 0 = off
    tile_size: int = 0
    tile_overlap: float = 0.2
    tile_full_image: bool = True  # Also run on the whole image (finds the large objects)


@dataclass
class YoloPrediction:
    """Single prediction result."""
    class_id: int
    class_name: str
    confidence: float
    bbox: Tuple[float, float, float, float]  # x, y, w, h
    polygon: Optional[List[Tuple[float, float]]] = None
    mask: Optional[np.ndarray] = None
    # Pose models: (x, y, visibility) per keypoint, visibility 2 = visible, 0 = not found
    keypoints: Optional[List[Tuple[float, float, int]]] = None


@dataclass
class YoloResult:
    """Complete inference result."""
    predictions: List[YoloPrediction]
    model_name: str
    weights_hash: str
    inference_settings: Dict[str, Any]
    image_size: Tuple[int, int]  # width, height


class YoloService:
    """
    Service for YOLO model inference with model caching.
    Supports both detection and segmentation models.
    """
    
    def __init__(self, settings: Optional[YoloSettings] = None):
        self.settings = settings or YoloSettings()
        self._model: Optional[YOLO] = None
        self._current_weights_path: str = ""
        self._weights_hash: str = ""
        self._model_name: str = ""
        self._is_segmentation: bool = False
        self._is_pose: bool = False
        self._keypoint_names: Dict[int, List[str]] = {}
        self._class_names: Dict[int, str] = {}
    
    @property
    def is_available(self) -> bool:
        return YOLO_AVAILABLE
    
    @property
    def is_loaded(self) -> bool:
        return self._model is not None
    
    @property
    def class_names(self) -> Dict[int, str]:
        return self._class_names
    
    @property
    def is_segmentation_model(self) -> bool:
        return self._is_segmentation

    @property
    def is_pose_model(self) -> bool:
        return self._is_pose

    @property
    def keypoint_names(self) -> Dict[int, List[str]]:
        """Keypoint names per class id, when the pose model was trained with them."""
        return self._keypoint_names
    
    def load_model(self) -> bool:
        """Load YOLO model from weights file."""
        if not YOLO_AVAILABLE:
            log.warning("YOLO not available. Install ultralytics: pip install ultralytics")
            return False
        
        if not self.settings.weights_path:
            log.warning("No YOLO weights path configured.")
            return False
        
        try:
            weights_path = Path(self.settings.weights_path)
            if not weights_path.exists():
                log.warning(f"Weights not found: {weights_path}")
                return False
            
            # Check if we need to reload (different weights)
            new_hash = self._compute_weights_hash(weights_path)
            if self._model and new_hash == self._weights_hash:
                log.debug("Model already loaded with same weights")
                return True
            
            log.info(f"Loading YOLO model: {weights_path}...")
            
            # Load model
            self._model = YOLO(str(weights_path))
            self._current_weights_path = str(weights_path)
            self._weights_hash = new_hash
            self._model_name = weights_path.stem
            
            # Detect model type (segmentation vs detection)
            task = getattr(self._model, 'task', 'detect')
            self._is_segmentation = task == 'segment' or 'seg' in weights_path.stem.lower()
            self._is_pose = task == 'pose'
            names = getattr(getattr(self._model, 'model', None), 'kpt_names', None)
            self._keypoint_names = {int(k): [str(n) for n in v] for k, v in names.items()} if isinstance(names, dict) else {}
            
            # Get class names
            if hasattr(self._model, 'names'):
                self._class_names = dict(self._model.names)
            
            # Move to device
            device = self.settings.device
            if device == "cuda":
                try:
                    import torch
                    if not torch.cuda.is_available():
                        log.warning("CUDA not available, using CPU")
                        device = "cpu"
                except Exception:
                    device = "cpu"
            
            kind = "pose" if self._is_pose else "segmentation" if self._is_segmentation else task
            log.info(f"YOLO model loaded: {self._model_name} ({kind}) on {device}")
            return True
            
        except Exception as e:
            import traceback
            log.warning(f"Failed to load YOLO model: {e}")
            traceback.print_exc()
            return False
    
    def unload_model(self):
        """Unload model to free memory."""
        self._model = None
        self._current_weights_path = ""
        self._weights_hash = ""
    
    def predict(self, image_path: str) -> Optional[YoloResult]:
        """
        Run YOLO prediction on an image (tiled when settings.tile_size > 0
        and the image is larger than a tile).
        Returns YoloResult with all predictions.
        """
        if not self.is_loaded:
            return None
        if self.settings.tile_size > 0:
            return self._predict_tiled(image_path)
        return self._predict_source(image_path)

    def _predict_tiled(self, image_path: str) -> Optional[YoloResult]:
        from ..io.image_io import imread
        from ..io.tiling import predict_tiled, tile_grid
        image = imread(image_path)
        if image is None:
            return None
        if image.ndim == 3 and image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        elif image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        if image.dtype != np.uint8:
            image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        h, w = image.shape[:2]
        s = self.settings
        if len(tile_grid(w, h, s.tile_size, s.tile_overlap)) == 1:
            return self._predict_source(image)

        def predict(crop):
            result = self._predict_source(np.ascontiguousarray(crop))
            return result.predictions if result else []

        predictions = predict_tiled(image, predict, s.tile_size, s.tile_overlap, full_image=s.tile_full_image,
                                    match=0.6)
        predictions = predictions[: s.max_detections]
        return YoloResult(
            predictions=predictions, model_name=self._model_name, weights_hash=self._weights_hash,
            inference_settings={"confidence": s.confidence_threshold, "iou": s.iou_threshold, "device": s.device,
                                "tile_size": s.tile_size, "tile_overlap": s.tile_overlap},
            image_size=(w, h),
        )

    def _predict_source(self, source) -> Optional[YoloResult]:
        """One prediction on an image path or a BGR array."""
        try:
            # Run inference
            results = self._model.predict(
                source,
                conf=self.settings.confidence_threshold,
                iou=self.settings.iou_threshold,
                max_det=self.settings.max_detections,
                device=self.settings.device if self.settings.device != "cuda" else 0,
                half=self.settings.half_precision,
                verbose=False,
                retina_masks=True
            )
            
            if not results:
                return None
            
            result = results[0]
            img_h, img_w = result.orig_shape
            
            predictions = []
            output_type = OutputType(self.settings.output_type)
            
            # Process boxes
            if result.boxes is not None:
                boxes = result.boxes
                masks = result.masks if hasattr(result, 'masks') and result.masks is not None else None
                kpts = getattr(result, 'keypoints', None)
                kpt_data = kpts.data.cpu().numpy() if kpts is not None and kpts.data is not None else None
                
                for i, box in enumerate(boxes):
                    # Get box coordinates (xyxy -> x, y, w, h)
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    bbox = (float(x1), float(y1), float(x2 - x1), float(y2 - y1))
                    
                    class_id = int(box.cls[0].cpu().numpy())
                    confidence = float(box.conf[0].cpu().numpy())
                    class_name = self._class_names.get(class_id, f"class_{class_id}")
                    
                    # Get polygon from mask if available
                    polygon = None
                    if masks is not None and output_type in (OutputType.POLYGON, OutputType.BOTH):
                        mask = masks.data[i].cpu().numpy()
                        polygon = self._mask_to_polygon(mask, img_w, img_h)
                    
                    # Skip if output type doesn't match
                    if output_type == OutputType.POLYGON and polygon is None and self._is_segmentation:
                        continue
                    
                    keypoints = None
                    if kpt_data is not None and i < len(kpt_data):
                        keypoints = []
                        for row in kpt_data[i]:
                            x, y = float(row[0]), float(row[1])
                            conf = float(row[2]) if len(row) > 2 else 1.0
                            found = conf >= self.settings.keypoint_confidence and (x > 0 or y > 0)
                            keypoints.append((x, y, 2) if found else (0.0, 0.0, 0))

                    pred = YoloPrediction(
                        class_id=class_id,
                        class_name=class_name,
                        confidence=confidence,
                        bbox=bbox,
                        polygon=polygon,
                        keypoints=keypoints,
                    )
                    predictions.append(pred)
            
            return YoloResult(
                predictions=predictions,
                model_name=self._model_name,
                weights_hash=self._weights_hash,
                inference_settings={
                    "confidence": self.settings.confidence_threshold,
                    "iou": self.settings.iou_threshold,
                    "device": self.settings.device,
                },
                image_size=(img_w, img_h),
            )
            
        except Exception as e:
            import traceback
            log.warning(f"YOLO prediction failed: {e}")
            traceback.print_exc()
            return None
    
    def _mask_to_polygon(self, mask: np.ndarray, img_w: int, img_h: int) -> Optional[List[Tuple[float, float]]]:
        """Convert binary mask to polygon."""
        try:
            # Resize mask to image size if needed
            if mask.shape != (img_h, img_w):
                mask = cv2.resize(mask, (img_w, img_h), interpolation=cv2.INTER_NEAREST)
            
            # Threshold
            binary_mask = (mask > 0.5).astype(np.uint8) * 255
            
            # Find contours
            contours, _ = cv2.findContours(
                binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            
            if not contours:
                return None
            
            # Get largest contour
            contour = max(contours, key=cv2.contourArea)
            
            # Filter small contours
            if cv2.contourArea(contour) < self.settings.min_area:
                return None
            
            # Simplify
            epsilon = self.settings.simplification_epsilon
            simplified = cv2.approxPolyDP(contour, epsilon, True)
            
            # Limit max vertices
            while len(simplified) > self.settings.max_vertices and epsilon < 20:
                epsilon *= 1.5
                simplified = cv2.approxPolyDP(contour, epsilon, True)
            
            if len(simplified) < 3:
                return None
            
            # Convert to point list, through pixel centers (pixel i spans [i, i+1))
            points = [(float(p[0][0]) + 0.5, float(p[0][1]) + 0.5) for p in simplified]
            return points
            
        except Exception as e:
            log.warning(f"Mask to polygon failed: {e}")
            return None
    
    def _compute_weights_hash(self, path: Path) -> str:
        """Compute hash of weights file for cache invalidation."""
        try:
            # Use file size and mtime for faster hashing
            stat = path.stat()
            key_str = f"{path}:{stat.st_size}:{stat.st_mtime}"
            return hashlib.md5(key_str.encode()).hexdigest()[:16]
        except Exception:
            return ""
    
    def get_device_info(self) -> str:
        """Get current device info string."""
        if not YOLO_AVAILABLE:
            return "YOLO not installed"
        if not self.is_loaded:
            return "Model not loaded"
        
        device = self.settings.device
        if device == "cuda":
            try:
                import torch
                if torch.cuda.is_available():
                    name = torch.cuda.get_device_name(0)
                    return f"GPU: {name}"
            except Exception:
                pass
        return "CPU"
