"""
SAM3 Text Prompt Segmentation Service using Ultralytics.
"""
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional
from dataclasses import dataclass
import cv2

# Try to import ultralytics SAM3
SAM3_AVAILABLE = False
try:
    from ultralytics.models.sam import SAM3SemanticPredictor
    SAM3_AVAILABLE = True
except ImportError as e:
    print(f"SAM3 import failed: {e}")
except Exception as e:
    print(f"SAM3 import error: {e}")


@dataclass
class Sam3TextSettings:
    """SAM3 text segmentation settings."""
    checkpoint_path: str = "weights/sam3.pt"
    device: str = "cuda"
    confidence: float = 0.25
    half: bool = True  # FP16 for faster inference
    mask_threshold: float = 0.5
    min_area: int = 100
    simplification_epsilon: float = 2.0
    max_vertices: int = 100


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
            print("SAM3 not available. Install ultralytics with SAM3 support.")
            return False
        
        if not self.settings.checkpoint_path:
            print("No SAM3 checkpoint path configured.")
            return False
        
        try:
            checkpoint_path = Path(self.settings.checkpoint_path)
            if not checkpoint_path.exists():
                print(f"SAM3 checkpoint not found: {checkpoint_path}")
                return False
            
            # Determine device
            device = self.settings.device
            try:
                import torch
                if device == "cuda" and not torch.cuda.is_available():
                    print("CUDA not available, falling back to CPU")
                    device = "cpu"
                    self.settings.device = device
            except ImportError:
                device = "cpu"
                self.settings.device = device
            
            print(f"Loading SAM3 model on {device}...")
            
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
            print(f'SAM3 Condidence:{self.settings.confidence}')
            
            self._predictor = SAM3SemanticPredictor(overrides=overrides)
            print(f"SAM3 model loaded successfully on {device}")
            return True
            
        except Exception as e:
            import traceback
            print(f"Failed to load SAM3 model: {e}")
            traceback.print_exc()
            return False
    
    def unload_model(self):
        """Unload model to free memory."""
        self._predictor = None
        self._current_image_path = None
        try:
            import torch
            torch.cuda.empty_cache()
        except:
            pass
    
    def set_image(self, image_path: str) -> bool:
        """Set the current image for prediction."""
        if not self.is_loaded:
            return False
        
        try:
            if not Path(image_path).exists():
                print(f"Image not found: {image_path}")
                return False
            
            self._predictor.set_image(image_path)
            self._current_image_path = image_path
            return True
            
        except Exception as e:
            print(f"Failed to set image: {e}")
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
        if not self.is_loaded:
            return None, None, None
        
        if not self._current_image_path:
            print("No image set. Call set_image() first.")
            return None, None, None
        
        if not text_prompts:
            return None, None, None
        
        try:
            # Update confidence in predictor args in case it changed since load
            self._predictor.args.conf = self.settings.confidence
            
            # Run prediction with text prompts
            results = self._predictor(text=text_prompts)
            
            if not results or len(results) == 0:
                return None, None, None
            
            result = results[0]
            
            # Extract masks and boxes
            masks = None
            boxes = None
            labels = []
            
            if hasattr(result, 'masks') and result.masks is not None:
                masks = result.masks.data.cpu().numpy()
            
            if hasattr(result, 'boxes') and result.boxes is not None:
                boxes = result.boxes.xyxy.cpu().numpy()
            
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
            
            return masks, boxes, labels
            
        except Exception as e:
            import traceback
            print(f"SAM3 text prediction failed: {e}")
            traceback.print_exc()
            return None, None, None
    
    def mask_to_polygons(self, mask: np.ndarray) -> List[List[Tuple[float, float]]]:
        """
        Convert binary mask to polygon(s).
        Handles multiple components and applies simplification.
        """
        polygons = []
        
        # Ensure mask is 2D
        if len(mask.shape) == 3:
            mask = mask[0]
        
        # Threshold mask
        binary_mask = (mask > self.settings.mask_threshold).astype(np.uint8) * 255
        
        # Find contours
        contours, hierarchy = cv2.findContours(
            binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        
        for contour in contours:
            # Filter small contours
            area = cv2.contourArea(contour)
            if area < self.settings.min_area:
                continue
            
            # Simplify contour
            epsilon = self.settings.simplification_epsilon
            simplified = cv2.approxPolyDP(contour, epsilon, True)
            
            # Limit max vertices
            while len(simplified) > self.settings.max_vertices and epsilon < 20:
                epsilon *= 1.5
                simplified = cv2.approxPolyDP(contour, epsilon, True)
            
            # Convert to point list
            if len(simplified) >= 3:
                points = [(float(p[0][0]), float(p[0][1])) for p in simplified]
                polygons.append(points)
        
        return polygons
    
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
        except:
            pass
        return "CPU"
