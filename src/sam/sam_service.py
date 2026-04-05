"""
SAM (Segment Anything Model) service for inference.
"""
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass
import hashlib
import cv2

try:
    import torch
    from segment_anything import sam_model_registry, SamPredictor
    SAM_AVAILABLE = True
except ImportError as e:
    SAM_AVAILABLE = False
    torch = None
    print(f"SAM import failed: {e}")
except Exception as e:
    SAM_AVAILABLE = False
    torch = None
    print(f"SAM import error: {e}")


@dataclass
class SamSettings:
    """SAM configuration settings."""
    checkpoint_path: str = ""
    model_type: str = "vit_h"  # vit_h, vit_l, vit_b
    device: str = "cuda"  # cuda, cpu
    mask_threshold: float = 0.5
    min_area: int = 100
    simplification_epsilon: float = 2.0
    max_vertices: int = 100
    top_k_candidates: int = 3


class SamService:
    """
    Service for SAM model inference with embedding caching.
    """
    
    def __init__(self, settings: Optional[SamSettings] = None):
        self.settings = settings or SamSettings()
        self._predictor = None
        self._current_image_path = None
        self._embedding_cache: Dict[str, np.ndarray] = {}
        self._cache_max_size = 10  # LRU cache size
    
    @property
    def is_available(self) -> bool:
        return SAM_AVAILABLE
    
    @property
    def is_loaded(self) -> bool:
        return self._predictor is not None
    
    def load_model(self) -> bool:
        """Load SAM model from checkpoint."""
        if not SAM_AVAILABLE:
            print("SAM not available. Install segment-anything and torch.")
            return False
        
        if not self.settings.checkpoint_path:
            print("No SAM checkpoint path configured.")
            return False
        
        try:
            checkpoint_path = Path(self.settings.checkpoint_path)
            if not checkpoint_path.exists():
                print(f"Checkpoint not found: {checkpoint_path}")
                return False
            
            # Auto-detect model type from filename if not explicitly set
            filename = checkpoint_path.name.lower()
            if "vit_h" in filename:
                model_type = "vit_h"
            elif "vit_l" in filename:
                model_type = "vit_l"
            elif "vit_b" in filename:
                model_type = "vit_b"
            else:
                model_type = self.settings.model_type
            
            self.settings.model_type = model_type
            
            # Determine device
            device = self.settings.device
            if device == "cuda" and not torch.cuda.is_available():
                print("CUDA not available, falling back to CPU")
                device = "cpu"
                self.settings.device = device
            
            print(f"Loading SAM model: {model_type} on {device}...")
            
            # Load model
            sam = sam_model_registry[model_type](
                checkpoint=str(checkpoint_path)
            )
            sam.to(device=device)
            
            self._predictor = SamPredictor(sam)
            print(f"SAM model loaded successfully on {device}")
            return True
            
        except Exception as e:
            import traceback
            print(f"Failed to load SAM model: {e}")
            traceback.print_exc()
            return False
    
    def unload_model(self):
        """Unload model to free memory."""
        self._predictor = None
        self._embedding_cache.clear()
        if SAM_AVAILABLE and torch is not None:
            torch.cuda.empty_cache()
    
    def set_image(self, image_path: str, image_array: Optional[np.ndarray] = None) -> bool:
        """
        Set the current image for prediction.
        Computes and caches the image embedding.
        """
        if not self.is_loaded:
            return False
        
        # Check cache
        cache_key = self._get_cache_key(image_path)
        if cache_key in self._embedding_cache:
            # Use cached embedding
            self._predictor.features = self._embedding_cache[cache_key]
            self._current_image_path = image_path
            return True
        
        try:
            # Load image if not provided
            if image_array is None:
                image_array = cv2.imread(image_path)
                if image_array is None:
                    return False
                image_array = cv2.cvtColor(image_array, cv2.COLOR_BGR2RGB)
            
            # Compute embedding
            self._predictor.set_image(image_array)
            
            # Cache embedding
            self._cache_embedding(cache_key, self._predictor.features)
            self._current_image_path = image_path
            
            return True
            
        except Exception as e:
            print(f"Failed to set image: {e}")
            return False
    
    def predict(self, 
                positive_points: List[Tuple[float, float]],
                negative_points: List[Tuple[float, float]] = None,
                box: Optional[Tuple[float, float, float, float]] = None
                ) -> List[Tuple[np.ndarray, float]]:
        """
        Run SAM prediction with given prompts.
        Returns list of (mask, score) tuples.
        """
        if not self.is_loaded:
            return []
        
        try:
            # Prepare inputs
            point_coords = []
            point_labels = []
            
            for x, y in positive_points:
                point_coords.append([x, y])
                point_labels.append(1)
            
            if negative_points:
                for x, y in negative_points:
                    point_coords.append([x, y])
                    point_labels.append(0)
            
            point_coords = np.array(point_coords) if point_coords else None
            point_labels = np.array(point_labels) if point_labels else None
            
            # Prepare box if provided
            box_input = None
            if box:
                x, y, w, h = box
                box_input = np.array([x, y, x + w, y + h])
            
            # Run prediction
            masks, scores, logits = self._predictor.predict(
                point_coords=point_coords,
                point_labels=point_labels,
                box=box_input,
                multimask_output=True,
            )
            
            # Return top-k candidates
            results = []
            sorted_indices = np.argsort(scores)[::-1]
            for i in sorted_indices[:self.settings.top_k_candidates]:
                mask = masks[i]
                score = float(scores[i])
                results.append((mask, score))
            
            return results
            
        except Exception as e:
            print(f"SAM prediction failed: {e}")
            return []
    
    def mask_to_polygons(self, mask: np.ndarray) -> List[List[Tuple[float, float]]]:
        """
        Convert binary mask to polygon(s).
        Handles multiple components and applies simplification.
        """
        polygons = []
        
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
    
    def _get_cache_key(self, image_path: str) -> str:
        """Generate cache key from image path and model."""
        # Include file modification time for invalidation
        try:
            mtime = Path(image_path).stat().st_mtime
        except:
            mtime = 0
        
        key_str = f"{image_path}:{mtime}:{self.settings.checkpoint_path}"
        return hashlib.md5(key_str.encode()).hexdigest()
    
    def _cache_embedding(self, key: str, embedding):
        """Add embedding to cache with LRU eviction."""
        if len(self._embedding_cache) >= self._cache_max_size:
            # Remove oldest entry
            oldest_key = next(iter(self._embedding_cache))
            del self._embedding_cache[oldest_key]
        
        self._embedding_cache[key] = embedding
    
    def clear_cache(self):
        """Clear embedding cache."""
        self._embedding_cache.clear()
    
    def get_device_info(self) -> str:
        """Get current device info string."""
        if not SAM_AVAILABLE:
            return "SAM not installed"
        if not self.is_loaded:
            return "Model not loaded"
        
        device = self.settings.device
        if device == "cuda" and torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            return f"GPU: {name}"
        return "CPU"
