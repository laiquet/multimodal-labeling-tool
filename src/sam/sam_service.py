"""
SAM (Segment Anything Model) service for inference.
Supports both original SAM (.pth) and SAM 2 (.pt) checkpoints.
"""
import numpy as np
import logging
log = logging.getLogger(__name__)
from pathlib import Path
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass
import hashlib
import os
import cv2
import shutil
import threading
from ..io.image_io import imread  # unicode-safe, EXIF orientation applied

# Detected SAM 2 variants and (when linking fails) checkpoint copies, reused across runs
_SAM2_CACHE_DIR = Path.home() / ".cache" / "image-annotator" / "sam2"

try:
    import torch
    TORCH_AVAILABLE = True
except Exception as e:  # ImportError, or OSError when a DLL is blocked/broken
    TORCH_AVAILABLE = False
    torch = None
    if not isinstance(e, ImportError):
        log.warning(f"torch could not be loaded, SAM disabled: {e}")

# Original SAM (segment-anything)
SAM_AVAILABLE = False
try:
    from segment_anything import sam_model_registry, SamPredictor
    SAM_AVAILABLE = True
except ImportError:
    pass
except Exception as e:
    log.warning(f"SAM import error: {e}")

# SAM 2 (sam2 / segment-anything-2)
SAM2_AVAILABLE = False
try:
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    SAM2_AVAILABLE = True
except ImportError:
    pass
except Exception as e:
    log.warning(f"SAM2 import error: {e}")

# Ultralytics SAM (fallback for .pt when sam2 library is not installed)
ULTRALYTICS_SAM_AVAILABLE = False
try:
    from ultralytics import SAM as UltralyticsSAM
    ULTRALYTICS_SAM_AVAILABLE = True
except ImportError:
    pass
except Exception as e:
    log.warning(f"Ultralytics SAM import error: {e}")

if not SAM_AVAILABLE and not SAM2_AVAILABLE and not ULTRALYTICS_SAM_AVAILABLE:
    log.warning("Neither SAM, SAM2, nor ultralytics SAM is installed. "
          "Install segment-anything (for .pth), sam2 (for .pt), "
          "or ultralytics (for .pt via ultralytics).")

# SAM 2 checkpoint -> config mapping
SAM2_CONFIG_MAP = {
    "sam2_hiera_tiny": "configs/sam2/sam2_hiera_t.yaml",
    "sam2_hiera_small": "configs/sam2/sam2_hiera_s.yaml",
    "sam2_hiera_base_plus": "configs/sam2/sam2_hiera_b+.yaml",
    "sam2_hiera_large": "configs/sam2/sam2_hiera_l.yaml",
    "sam2.1_hiera_tiny": "configs/sam2.1/sam2.1_hiera_t.yaml",
    "sam2.1_hiera_small": "configs/sam2.1/sam2.1_hiera_s.yaml",
    "sam2.1_hiera_base_plus": "configs/sam2.1/sam2.1_hiera_b+.yaml",
    "sam2.1_hiera_large": "configs/sam2.1/sam2.1_hiera_l.yaml",
}


def contour_to_points(contour: np.ndarray) -> List[Tuple[float, float]]:
    """
    OpenCV contour (pixel indices) -> image coordinates. Pixel (i, j) covers
    [i, i+1) x [j, j+1) on the canvas, so its center is (i + 0.5, j + 0.5);
    the outline runs through the centers of the mask's edge pixels.
    """
    return [(float(p[0][0]) + 0.5, float(p[0][1]) + 0.5) for p in contour]


def contour_pixel_area(binary_mask: np.ndarray, contour: np.ndarray) -> int:
    """Count the mask pixels inside one outer contour (holes in the mask excluded)."""
    x, y, w, h = cv2.boundingRect(contour)
    region = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(region, [contour - np.array([x, y])], -1, 1, thickness=cv2.FILLED)
    return int(np.count_nonzero(region.astype(bool) & (binary_mask[y:y + h, x:x + w] > 0)))


class Outline(list):
    """
    A polygon's outer ring (a list of (x, y)) that also carries its holes,
    so code that only knows plain point lists keeps working. Build the
    annotation with PolygonAnnotation(points=list(o), holes=o.holes).
    """

    def __init__(self, points=(), holes=None):
        super().__init__(points)
        self.holes: List[List[Tuple[float, float]]] = holes or []


def holes_of(points) -> List[List[Tuple[float, float]]]:
    return [list(h) for h in getattr(points, "holes", [])]


def _simplify(contour, settings):
    epsilon = settings.simplification_epsilon
    simplified = cv2.approxPolyDP(contour, epsilon, True)
    while len(simplified) > settings.max_vertices and epsilon < 20:
        epsilon *= 1.5
        simplified = cv2.approxPolyDP(contour, epsilon, True)
    return simplified


def _mask_holes(binary_mask: np.ndarray, contour, settings) -> List[List[Tuple[float, float]]]:
    """Holes (background regions) inside one outer contour, at least min_area pixels each."""
    x, y, w, h = cv2.boundingRect(contour)
    filled = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(filled, [contour - np.array([x, y])], -1, 1, thickness=cv2.FILLED)
    hole_mask = (filled > 0) & (binary_mask[y:y + h, x:x + w] == 0)
    if not hole_mask.any():
        return []
    contours, _ = cv2.findContours(hole_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    holes = []
    for hole in contours:
        if cv2.contourArea(hole) < settings.min_area:
            continue
        simplified = _simplify(hole, settings)
        if len(simplified) >= 3:
            holes.append([(px + x, py + y) for px, py in contour_to_points(simplified)])
    return holes


def mask_to_polygons_with_area(mask: np.ndarray, settings) -> List[Tuple[List[Tuple[float, float]], int]]:
    """
    Convert a mask to simplified polygons, one per connected outer region,
    each paired with the exact number of mask pixels it encloses. Each
    polygon is an Outline whose .holes lists holes of at least min_area
    pixels (when settings.keep_holes is on).
    `settings` provides mask_threshold, min_area, simplification_epsilon, max_vertices.
    """
    results = []

    if mask.ndim == 3:
        mask = mask[0]
    binary_mask = (mask > settings.mask_threshold).astype(np.uint8) * 255

    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    keep_holes = getattr(settings, "keep_holes", True)

    for contour in contours:
        # Filter small contours
        if cv2.contourArea(contour) < settings.min_area:
            continue

        # Simplify contour
        epsilon = settings.simplification_epsilon
        simplified = cv2.approxPolyDP(contour, epsilon, True)

        # Limit max vertices
        while len(simplified) > settings.max_vertices and epsilon < 20:
            epsilon *= 1.5
            simplified = cv2.approxPolyDP(contour, epsilon, True)

        if len(simplified) >= 3:
            holes = _mask_holes(binary_mask, contour, settings) if keep_holes else []
            points = Outline(contour_to_points(simplified), holes)
            results.append((points, contour_pixel_area(binary_mask, contour)))

    return results


@dataclass
class SamSettings:
    """SAM configuration settings."""
    checkpoint_path: str = ""
    model_type: str = "vit_h"  # vit_h, vit_l, vit_b (SAM 1) — ignored for SAM 2
    device: str = "cuda"  # cuda, cpu
    mask_threshold: float = 0.5
    min_area: int = 100
    simplification_epsilon: float = 2.0
    max_vertices: int = 100
    keep_holes: bool = True  # Holes of at least min_area pixels become polygon holes
    top_k_candidates: int = 3
    sam2_model_cfg: str = ""  # Optional override for SAM 2 YAML config


class SamService:
    """
    Service for SAM model inference with embedding caching.
    Supports original SAM (.pth), SAM 2 (.pt) and interactive SAM 3 (sam3*.pt) checkpoints.
    All of them take point and box prompts.
    """

    def __init__(self, settings: Optional[SamSettings] = None):
        self.settings = settings or SamSettings()
        self._predictor = None
        self._current_image_path = None
        self._embedding_cache: Dict[str, np.ndarray] = {}
        self._cache_max_size = 10  # LRU cache size
        self._is_sam2 = False  # Track which backend is loaded
        self._is_sam3 = False
        self._is_ultralytics = False  # Track if using ultralytics SAM
        self._ultralytics_model = None
        self._ultralytics_predictor = None  # Keeps image features between prompts
        self._ultralytics_device = "cpu"
        self._current_image_array = None
        # Inference workers run on a thread pool; the predictors hold per-image state
        self._lock = threading.Lock()
        # Held by a caller across set_image() + predict() so another thread can't
        # swap the image in between (the result would belong to the wrong image)
        self.request_lock = threading.RLock()
    
    @property
    def is_available(self) -> bool:
        return SAM_AVAILABLE or SAM2_AVAILABLE or ULTRALYTICS_SAM_AVAILABLE
    
    @property
    def is_loaded(self) -> bool:
        return self._predictor is not None or self._ultralytics_model is not None
    
    @staticmethod
    def _detect_sam3(checkpoint_path: Path) -> bool:
        """SAM 3 checkpoints are recognized by 'sam3' in the filename (as ultralytics does)."""
        return "sam3" in checkpoint_path.stem.lower()

    def _detect_sam2(self, checkpoint_path: Path) -> bool:
        """Detect if the checkpoint is a SAM 2 model based on extension and name."""
        suffix = checkpoint_path.suffix.lower()
        name = checkpoint_path.stem.lower()
        # .pt files are SAM 2; .pth files with 'sam2' in name are also SAM 2
        if suffix == ".pt":
            return True
        if "sam2" in name:
            return True
        return False
    
    def _resolve_sam2_config(self, checkpoint_path: Path) -> Optional[str]:
        """Resolve the SAM 2 YAML config for a given checkpoint."""
        # User-provided override
        if self.settings.sam2_model_cfg:
            return self.settings.sam2_model_cfg
        
        stem = checkpoint_path.stem.lower()
        # Try exact match first, then partial
        for key, cfg in SAM2_CONFIG_MAP.items():
            if key in stem:
                return cfg
        
        # Fallback: guess by size keywords
        if "tiny" in stem or "_t." in stem or "_t_" in stem:
            return "configs/sam2.1/sam2.1_hiera_t.yaml"
        elif "small" in stem or "_s." in stem or "_s_" in stem:
            return "configs/sam2.1/sam2.1_hiera_s.yaml"
        elif "base" in stem or "_b" in stem:
            return "configs/sam2.1/sam2.1_hiera_b+.yaml"
        elif "large" in stem or "_l." in stem or "_l_" in stem:
            return "configs/sam2.1/sam2.1_hiera_l.yaml"
        
        return None
    
    def load_model(self) -> bool:
        """Load SAM model from checkpoint."""
        if not TORCH_AVAILABLE:
            log.warning("PyTorch not available. Install torch.")
            return False
        
        if not self.settings.checkpoint_path:
            log.warning("No SAM checkpoint path configured.")
            return False
        
        try:
            checkpoint_path = Path(self.settings.checkpoint_path)
            if not checkpoint_path.exists():
                log.warning(f"Checkpoint not found: {checkpoint_path}")
                return False
            
            # Check if we need to reload (different weights)
            new_hash = self._compute_weights_hash(checkpoint_path)
            if self._predictor and new_hash == getattr(self, '_weights_hash', ''):
                log.debug("Model already loaded with same weights")
                return True
            
            # Determine device
            device = self.settings.device
            if device == "cuda" and not torch.cuda.is_available():
                log.warning("CUDA not available, falling back to CPU")
                device = "cpu"
                self.settings.device = device
            
            if self._detect_sam3(checkpoint_path):
                return self._load_sam3(checkpoint_path, device)

            use_sam2 = self._detect_sam2(checkpoint_path)

            if use_sam2:
                return self._load_sam2(checkpoint_path, device)
            else:
                return self._load_sam1(checkpoint_path, device)
            
        except Exception as e:
            import traceback
            log.warning(f"Failed to load SAM model: {e}")
            traceback.print_exc()
            return False
    
    def _load_sam1(self, checkpoint_path: Path, device: str) -> bool:
        """Load original SAM model (.pth)."""
        if not SAM_AVAILABLE:
            log.warning("segment-anything not installed. Install it for .pth checkpoints.")
            return False
        
        # Auto-detect model type from filename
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
        
        log.info(f"Loading SAM model: {model_type} on {device}...")
        
        sam = sam_model_registry[model_type](checkpoint=str(checkpoint_path))
        sam.to(device=device)
        
        self._predictor = SamPredictor(sam)
        self._is_sam2 = False
        self._weights_hash = self._compute_weights_hash(checkpoint_path)
        log.info(f"SAM model loaded successfully on {device}")
        return True
    
    def _load_sam2(self, checkpoint_path: Path, device: str) -> bool:
        """Load SAM 2 model (.pt). Tries sam2 library first, then ultralytics fallback."""
        # Strategy 1: Use sam2 library with config resolution
        if SAM2_AVAILABLE:
            model_cfg = self._resolve_sam2_config(checkpoint_path)
            if model_cfg:
                try:
                    log.info(f"Loading SAM 2 model: {checkpoint_path.name} (config: {model_cfg}) on {device}...")
                    sam2_model = build_sam2(model_cfg, str(checkpoint_path), device=device)
                    self._predictor = SAM2ImagePredictor(sam2_model)
                    self._is_sam2 = True
                    self._weights_hash = self._compute_weights_hash(checkpoint_path)
                    log.info(f"SAM 2 model loaded successfully on {device}")
                    return True
                except Exception as e:
                    log.warning(f"sam2 library load failed: {e}, trying ultralytics fallback...")
            else:
                log.warning(f"Could not determine SAM 2 config for: {checkpoint_path.name}, trying ultralytics fallback...")
        
        # Strategy 2: Use ultralytics SAM (no config needed)
        if ULTRALYTICS_SAM_AVAILABLE:
            return self._load_sam2_ultralytics(checkpoint_path, device)
        
        log.warning("Neither sam2 nor ultralytics SAM is available. "
              "Install ultralytics (pip install ultralytics) or sam2.")
        return False
    
    def _load_sam3(self, checkpoint_path: Path, device: str) -> bool:
        """Load SAM 3 as an interactive (point/box prompted) model via ultralytics."""
        if not ULTRALYTICS_SAM_AVAILABLE:
            log.warning("ultralytics is required for SAM 3 point/box prompts.")
            return False
        log.info(f"Loading SAM 3 interactive model: {checkpoint_path.name} on {device}...")
        return self._try_ultralytics_load(checkpoint_path, device)

    def _load_sam2_ultralytics(self, checkpoint_path: Path, device: str) -> bool:
        """Load SAM 2 model via ultralytics (no config file needed).
        
        Handles fine-tuned checkpoints with non-standard filenames by detecting
        the variant from the weights and creating a temporary symlink with a
        recognized name.
        """
        import tempfile
        
        log.info(f"Loading SAM 2 via ultralytics: {checkpoint_path.name} on {device}...")
        
        # Check if filename is already recognized by ultralytics
        recognized_names = [
            'sam_h.pt', 'sam_l.pt', 'sam_b.pt', 'mobile_sam.pt',
            'sam2_t.pt', 'sam2_s.pt', 'sam2_b.pt', 'sam2_l.pt',
            'sam2.1_t.pt', 'sam2.1_s.pt', 'sam2.1_b.pt', 'sam2.1_l.pt',
        ]
        
        if checkpoint_path.name in recognized_names:
            # Direct load
            return self._try_ultralytics_load(checkpoint_path, device)
        
        # Filename not recognized — detect variant and load through a link with a recognized name
        weights_hash = self._compute_weights_hash(checkpoint_path)
        variant_name = self._cached_variant(weights_hash, checkpoint_path)
        log.info(f"Detected SAM 2 variant: {variant_name}")

        # Symlinks need admin rights on Windows; hard links don't (same drive only).
        # Last resort: one copy in the cache, reused on later loads.
        tmp_dir = Path(tempfile.mkdtemp(prefix="sam2_"))
        symlink_path = tmp_dir / variant_name

        try:
            try:
                symlink_path.symlink_to(checkpoint_path.resolve())
            except OSError:
                try:
                    os.link(checkpoint_path.resolve(), symlink_path)
                except OSError:
                    cached = _SAM2_CACHE_DIR / weights_hash / variant_name
                    if not cached.exists():
                        log.info(f"Copying checkpoint to cache (once): {cached}")
                        cached.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(checkpoint_path.resolve(), cached)
                    return self._try_ultralytics_load(cached, device)

            return self._try_ultralytics_load(symlink_path, device)
        finally:
            # Clean up symlink and temp dir
            try:
                symlink_path.unlink(missing_ok=True)
                tmp_dir.rmdir()
            except Exception:
                pass
    
    #def _try_ultralytics_load(self, model_path: Path, device: str) -> bool:
    #    """Try to load a SAM model via ultralytics from the given path."""
    #    model = UltralyticsSAM(str(model_path))
        
    #    # Store the ultralytics model
    #    self._ultralytics_model = model
    #    self._ultralytics_device = device
    #    self._predictor = None  # ultralytics model handles prediction directly
    #    self._is_sam2 = True
    #    self._is_ultralytics = True
    #    self._weights_hash = self._compute_weights_hash(Path(self.settings.checkpoint_path))
    #    print(f"SAM 2 model loaded via ultralytics on {device}")
    #    return True

    def _try_ultralytics_load(self, model_path: Path, device: str) -> bool:
        """Try to load a SAM model via ultralytics from the given path."""
        import torch
        import ultralytics.utils.patches as ultralytics_patches

        original_torch_load = ultralytics_patches.torch_load

        def torch_load_cpu_safe(*args, **kwargs):
            if str(device) == "cpu" or not torch.cuda.is_available():
                kwargs.setdefault("map_location", torch.device("cpu"))
            return torch.load(*args, **kwargs)

        try:
            if str(device) == "cpu" or not torch.cuda.is_available():
                ultralytics_patches.torch_load = torch_load_cpu_safe

            model = UltralyticsSAM(str(model_path))

        finally:
            ultralytics_patches.torch_load = original_torch_load

        # Build the predictor once and keep it, so the image is encoded once
        # and every new click/box only runs the lightweight mask decoder.
        # conf=0 keeps all multimask candidates; we rank them ourselves.
        predictor_cls = model._smart_load("predictor")
        predictor = predictor_cls(
            overrides=dict(
                conf=0.0,
                imgsz=1008 if model.is_sam3 else 1024,  # SAM 3 uses stride 14
                device="cpu" if str(device) == "cpu" else 0,
                save=False,
                verbose=False,
            ),
            _callbacks=model.callbacks,
        )
        predictor.setup_model(model=model.model, verbose=False)

        # Store the ultralytics model
        self._ultralytics_model = model
        self._ultralytics_predictor = predictor
        self._ultralytics_device = device
        self._predictor = None  # ultralytics predictor handles prediction directly
        self._is_sam3 = model.is_sam3
        self._is_sam2 = not model.is_sam3
        self._is_ultralytics = True
        self._current_image_path = None
        self._weights_hash = self._compute_weights_hash(Path(self.settings.checkpoint_path))

        log.info(f"{'SAM 3' if self._is_sam3 else 'SAM 2'} model loaded via ultralytics on {device}")
        return True
    
    def _cached_variant(self, weights_hash: str, checkpoint_path: Path) -> str:
        """Variant name for a checkpoint; detection reads the whole file, so remember it."""
        record = _SAM2_CACHE_DIR / f"{weights_hash}.variant"
        try:
            name = record.read_text(encoding="utf-8").strip()
            if name:
                return name
        except OSError:
            pass
        name = self._detect_sam2_variant_from_weights(checkpoint_path)
        try:
            record.parent.mkdir(parents=True, exist_ok=True)
            record.write_text(name, encoding="utf-8")
        except OSError:
            pass
        return name

    def _detect_sam2_variant_from_weights(self, checkpoint_path: Path) -> str:
        """Detect SAM 2 variant by inspecting checkpoint parameter count."""
        try:
            try:
                # Plain tensor checkpoints (official SAM 2 releases) load without unpickling objects
                ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=True)
            except Exception:
                # A full pickle (e.g. an Ultralytics-saved model) can run code when loaded, and
                # Ultralytics will load it the same way next: only use checkpoints you trust.
                log.warning("%s is a full pickle checkpoint, not plain weights: only load files from "
                            "sources you trust", checkpoint_path)
                ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
            
            # Navigate to the state dict
            state_dict = ckpt
            if isinstance(ckpt, dict):
                # Ultralytics saves as {"model": state_dict, ...}
                for key in ("model", "state_dict", "net"):
                    if key in ckpt and isinstance(ckpt[key], dict):
                        state_dict = ckpt[key]
                        break
                    elif key in ckpt and hasattr(ckpt[key], 'state_dict'):
                        state_dict = ckpt[key].state_dict()
                        break
            
            if hasattr(state_dict, 'state_dict'):
                state_dict = state_dict.state_dict()
            
            # Count parameters
            total_params = 0
            if isinstance(state_dict, dict):
                for v in state_dict.values():
                    if hasattr(v, 'numel'):
                        total_params += v.numel()
            
            log.debug(f"Checkpoint has ~{total_params / 1e6:.1f}M parameters")
            
            # Map parameter count to variant (approximate ranges)
            # SAM 2.1: tiny ~39M, small ~46M, base+ ~81M, large ~224M
            if total_params < 42_000_000:
                return "sam2.1_t.pt"
            elif total_params < 60_000_000:
                return "sam2.1_s.pt"
            elif total_params < 150_000_000:
                return "sam2.1_b.pt"
            else:
                return "sam2.1_l.pt"
                
        except Exception as e:
            log.warning(f"Could not detect variant from weights ({e}), defaulting to sam2.1_l.pt")
            return "sam2.1_l.pt"
    
    def unload_model(self):
        """Unload model to free memory."""
        self._predictor = None
        self._ultralytics_model = None
        self._ultralytics_predictor = None
        self._is_sam2 = False
        self._is_sam3 = False
        self._is_ultralytics = False
        self._current_image_path = None
        self._current_image_array = None
        self._embedding_cache.clear()
        if TORCH_AVAILABLE and torch is not None:
            torch.cuda.empty_cache()
    
    def set_image(self, image_path: str, image_array: Optional[np.ndarray] = None) -> bool:
        """
        Set the current image for prediction.
        Computes and caches the image embedding.
        """
        with self._lock:
            return self._set_image(image_path, image_array)

    def _set_image(self, image_path: str, image_array: Optional[np.ndarray] = None) -> bool:
        if not self.is_loaded:
            return False

        # Ultralytics SAM: encode once, the predictor keeps the features
        if self._is_ultralytics:
            try:
                if image_path == self._current_image_path:
                    return True

                if image_array is None:
                    bgr = imread(image_path)
                    if bgr is None:
                        return False
                else:
                    bgr = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)  # ultralytics expects BGR

                self._ultralytics_predictor.set_image(bgr)
                self._current_image_path = image_path
                return True
            except Exception as e:
                log.warning(f"Failed to set image (ultralytics SAM): {e}")
                return False
        
        # SAM 2 (sam2 library) manages its own internal state; skip our embedding cache
        if self._is_sam2:
            try:
                if image_path == self._current_image_path:
                    return True  # Already set
                
                if image_array is None:
                    image_array = imread(image_path)
                    if image_array is None:
                        return False
                    image_array = cv2.cvtColor(image_array, cv2.COLOR_BGR2RGB)
                
                self._predictor.set_image(image_array)
                self._current_image_path = image_path
                return True
            except Exception as e:
                log.warning(f"Failed to set image (SAM 2): {e}")
                return False
        
        # Original SAM path with embedding caching
        cache_key = self._get_cache_key(image_path)
        if cache_key in self._embedding_cache:
            # Use cached embedding
            self._predictor.features = self._embedding_cache[cache_key]
            self._current_image_path = image_path
            return True
        
        try:
            # Load image if not provided
            if image_array is None:
                image_array = imread(image_path)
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
            log.warning(f"Failed to set image: {e}")
            return False
    
    def predict(self, 
                positive_points: List[Tuple[float, float]],
                negative_points: List[Tuple[float, float]] = None,
                box: Optional[Tuple[float, float, float, float]] = None
                ) -> List[Tuple[np.ndarray, float]]:
        """
        Run SAM prediction with given prompts.
        All points and the box describe one object.
        Returns list of (mask, score) tuples.
        """
        with self._lock:
            return self._predict(positive_points, negative_points, box)

    def _predict(self,
                 positive_points: List[Tuple[float, float]],
                 negative_points: List[Tuple[float, float]] = None,
                 box: Optional[Tuple[float, float, float, float]] = None
                 ) -> List[Tuple[np.ndarray, float]]:
        if not self.is_loaded:
            return []
        
        try:
            # Ultralytics SAM path: use model.predict() directly
            if self._is_ultralytics:
                return self._predict_ultralytics(positive_points, negative_points, box)
            
            # Standard SAM / SAM 2 predictor path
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
            log.warning(f"SAM prediction failed: {e}")
            return []
    
    def _predict_ultralytics(self,
                             positive_points: List[Tuple[float, float]],
                             negative_points: List[Tuple[float, float]] = None,
                             box: Optional[Tuple[float, float, float, float]] = None
                             ) -> List[Tuple[np.ndarray, float]]:
        """Run prediction via the ultralytics SAM 2 / SAM 3 predictor."""
        if self._current_image_path is None:
            log.warning("No image set for ultralytics SAM prediction")
            return []

        points = [[x, y] for x, y in positive_points]
        labels = [1] * len(positive_points)

        if negative_points:
            points.extend([[x, y] for x, y in negative_points])
            labels.extend([0] * len(negative_points))

        # Shapes (1, N, 2) / (1, N) make ultralytics treat all points as one
        # object. A flat (N, 2) list would be read as N separate objects.
        prompts = {}
        if points:
            prompts["points"] = [points]
            prompts["labels"] = [labels]
        if box:
            x, y, w, h = box
            prompts["bboxes"] = [[x, y, x + w, y + h]]

        results = self._ultralytics_predictor(multimask_output=True, **prompts)

        if not results or len(results) == 0:
            return []

        result = results[0]

        # Extract masks and scores
        output = []
        if hasattr(result, 'masks') and result.masks is not None:
            masks_data = result.masks.data.cpu().numpy().astype(np.float32)

            # Get confidence scores if available
            if hasattr(result, 'boxes') and result.boxes is not None and hasattr(result.boxes, 'conf'):
                confs = result.boxes.conf.cpu().numpy()
            else:
                confs = np.ones(masks_data.shape[0])

            # Sort by confidence
            sorted_indices = np.argsort(confs)[::-1]
            for i in sorted_indices[:self.settings.top_k_candidates]:
                mask = masks_data[i]
                score = float(confs[i])
                output.append((mask, score))
        
        return output
    
    def mask_to_polygons(self, mask: np.ndarray) -> List[List[Tuple[float, float]]]:
        """
        Convert binary mask to polygon(s).
        Handles multiple components and applies simplification.
        """
        return [points for points, _ in self.mask_to_polygons_with_area(mask)]

    def mask_to_polygons_with_area(self, mask: np.ndarray) -> List[Tuple[List[Tuple[float, float]], int]]:
        """Like mask_to_polygons, with each polygon's exact mask pixel count."""
        return mask_to_polygons_with_area(mask, self.settings)
    
    def _compute_weights_hash(self, path: Path) -> str:
        """Compute hash of weights file for cache invalidation."""
        try:
            # Use file size and mtime for faster hashing
            stat = path.stat()
            key_str = f"{path}:{stat.st_size}:{stat.st_mtime}"
            return hashlib.md5(key_str.encode()).hexdigest()[:16]
        except Exception:
            return ""
    
    def _get_cache_key(self, image_path: str) -> str:
        """Generate cache key from image path and model."""
        # Include file modification time for invalidation
        try:
            mtime = Path(image_path).stat().st_mtime
        except Exception:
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

    def invalidate_image(self, image_path: str):
        """Forget a cached image whose file contents changed (e.g. rotated)."""
        if self._current_image_path == image_path:
            self._current_image_path = None
            self._current_image_array = None
        self._embedding_cache.clear()
    
    def get_device_info(self) -> str:
        """Get current device info string."""
        if not (SAM_AVAILABLE or SAM2_AVAILABLE or ULTRALYTICS_SAM_AVAILABLE):
            return "SAM not installed"
        if not self.is_loaded:
            return "Model not loaded"
        
        prefix = "SAM 3" if self._is_sam3 else "SAM 2" if self._is_sam2 else "SAM"
        device = self.settings.device
        if device == "cuda" and torch is not None and torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            return f"{prefix} on GPU: {name}"
        return f"{prefix} on CPU"
