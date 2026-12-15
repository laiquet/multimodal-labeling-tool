"""
Follow one object through a sequence of images with the SAM 2 video
predictor (memory attention: copes with occlusion and appearance change
better than prompting each image with the previous box).

The sequence is written to a temporary folder of JPEG frames (what the
predictor reads). All images must have the same size.
"""
import logging
import shutil
import tempfile
from pathlib import Path
from typing import Callable, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from .sam_service import SAM2_CONFIG_MAP

log = logging.getLogger(__name__)


def video_predictor_available() -> bool:
    try:
        from sam2.build_sam import build_sam2_video_predictor  # noqa: F401
        return True
    except ImportError:
        return False
    except Exception as e:  # e.g. OSError: a torch DLL is blocked or broken
        log.warning(f"SAM 2 video predictor unavailable: {e}")
        return False


def _candidate_configs(checkpoint: str, override: str = "") -> List[str]:
    stem = Path(checkpoint).stem.lower()
    first = [override] if override else []
    first += [cfg for key, cfg in SAM2_CONFIG_MAP.items() if key in stem]
    # Unknown name (e.g. "sam2.pt"): try them all, the 2.1 large/base ones first
    rest = sorted(set(SAM2_CONFIG_MAP.values()), key=lambda c: ("2.1" not in c, "_l" not in c, "b+" not in c, c))
    seen, out = set(), []
    for cfg in first + rest:
        if cfg and cfg not in seen:
            seen.add(cfg)
            out.append(cfg)
    return out


class VideoPropagator:
    def __init__(self, checkpoint: str, device: str = "cuda", model_cfg: str = ""):
        self.checkpoint = checkpoint
        self.device = device
        self.model_cfg = model_cfg
        self._predictor = None

    def load(self) -> Optional[str]:
        """Build the predictor; returns an error message or None."""
        if self._predictor is not None:
            return None
        if not video_predictor_available():
            return "The sam2 package is not installed (pip install sam2)."
        import torch
        from sam2.build_sam import build_sam2_video_predictor
        device = self.device if (self.device != "cuda" or torch.cuda.is_available()) else "cpu"
        errors = []
        for cfg in _candidate_configs(self.checkpoint, self.model_cfg):
            try:
                self._predictor = build_sam2_video_predictor(cfg, self.checkpoint, device=device)
                self.model_cfg, self.device = cfg, device
                log.info("SAM 2 video predictor: %s with %s on %s", Path(self.checkpoint).name, cfg, device)
                return None
            except Exception as e:  # Wrong config for these weights: state dict mismatch
                errors.append(f"{cfg}: {str(e).splitlines()[0][:120]}")
        return "These weights don't match a SAM 2 config:\n" + "\n".join(errors[:4])

    def propagate(self, paths: Sequence[str], mask: np.ndarray,
                  progress: Optional[Callable[[int, int], bool]] = None) -> Iterator[Tuple[int, np.ndarray]]:
        """
        Yield (position in `paths`, boolean mask) for frames 1..n, given the
        object's mask on frames[0]. Stops when progress() returns False.
        """
        import cv2
        import torch
        from ..io.image_io import imread
        tmp = Path(tempfile.mkdtemp(prefix="sam2_video_"))
        try:
            size = None
            for i, path in enumerate(paths):
                img = imread(path)
                if img is None:
                    raise OSError(f"Could not read {path}")
                if img.ndim == 2:
                    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
                img = img[..., :3]
                if img.dtype != np.uint8:
                    img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                if size is None:
                    size = img.shape[:2]
                elif img.shape[:2] != size:
                    raise ValueError(f"{Path(path).name} has a different size than the first image; "
                                     "SAM 2 video needs frames of one size (use the image-by-image mode)")
                cv2.imwrite(str(tmp / f"{i:05d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                if progress and not progress(0, len(paths)):
                    return
            autocast = torch.autocast("cuda", dtype=torch.bfloat16) if self.device == "cuda" else _NoContext()
            with torch.inference_mode(), autocast:
                state = self._predictor.init_state(video_path=str(tmp), offload_video_to_cpu=True)
                self._predictor.add_new_mask(state, frame_idx=0, obj_id=1, mask=np.asarray(mask, dtype=bool))
                for frame_idx, _obj_ids, logits in self._predictor.propagate_in_video(state):
                    if frame_idx == 0:
                        continue
                    if progress and not progress(frame_idx, len(paths)):
                        break
                    out = (logits[0] > 0.0).cpu().numpy()
                    yield frame_idx, out[0] if out.ndim == 3 else out
                self._predictor.reset_state(state)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class _NoContext:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False
