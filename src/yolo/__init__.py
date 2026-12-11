"""
YOLO integration for auto-labeling.
"""
from .yolo_service import YoloService, YoloSettings
from .yolo_worker import YoloWorker, YoloInferenceManager

__all__ = [
    "YoloService",
    "YoloSettings",
    "YoloWorker",
    "YoloInferenceManager",
]
