"""Model adapters: YOLO (detection / segmentation), SAM 2 fine-tuning, RT-DETR; extensible via register_adapter."""
from .base import (ModelAdapter, ModelVariant, ExportFormat, Capabilities, TrainResult,
                   register_adapter, get_adapter, list_adapters)

__all__ = ["ModelAdapter", "ModelVariant", "ExportFormat", "Capabilities", "TrainResult",
           "register_adapter", "get_adapter", "list_adapters"]
