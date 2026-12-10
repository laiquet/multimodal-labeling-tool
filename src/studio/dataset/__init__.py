"""Dataset management: unified manifest, validation, versioning, splitting, analytics, converters."""
from .manifest import (DatasetManifest, ImageRecord, Instance, ClassInfo, manifest_from_project,
                       KIND_BBOX, KIND_POLYGON, KIND_OBB, KIND_KEYPOINTS, SPLITS)
from .splitting import SplitConfig, assign_splits, split_summary, leakage_check
from .versioning import DatasetStore
from .validation import validate_manifest, ValidationReport
from .analytics import compute_analytics

__all__ = [
    "DatasetManifest", "ImageRecord", "Instance", "ClassInfo", "manifest_from_project",
    "KIND_BBOX", "KIND_POLYGON", "KIND_OBB", "KIND_KEYPOINTS", "SPLITS",
    "SplitConfig", "assign_splits", "split_summary", "leakage_check",
    "DatasetStore", "validate_manifest", "ValidationReport", "compute_analytics",
]
