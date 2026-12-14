"""
Project and ImageEntry models.
"""
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Union
from pathlib import Path
import time

from .annotation import Annotation, PolygonAnnotation, BBoxAnnotation
from .class_def import ClassDefinition, create_default_classes


@dataclass
class ImageEntry:
    """Represents a single image in the project."""
    path: str
    filename: str = ""
    width: int = 0
    height: int = 0
    annotations: List[Union[PolygonAnnotation, BBoxAnnotation]] = field(default_factory=list)
    dirty: bool = False
    labeled: bool = False
    reviewed: bool = False
    reviewed_by: str = ""
    # Scale for this image only (e.g. a different microscope zoom); None = the project's scale
    mm_per_pixel: Optional[float] = None
    # Image-level tags (e.g. "blurry", "exclude"); names come from Project.tag_definitions
    tags: List[str] = field(default_factory=list)
    # Annotator this image is assigned to ("" = nobody); Review → Assign Images
    assigned_to: str = ""
    
    def __post_init__(self):
        if not self.filename:
            self.filename = Path(self.path).name
    
    @property
    def labels(self) -> List[Annotation]:
        """Accepted annotations: what gets exported. Unreviewed proposals are left out."""
        return [a for a in self.annotations if not a.is_proposed]

    def add_annotation(self, annotation: Annotation):
        self.annotations.append(annotation)
        self.dirty = True
        self.labeled = True
    
    def remove_annotation(self, annotation_id: str) -> bool:
        for i, ann in enumerate(self.annotations):
            if ann.id == annotation_id:
                del self.annotations[i]
                self.dirty = True
                return True
        return False
    
    def get_annotation(self, annotation_id: str) -> Optional[Annotation]:
        for ann in self.annotations:
            if ann.id == annotation_id:
                return ann
        return None
    
    def mark_clean(self):
        self.dirty = False


def image_scale(project, image) -> float:
    """mm per pixel for this image: its own scale, else the project's (0 = not calibrated)."""
    if image is not None and image.mm_per_pixel:
        return image.mm_per_pixel
    return project.mm_per_pixel if project else 0.0


@dataclass
class Project:
    """Project container for images and settings."""
    name: str = "Untitled Project"
    root_path: str = ""
    images: List[ImageEntry] = field(default_factory=list)
    classes: List[ClassDefinition] = field(default_factory=create_default_classes)
    current_image_index: int = 0
    created_at: float = field(default_factory=time.time)
    modified_at: float = field(default_factory=time.time)
    
    # Settings
    autosave_enabled: bool = True
    autosave_interval: int = 60  # seconds
    
    # SAM settings
    sam_checkpoint: str = ""
    sam_device: str = "cuda"
    sam_mask_threshold: float = 0.5
    sam_min_area: int = 100
    sam_simplification_epsilon: float = 2.0
    sam_max_vertices: int = 100
    sam_keep_holes: bool = True
    sam_top_k_candidates: int = 3

    # Real-world scale for measurements; 0 = not calibrated (pixels only)
    mm_per_pixel: float = 0.0

    # Image-level tags available in this project
    tag_definitions: List[str] = field(default_factory=list)

    # Set by ProjectIO when loading (not saved): what was skipped or converted
    load_warnings: List[str] = field(default_factory=list, repr=False, compare=False)
    migrated: bool = field(default=False, repr=False, compare=False)

    @property
    def current_image(self) -> Optional[ImageEntry]:
        if 0 <= self.current_image_index < len(self.images):
            return self.images[self.current_image_index]
        return None
    
    @property
    def num_images(self) -> int:
        return len(self.images)
    
    @property
    def num_labeled(self) -> int:
        return sum(1 for img in self.images if img.labeled)
    
    @property
    def num_reviewed(self) -> int:
        return sum(1 for img in self.images if img.reviewed)
    
    def get_class_by_id(self, class_id: int) -> Optional[ClassDefinition]:
        for cls in self.classes:
            if cls.id == class_id:
                return cls
        return None
    
    def keypoint_schema(self, class_id: int):
        """The class's KeypointSchema, or None when it has no keypoints."""
        cls = self.get_class_by_id(class_id)
        return cls.keypoints if cls else None

    def get_class_by_name(self, name: str) -> Optional[ClassDefinition]:
        for cls in self.classes:
            if cls.name.lower() == name.lower():
                return cls
        return None
    
    def add_class(self, name: str, color: str = "", hotkey: str = None) -> ClassDefinition:
        new_id = max((c.id for c in self.classes), default=-1) + 1
        cls = ClassDefinition(new_id, name, color, hotkey)
        self.classes.append(cls)
        self.touch()
        return cls
    
    def touch(self):
        self.modified_at = time.time()
    
    def next_image(self) -> bool:
        if self.current_image_index < len(self.images) - 1:
            self.current_image_index += 1
            return True
        return False
    
    def prev_image(self) -> bool:
        if self.current_image_index > 0:
            self.current_image_index -= 1
            return True
        return False
    
    def go_to_image(self, index: int) -> bool:
        if 0 <= index < len(self.images):
            self.current_image_index = index
            return True
        return False
    
    def get_unlabeled_images(self) -> List[int]:
        """Return indices of unlabeled images."""
        return [i for i, img in enumerate(self.images) if not img.labeled]
    
    def get_stats(self) -> Dict:
        """Return project statistics."""
        total_annotations = sum(len(img.annotations) for img in self.images)
        class_counts = {}
        for img in self.images:
            for ann in img.annotations:
                class_counts[ann.class_name] = class_counts.get(ann.class_name, 0) + 1
        
        return {
            "total_images": len(self.images),
            "labeled_images": self.num_labeled,
            "reviewed_images": self.num_reviewed,
            "total_annotations": total_annotations,
            "class_counts": class_counts,
        }
