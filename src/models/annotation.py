"""
Data models for annotations - pure Python, no Qt dependencies.
"""
from dataclasses import dataclass, field
from typing import List, Tuple, Optional
from enum import Enum
import uuid
import time


class AnnotationSource(Enum):
    MANUAL = "manual"
    SAM = "sam"
    YOLO = "yolo"


class LabelStatus(Enum):
    """Status of annotation - proposed (not yet accepted) or accepted."""
    PROPOSED = "proposed"
    ACCEPTED = "accepted"


@dataclass
class Annotation:
    """Base class for all annotation types."""
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    class_id: int = 0
    class_name: str = ""
    color: str = "#FF0000"
    source: AnnotationSource = AnnotationSource.MANUAL
    visible: bool = True
    locked: bool = False
    created_at: float = field(default_factory=time.time)
    modified_at: float = field(default_factory=time.time)
    confidence: Optional[float] = None
    notes: str = ""
    # Exact pixel count of the SAM mask this shape was traced from.
    # None for shapes without a mask, or once the shape is edited.
    mask_area: Optional[int] = None
    # Identity of the same physical object across images (e.g. one fish); None = not linked
    track_id: Optional[int] = None

    # Proposal tracking
    label_status: LabelStatus = LabelStatus.ACCEPTED
    model_name: str = ""
    weights_hash: str = ""
    inference_settings: dict = field(default_factory=dict)
    
    @property
    def is_proposed(self) -> bool:
        return self.label_status == LabelStatus.PROPOSED
    
    def accept(self):
        """Accept this annotation (mark as no longer proposed)."""
        self.label_status = LabelStatus.ACCEPTED
        self.touch()
    
    def touch(self):
        """Update modification timestamp."""
        self.modified_at = time.time()

    def outline(self) -> List[Tuple[float, float]]:
        """Corner/vertex points of the shape. Overridden by subclasses."""
        return []

    def pixel_area(self, image_width: Optional[int] = None, image_height: Optional[int] = None) -> int:
        """Number of image pixels covered by the shape.

        Returns the SAM mask's pixel count when known. Otherwise counts the
        pixels whose centers lie inside the shape (pixel (i, j) covers
        [i, i+1) x [j, j+1) in image coordinates), clipped to the image if
        its size is given.
        """
        if self.mask_area is not None:
            return self.mask_area

        points = self.outline()
        if len(points) < 3:
            return 0
        from skimage.draw import polygon  # lazy: keep models import-light
        rows = [y - 0.5 for _, y in points]  # pixel-center coordinates
        cols = [x - 0.5 for x, _ in points]
        shape = (image_height, image_width) if image_width and image_height else None
        rr, _ = polygon(rows, cols, shape)
        return len(rr)


@dataclass
class PolygonAnnotation(Annotation):
    """Polygon annotation with list of (x, y) points."""
    points: List[Tuple[float, float]] = field(default_factory=list)
    
    @property
    def num_vertices(self) -> int:
        return len(self.points)
    
    @property
    def is_valid(self) -> bool:
        """A valid polygon has at least 3 vertices."""
        return len(self.points) >= 3
    
    @property
    def area(self) -> float:
        """Calculate polygon area using shoelace formula."""
        if len(self.points) < 3:
            return 0.0
        n = len(self.points)
        area = 0.0
        for i in range(n):
            j = (i + 1) % n
            area += self.points[i][0] * self.points[j][1]
            area -= self.points[j][0] * self.points[i][1]
        return abs(area) / 2.0

    def outline(self) -> List[Tuple[float, float]]:
        return self.points

    def get_bounding_box(self) -> Tuple[float, float, float, float]:
        """Return (x, y, width, height) bounding box."""
        if not self.points:
            return (0, 0, 0, 0)
        xs = [p[0] for p in self.points]
        ys = [p[1] for p in self.points]
        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)
        return (x_min, y_min, x_max - x_min, y_max - y_min)
    
    def contains_point(self, x: float, y: float) -> bool:
        """Check if point is inside polygon using ray casting."""
        n = len(self.points)
        if n < 3:
            return False
        inside = False
        j = n - 1
        for i in range(n):
            xi, yi = self.points[i]
            xj, yj = self.points[j]
            if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi) + xi):
                inside = not inside
            j = i
        return inside


@dataclass
class BBoxAnnotation(Annotation):
    """Bounding box annotation."""
    x: float = 0.0
    y: float = 0.0
    width: float = 0.0
    height: float = 0.0
    
    @property
    def is_valid(self) -> bool:
        """A valid bbox has positive width and height."""
        return self.width > 0 and self.height > 0
    
    @property
    def area(self) -> float:
        return self.width * self.height

    def outline(self) -> List[Tuple[float, float]]:
        return [
            (self.x, self.y),
            (self.x + self.width, self.y),
            (self.x + self.width, self.y + self.height),
            (self.x, self.y + self.height),
        ]

    @property
    def center(self) -> Tuple[float, float]:
        return (self.x + self.width / 2, self.y + self.height / 2)
    
    def contains_point(self, px: float, py: float) -> bool:
        return (self.x <= px <= self.x + self.width and 
                self.y <= py <= self.y + self.height)
    
    def to_polygon(self) -> PolygonAnnotation:
        """Convert bbox to polygon annotation."""
        points = [
            (self.x, self.y),
            (self.x + self.width, self.y),
            (self.x + self.width, self.y + self.height),
            (self.x, self.y + self.height),
        ]
        return PolygonAnnotation(
            id=self.id,
            class_id=self.class_id,
            class_name=self.class_name,
            color=self.color,
            source=self.source,
            visible=self.visible,
            locked=self.locked,
            created_at=self.created_at,
            modified_at=self.modified_at,
            confidence=self.confidence,
            notes=self.notes,
            points=points,
        )


@dataclass
class OBBAnnotation(Annotation):
    """Oriented bounding box annotation defined by 4 corner points."""
    points: List[Tuple[float, float]] = field(default_factory=list)
    
    @property
    def is_valid(self) -> bool:
        """A valid OBB has exactly 4 vertices."""
        return len(self.points) == 4
    
    @property
    def area(self) -> float:
        """Calculate area using shoelace formula."""
        if len(self.points) != 4:
            return 0.0
        n = len(self.points)
        area = 0.0
        for i in range(n):
            j = (i + 1) % n
            area += self.points[i][0] * self.points[j][1]
            area -= self.points[j][0] * self.points[i][1]
        return abs(area) / 2.0

    def outline(self) -> List[Tuple[float, float]]:
        return self.points

    @property
    def center(self) -> Tuple[float, float]:
        """Calculate center of OBB."""
        if not self.points:
            return (0.0, 0.0)
        cx = sum(p[0] for p in self.points) / len(self.points)
        cy = sum(p[1] for p in self.points) / len(self.points)
        return (cx, cy)
    
    @property
    def angle(self) -> float:
        """Calculate rotation angle in degrees from the first edge."""
        import math
        if len(self.points) < 2:
            return 0.0
        dx = self.points[1][0] - self.points[0][0]
        dy = self.points[1][1] - self.points[0][1]
        return math.degrees(math.atan2(dy, dx))
    
    def contains_point(self, x: float, y: float) -> bool:
        """Check if point is inside the OBB using cross product method."""
        if len(self.points) != 4:
            return False
        # Use ray casting (same as polygon)
        n = len(self.points)
        inside = False
        j = n - 1
        for i in range(n):
            xi, yi = self.points[i]
            xj, yj = self.points[j]
            if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi) + xi):
                inside = not inside
            j = i
        return inside
    
    def get_bounding_box(self) -> Tuple[float, float, float, float]:
        """Return axis-aligned (x, y, width, height) bounding box."""
        if not self.points:
            return (0, 0, 0, 0)
        xs = [p[0] for p in self.points]
        ys = [p[1] for p in self.points]
        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)
        return (x_min, y_min, x_max - x_min, y_max - y_min)
