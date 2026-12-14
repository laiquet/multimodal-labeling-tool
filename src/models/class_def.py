"""
Class definition model.
"""
from dataclasses import dataclass, field
from typing import List, Optional
import colorsys

from .attributes import AttributeDef
from .keypoints import KeypointSchema


# Default color palette for classes
DEFAULT_COLORS = [
    "#FF6B6B", "#4ECDC4", "#45B7D1", "#96CEB4", "#FFEAA7",
    "#DDA0DD", "#98D8C8", "#F7DC6F", "#BB8FCE", "#85C1E9",
    "#F8B500", "#00CED1", "#FF69B4", "#32CD32", "#FFD700",
]


@dataclass
class ClassDefinition:
    """Definition of an annotation class."""
    id: int
    name: str
    color: str = ""
    hotkey: Optional[str] = None
    description: str = ""
    # Keypoints this class has (pose / landmarks); None = no keypoints
    keypoints: Optional[KeypointSchema] = None
    # Typed attributes its annotations carry (occluded, side, quality...)
    attributes: List[AttributeDef] = field(default_factory=list)

    def attribute(self, name: str) -> Optional[AttributeDef]:
        return next((a for a in self.attributes if a.name == name), None)

    def __post_init__(self):
        if not self.color:
            self.color = DEFAULT_COLORS[self.id % len(DEFAULT_COLORS)]
    
    @staticmethod
    def generate_color(class_id: int) -> str:
        """Generate a distinct color based on class ID."""
        hue = (class_id * 0.618033988749895) % 1.0  # Golden ratio
        saturation = 0.7
        value = 0.9
        r, g, b = colorsys.hsv_to_rgb(hue, saturation, value)
        return f"#{int(r*255):02x}{int(g*255):02x}{int(b*255):02x}"


def create_default_classes() -> list:
    """Create a default set of classes."""
    return [
        ClassDefinition(0, "object", DEFAULT_COLORS[0]),
    ]
