"""
Base tool class for the tool system.
"""
from PySide6.QtCore import QObject, Signal, QPointF
from PySide6.QtGui import QMouseEvent, QKeyEvent
from PySide6.QtWidgets import QGraphicsView

from abc import abstractmethod
from enum import Enum, auto


class ToolType(Enum):
    SELECT = auto()
    PAN = auto()
    POLYGON = auto()
    SMART_POLYGON = auto()
    SAM3_INTERACTIVE = auto()
    BBOX = auto()
    OBB = auto()
    ALIGN = auto()
    BRUSH = auto()
    CALIBRATE = auto()
    KEYPOINT = auto()
    POLYLINE = auto()
    POINT = auto()
    ELLIPSE = auto()
    CUT_LINE = auto()


class BaseTool(QObject):
    """
    Abstract base class for annotation tools.
    
    Tools implement a state machine pattern for handling user input.
    Each tool has:
    - Mouse event handlers (press, move, release)
    - Key event handlers
    - Activation/deactivation hooks
    - Access to canvas view/scene
    """
    
    # Signals
    status_message = Signal(str)
    cursor_changed = Signal(object)  # Qt.CursorShape or QCursor
    annotation_created = Signal(object)  # Annotation
    annotation_modified = Signal(object)  # Annotation
    request_redraw = Signal()
    
    def __init__(self, tool_type: ToolType, parent=None):
        super().__init__(parent)
        self.tool_type = tool_type
        self._active = False
        self._view = None
        self._scene = None
    
    def set_view(self, view: QGraphicsView):
        """Set the canvas view reference."""
        self._view = view
        self._scene = view.scene()
    
    @property
    def is_active(self) -> bool:
        return self._active
    
    def activate(self):
        """Called when tool becomes active."""
        self._active = True
        self.on_activate()
    
    def deactivate(self):
        """Called when tool becomes inactive."""
        self.on_deactivate()
        self._active = False
    
    def on_activate(self):
        """Override for activation logic."""
        pass
    
    def on_deactivate(self):
        """Override for deactivation logic."""
        pass
    
    @abstractmethod
    def mouse_press(self, event: QMouseEvent, scene_pos: QPointF):
        """Handle mouse press event."""
        pass
    
    @abstractmethod
    def mouse_move(self, event: QMouseEvent, scene_pos: QPointF):
        """Handle mouse move event."""
        pass
    
    @abstractmethod
    def mouse_release(self, event: QMouseEvent, scene_pos: QPointF):
        """Handle mouse release event."""
        pass
    
    def key_press(self, event: QKeyEvent):
        """Handle key press event. Override as needed."""
        pass
    
    def key_release(self, event: QKeyEvent):
        """Handle key release event. Override as needed."""
        pass
    
    def cancel(self):
        """Cancel current operation. Override as needed."""
        pass
    
    def on_image_changing(self):
        """Called before the current image changes.
        
        Override to auto-accept or save in-progress work before the
        image index changes. Unlike cancel(), this should preserve work.
        """
        pass
