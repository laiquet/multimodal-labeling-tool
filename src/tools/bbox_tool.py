"""
Bounding box creation tool.
"""
from PySide6.QtCore import Qt, QPointF, Signal
from PySide6.QtGui import QMouseEvent, QKeyEvent, QPen, QColor, QBrush
from PySide6.QtWidgets import QGraphicsRectItem

from typing import Optional

from .base_tool import BaseTool, ToolType
from ..models import BBoxAnnotation


class BBoxTool(BaseTool):
    """
    Tool for creating bounding box annotations.
    
    - Click and drag to create a box
    - Release to finalize
    - Escape to cancel
    """
    
    # Signals
    bbox_created = Signal(object)  # BBoxAnnotation
    
    def __init__(self, parent=None):
        super().__init__(ToolType.BBOX, parent)
        
        self._drawing = False
        self._start_pos = QPointF()
        self._preview: Optional[QGraphicsRectItem] = None
        
        # Class info
        self._class_id = 0
        self._class_name = "object"
        self._color = "#45B7D1"
    
    def set_class(self, class_id: int, class_name: str, color: str):
        """Set the class for new bboxes."""
        self._class_id = class_id
        self._class_name = class_name
        self._color = color
    
    def on_activate(self):
        self.cursor_changed.emit(Qt.CrossCursor)
        self.status_message.emit("BBox: Click and drag to create bounding box")
    
    def on_deactivate(self):
        self._cancel()
    
    def mouse_press(self, event: QMouseEvent, scene_pos: QPointF):
        if event.button() == Qt.LeftButton:
            self._drawing = True
            self._start_pos = scene_pos
            self._create_preview(scene_pos)
    
    def mouse_move(self, event: QMouseEvent, scene_pos: QPointF):
        if self._drawing:
            self._update_preview(scene_pos)
    
    def mouse_release(self, event: QMouseEvent, scene_pos: QPointF):
        if event.button() == Qt.LeftButton and self._drawing:
            self._drawing = False
            self._finalize(scene_pos)
    
    def key_press(self, event: QKeyEvent):
        if event.key() == Qt.Key_Escape:
            self._cancel()
            self.status_message.emit("BBox creation cancelled")
            event.accept()
        elif event.key() == Qt.Key_Z and event.modifiers() & Qt.ControlModifier:
            # Ctrl+Z while drawing: cancel current bbox
            if self._drawing:
                self._cancel()
                self.status_message.emit("BBox creation undone")
                event.accept()  # Prevent undo stack from also firing
    
    def cancel(self):
        self._cancel()
    
    def _create_preview(self, pos: QPointF):
        """Create preview rectangle."""
        self._preview = QGraphicsRectItem()
        pen = QPen(QColor(self._color), 2, Qt.DashLine)
        pen.setCosmetic(True)
        self._preview.setPen(pen)
        
        fill = QColor(self._color)
        fill.setAlpha(40)
        self._preview.setBrush(QBrush(fill))
        self._preview.setZValue(50)
        
        self._scene.addItem(self._preview)
        self._preview.setRect(pos.x(), pos.y(), 0, 0)
    
    def _update_preview(self, current_pos: QPointF):
        """Update preview rectangle."""
        if not self._preview:
            return
        
        x1, y1 = self._start_pos.x(), self._start_pos.y()
        x2, y2 = current_pos.x(), current_pos.y()
        
        x = min(x1, x2)
        y = min(y1, y2)
        w = abs(x2 - x1)
        h = abs(y2 - y1)
        
        self._preview.setRect(x, y, w, h)
    
    def _finalize(self, end_pos: QPointF):
        """Finalize and emit bbox."""
        if not self._preview:
            return
        
        x1, y1 = self._start_pos.x(), self._start_pos.y()
        x2, y2 = end_pos.x(), end_pos.y()

        # Keep the box inside the image (dragging past the edge is easy)
        img_w, img_h = self._scene.image_size
        if img_w > 0 and img_h > 0:
            x1, x2 = (min(max(v, 0.0), float(img_w)) for v in (x1, x2))
            y1, y2 = (min(max(v, 0.0), float(img_h)) for v in (y1, y2))

        x = min(x1, x2)
        y = min(y1, y2)
        w = abs(x2 - x1)
        h = abs(y2 - y1)

        # Remove preview
        self._scene.removeItem(self._preview)
        self._preview = None
        
        # Validate minimum size
        if w < 5 or h < 5:
            self.status_message.emit("BBox too small, cancelled")
            return
        
        annotation = BBoxAnnotation(
            class_id=self._class_id,
            class_name=self._class_name,
            color=self._color,
            x=x, y=y,
            width=w, height=h
        )
        
        self.bbox_created.emit(annotation)
        self.status_message.emit("BBox created! Drag to create another")
    
    def _cancel(self):
        """Cancel current operation."""
        self._drawing = False
        if self._preview:
            self._scene.removeItem(self._preview)
            self._preview = None
