"""
QGraphicsView with smooth zoom/pan for the annotation canvas.
"""
from PySide6.QtWidgets import QGraphicsView, QApplication
from PySide6.QtCore import Qt, Signal, QPointF, QTimer
from PySide6.QtGui import QPainter, QWheelEvent, QMouseEvent, QKeyEvent

from typing import Optional


class CanvasView(QGraphicsView):
    """
    View with smooth zoom anchored at cursor and pan support.
    """
    
    # Signals
    zoom_changed = Signal(float)  # zoom percentage
    mouse_scene_pos = Signal(float, float)  # x, y in image coords
    
    # Tool event signals
    tool_mouse_press = Signal(object, object)  # event, scene_pos
    tool_mouse_move = Signal(object, object)  # event, scene_pos
    tool_mouse_release = Signal(object, object)  # event, scene_pos
    tool_mouse_double_click = Signal(object, object)  # event, scene_pos
    tool_key_press = Signal(object)  # QKeyEvent
    
    # Zoom limits
    MIN_ZOOM = 0.1
    MAX_ZOOM = 50.0
    ZOOM_FACTOR = 1.15
    
    def __init__(self, scene, parent=None):
        super().__init__(scene, parent)
        
        self._zoom_level = 1.0
        self._panning = False
        self._pan_start = QPointF()
        self._space_held = False
        
        # High quality rendering
        self.setRenderHints(
            QPainter.Antialiasing |
            QPainter.SmoothPixmapTransform |
            QPainter.TextAntialiasing
        )
        
        self.setTransformationAnchor(QGraphicsView.NoAnchor)
        self.setResizeAnchor(QGraphicsView.NoAnchor)
        self.setDragMode(QGraphicsView.NoDrag)
        self.setViewportUpdateMode(QGraphicsView.FullViewportUpdate)
        
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
    
    @property
    def zoom_level(self) -> float:
        return self._zoom_level
    
    def zoom_to(self, factor: float, center: Optional[QPointF] = None):
        """Zoom to a specific factor, optionally centered at a point."""
        factor = max(self.MIN_ZOOM, min(self.MAX_ZOOM, factor))
        
        if center is None:
            center = self.mapToScene(self.viewport().rect().center())
        
        # Get the scene position before zoom
        old_pos = center
        
        # Calculate scale change
        scale_change = factor / self._zoom_level
        self._zoom_level = factor
        
        # Apply the new transform
        self.setTransform(self.transform().scale(scale_change, scale_change))
        
        # Get new position and adjust scroll to keep center point stationary
        new_pos = self.mapToScene(self.mapFromScene(old_pos))
        delta = new_pos - old_pos
        
        self.horizontalScrollBar().setValue(
            int(self.horizontalScrollBar().value() - delta.x())
        )
        self.verticalScrollBar().setValue(
            int(self.verticalScrollBar().value() - delta.y())
        )
        
        self.zoom_changed.emit(self._zoom_level * 100)
    
    def zoom_in(self):
        """Zoom in by standard factor."""
        self.zoom_to(self._zoom_level * self.ZOOM_FACTOR)
    
    def zoom_out(self):
        """Zoom out by standard factor."""
        self.zoom_to(self._zoom_level / self.ZOOM_FACTOR)
    
    def fit_in_view(self):
        """Fit the entire scene in the view."""
        if self.scene() and not self.scene().sceneRect().isEmpty():
            self.fitInView(self.scene().sceneRect(), Qt.KeepAspectRatio)
            # Update zoom level from current transform
            self._zoom_level = self.transform().m11()
            self.zoom_changed.emit(self._zoom_level * 100)
    
    def reset_zoom(self):
        """Reset to 100% zoom."""
        self.resetTransform()
        self._zoom_level = 1.0
        self.zoom_changed.emit(100.0)
    
    def wheelEvent(self, event: QWheelEvent):
        """Handle mouse wheel for zooming."""
        if event.modifiers() & Qt.ControlModifier:
            # Pass to scroll
            super().wheelEvent(event)
            return
        
        # Zoom at cursor position
        cursor_scene_pos = self.mapToScene(event.position().toPoint())
        
        if event.angleDelta().y() > 0:
            new_zoom = self._zoom_level * self.ZOOM_FACTOR
        else:
            new_zoom = self._zoom_level / self.ZOOM_FACTOR
        
        self.zoom_to(new_zoom, cursor_scene_pos)
    
    def mousePressEvent(self, event: QMouseEvent):
        """Handle mouse press for panning."""
        if event.button() == Qt.MiddleButton or (
            event.button() == Qt.LeftButton and self._space_held
        ):
            self._panning = True
            self._pan_start = event.position()
            self.setCursor(Qt.ClosedHandCursor)
            event.accept()
            return
        
        # Forward to tool
        scene_pos = self.mapToScene(event.position().toPoint())
        self.tool_mouse_press.emit(event, scene_pos)
        
        super().mousePressEvent(event)
    
    def mouseMoveEvent(self, event: QMouseEvent):
        """Handle mouse move for panning and position tracking."""
        scene_pos = self.mapToScene(event.position().toPoint())
        self.mouse_scene_pos.emit(scene_pos.x(), scene_pos.y())
        
        if self._panning:
            delta = event.position() - self._pan_start
            self._pan_start = event.position()
            
            self.horizontalScrollBar().setValue(
                int(self.horizontalScrollBar().value() - delta.x())
            )
            self.verticalScrollBar().setValue(
                int(self.verticalScrollBar().value() - delta.y())
            )
            event.accept()
            return
        
        # Forward to tool
        self.tool_mouse_move.emit(event, scene_pos)
        
        super().mouseMoveEvent(event)
    
    def mouseReleaseEvent(self, event: QMouseEvent):
        """Handle mouse release."""
        if event.button() == Qt.MiddleButton or (
            event.button() == Qt.LeftButton and self._panning
        ):
            self._panning = False
            self.setCursor(Qt.ArrowCursor if not self._space_held else Qt.OpenHandCursor)
            event.accept()
            return
        
        # Forward to tool
        scene_pos = self.mapToScene(event.position().toPoint())
        self.tool_mouse_release.emit(event, scene_pos)
        
        super().mouseReleaseEvent(event)
    
    def mouseDoubleClickEvent(self, event: QMouseEvent):
        """Handle mouse double-click."""
        scene_pos = self.mapToScene(event.position().toPoint())
        self.tool_mouse_double_click.emit(event, scene_pos)
        super().mouseDoubleClickEvent(event)
    
    def keyPressEvent(self, event: QKeyEvent):
        """Handle key press."""
        if event.key() == Qt.Key_Space and not event.isAutoRepeat():
            self._space_held = True
            self.setCursor(Qt.OpenHandCursor)
            event.accept()
            return
        
        # Forward key events to tools
        # The tool handler may accept the event to prevent further propagation
        event.setAccepted(False)
        self.tool_key_press.emit(event)
        
        # Only propagate to base class (undo stack shortcuts etc.) if tool didn't handle it
        if not event.isAccepted():
            super().keyPressEvent(event)
    
    def keyReleaseEvent(self, event: QKeyEvent):
        """Handle key release."""
        if event.key() == Qt.Key_Space and not event.isAutoRepeat():
            self._space_held = False
            if not self._panning:
                self.setCursor(Qt.ArrowCursor)
            event.accept()
            return
        
        super().keyReleaseEvent(event)
    
    def map_to_image(self, view_pos: QPointF) -> QPointF:
        """Map view coordinates to image (scene) coordinates."""
        return self.mapToScene(view_pos.toPoint())
