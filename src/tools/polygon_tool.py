"""
Manual polygon creation and editing tool.
"""
from PySide6.QtCore import Qt, QPointF, Signal
from PySide6.QtGui import QMouseEvent, QKeyEvent, QPen, QColor
from PySide6.QtWidgets import QGraphicsLineItem, QGraphicsEllipseItem

from typing import List, Tuple, Optional

from .base_tool import BaseTool, ToolType
from ..models import PolygonAnnotation


class PolygonTool(BaseTool):
    """
    Tool for creating and editing polygons manually.
    
    Creation mode:
    - Left click adds vertices
    - Preview edge shows from last vertex to cursor
    - Close polygon by clicking first vertex or pressing Enter
    - Backspace removes last vertex
    - Escape cancels creation
    
    Edit mode:
    - Select polygon first (via select tool)
    - Drag vertex handles to move
    - Click on edge + Shift to insert vertex
    - Select handle + Delete to remove vertex
    """
    
    # Signals
    polygon_created = Signal(object)  # PolygonAnnotation
    polygon_modified = Signal(str, list)  # annotation_id, new_points
    
    # Constants
    CLOSE_RADIUS = 12  # Pixels to detect click on first vertex
    
    def __init__(self, parent=None):
        super().__init__(ToolType.POLYGON, parent)
        
        # Creation state
        self._creating = False
        self._points: List[Tuple[float, float]] = []
        self._preview_line: Optional[QGraphicsLineItem] = None
        self._vertex_markers: List[QGraphicsEllipseItem] = []
        self._edge_lines: List[QGraphicsLineItem] = []  # Lines connecting vertices
        
        # Current class
        self._class_id = 0
        self._class_name = "object"
        self._color = "#FF6B6B"
    
    def set_class(self, class_id: int, class_name: str, color: str):
        """Set the class for new polygons."""
        self._class_id = class_id
        self._class_name = class_name
        self._color = color
    
    def on_activate(self):
        self.cursor_changed.emit(Qt.CrossCursor)
        self.status_message.emit("Polygon: Click to add vertices, Enter to close, Esc to cancel")
    
    def on_deactivate(self):
        self._cancel_creation()
    
    def mouse_press(self, event: QMouseEvent, scene_pos: QPointF):
        # Right-click removes last point
        if event.button() == Qt.RightButton:
            if self._points:
                self._points.pop()
                if self._vertex_markers:
                    marker = self._vertex_markers.pop()
                    self._scene.removeItem(marker)
                # Remove the corresponding edge line
                if self._edge_lines:
                    edge = self._edge_lines.pop()
                    self._scene.removeItem(edge)
                self.status_message.emit(f"Polygon: {len(self._points)} vertices")
                if not self._points:
                    self._creating = False
                    self._remove_preview_line()
            return
        
        if event.button() != Qt.LeftButton:
            return
        
        x, y = scene_pos.x(), scene_pos.y()
        
        # Check if clicking on first vertex to close
        if len(self._points) >= 3:
            first = self._points[0]
            dx = x - first[0]
            dy = y - first[1]
            # Convert pixel distance accounting for zoom
            view_dist = (dx * dx + dy * dy) ** 0.5
            if view_dist < self.CLOSE_RADIUS / self._view.zoom_level:
                self._complete_polygon()
                return
        
        # Add new vertex
        self._points.append((x, y))
        self._creating = True
        self._add_vertex_marker(x, y)
        
        # Add edge line from previous vertex to this one
        if len(self._points) >= 2:
            self._add_edge_line(self._points[-2], self._points[-1])
        
        self._update_preview_line(scene_pos)
        
        vertex_count = len(self._points)
        self.status_message.emit(
            f"Polygon: {vertex_count} vertices - Click to add, Right-click to undo, Enter to close"
        )
    
    def mouse_move(self, event: QMouseEvent, scene_pos: QPointF):
        if self._creating and self._points:
            self._update_preview_line(scene_pos)
    
    def mouse_release(self, event: QMouseEvent, scene_pos: QPointF):
        pass  # Vertices added on press
    
    def key_press(self, event: QKeyEvent):
        if event.key() == Qt.Key_Return or event.key() == Qt.Key_Enter:
            if len(self._points) >= 3:
                self._complete_polygon()
            else:
                self.status_message.emit("Need at least 3 vertices to close polygon")
        
        elif event.key() == Qt.Key_Backspace or (
            event.key() == Qt.Key_Z and event.modifiers() & Qt.ControlModifier
        ):
            # Ctrl+Z or Backspace: undo last vertex while drawing
            if self._creating and self._points:
                self._points.pop()
                if self._vertex_markers:
                    marker = self._vertex_markers.pop()
                    self._scene.removeItem(marker)
                # Remove the corresponding edge line
                if self._edge_lines:
                    edge = self._edge_lines.pop()
                    self._scene.removeItem(edge)
                self.status_message.emit(f"Polygon: {len(self._points)} vertices")
                if not self._points:
                    self._creating = False
                    self._remove_preview_line()
                event.accept()  # Prevent undo stack from also firing
        
        elif event.key() == Qt.Key_Escape:
            self._cancel_creation()
            self.status_message.emit("Polygon creation cancelled")
            event.accept()
    
    def cancel(self):
        self._cancel_creation()
    
    def _add_vertex_marker(self, x: float, y: float):
        """Add a temporary marker for the vertex during creation."""
        radius = 5
        marker = QGraphicsEllipseItem(-radius, -radius, radius * 2, radius * 2)
        marker.setPos(x, y)
        marker.setPen(QPen(Qt.white, 2))
        marker.setBrush(QColor(self._color))
        marker.setZValue(50)
        self._scene.addItem(marker)
        self._vertex_markers.append(marker)
    
    def _update_preview_line(self, cursor_pos: QPointF):
        """Update the preview line from last vertex to cursor."""
        if not self._points:
            return
        
        last = self._points[-1]
        
        if self._preview_line is None:
            self._preview_line = QGraphicsLineItem()
            pen = QPen(QColor(self._color), 2, Qt.DashLine)
            pen.setCosmetic(True)
            self._preview_line.setPen(pen)
            self._preview_line.setZValue(49)
            self._scene.addItem(self._preview_line)
        
        self._preview_line.setLine(last[0], last[1], cursor_pos.x(), cursor_pos.y())
    
    def _remove_preview_line(self):
        """Remove the preview line."""
        if self._preview_line:
            self._scene.removeItem(self._preview_line)
            self._preview_line = None
    
    def _clear_vertex_markers(self):
        """Remove all temporary vertex markers."""
        for marker in self._vertex_markers:
            self._scene.removeItem(marker)
        self._vertex_markers.clear()
    
    def _add_edge_line(self, p1: Tuple[float, float], p2: Tuple[float, float]):
        """Add a permanent edge line between two vertices."""
        edge = QGraphicsLineItem(p1[0], p1[1], p2[0], p2[1])
        pen = QPen(QColor(self._color), 2)
        pen.setCosmetic(True)
        edge.setPen(pen)
        edge.setZValue(48)
        self._scene.addItem(edge)
        self._edge_lines.append(edge)
    
    def _clear_edge_lines(self):
        """Remove all edge lines."""
        for edge in self._edge_lines:
            self._scene.removeItem(edge)
        self._edge_lines.clear()
    
    def _complete_polygon(self):
        """Finalize and emit the polygon."""
        if len(self._points) < 3:
            return
        
        annotation = PolygonAnnotation(
            class_id=self._class_id,
            class_name=self._class_name,
            color=self._color,
            points=self._points.copy()
        )
        
        self.polygon_created.emit(annotation)
        self._reset_state()
        self.status_message.emit("Polygon created! Click to start new polygon")
    
    def _cancel_creation(self):
        """Cancel current polygon creation."""
        self._reset_state()
    
    def _reset_state(self):
        """Reset tool state."""
        self._points.clear()
        self._creating = False
        self._remove_preview_line()
        self._clear_vertex_markers()
        self._clear_edge_lines()
