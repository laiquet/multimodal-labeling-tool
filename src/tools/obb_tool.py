"""
Oriented bounding box creation tool.

Two-phase interaction:
  Phase 1: Click and drag to define the baseline (first edge) of the OBB.
  Phase 2: Move mouse perpendicular to baseline, click to set width.
"""
import math
from PySide6.QtCore import Qt, QPointF, Signal
from PySide6.QtGui import QMouseEvent, QKeyEvent, QPen, QColor, QBrush
from PySide6.QtWidgets import QGraphicsPolygonItem, QGraphicsLineItem, QGraphicsEllipseItem
from PySide6.QtGui import QPolygonF

from typing import Optional, List, Tuple

from .base_tool import BaseTool, ToolType
from ..models import OBBAnnotation


class OBBTool(BaseTool):
    """
    Tool for creating oriented bounding box annotations.
    
    Phase 1: Click and drag to define the first edge (baseline).
    Phase 2: Move mouse to set perpendicular width, click to finalize.
    Escape to cancel at any phase.
    """
    
    # Signals
    obb_created = Signal(object)  # OBBAnnotation
    
    def __init__(self, parent=None):
        super().__init__(ToolType.OBB, parent)
        
        self._phase = 0  # 0 = idle, 1 = drawing baseline, 2 = setting width
        self._start_pos = QPointF()
        self._end_pos = QPointF()
        
        # Preview items
        self._preview_line: Optional[QGraphicsLineItem] = None
        self._preview_polygon: Optional[QGraphicsPolygonItem] = None
        self._start_dot: Optional[QGraphicsEllipseItem] = None
        
        # Class info
        self._class_id = 0
        self._class_name = "object"
        self._color = "#45B7D1"
    
    def set_class(self, class_id: int, class_name: str, color: str):
        """Set the class for new OBBs."""
        self._class_id = class_id
        self._class_name = class_name
        self._color = color
    
    def on_activate(self):
        self.cursor_changed.emit(Qt.CrossCursor)
        self.status_message.emit("OBB: Click and drag to define the first edge")
    
    def on_deactivate(self):
        self._cancel()
    
    def mouse_press(self, event: QMouseEvent, scene_pos: QPointF):
        if event.button() == Qt.LeftButton:
            if self._phase == 0:
                # Start phase 1: begin baseline
                self._phase = 1
                self._start_pos = scene_pos
                self._create_baseline_preview(scene_pos)
            elif self._phase == 2:
                # Finalize the OBB
                self._finalize(scene_pos)
    
    def mouse_move(self, event: QMouseEvent, scene_pos: QPointF):
        if self._phase == 1:
            self._update_baseline_preview(scene_pos)
        elif self._phase == 2:
            self._update_width_preview(scene_pos)
    
    def mouse_release(self, event: QMouseEvent, scene_pos: QPointF):
        if event.button() == Qt.LeftButton and self._phase == 1:
            # End phase 1, start phase 2
            baseline_len = math.hypot(
                scene_pos.x() - self._start_pos.x(),
                scene_pos.y() - self._start_pos.y()
            )
            if baseline_len < 5:
                self.status_message.emit("Baseline too short, try again")
                self._cancel()
                return
            
            self._end_pos = scene_pos
            self._phase = 2
            
            # Remove baseline preview, create polygon preview
            self._remove_baseline_preview()
            self._create_width_preview()
            self.status_message.emit("OBB: Move mouse to set width, click to finalize")
    
    def key_press(self, event: QKeyEvent):
        if event.key() == Qt.Key_Escape:
            self._cancel()
            self.status_message.emit("OBB creation cancelled")
            event.accept()
        elif event.key() == Qt.Key_Z and event.modifiers() & Qt.ControlModifier:
            # Ctrl+Z while drawing: cancel/undo current OBB
            if self._phase > 0:
                self._cancel()
                self.status_message.emit("OBB creation undone")
                event.accept()  # Prevent undo stack from also firing
    
    def cancel(self):
        self._cancel()
    
    def _compute_obb_points(self, mouse_pos: QPointF) -> List[Tuple[float, float]]:
        """Compute the 4 OBB corner points given the baseline and mouse position."""
        # Baseline vector
        bx = self._end_pos.x() - self._start_pos.x()
        by = self._end_pos.y() - self._start_pos.y()
        baseline_len = math.hypot(bx, by)
        if baseline_len == 0:
            return []
        
        # Unit baseline direction
        ux, uy = bx / baseline_len, by / baseline_len
        
        # Perpendicular unit vector (90 degrees CCW)
        px, py = -uy, ux
        
        # Project mouse position onto the perpendicular direction
        # Vector from start to mouse
        mx = mouse_pos.x() - self._start_pos.x()
        my = mouse_pos.y() - self._start_pos.y()
        
        # Signed distance along perpendicular
        width = mx * px + my * py
        
        # Offset vector
        ox, oy = px * width, py * width
        
        # 4 corners: start, end, end+offset, start+offset
        p1 = (self._start_pos.x(), self._start_pos.y())
        p2 = (self._end_pos.x(), self._end_pos.y())
        p3 = (self._end_pos.x() + ox, self._end_pos.y() + oy)
        p4 = (self._start_pos.x() + ox, self._start_pos.y() + oy)
        
        return [p1, p2, p3, p4]
    
    def _create_baseline_preview(self, pos: QPointF):
        """Create a line preview for the baseline."""
        pen = QPen(QColor(self._color), 2, Qt.DashLine)
        pen.setCosmetic(True)
        
        self._preview_line = QGraphicsLineItem(
            pos.x(), pos.y(), pos.x(), pos.y()
        )
        self._preview_line.setPen(pen)
        self._preview_line.setZValue(50)
        self._scene.addItem(self._preview_line)
        
        # Start dot indicator
        dot_size = 6
        self._start_dot = QGraphicsEllipseItem(
            pos.x() - dot_size/2, pos.y() - dot_size/2,
            dot_size, dot_size
        )
        dot_pen = QPen(QColor(self._color), 1)
        dot_pen.setCosmetic(True)
        self._start_dot.setPen(dot_pen)
        self._start_dot.setBrush(QBrush(QColor(self._color)))
        self._start_dot.setZValue(51)
        self._scene.addItem(self._start_dot)
    
    def _update_baseline_preview(self, current_pos: QPointF):
        """Update the baseline line preview."""
        if self._preview_line:
            self._preview_line.setLine(
                self._start_pos.x(), self._start_pos.y(),
                current_pos.x(), current_pos.y()
            )
    
    def _remove_baseline_preview(self):
        """Remove the baseline preview items."""
        if self._preview_line:
            self._scene.removeItem(self._preview_line)
            self._preview_line = None
        if self._start_dot:
            self._scene.removeItem(self._start_dot)
            self._start_dot = None
    
    def _create_width_preview(self):
        """Create a polygon preview for the OBB."""
        self._preview_polygon = QGraphicsPolygonItem()
        pen = QPen(QColor(self._color), 2, Qt.DashLine)
        pen.setCosmetic(True)
        self._preview_polygon.setPen(pen)
        
        fill = QColor(self._color)
        fill.setAlpha(40)
        self._preview_polygon.setBrush(QBrush(fill))
        self._preview_polygon.setZValue(50)
        self._scene.addItem(self._preview_polygon)
    
    def _update_width_preview(self, mouse_pos: QPointF):
        """Update the polygon preview based on mouse position."""
        if not self._preview_polygon:
            return
        
        points = self._compute_obb_points(mouse_pos)
        if not points:
            return
        
        polygon = QPolygonF()
        for x, y in points:
            polygon.append(QPointF(x, y))
        self._preview_polygon.setPolygon(polygon)
    
    def _finalize(self, mouse_pos: QPointF):
        """Finalize and emit OBB."""
        points = self._compute_obb_points(mouse_pos)
        
        # Remove preview
        if self._preview_polygon:
            self._scene.removeItem(self._preview_polygon)
            self._preview_polygon = None
        
        self._phase = 0
        
        if not points or len(points) != 4:
            self.status_message.emit("OBB creation failed")
            return
        
        # Validate minimum size
        area = self._compute_area(points)
        if area < 25:  # 5x5 minimum
            self.status_message.emit("OBB too small, cancelled")
            return
        
        annotation = OBBAnnotation(
            class_id=self._class_id,
            class_name=self._class_name,
            color=self._color,
            points=points,
        )
        
        self.obb_created.emit(annotation)
        self.status_message.emit("OBB created! Click and drag to create another")
    
    def _compute_area(self, points: List[Tuple[float, float]]) -> float:
        """Compute area of polygon using shoelace formula."""
        n = len(points)
        area = 0.0
        for i in range(n):
            j = (i + 1) % n
            area += points[i][0] * points[j][1]
            area -= points[j][0] * points[i][1]
        return abs(area) / 2.0
    
    def _cancel(self):
        """Cancel current operation."""
        self._phase = 0
        self._remove_baseline_preview()
        if self._preview_polygon:
            self._scene.removeItem(self._preview_polygon)
            self._preview_polygon = None
