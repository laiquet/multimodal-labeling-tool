"""
Custom QGraphicsItem for polygon annotations.
"""
from PySide6.QtWidgets import QGraphicsPathItem, QGraphicsItem
from PySide6.QtCore import Qt, QPointF
from PySide6.QtGui import QPen, QBrush, QColor, QPainterPath

from typing import List, Tuple, Optional


class PolygonItem(QGraphicsPathItem):
    """
    Graphics item for displaying and interacting with polygon annotations.
    """
    
    def __init__(self, annotation_id: str, points: List[Tuple[float, float]], 
                 color: str = "#FF0000", proposed: bool = False, parent=None,
                 holes: Optional[List[List[Tuple[float, float]]]] = None, closed: bool = True):
        super().__init__(parent)
        self.annotation_id = annotation_id
        self._points = points
        self._holes = holes or []
        self._closed = closed  # False: an open polyline, drawn without fill
        self._color = QColor(color)
        self._selected = False
        self._hovered = False
        self._locked = False
        self._visible = True
        self._proposed = proposed  # Dashed style for proposals
        
        self.setAcceptHoverEvents(True)
        self.setFlag(QGraphicsItem.ItemIsSelectable, True)
        self.setZValue(10)  # Ensure polygon is above image (image is at -100)
        
        self._update_path()
        self._update_style()
    
    def _update_path(self):
        """Rebuild the QPainterPath from points."""
        path = QPainterPath()
        path.setFillRule(Qt.OddEvenFill)  # Holes are drawn as unfilled
        rings = [self._points] + (list(self._holes) if self._closed else [])
        for ring in rings:
            if len(ring) >= 2:
                path.moveTo(ring[0][0], ring[0][1])
                for x, y in ring[1:]:
                    path.lineTo(x, y)
                if self._closed and len(ring) >= 3:
                    path.closeSubpath()
        self.setPath(path)

    def shape(self) -> QPainterPath:
        if self._closed:
            return super().shape()
        # An open line: hit-test a band around it, not the area it would enclose
        from PySide6.QtGui import QPainterPathStroker
        stroker = QPainterPathStroker()
        stroker.setWidth(6)
        return stroker.createStroke(self.path())
    
    def _update_style(self):
        """Update pen and brush based on state."""
        pen_width = 3 if self._selected else 2
        alpha = 180 if self._hovered else 120
        
        pen_color = self._color
        if self._locked:
            pen_color = QColor("#888888")
        
        pen = QPen(pen_color, pen_width)
        pen.setCosmetic(True)  # Constant width regardless of zoom
        
        # Use dashed style for proposed annotations
        if self._proposed:
            pen.setStyle(Qt.DashLine)
        
        self.setPen(pen)
        
        fill_color = QColor(self._color)
        fill_alpha = alpha if self._visible else 30
        if self._proposed:
            fill_alpha = min(fill_alpha, 60)  # More transparent for proposals
        fill_color.setAlpha(fill_alpha)
        self.setBrush(QBrush(fill_color) if self._closed else QBrush(Qt.NoBrush))
    
    def set_points(self, points: List[Tuple[float, float]], holes=None):
        """Update polygon points (and holes, when given)."""
        self._points = points
        if holes is not None:
            self._holes = holes
        self._update_path()
    
    def get_points(self) -> List[Tuple[float, float]]:
        return self._points.copy()
    
    def set_color(self, color: str):
        self._color = QColor(color)
        self._update_style()
    
    def set_selected(self, selected: bool):
        self._selected = selected
        self._update_style()
    
    def set_hovered(self, hovered: bool):
        self._hovered = hovered
        self._update_style()
    
    def set_locked(self, locked: bool):
        self._locked = locked
        self._update_style()
    
    def set_visible_state(self, visible: bool):
        self._visible = visible
        self.setVisible(visible)
        self._update_style()
    
    def hoverEnterEvent(self, event):
        if not self._locked:
            self.set_hovered(True)
        super().hoverEnterEvent(event)
    
    def hoverLeaveEvent(self, event):
        self.set_hovered(False)
        super().hoverLeaveEvent(event)
    
    def get_vertex_at(self, scene_pos: QPointF, radius: float = 8.0) -> Optional[int]:
        """Return index of vertex near scene_pos, or None."""
        for i, (x, y) in enumerate(self._points):
            dx = scene_pos.x() - x
            dy = scene_pos.y() - y
            if (dx * dx + dy * dy) <= radius * radius:
                return i
        return None
    
    def get_edge_at(self, scene_pos: QPointF, threshold: float = 5.0) -> Optional[int]:
        """Return index of edge (start vertex) near scene_pos, or None."""
        if len(self._points) < 2:
            return None
        
        count = len(self._points) if self._closed else len(self._points) - 1
        for i in range(count):
            j = (i + 1) % len(self._points)
            p1 = self._points[i]
            p2 = self._points[j]
            
            dist = self._point_to_segment_distance(
                scene_pos.x(), scene_pos.y(),
                p1[0], p1[1], p2[0], p2[1]
            )
            if dist <= threshold:
                return i
        return None
    
    @staticmethod
    def _point_to_segment_distance(px, py, x1, y1, x2, y2) -> float:
        """Calculate distance from point to line segment."""
        dx = x2 - x1
        dy = y2 - y1
        if dx == 0 and dy == 0:
            return ((px - x1) ** 2 + (py - y1) ** 2) ** 0.5
        
        t = max(0, min(1, ((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy)))
        proj_x = x1 + t * dx
        proj_y = y1 + t * dy
        return ((px - proj_x) ** 2 + (py - proj_y) ** 2) ** 0.5


class PointItem(QGraphicsPathItem):
    """
    A point annotation: a ring with a cross that keeps its size on screen.
    Same interface as PolygonItem so the scene treats both alike.
    """
    RADIUS = 5.0

    def __init__(self, annotation_id: str, x: float, y: float, color: str = "#FF0000",
                 proposed: bool = False, parent=None):
        super().__init__(parent)
        self.annotation_id = annotation_id
        self._color = QColor(color)
        self._selected = self._hovered = self._locked = False
        self._visible = True
        self._proposed = proposed
        self.setAcceptHoverEvents(True)
        self.setFlag(QGraphicsItem.ItemIsSelectable, True)
        self.setFlag(QGraphicsItem.ItemIgnoresTransformations, True)
        self.setZValue(12)
        r = self.RADIUS
        path = QPainterPath()
        path.addEllipse(QPointF(0, 0), r, r)
        path.moveTo(-r - 3, 0)
        path.lineTo(r + 3, 0)
        path.moveTo(0, -r - 3)
        path.lineTo(0, r + 3)
        self.setPath(path)
        self.setPos(x, y)
        self._update_style()

    def _update_style(self):
        color = QColor("#888888") if self._locked else QColor(self._color)
        pen = QPen(color, 3 if self._selected else 2)
        pen.setCosmetic(True)
        if self._proposed:
            pen.setStyle(Qt.DashLine)
        self.setPen(pen)
        fill = QColor(self._color)
        fill.setAlpha(160 if self._hovered else 90)
        self.setBrush(QBrush(fill))

    def set_points(self, points, holes=None):
        if points:
            self.setPos(points[0][0], points[0][1])

    def get_points(self):
        return [(self.pos().x(), self.pos().y())]

    def set_color(self, color: str):
        self._color = QColor(color)
        self._update_style()

    def set_selected(self, selected: bool):
        self._selected = selected
        self._update_style()

    def set_hovered(self, hovered: bool):
        self._hovered = hovered
        self._update_style()

    def set_locked(self, locked: bool):
        self._locked = locked
        self._update_style()

    def set_visible_state(self, visible: bool):
        self._visible = visible
        self.setVisible(visible)
        self._update_style()

    def hoverEnterEvent(self, event):
        if not self._locked:
            self.set_hovered(True)
        super().hoverEnterEvent(event)

    def hoverLeaveEvent(self, event):
        self.set_hovered(False)
        super().hoverLeaveEvent(event)

    def get_vertex_at(self, scene_pos: QPointF, radius: float = 8.0) -> Optional[int]:
        return None

    def get_edge_at(self, scene_pos: QPointF, threshold: float = 5.0) -> Optional[int]:
        return None
