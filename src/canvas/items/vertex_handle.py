"""
Vertex handle for polygon editing.
"""
from PySide6.QtWidgets import QGraphicsEllipseItem, QGraphicsItem
from PySide6.QtCore import Qt, QPointF, QRectF
from PySide6.QtGui import QPen, QBrush, QColor


class VertexHandle(QGraphicsEllipseItem):
    """
    Interactive handle for polygon vertices.
    """
    
    RADIUS = 6  # Visual radius in pixels
    
    def __init__(self, annotation_id: str, vertex_index: int, 
                 x: float, y: float, color: str = "#FFFFFF", parent=None):
        super().__init__(-self.RADIUS, -self.RADIUS, 
                         self.RADIUS * 2, self.RADIUS * 2, parent)
        
        self.annotation_id = annotation_id
        self.vertex_index = vertex_index
        self._color = QColor(color)
        self._selected = False
        self._hovered = False
        
        self.setPos(x, y)
        self.setAcceptHoverEvents(True)
        self.setFlag(QGraphicsItem.ItemIsMovable, True)
        self.setFlag(QGraphicsItem.ItemIsSelectable, True)
        self.setFlag(QGraphicsItem.ItemSendsGeometryChanges, True)
        self.setZValue(100)  # Always on top
        
        self._update_style()
    
    def _update_style(self):
        """Update visual style based on state."""
        pen_width = 2
        pen = QPen(Qt.black, pen_width)
        pen.setCosmetic(True)
        self.setPen(pen)
        
        if self._selected:
            fill = QColor("#FFD700")  # Gold
        elif self._hovered:
            fill = QColor("#FFFFFF")
        else:
            fill = self._color
        
        self.setBrush(QBrush(fill))
    
    def set_selected(self, selected: bool):
        self._selected = selected
        self._update_style()
    
    def set_hovered(self, hovered: bool):
        self._hovered = hovered
        self._update_style()
    
    def set_color(self, color: str):
        self._color = QColor(color)
        self._update_style()
    
    def hoverEnterEvent(self, event):
        self.set_hovered(True)
        self.setCursor(Qt.SizeAllCursor)
        super().hoverEnterEvent(event)
    
    def hoverLeaveEvent(self, event):
        self.set_hovered(False)
        self.unsetCursor()
        super().hoverLeaveEvent(event)
    
    def mousePressEvent(self, event):
        # One undo step per drag: the scene records the shape before it changes
        scene = self.scene()
        if event.button() == Qt.LeftButton and scene and hasattr(scene, 'on_vertex_drag_started'):
            scene.on_vertex_drag_started(self.annotation_id)
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        super().mouseReleaseEvent(event)
        scene = self.scene()
        if event.button() == Qt.LeftButton and scene and hasattr(scene, 'on_vertex_drag_finished'):
            scene.on_vertex_drag_finished(self.annotation_id)

    def itemChange(self, change, value):
        """Notify of position changes for live polygon updates."""
        if change == QGraphicsItem.ItemPositionHasChanged:
            # Parent scene will handle syncing back to model
            scene = self.scene()
            if scene and hasattr(scene, 'on_vertex_moved'):
                scene.on_vertex_moved(self.annotation_id, self.vertex_index, 
                                      value.x(), value.y())
        return super().itemChange(change, value)
