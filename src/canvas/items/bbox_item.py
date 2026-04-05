"""
Bounding box graphics item.
"""
from PySide6.QtWidgets import QGraphicsRectItem, QGraphicsItem
from PySide6.QtCore import Qt, QRectF
from PySide6.QtGui import QPen, QBrush, QColor


class BBoxItem(QGraphicsRectItem):
    """
    Graphics item for bounding box annotations.
    """
    
    def __init__(self, annotation_id: str, x: float, y: float, 
                 width: float, height: float, color: str = "#00FF00", parent=None):
        super().__init__(x, y, width, height, parent)
        
        self.annotation_id = annotation_id
        self._color = QColor(color)
        self._selected = False
        self._hovered = False
        self._locked = False
        self._visible = True
        
        self.setAcceptHoverEvents(True)
        self.setFlag(QGraphicsItem.ItemIsSelectable, True)
        self.setFlag(QGraphicsItem.ItemIsMovable, False)
        
        self._update_style()
    
    def _update_style(self):
        """Update pen and brush based on state."""
        pen_width = 3 if self._selected else 2
        alpha = 60 if self._hovered else 40
        
        pen_color = self._color
        if self._locked:
            pen_color = QColor("#888888")
        
        pen = QPen(pen_color, pen_width)
        pen.setCosmetic(True)
        if not self._selected:
            pen.setStyle(Qt.DashLine)
        self.setPen(pen)
        
        fill_color = QColor(self._color)
        fill_color.setAlpha(alpha if self._visible else 10)
        self.setBrush(QBrush(fill_color))
    
    def set_rect_coords(self, x: float, y: float, width: float, height: float):
        """Update bounding box coordinates."""
        self.setRect(x, y, width, height)
    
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
