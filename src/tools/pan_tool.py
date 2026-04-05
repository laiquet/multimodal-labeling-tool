"""
Pan tool for canvas navigation.
"""
from PySide6.QtCore import Qt, QPointF
from PySide6.QtGui import QMouseEvent

from .base_tool import BaseTool, ToolType


class PanTool(BaseTool):
    """
    Tool for panning the canvas view.
    """
    
    def __init__(self, parent=None):
        super().__init__(ToolType.PAN, parent)
        self._panning = False
        self._last_pos = QPointF()
    
    def on_activate(self):
        self.cursor_changed.emit(Qt.OpenHandCursor)
        self.status_message.emit("Pan: Drag to move view")
    
    def on_deactivate(self):
        self._panning = False
    
    def mouse_press(self, event: QMouseEvent, scene_pos: QPointF):
        if event.button() == Qt.LeftButton:
            self._panning = True
            self._last_pos = event.position()
            self.cursor_changed.emit(Qt.ClosedHandCursor)
    
    def mouse_move(self, event: QMouseEvent, scene_pos: QPointF):
        if self._panning:
            delta = event.position() - self._last_pos
            self._last_pos = event.position()
            
            # Move scrollbars
            h_bar = self._view.horizontalScrollBar()
            v_bar = self._view.verticalScrollBar()
            h_bar.setValue(int(h_bar.value() - delta.x()))
            v_bar.setValue(int(v_bar.value() - delta.y()))
    
    def mouse_release(self, event: QMouseEvent, scene_pos: QPointF):
        if event.button() == Qt.LeftButton:
            self._panning = False
            self.cursor_changed.emit(Qt.OpenHandCursor)
