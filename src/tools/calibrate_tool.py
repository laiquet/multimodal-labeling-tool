"""
Calibrate tool: drag along something of known length (a ruler, a scale bar)
to set the image scale in millimetres per pixel.
"""
from PySide6.QtCore import Qt, QPointF, QLineF
from PySide6.QtGui import QMouseEvent

from .align_tool import AlignTool
from .base_tool import ToolType


class CalibrateTool(AlignTool):
    """Same line drawing as the Align tool; emits line_drawn when done."""

    def __init__(self, parent=None):
        super().__init__(parent, tool_type=ToolType.CALIBRATE)

    def on_activate(self):
        self.cursor_changed.emit(Qt.CrossCursor)
        self.status_message.emit(
            "Calibrate: drag along a distance you know (e.g. 10 mm on a ruler), then enter its length")

    def mouse_move(self, event: QMouseEvent, scene_pos: QPointF):
        if self._drawing and self._line_item:
            self._line_item.setLine(QLineF(self._start, scene_pos))
            self.status_message.emit(f"Calibrate: {QLineF(self._start, scene_pos).length():.1f} px")
