"""
Align tool: draw a reference line along a feature that should be
horizontal or vertical; the image is then straightened to match.
"""
from PySide6.QtCore import Qt, QPointF, QLineF, Signal
from PySide6.QtGui import QMouseEvent, QKeyEvent, QPen, QColor
from PySide6.QtWidgets import QGraphicsLineItem

from typing import Optional

from .base_tool import BaseTool, ToolType
from ..io.image_transform import angle_to_nearest_axis


class AlignTool(BaseTool):
    """
    - Click and drag along an edge that should be level or plumb
    - Release to compute the straightening angle
    - Escape to cancel
    """

    # Emitted with the line endpoints in image coordinates
    line_drawn = Signal(float, float, float, float)

    MIN_LINE_LENGTH = 5.0  # image pixels

    def __init__(self, parent=None, tool_type: ToolType = ToolType.ALIGN):
        super().__init__(tool_type, parent)
        self._drawing = False
        self._start = QPointF()
        self._line_item: Optional[QGraphicsLineItem] = None

    def on_activate(self):
        self.cursor_changed.emit(Qt.CrossCursor)
        self.status_message.emit(
            "Align: Drag along an edge that should be horizontal or vertical")

    def on_deactivate(self):
        self._cancel()

    def mouse_press(self, event: QMouseEvent, scene_pos: QPointF):
        if event.button() == Qt.LeftButton:
            self._cancel()
            self._drawing = True
            self._start = scene_pos
            self._line_item = QGraphicsLineItem(QLineF(scene_pos, scene_pos))
            pen = QPen(QColor("#FFD200"), 2, Qt.DashLine)
            pen.setCosmetic(True)
            self._line_item.setPen(pen)
            self._line_item.setZValue(1000)
            self._scene.addItem(self._line_item)

    def mouse_move(self, event: QMouseEvent, scene_pos: QPointF):
        if self._drawing and self._line_item:
            self._line_item.setLine(QLineF(self._start, scene_pos))
            angle = angle_to_nearest_axis(self._start.x(), self._start.y(),
                                          scene_pos.x(), scene_pos.y())
            self.status_message.emit(f"Align: rotation {angle:+.1f}°")

    def mouse_release(self, event: QMouseEvent, scene_pos: QPointF):
        if event.button() != Qt.LeftButton or not self._drawing:
            return
        start = self._start
        self._cancel()
        if QLineF(start, scene_pos).length() < self.MIN_LINE_LENGTH:
            self.status_message.emit("Align: line too short, drag a longer line")
            return
        self.line_drawn.emit(start.x(), start.y(), scene_pos.x(), scene_pos.y())

    def key_press(self, event: QKeyEvent):
        if event.key() == Qt.Key_Escape and self._drawing:
            self._cancel()
            self.status_message.emit("Align cancelled")
            event.accept()

    def cancel(self):
        self._cancel()

    def _cancel(self):
        self._drawing = False
        if self._line_item is not None:
            if self._line_item.scene() is not None:
                self._line_item.scene().removeItem(self._line_item)
            self._line_item = None
