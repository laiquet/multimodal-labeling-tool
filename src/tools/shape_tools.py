"""
Tools for the simpler shapes: open lines (polylines), points and
ellipses/circles (stored as polygons), plus the cut line used by
Edit → Shape → Split.
"""
import math
from typing import List, Optional, Tuple

from PySide6.QtCore import Qt, QPointF, Signal
from PySide6.QtGui import QMouseEvent, QKeyEvent, QPen, QColor, QBrush, QPainterPath
from PySide6.QtWidgets import QGraphicsPathItem

from .base_tool import BaseTool, ToolType
from ..models import PolylineAnnotation, PointAnnotation, PolygonAnnotation


class _ClassMixin:
    def _init_class(self, color: str):
        self._class_id = 0
        self._class_name = "object"
        self._color = color

    def set_class(self, class_id: int, class_name: str, color: str):
        self._class_id = class_id
        self._class_name = class_name
        self._color = color

    def _fields(self) -> dict:
        return dict(class_id=self._class_id, class_name=self._class_name, color=self._color)


def _clamp(scene, x: float, y: float) -> Tuple[float, float]:
    """Keep a point inside the image (clicking just past the edge is easy)."""
    w, h = scene.image_size if scene is not None else (0, 0)
    if w > 0 and h > 0:
        return min(max(x, 0.0), float(w)), min(max(y, 0.0), float(h))
    return x, y


class PolylineTool(_ClassMixin, BaseTool):
    """
    Open line through clicked points (e.g. a length along a curved body).

    - Left click adds a point; double-click or Enter finishes (2+ points)
    - Right click or Backspace removes the last point; Escape cancels
    """

    shape_created = Signal(object)  # PolylineAnnotation (or the cut line, in cut mode)

    def __init__(self, parent=None, tool_type: ToolType = ToolType.POLYLINE, label: str = "Line"):
        super().__init__(tool_type, parent)
        self._init_class("#F5A623")
        self._label = label
        self._points: List[Tuple[float, float]] = []
        self._cursor: Optional[Tuple[float, float]] = None
        self._preview: Optional[QGraphicsPathItem] = None

    def on_activate(self):
        self.cursor_changed.emit(Qt.CrossCursor)
        self.status_message.emit(f"{self._label}: click points, double-click or Enter to finish, Esc to cancel")

    def on_deactivate(self):
        self.cancel()

    def cancel(self):
        self._points = []
        self._cursor = None
        if self._preview is not None and self._scene is not None:
            self._scene.removeItem(self._preview)
        self._preview = None

    def mouse_press(self, event: QMouseEvent, scene_pos: QPointF):
        if event.button() == Qt.LeftButton:
            point = _clamp(self._scene, scene_pos.x(), scene_pos.y())
            if not self._points or math.dist(point, self._points[-1]) > 0.5:
                self._points.append(point)
            self._redraw()
            self.status_message.emit(f"{self._label}: {len(self._points)} point(s)")
        elif event.button() == Qt.RightButton:
            self._remove_last()

    def mouse_move(self, event: QMouseEvent, scene_pos: QPointF):
        if self._points:
            self._cursor = (scene_pos.x(), scene_pos.y())
            self._redraw()

    def mouse_release(self, event: QMouseEvent, scene_pos: QPointF):
        pass

    def mouse_double_click(self, event: QMouseEvent, scene_pos: QPointF):
        if event.button() == Qt.LeftButton:
            self.finish()

    def key_press(self, event: QKeyEvent):
        if event.key() in (Qt.Key_Return, Qt.Key_Enter):
            self.finish()
            event.accept()
        elif event.key() == Qt.Key_Escape:
            self.cancel()
            self.status_message.emit(f"{self._label}: cancelled")
            event.accept()
        elif event.key() == Qt.Key_Backspace:
            self._remove_last()
            event.accept()

    def _remove_last(self):
        if self._points:
            self._points.pop()
            self._redraw()
            self.status_message.emit(f"{self._label}: {len(self._points)} point(s)")

    def finish(self):
        points = list(self._points)
        self.cancel()
        if len(points) < 2:
            self.status_message.emit(f"{self._label}: needs at least 2 points")
            return
        self._emit(points)

    def _emit(self, points):
        self.shape_created.emit(PolylineAnnotation(points=points, **self._fields()))
        self.status_message.emit(f"{self._label} created ({len(points)} points)")

    def _redraw(self):
        if self._scene is None:
            return
        if self._preview is None:
            self._preview = QGraphicsPathItem()
            pen = QPen(QColor(self._color), 2, Qt.DashLine)
            pen.setCosmetic(True)
            self._preview.setPen(pen)
            self._preview.setZValue(50)
            self._scene.addItem(self._preview)
        path = QPainterPath()
        points = self._points + ([self._cursor] if self._cursor else [])
        if points:
            path.moveTo(*points[0])
            for p in points[1:]:
                path.lineTo(*p)
        self._preview.setPath(path)


class CutLineTool(PolylineTool):
    """Draw the line along which the selected shape is split; emits the points (a list)."""

    cut_drawn = Signal(list)

    def __init__(self, parent=None):
        super().__init__(parent, tool_type=ToolType.CUT_LINE, label="Split")
        self._color = "#FFFFFF"

    def set_class(self, class_id: int, class_name: str, color: str):
        pass  # The cut line isn't a label

    def on_activate(self):
        self.cursor_changed.emit(Qt.CrossCursor)
        self.status_message.emit("Split: draw a line across the selected shape, double-click or Enter to cut")

    def _emit(self, points):
        self.cut_drawn.emit(points)


class PointTool(_ClassMixin, BaseTool):
    """One click, one point (counting spots, landmarks without a schema)."""

    shape_created = Signal(object)  # PointAnnotation

    def __init__(self, parent=None):
        super().__init__(ToolType.POINT, parent)
        self._init_class("#7ED321")

    def on_activate(self):
        self.cursor_changed.emit(Qt.CrossCursor)
        self.status_message.emit("Point: click to place a point")

    def mouse_press(self, event: QMouseEvent, scene_pos: QPointF):
        if event.button() != Qt.LeftButton:
            return
        w, h = self._scene.image_size if self._scene is not None else (0, 0)
        x, y = scene_pos.x(), scene_pos.y()
        if w > 0 and h > 0 and not (0 <= x <= w and 0 <= y <= h):
            self.status_message.emit("Point: outside the image")
            return
        self.shape_created.emit(PointAnnotation(x=x, y=y, **self._fields()))
        self.status_message.emit(f"Point at ({x:.1f}, {y:.1f})")

    def mouse_move(self, event: QMouseEvent, scene_pos: QPointF):
        pass

    def mouse_release(self, event: QMouseEvent, scene_pos: QPointF):
        pass


class EllipseTool(_ClassMixin, BaseTool):
    """
    Drag a box to draw an ellipse inside it; hold Shift for a circle. The
    result is a polygon (so it exports, measures and edits like one).
    """

    shape_created = Signal(object)  # PolygonAnnotation

    def __init__(self, parent=None):
        super().__init__(ToolType.ELLIPSE, parent)
        self._init_class("#BD10E0")
        self._start: Optional[QPointF] = None
        self._preview: Optional[QGraphicsPathItem] = None

    def on_activate(self):
        self.cursor_changed.emit(Qt.CrossCursor)
        self.status_message.emit("Ellipse: drag a box, hold Shift for a circle")

    def on_deactivate(self):
        self.cancel()

    def cancel(self):
        self._start = None
        if self._preview is not None and self._scene is not None:
            self._scene.removeItem(self._preview)
        self._preview = None

    def _geometry(self, pos: QPointF, circle: bool):
        x0, y0 = self._start.x(), self._start.y()
        x1, y1 = pos.x(), pos.y()
        if circle:
            side = max(abs(x1 - x0), abs(y1 - y0))
            x1 = x0 + math.copysign(side, x1 - x0 or 1)
            y1 = y0 + math.copysign(side, y1 - y0 or 1)
        return (x0 + x1) / 2, (y0 + y1) / 2, abs(x1 - x0) / 2, abs(y1 - y0) / 2

    def mouse_press(self, event: QMouseEvent, scene_pos: QPointF):
        if event.button() == Qt.LeftButton:
            self._start = scene_pos
            self._preview = QGraphicsPathItem()
            pen = QPen(QColor(self._color), 2, Qt.DashLine)
            pen.setCosmetic(True)
            self._preview.setPen(pen)
            fill = QColor(self._color)
            fill.setAlpha(40)
            self._preview.setBrush(QBrush(fill))
            self._preview.setZValue(50)
            self._scene.addItem(self._preview)

    def mouse_move(self, event: QMouseEvent, scene_pos: QPointF):
        if self._start is None or self._preview is None:
            return
        cx, cy, rx, ry = self._geometry(scene_pos, bool(event.modifiers() & Qt.ShiftModifier))
        path = QPainterPath()
        path.addEllipse(QPointF(cx, cy), rx, ry)
        self._preview.setPath(path)

    def mouse_release(self, event: QMouseEvent, scene_pos: QPointF):
        if event.button() != Qt.LeftButton or self._start is None:
            return
        cx, cy, rx, ry = self._geometry(scene_pos, bool(event.modifiers() & Qt.ShiftModifier))
        self.cancel()
        if rx < 2 or ry < 2:
            self.status_message.emit("Ellipse too small, cancelled")
            return
        from ..io.shape_ops import ellipse_points
        points = [_clamp(self._scene, x, y) for x, y in ellipse_points(cx, cy, rx, ry)]
        self.shape_created.emit(PolygonAnnotation(points=points, **self._fields()))
        self.status_message.emit("Ellipse created (as a polygon)")

    def key_press(self, event: QKeyEvent):
        if event.key() == Qt.Key_Escape:
            self.cancel()
            event.accept()
