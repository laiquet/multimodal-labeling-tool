"""
Mask brush / eraser for fixing polygon masks by painting.
"""
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PySide6.QtCore import Qt, QPointF, Signal
from PySide6.QtGui import QMouseEvent, QKeyEvent, QPen, QBrush, QColor, QPainterPath
from PySide6.QtWidgets import QGraphicsEllipseItem, QGraphicsPathItem
from shiboken6 import isValid

from .base_tool import BaseTool, ToolType
from ..models import PolygonAnnotation


class BrushTool(BaseTool):
    """
    - Left drag: paint into the selected polygon's mask (or a new mask)
    - Right drag: erase from it
    - [ / ]: smaller / larger brush
    - Ctrl+click: pick the polygon to edit; Escape: stop editing it
    After each stroke the outline is retraced from the mask.
    """

    # (target annotation or None for a new shape, new outline points, mask pixel count)
    # An empty point list means the mask was erased completely.
    mask_edited = Signal(object, list, int)
    target_pick_requested = Signal(QPointF)  # Ctrl+click: ask the window to select a shape here

    MIN_RADIUS, MAX_RADIUS = 1, 300

    def __init__(self, parent=None):
        super().__init__(ToolType.BRUSH, parent)
        self._radius = 10
        self._target: Optional[PolygonAnnotation] = None
        self._image_size = (0, 0)
        self._class = (0, "object", "#4ECDC4")
        self._stroke: List[Tuple[float, float]] = []
        self._erasing = False
        self._cursor_item: Optional[QGraphicsEllipseItem] = None
        self._stroke_item: Optional[QGraphicsPathItem] = None
        self._stroke_path = QPainterPath()

    # Setup from the main window ------------------------------------------

    def set_class(self, class_id: int, class_name: str, color: str):
        self._class = (class_id, class_name, color)

    def set_image_size(self, width: int, height: int):
        self._image_size = (width, height)

    def set_target(self, annotation):
        """Polygon to edit, or None to paint a new shape."""
        self._target = annotation if isinstance(annotation, PolygonAnnotation) else None
        if annotation is not None and self._target is None and self._active:
            self.status_message.emit("Brush: only polygons can be painted. Convert boxes to polygons first.")
        elif self._active:
            self._announce()

    @property
    def radius(self) -> int:
        return self._radius

    # Tool events ---------------------------------------------------------

    def on_activate(self):
        self.cursor_changed.emit(Qt.BlankCursor)
        self._announce()

    def on_deactivate(self):
        self._clear_stroke()
        self._remove_cursor()

    def cancel(self):
        self._clear_stroke()

    def _announce(self):
        what = f"editing '{self._target.class_name}'" if self._target else "new shape"
        self.status_message.emit(
            f"Brush ({what}, size {self._radius * 2}px): Left=paint, Right=erase, [ ]=size, "
            "Ctrl+click=pick shape, Esc=stop editing"
        )

    def mouse_press(self, event: QMouseEvent, scene_pos: QPointF):
        if event.button() == Qt.LeftButton and event.modifiers() & Qt.ControlModifier:
            self.target_pick_requested.emit(scene_pos)
            return
        if event.button() not in (Qt.LeftButton, Qt.RightButton):
            return
        self._erasing = event.button() == Qt.RightButton
        if self._erasing and self._target is None:
            self.status_message.emit("Brush: nothing to erase. Select a polygon (Ctrl+click) first.")
            return
        self._stroke = [(scene_pos.x(), scene_pos.y())]
        self._stroke_path = QPainterPath()
        self._stroke_path.addEllipse(scene_pos, self._radius, self._radius)
        self._stroke_item = QGraphicsPathItem()
        color = QColor("#202020") if self._erasing else QColor(self._color())
        color.setAlpha(140)
        self._stroke_item.setBrush(QBrush(color))
        self._stroke_item.setPen(QPen(Qt.NoPen))
        self._stroke_item.setZValue(70)
        self._stroke_item.setPath(self._stroke_path)
        self._scene.addItem(self._stroke_item)

    def mouse_move(self, event: QMouseEvent, scene_pos: QPointF):
        self._update_cursor(scene_pos)
        if not self._stroke:
            return
        last = QPointF(*self._stroke[-1])
        # Fill gaps between mouse events so fast strokes stay continuous
        steps = max(1, int((scene_pos - last).manhattanLength() / max(1, self._radius / 2)))
        for k in range(1, steps + 1):
            p = last + (scene_pos - last) * (k / steps)
            self._stroke.append((p.x(), p.y()))
            self._stroke_path.addEllipse(p, self._radius, self._radius)
        self._stroke_item.setPath(self._stroke_path)

    def mouse_release(self, event: QMouseEvent, scene_pos: QPointF):
        if not self._stroke or event.button() not in (Qt.LeftButton, Qt.RightButton):
            return
        stroke, erasing = self._stroke, self._erasing
        self._clear_stroke()
        self._apply_stroke(stroke, erasing)

    def key_press(self, event: QKeyEvent):
        if event.key() == Qt.Key_BracketLeft:
            self._radius = max(self.MIN_RADIUS, int(self._radius / 1.25))
        elif event.key() == Qt.Key_BracketRight:
            self._radius = min(self.MAX_RADIUS, int(self._radius * 1.25) + 1)
        elif event.key() == Qt.Key_Escape:
            self._clear_stroke()
            self._target = None
        else:
            return
        if self._cursor_item is not None and isValid(self._cursor_item):
            self._update_cursor(self._cursor_item.pos())
        self._announce()
        event.accept()

    # Mask editing --------------------------------------------------------

    def _color(self) -> str:
        return self._target.color if self._target else self._class[2]

    def _apply_stroke(self, stroke, erasing: bool):
        width, height = self._image_size
        if width <= 0 or height <= 0:
            return
        mask = np.zeros((height, width), dtype=np.uint8)
        if self._target is not None:
            mask = polygon_to_mask(self._target.points, width, height)
        original = mask.copy()

        value = 0 if erasing else 1
        for x, y in stroke:
            # Pixel (i, j) has its center at (i + 0.5, j + 0.5)
            cv2.circle(mask, (int(round(x - 0.5)), int(round(y - 0.5))), self._radius, value, thickness=-1)
        if np.array_equal(mask, original):
            return  # Stroke didn't change anything: keep the outline exactly as it was

        points, pixels = mask_to_outline(mask)
        if not points and self._target is None:
            return  # Nothing painted inside the image
        self.mask_edited.emit(self._target, points, pixels)

    # Visuals -------------------------------------------------------------

    def _update_cursor(self, pos: QPointF):
        if self._cursor_item is None or not isValid(self._cursor_item):
            self._cursor_item = QGraphicsEllipseItem()
            pen = QPen(Qt.white, 1.5)
            pen.setCosmetic(True)
            self._cursor_item.setPen(pen)
            self._cursor_item.setZValue(80)
            self._scene.addItem(self._cursor_item)
        r = self._radius
        self._cursor_item.setRect(-r, -r, 2 * r, 2 * r)
        self._cursor_item.setPos(pos)

    def _remove_cursor(self):
        if self._cursor_item is not None and isValid(self._cursor_item) and self._cursor_item.scene():
            self._scene.removeItem(self._cursor_item)
        self._cursor_item = None

    def _clear_stroke(self):
        self._stroke = []
        if self._stroke_item is not None and isValid(self._stroke_item) and self._stroke_item.scene():
            self._scene.removeItem(self._stroke_item)
        self._stroke_item = None


def polygon_to_mask(points, width: int, height: int) -> np.ndarray:
    """Rasterize an outline to a mask; outlines through pixel centers map back exactly."""
    mask = np.zeros((height, width), dtype=np.uint8)
    if len(points) >= 3:
        pts = np.round(np.array(points, dtype=np.float64) - 0.5).astype(np.int32)
        cv2.fillPoly(mask, [pts], 1)
    return mask


def mask_to_outline(mask: np.ndarray, epsilon: float = 1.0):
    """Largest region of a mask -> (outline points through pixel centers, pixel count)."""
    from ..sam.sam_service import contour_to_points, contour_pixel_area
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return [], 0
    largest = max(contours, key=cv2.contourArea)
    simplified = cv2.approxPolyDP(largest, epsilon, True)
    if len(simplified) < 3:
        return [], 0
    return contour_to_points(simplified), contour_pixel_area(mask, largest)
