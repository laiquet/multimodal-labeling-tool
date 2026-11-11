"""
Graphics items for keypoint (pose / landmark) instances.

KeypointItem is the instance's bounding box. Its children are the skeleton
lines and one KeypointDot per labeled keypoint. Dots keep the same size on
screen at any zoom (so points stay precise when zoomed in) and can be dragged
while their instance is selected.
"""
from typing import List, Optional

from PySide6.QtCore import Qt, QPointF, QRectF
from PySide6.QtGui import QBrush, QColor, QPainter, QPainterPath, QPen, QFont, QFontMetricsF
from PySide6.QtWidgets import QGraphicsItem, QGraphicsPathItem, QGraphicsRectItem, QGraphicsEllipseItem

from ...models.keypoints import OCCLUDED, VISIBLE, keypoint_color


class KeypointLabel(QGraphicsItem):
    """Keypoint name on a dark tag, constant size on screen."""

    def __init__(self, text: str, parent=None):
        super().__init__(parent)
        self._text = text
        self._font = QFont()
        self._font.setPointSizeF(8.5)
        metrics = QFontMetricsF(self._font)
        self._rect = QRectF(0, 0, metrics.horizontalAdvance(text) + 8, metrics.height() + 2)
        self.setAcceptedMouseButtons(Qt.NoButton)
        self.setAcceptHoverEvents(False)

    def boundingRect(self) -> QRectF:
        return self._rect

    def paint(self, painter: QPainter, option, widget=None):
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(20, 20, 20, 190))
        painter.drawRoundedRect(self._rect, 3, 3)
        painter.setPen(QColor(255, 255, 255))
        painter.setFont(self._font)
        painter.drawText(self._rect, Qt.AlignCenter, self._text)


class KeypointDot(QGraphicsEllipseItem):
    """One keypoint. Filled = visible, ring = occluded."""

    RADIUS = 5.0

    def __init__(self, owner: "KeypointItem", index: int, name: str):
        r = self.RADIUS
        super().__init__(-r, -r, 2 * r, 2 * r, owner)
        self.annotation_id = owner.annotation_id
        self.keypoint_index = index
        self._owner = owner
        self._syncing = False
        self._dragging = False
        self.setFlag(QGraphicsItem.ItemIgnoresTransformations, True)
        self.setFlag(QGraphicsItem.ItemSendsGeometryChanges, True)
        self.setAcceptHoverEvents(True)
        self.setZValue(5)
        self._label = KeypointLabel(f"{index + 1} {name}", self)
        self._label.setPos(r + 3, -r - 14)
        self._label.setVisible(False)
        self._hovered = False

    def set_label(self, index: int, name: str):
        visible = self._label.isVisible()
        if self._label.scene() is not None:
            self._label.scene().removeItem(self._label)
        else:
            self._label.setParentItem(None)
        self._label = KeypointLabel(f"{index + 1} {name}", self)
        self._label.setPos(self.RADIUS + 3, -self.RADIUS - 14)
        self._label.setVisible(visible)

    def set_position(self, x: float, y: float):
        """Move without reporting it as a user edit."""
        if self._dragging:
            return  # The user's drag decides where this dot is
        self._syncing = True
        self.setPos(x, y)
        self._syncing = False

    def apply_style(self, visibility: int, highlighted: bool, proposed: bool, show_label: bool):
        color = QColor(keypoint_color(self.keypoint_index))
        r = self.RADIUS + (2 if highlighted or self._hovered else 0)
        self.setRect(-r, -r, 2 * r, 2 * r)
        outline = QColor("#FFD700") if highlighted else QColor(0, 0, 0)
        pen = QPen(outline, 2.5 if highlighted else 1.5)
        if visibility == OCCLUDED:
            # Ring in the keypoint's colour on a faint fill: "here, but hidden"
            pen = QPen(QColor("#FFD700") if highlighted else color, 2.5)
            pen.setStyle(Qt.DotLine if not highlighted else Qt.SolidLine)
            fill = QColor(0, 0, 0, 90)
        else:
            fill = color
        if proposed:
            fill.setAlpha(min(fill.alpha(), 130))
        self.setPen(pen)
        self.setBrush(QBrush(fill))
        self._label.setVisible(show_label or self._hovered or highlighted)

    def hoverEnterEvent(self, event):
        self._hovered = True
        self._owner.refresh_style()
        if self.flags() & QGraphicsItem.ItemIsMovable:
            self.setCursor(Qt.SizeAllCursor)
        super().hoverEnterEvent(event)

    def hoverLeaveEvent(self, event):
        self._hovered = False
        self._owner.refresh_style()
        self.unsetCursor()
        super().hoverLeaveEvent(event)

    def itemChange(self, change, value):
        if change == QGraphicsItem.ItemPositionChange and not self._syncing:
            # Keypoints stay on the image
            scene = self.scene()
            if scene is not None:
                rect = scene.sceneRect()
                value = QPointF(min(max(value.x(), rect.left()), rect.right()),
                                min(max(value.y(), rect.top()), rect.bottom()))
                return value
        if change == QGraphicsItem.ItemPositionHasChanged and not self._syncing:
            scene = self.scene()
            if scene is not None and hasattr(scene, "on_keypoint_moved"):
                scene.on_keypoint_moved(self.annotation_id, self.keypoint_index, value.x(), value.y())
        return super().itemChange(change, value)

    def mousePressEvent(self, event):
        scene = self.scene()
        if event.button() == Qt.RightButton and scene is not None and hasattr(scene, "on_keypoint_context"):
            scene.on_keypoint_context(self.annotation_id, self.keypoint_index, event.screenPos())
            event.accept()
            return
        if event.button() == Qt.LeftButton and self.flags() & QGraphicsItem.ItemIsMovable:
            self._dragging = True
            if scene is not None and hasattr(scene, "on_vertex_drag_started"):
                scene.on_vertex_drag_started(self.annotation_id)
            if scene is not None and hasattr(scene, "on_keypoint_clicked"):
                scene.on_keypoint_clicked(self.annotation_id, self.keypoint_index)
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        super().mouseReleaseEvent(event)
        if event.button() == Qt.LeftButton and self._dragging:
            self._dragging = False
            scene = self.scene()
            if scene is not None and hasattr(scene, "on_vertex_drag_finished"):
                scene.on_vertex_drag_finished(self.annotation_id)


class KeypointItem(QGraphicsRectItem):
    """A keypoint instance: its box, skeleton and points."""

    def __init__(self, annotation, schema=None, proposed: bool = False, parent=None):
        super().__init__(parent)
        self.annotation_id = annotation.id
        self._color = QColor(annotation.color)
        self._selected = False
        self._hovered = False
        self._locked = False
        self._visible = True
        self._proposed = proposed
        self._editable = False
        self._show_names = False
        self._highlight: Optional[int] = None
        self._names: List[str] = []
        self._skeleton = []
        self._visibility: List[int] = []
        self._dots: List[Optional[KeypointDot]] = []

        self.setAcceptHoverEvents(True)
        self.setFlag(QGraphicsItem.ItemIsSelectable, True)
        self.setZValue(10)

        self._bones = QGraphicsPathItem(self)  # Lines between visible points
        self._bones_hidden = QGraphicsPathItem(self)  # Lines touching an occluded point
        for bones in (self._bones, self._bones_hidden):
            bones.setAcceptedMouseButtons(Qt.NoButton)
            bones.setZValue(1)
        self.set_data(annotation, schema)

    # Data ------------------------------------------------------------------

    def set_data(self, annotation, schema=None):
        """Sync box, points and skeleton with the annotation."""
        self._color = QColor(annotation.color)
        self._proposed = getattr(annotation, "is_proposed", False)
        self.setRect(QRectF(annotation.x, annotation.y, annotation.width, annotation.height))
        count = len(annotation.keypoints)
        names = list(schema.names) if schema else []
        names += [f"point {i + 1}" for i in range(len(names), count)]
        self._skeleton = [tuple(e) for e in schema.skeleton] if schema else []

        # Dots: one per labeled point, created / removed as visibility changes
        while len(self._dots) < count:
            self._dots.append(None)
        for i in range(count, len(self._dots)):
            self._remove_dot(i)
        del self._dots[count:]
        for i, kp in enumerate(annotation.keypoints):
            if kp.labeled:
                dot = self._dots[i]
                if dot is None:
                    dot = KeypointDot(self, i, names[i])
                    self._dots[i] = dot
                elif i >= len(self._names) or self._names[i] != names[i]:
                    dot.set_label(i, names[i])
                dot.set_position(kp.x, kp.y)
            else:
                self._remove_dot(i)
        self._names = names
        self._visibility = [k.visibility for k in annotation.keypoints]
        self._points = [(k.x, k.y) for k in annotation.keypoints]
        self._update_bones()
        self.set_editable(self._editable)  # New dots too
        self.refresh_style()

    def _remove_dot(self, i: int):
        dot = self._dots[i] if i < len(self._dots) else None
        if dot is not None:
            if dot.scene() is not None:
                dot.scene().removeItem(dot)
            else:
                dot.setParentItem(None)
            self._dots[i] = None

    def _update_bones(self):
        solid, dashed = QPainterPath(), QPainterPath()
        for a, b in self._skeleton:
            if not (a < len(self._visibility) and b < len(self._visibility)):
                continue
            va, vb = self._visibility[a], self._visibility[b]
            if not va or not vb:
                continue
            path = dashed if OCCLUDED in (va, vb) else solid
            path.moveTo(*self._points[a])
            path.lineTo(*self._points[b])
        self._bones.setPath(solid)
        self._bones_hidden.setPath(dashed)

    def dot(self, index: int) -> Optional[KeypointDot]:
        return self._dots[index] if 0 <= index < len(self._dots) else None

    # Style -----------------------------------------------------------------

    def refresh_style(self):
        color = QColor("#888888") if self._locked else QColor(self._color)
        pen = QPen(color, 3 if self._selected else 2)
        pen.setCosmetic(True)
        if not self._selected or self._proposed:
            pen.setStyle(Qt.DashLine)
        self.setPen(pen)
        fill = QColor(self._color)
        fill.setAlpha((35 if self._hovered else 18) if self._visible else 5)
        self.setBrush(QBrush(fill))

        bone_color = QColor(self._color).lighter(130)
        bone = QPen(bone_color, 2.5 if self._selected else 2)
        bone.setCosmetic(True)
        self._bones.setPen(bone)
        hidden = QPen(bone)
        hidden.setStyle(Qt.DashLine)
        self._bones_hidden.setPen(hidden)

        show_labels = self._show_names or self._selected
        for i, dot in enumerate(self._dots):
            if dot is not None:
                dot.apply_style(self._visibility[i], i == self._highlight, self._proposed, show_labels)

    def set_color(self, color: str):
        self._color = QColor(color)
        self.refresh_style()

    def set_selected(self, selected: bool):
        self._selected = selected
        self.refresh_style()

    def set_hovered(self, hovered: bool):
        self._hovered = hovered
        self.refresh_style()

    def set_locked(self, locked: bool):
        self._locked = locked
        self.set_editable(self._editable)
        self.refresh_style()

    def set_visible_state(self, visible: bool):
        self._visible = visible
        self.setVisible(visible)
        self.refresh_style()

    def set_editable(self, editable: bool):
        """Dots can be dragged (instance selected and not locked)."""
        self._editable = editable
        for dot in self._dots:
            if dot is not None:
                dot.setFlag(QGraphicsItem.ItemIsMovable, editable and not self._locked)

    def set_show_names(self, show: bool):
        self._show_names = show
        self.refresh_style()

    def set_highlight(self, index: Optional[int]):
        self._highlight = index
        self.refresh_style()

    def hoverEnterEvent(self, event):
        if not self._locked:
            self.set_hovered(True)
        super().hoverEnterEvent(event)

    def hoverLeaveEvent(self, event):
        self.set_hovered(False)
        super().hoverLeaveEvent(event)
