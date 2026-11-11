"""
Keypoint tool: place the keypoints of an object one after another, in the
order of its class's schema.

    Click          place the next keypoint (visible)
    Shift+click    place it as occluded (hidden, position estimated)
    Drag           draw the instance's box; with a skeleton template the whole
                   skeleton is dropped into it (right-to-left = mirrored)
    X              skip this keypoint (leave it not labeled)
    [ / ]          choose the previous / next keypoint to place
    Backspace      remove the last keypoint placed
    Enter / Esc    finish this instance (the next click starts a new one)
    Ctrl+click     continue an existing instance

Every point is committed as it is placed (one undo step each), so nothing is
lost when switching images or tools.
"""
from typing import Callable, List, Optional

from PySide6.QtCore import Qt, QPointF, QRectF, Signal
from PySide6.QtGui import QBrush, QColor, QKeyEvent, QMouseEvent, QPen
from PySide6.QtWidgets import QGraphicsItem, QGraphicsRectItem

from .base_tool import BaseTool, ToolType
from ..models import Keypoint, KeypointAnnotation, OCCLUDED, VISIBLE

DRAG_THRESHOLD = 6  # screen px before a press counts as drawing a box
MIN_BOX = 4  # image px


class KeypointTool(BaseTool):
    instance_created = Signal(object)  # KeypointAnnotation (already holds its first point / box)
    keypoint_placed = Signal(object, int, float, float, int)  # annotation, index, x, y, visibility
    keypoint_cleared = Signal(object, int)  # annotation, index (back to not labeled)
    schema_missing = Signal(int)  # class id without a keypoint schema
    pick_requested = Signal(object)  # QPointF: Ctrl+click to continue an existing instance
    next_keypoint_changed = Signal(object, int)  # annotation or None, index (-1 = none)

    def __init__(self, parent=None):
        super().__init__(ToolType.KEYPOINT, parent)
        self._class = (0, "object", "#45B7D1")
        self._schema_for: Callable = lambda class_id: None
        self._lookup: Callable = lambda ann_id: None  # Is the annotation still on the image?
        self._target: Optional[KeypointAnnotation] = None
        self._cursor: Optional[int] = None  # Keypoint chosen with [ ] or the panel
        self._skipped = set()
        self._history: List[int] = []  # Indices placed on the target, for Backspace

        self._pressed = False
        self._press_pos = QPointF()
        self._press_view = None
        self._drawing_box = False
        self._preview: Optional[QGraphicsRectItem] = None

    # Wiring ------------------------------------------------------------------

    def set_class(self, class_id: int, class_name: str, color: str):
        self._class = (class_id, class_name, color)
        if self._active:
            self._announce()

    def set_schema_provider(self, provider: Callable):
        """provider(class_id) -> KeypointSchema or None."""
        self._schema_for = provider

    def set_annotation_lookup(self, lookup: Callable):
        """lookup(annotation_id) -> the annotation if it is still on the current image."""
        self._lookup = lookup

    @property
    def target(self) -> Optional[KeypointAnnotation]:
        self._check_target()
        return self._target

    def set_target(self, annotation, index: Optional[int] = None):
        """Continue `annotation` (a keypoint instance, else ignored); `index` = keypoint to place next."""
        if not isinstance(annotation, KeypointAnnotation):
            annotation = None
        if annotation is not self._target:
            self._skipped.clear()
            self._history.clear()
        self._target = annotation
        self._cursor = index
        self._announce()

    def finish(self):
        """Stop adding to the current instance."""
        self._target = None
        self._cursor = None
        self._skipped.clear()
        self._history.clear()
        self._announce()

    # Next keypoint -------------------------------------------------------------

    def _check_target(self):
        if self._target is not None and self._lookup(self._target.id) is not self._target:
            self._target = None  # Deleted or undone
            self._cursor = None
            self._skipped.clear()
            self._history.clear()

    def _schema(self, class_id: Optional[int] = None):
        if class_id is None:
            class_id = self._target.class_id if self._target else self._class[0]
        return self._schema_for(class_id)

    def next_index(self) -> Optional[int]:
        """Keypoint the next click places; None when the instance is complete."""
        self._check_target()
        if self._target is None:
            schema = self._schema()
            if not schema or not schema.names:
                return None
            if self._cursor is not None and self._cursor < schema.num_keypoints:
                return self._cursor
            return 0
        n = len(self._target.keypoints)
        if self._cursor is not None and self._cursor < n:
            return self._cursor
        for i, kp in enumerate(self._target.keypoints):
            if not kp.labeled and i not in self._skipped:
                return i
        return None

    def _name(self, index: Optional[int]) -> str:
        schema = self._schema()
        if index is None:
            return ""
        if schema and index < len(schema.names):
            return f"{index + 1} {schema.names[index]}"
        return f"point {index + 1}"

    def _announce(self):
        if not self._active:
            return
        index = self.next_index()
        self.next_keypoint_changed.emit(self._target, -1 if index is None else index)
        schema = self._schema()
        if schema is None:
            self.status_message.emit(
                f"Keypoints: class '{self._class[1]}' has no keypoint schema yet - click to define one")
            return
        if self._target is None:
            if schema.has_template:
                self.status_message.emit(
                    f"Keypoints ({self._class[1]}): drag a box around the object to drop the skeleton "
                    f"(right-to-left = mirrored), or click to place {self._name(index)} point by point")
            else:
                self.status_message.emit(
                    f"Keypoints ({self._class[1]}): click to place {self._name(index)} "
                    "(Shift = occluded), or drag a box first")
        elif index is None:
            self.status_message.emit(
                "Instance complete - Enter to finish, [ ] to re-place a point, or click to start the next instance")
        else:
            done = self._target.num_labeled
            self.status_message.emit(
                f"Keypoints {done}/{len(self._target.keypoints)}: click to place {self._name(index)} "
                "(Shift = occluded, X = skip, Backspace = undo point, Enter = finish)")

    # Activation --------------------------------------------------------------

    def on_activate(self):
        self.cursor_changed.emit(Qt.CrossCursor)
        self._announce()

    def on_deactivate(self):
        self._cancel_box()
        self.next_keypoint_changed.emit(None, -1)

    def cancel(self):
        self._cancel_box()
        self.finish()

    def on_image_changing(self):
        self._cancel_box()
        self.finish()

    # Mouse -------------------------------------------------------------------

    def _image_rect(self) -> QRectF:
        return self._scene.sceneRect() if self._scene else QRectF()

    def mouse_press(self, event: QMouseEvent, scene_pos: QPointF):
        if event.button() != Qt.LeftButton:
            return
        # Dragging an existing point or box corner: the item handles it
        dot = self._scene.keypoint_dot_at(scene_pos)
        if dot is not None and dot.flags() & QGraphicsItem.ItemIsMovable:
            return
        from ..canvas.items import VertexHandle
        if any(isinstance(i, VertexHandle) for i in self._scene.items(scene_pos)):
            return
        if event.modifiers() & Qt.ControlModifier:
            self.pick_requested.emit(scene_pos)
            return
        self._pressed = True
        self._drawing_box = False
        self._press_pos = scene_pos
        self._press_view = event.position()

    def mouse_double_click(self, event: QMouseEvent, scene_pos: QPointF):
        """Quick clicks arrive as a double-click: it is just the next point."""
        self.mouse_press(event, scene_pos)

    def mouse_move(self, event: QMouseEvent, scene_pos: QPointF):
        if not self._pressed:
            return
        if not self._drawing_box:
            delta = event.position() - self._press_view
            if abs(delta.x()) + abs(delta.y()) < DRAG_THRESHOLD:
                return
            self._drawing_box = True
            self._start_preview()
        self._preview.setRect(self._box_rect(scene_pos))

    def mouse_release(self, event: QMouseEvent, scene_pos: QPointF):
        if event.button() != Qt.LeftButton or not self._pressed:
            return
        self._pressed = False
        if self._drawing_box:
            rect = self._box_rect(scene_pos)
            mirror = scene_pos.x() < self._press_pos.x()  # Dragged right-to-left
            self._cancel_box()
            self._new_instance_from_box(rect, mirror)
            return
        visibility = OCCLUDED if event.modifiers() & Qt.ShiftModifier else VISIBLE
        self._place(scene_pos, visibility)

    def _box_rect(self, end: QPointF) -> QRectF:
        rect = QRectF(self._press_pos, end).normalized()
        return rect.intersected(self._image_rect())

    def _start_preview(self):
        self._preview = QGraphicsRectItem()
        pen = QPen(QColor(self._class[2]), 2, Qt.DashLine)
        pen.setCosmetic(True)
        self._preview.setPen(pen)
        fill = QColor(self._class[2])
        fill.setAlpha(30)
        self._preview.setBrush(QBrush(fill))
        self._preview.setZValue(50)
        self._scene.addItem(self._preview)

    def _cancel_box(self):
        self._pressed = False
        self._drawing_box = False
        if self._preview is not None:
            if self._preview.scene() is not None:
                self._scene.removeItem(self._preview)
            self._preview = None

    def _new_annotation(self, schema) -> KeypointAnnotation:
        class_id, class_name, color = self._class
        return KeypointAnnotation(class_id=class_id, class_name=class_name, color=color,
                                  keypoints=[Keypoint() for _ in schema.names])

    def _new_instance_from_box(self, rect: QRectF, mirror: bool = False):
        """A drawn box: the class's skeleton template is dropped into it, or an empty instance without one."""
        schema = self._schema(self._class[0])
        if schema is None:
            self.schema_missing.emit(self._class[0])
            return
        if rect.width() < MIN_BOX or rect.height() < MIN_BOX:
            self.status_message.emit("Box too small, cancelled")
            return
        ann = self._new_annotation(schema)
        ann.x, ann.y, ann.width, ann.height = rect.x(), rect.y(), rect.width(), rect.height()
        ann.auto_box = False
        if schema.has_template:
            ann.keypoints = schema.template_keypoints(rect.x(), rect.y(), rect.width(), rect.height(), mirror)
        self.instance_created.emit(ann)  # Adds it to the image (and selects it)
        self.set_target(ann)
        if schema.has_template:
            self.status_message.emit(
                "Skeleton placed" + (" (mirrored)" if mirror else "") + ": drag the points onto the object; "
                "right-click a point to mark it occluded or delete it. Drag right-to-left to mirror.")

    def _place(self, pos: QPointF, visibility: int):
        if not self._image_rect().contains(pos):
            self.status_message.emit("Keypoints must be on the image")
            return
        index = self.next_index()
        if self._target is not None and index is None:
            self.finish()  # Complete: this click starts the next instance
            index = self.next_index()
        schema = self._schema()
        if schema is None:
            self.schema_missing.emit(self._target.class_id if self._target else self._class[0])
            return
        if index is None:
            return

        if self._target is None:
            ann = self._new_annotation(schema)
            ann.keypoints[index] = Keypoint(pos.x(), pos.y(), visibility)
            rect = self._image_rect()
            ann.fit_box(int(rect.width()), int(rect.height()))
            self.instance_created.emit(ann)  # Adds it to the image (and selects it)
            self.set_target(ann)
            self._history.append(index)
        else:
            self._history.append(index)
            self.keypoint_placed.emit(self._target, index, pos.x(), pos.y(), visibility)
        self._skipped.discard(index)
        self._cursor = None
        self._announce()

    # Keys ----------------------------------------------------------------------

    def key_press(self, event: QKeyEvent):
        key = event.key()
        if key in (Qt.Key_Escape, Qt.Key_Return, Qt.Key_Enter):
            had = self._drawing_box or self.target is not None
            self._cancel_box()
            self.finish()
            if had:
                event.accept()
        elif key == Qt.Key_X and not event.modifiers() & Qt.ControlModifier:
            index = self.next_index()
            if index is not None:
                self._skipped.add(index)
                self._cursor = None
                self._announce()
            event.accept()
        elif key in (Qt.Key_BracketLeft, Qt.Key_BracketRight):
            self._step(-1 if key == Qt.Key_BracketLeft else 1)
            event.accept()
        elif key == Qt.Key_Backspace:
            self._undo_point()
            event.accept()

    def _step(self, delta: int):
        schema = self._schema()
        count = len(self._target.keypoints) if self.target else (schema.num_keypoints if schema else 0)
        if count == 0:
            return
        current = self.next_index()
        current = 0 if current is None else current
        self._cursor = (current + delta) % count
        self._announce()

    def _undo_point(self):
        target = self.target
        while target is not None and self._history:
            index = self._history.pop()
            if index < len(target.keypoints) and target.keypoints[index].labeled:
                self.keypoint_cleared.emit(target, index)
                self._cursor = index
                self._announce()
                return
        self.status_message.emit("No keypoint to remove (Ctrl+Z undoes any step)")
