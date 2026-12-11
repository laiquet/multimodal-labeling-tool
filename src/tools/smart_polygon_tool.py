"""
SAM-powered smart polygon tool.
"""
from PySide6.QtCore import Qt, QPointF, Signal, QTimer
import logging
log = logging.getLogger(__name__)
from PySide6.QtGui import QMouseEvent, QKeyEvent, QPen, QColor, QBrush
from PySide6.QtWidgets import QGraphicsEllipseItem, QGraphicsRectItem, QGraphicsPathItem
from shiboken6 import isValid

from typing import List, Tuple, Optional
from dataclasses import dataclass

from .base_tool import BaseTool, ToolType
from ..models import PolygonAnnotation, AnnotationSource


@dataclass
class SamPrompt:
    """Container for SAM prompt data."""
    positive_points: List[Tuple[float, float]]
    negative_points: List[Tuple[float, float]]
    box: Optional[Tuple[float, float, float, float]] = None  # x, y, w, h


class SmartPolygonTool(BaseTool):
    """
    SAM-powered polygon creation tool (used for both SAM 2 and SAM 3).

    Inputs:
    - Left drag: box prompt (starts a new object)
    - Left click: positive point (starts a new object, or refines one that has a box)
    - Shift+click: positive point that always refines the current object
    - Right click: negative point
    - Backspace: undo the last prompt

    Workflow:
    1. User draws a box and/or adds positive/negative clicks
    2. Tool debounces and triggers SAM inference
    3. Preview mask candidates (Tab to cycle)
    4. Enter to accept, Esc to cancel
    """

    # Signals
    polygon_created = Signal(object)  # PolygonAnnotation
    inference_requested = Signal(object)  # SamPrompt

    # Constants
    DEBOUNCE_MS = 150
    POINT_RADIUS = 6
    DRAG_THRESHOLD_PX = 6  # Screen pixels before a press becomes a box drag
    MIN_BOX_SIZE = 5  # Image pixels

    def __init__(self, parent=None, tool_type: ToolType = ToolType.SMART_POLYGON, label: str = "SAM"):
        super().__init__(tool_type, parent)
        self._label = label  # Prefix for status messages

        # Prompt state
        self._positive_points: List[Tuple[float, float]] = []
        self._negative_points: List[Tuple[float, float]] = []
        self._box: Optional[Tuple[float, float, float, float]] = None
        self._prompt_history: List[str] = []  # "pos" / "neg" / "box", for Backspace

        # Visual markers
        self._point_markers: List[QGraphicsEllipseItem] = []
        self._box_item: Optional[QGraphicsRectItem] = None
        self._mask_preview: Optional[QGraphicsPathItem] = None

        # Press/drag state: a left press becomes a click or a box once we see the motion
        self._left_pressed = False
        self._drawing_box = False
        self._press_scene_pos = QPointF()
        self._press_view_pos = QPointF()

        # Mask candidates
        self._candidates: List[List[Tuple[float, float]]] = []
        self._candidate_pixel_areas: List[int] = []  # Mask pixel count per candidate
        self._current_candidate_idx = 0

        # Debounce timer - must have parent to prevent GC issues on Windows
        self._debounce_timer = QTimer(self)
        self._debounce_timer.setSingleShot(True)
        self._debounce_timer.timeout.connect(self._trigger_inference)

        # Inference request tracking to filter out stale results
        self._inference_request_counter = 0
        self._last_accepted_request = 0

        # Class info
        self._class_id = 0
        self._class_name = "object"
        self._color = "#4ECDC4"

    def set_class(self, class_id: int, class_name: str, color: str):
        """Set the class for new polygons."""
        self._class_id = class_id
        self._class_name = class_name
        self._color = color

    def on_activate(self):
        self.cursor_changed.emit(Qt.CrossCursor)
        self.status_message.emit(
            f"{self._label}: Drag=box, Left=positive, Right=negative, Shift+click=refine, "
            "Tab=cycle, Enter=accept, Backspace=undo prompt"
        )

    def on_deactivate(self):
        # Auto-accept current candidate if there's one selected
        if self._candidates:
            log.debug(f"[{self._label}] Auto-accepting current candidate on tool switch")
            self._accept_current()
        else:
            self._cancel()
        self._debounce_timer.stop()

    def on_image_changing(self):
        """Auto-accept current candidate before image switch."""
        if self._candidates:
            log.debug(f"[{self._label}] Auto-accepting current candidate on image switch")
            self._accept_current()
        else:
            self._cancel()
        self._debounce_timer.stop()

    def mouse_press(self, event: QMouseEvent, scene_pos: QPointF):
        if event.button() == Qt.LeftButton:
            # Decide on release (click) or on motion (box drag)
            self._left_pressed = True
            self._drawing_box = False
            self._press_scene_pos = scene_pos
            self._press_view_pos = event.position()

        # Negative point (adds to current prompts for refining the same object)
        elif event.button() == Qt.RightButton:
            x, y = scene_pos.x(), scene_pos.y()
            self._negative_points.append((x, y))
            self._prompt_history.append("neg")
            self._add_point_marker(x, y, positive=False)
            self._schedule_inference()

    def mouse_move(self, event: QMouseEvent, scene_pos: QPointF):
        if not self._left_pressed:
            return

        if not self._drawing_box:
            moved = (event.position() - self._press_view_pos).manhattanLength()
            if moved < self.DRAG_THRESHOLD_PX:
                return
            self._start_box()

        self._update_box_preview(scene_pos)

    def mouse_release(self, event: QMouseEvent, scene_pos: QPointF):
        if event.button() != Qt.LeftButton or not self._left_pressed:
            return
        self._left_pressed = False

        if self._drawing_box:
            self._drawing_box = False
            self._finalize_box(scene_pos)
        else:
            refine = bool(event.modifiers() & Qt.ShiftModifier)
            self._add_positive_point(self._press_scene_pos, refine)

    def key_press(self, event: QKeyEvent):
        if event.key() == Qt.Key_Tab:
            self._cycle_candidate()

        elif event.key() == Qt.Key_Return or event.key() == Qt.Key_Enter:
            self._accept_current()

        elif event.key() == Qt.Key_Backspace:
            self._remove_last_prompt()

        elif event.key() == Qt.Key_Escape:
            self._cancel()
            self.status_message.emit(f"{self._label}: cancelled")

    def cancel(self):
        self._cancel()

    def get_current_session(self) -> int:
        """Get current session ID for tracking stale results."""
        return self._inference_request_counter

    def set_mask_candidates(self, candidates: List[List[Tuple[float, float]]], session_id: int = -1,
                            pixel_areas: Optional[List[int]] = None):
        """Set mask candidates from SAM inference.

        Args:
            candidates: List of polygon point lists
            session_id: Session ID when inference was requested. If -1, always accept.
                        If provided, only accept if matches current session.
            pixel_areas: Mask pixel count for each candidate, if known
        """
        # Ignore stale results from previous sessions
        if session_id != -1 and session_id != self._inference_request_counter:
            log.debug(f"[{self._label}] Ignoring stale result from session {session_id}, current is {self._inference_request_counter}")
            return

        # Prompts were all removed while inference was running
        if not self._has_prompts():
            return

        self._candidates = candidates
        self._candidate_pixel_areas = list(pixel_areas or [])
        self._current_candidate_idx = 0
        if candidates:
            self._show_candidate(0)
            self.status_message.emit(
                f"{self._label}: {len(candidates)} candidates - Tab to cycle, Enter to accept"
            )

    def _has_prompts(self) -> bool:
        return bool(self._positive_points or self._negative_points or self._box)

    def _add_positive_point(self, scene_pos: QPointF, refine: bool):
        """Add a positive point, starting a new object unless refining the current one."""
        # A box marks the object being worked on, so clicks refine it.
        # Otherwise a plain click auto-accepts the previous result
        # (enables rapid successive annotation).
        if self._candidates and not refine and self._box is None:
            log.debug(f"[{self._label}] Auto-accepting previous candidate on new click")
            self._accept_current()

        x, y = scene_pos.x(), scene_pos.y()
        self._positive_points.append((x, y))
        self._prompt_history.append("pos")
        self._add_point_marker(x, y, positive=True)
        self._schedule_inference()

    def _add_point_marker(self, x: float, y: float, positive: bool):
        """Add visual marker for a prompt point."""
        r = self.POINT_RADIUS
        marker = QGraphicsEllipseItem(-r, -r, r * 2, r * 2)
        marker.setPos(x, y)

        color = QColor("#00FF00") if positive else QColor("#FF0000")
        marker.setPen(QPen(Qt.white, 2))
        marker.setBrush(QBrush(color))
        marker.setZValue(60)

        self._scene.addItem(marker)
        self._point_markers.append(marker)

    def _start_box(self):
        """A left press turned into a drag: begin a box prompt."""
        # A new box means a new object once the current one has a result
        if self._candidates:
            log.debug(f"[{self._label}] Auto-accepting previous candidate on new box")
            self._accept_current()
        elif self._box is not None:
            self._remove_box()
        # Accepting resets the tool state, but this press is still in progress
        self._left_pressed = True
        self._drawing_box = True

    def _update_box_preview(self, current_pos: QPointF):
        """Update box preview during drag."""
        x1, y1 = self._press_scene_pos.x(), self._press_scene_pos.y()
        x2, y2 = current_pos.x(), current_pos.y()

        x = min(x1, x2)
        y = min(y1, y2)
        w = abs(x2 - x1)
        h = abs(y2 - y1)

        if self._box_item is None:
            self._box_item = QGraphicsRectItem()
            pen = QPen(QColor("#FFD700"), 2, Qt.DashLine)
            pen.setCosmetic(True)
            self._box_item.setPen(pen)
            self._box_item.setBrush(QBrush(QColor(255, 215, 0, 30)))
            self._box_item.setZValue(55)
            self._scene.addItem(self._box_item)

        self._box_item.setRect(x, y, w, h)

    def _finalize_box(self, end_pos: QPointF):
        """Finalize box prompt."""
        x1, y1 = self._press_scene_pos.x(), self._press_scene_pos.y()
        x2, y2 = end_pos.x(), end_pos.y()

        x = min(x1, x2)
        y = min(y1, y2)
        w = abs(x2 - x1)
        h = abs(y2 - y1)

        if w <= self.MIN_BOX_SIZE or h <= self.MIN_BOX_SIZE:
            self._remove_box()
            self.status_message.emit(f"{self._label}: box too small")
            return

        self._box = (x, y, w, h)
        self._prompt_history.append("box")
        # Solid outline once the box is a committed prompt
        pen = QPen(QColor("#FFD700"), 2, Qt.SolidLine)
        pen.setCosmetic(True)
        self._box_item.setPen(pen)
        self._schedule_inference()

    def _remove_box(self):
        """Remove the box prompt and its visual."""
        self._box = None
        if "box" in self._prompt_history:
            self._prompt_history.remove("box")
        if self._box_item and isValid(self._box_item):
            self._scene.removeItem(self._box_item)
        self._box_item = None

    def _schedule_inference(self):
        """Schedule debounced inference."""
        self._debounce_timer.start(self.DEBOUNCE_MS)

    def _trigger_inference(self):
        """Trigger SAM inference with current prompts."""
        # Negative points alone don't describe an object
        if not self._positive_points and not self._box:
            return

        prompt = SamPrompt(
            positive_points=self._positive_points.copy(),
            negative_points=self._negative_points.copy(),
            box=self._box
        )
        self.inference_requested.emit(prompt)
        self.status_message.emit(f"{self._label}: Running inference...")

    def _show_candidate(self, index: int):
        """Show a candidate polygon preview."""
        if not self._candidates or index >= len(self._candidates):
            return

        from PySide6.QtGui import QPainterPath

        points = self._candidates[index]
        if len(points) < 3:
            return

        self._clear_preview()

        # Create path
        path = QPainterPath()
        path.moveTo(points[0][0], points[0][1])
        for x, y in points[1:]:
            path.lineTo(x, y)
        path.closeSubpath()

        self._mask_preview = QGraphicsPathItem(path)
        pen = QPen(QColor(self._color), 3)
        pen.setCosmetic(True)
        self._mask_preview.setPen(pen)

        fill = QColor(self._color)
        fill.setAlpha(100)
        self._mask_preview.setBrush(QBrush(fill))
        self._mask_preview.setZValue(40)

        self._scene.addItem(self._mask_preview)

    def _clear_preview(self):
        if self._mask_preview and isValid(self._mask_preview):
            self._scene.removeItem(self._mask_preview)
        self._mask_preview = None

    def _cycle_candidate(self):
        """Cycle through mask candidates."""
        if not self._candidates:
            return

        self._current_candidate_idx = (self._current_candidate_idx + 1) % len(self._candidates)
        self._show_candidate(self._current_candidate_idx)
        self.status_message.emit(
            f"{self._label}: Candidate {self._current_candidate_idx + 1}/{len(self._candidates)}"
        )

    def _accept_current(self):
        """Accept the current candidate as a polygon."""
        if not self._candidates:
            self.status_message.emit("No mask to accept")
            return

        idx = self._current_candidate_idx
        points = self._candidates[idx]
        if len(points) < 3:
            self.status_message.emit("Invalid polygon")
            return

        has_area = len(self._candidate_pixel_areas) == len(self._candidates)
        annotation = PolygonAnnotation(
            class_id=self._class_id,
            class_name=self._class_name,
            color=self._color,
            source=AnnotationSource.SAM,
            points=points,
            mask_area=self._candidate_pixel_areas[idx] if has_area else None,
        )

        log.debug(f"[{self._label}] Creating polygon with {len(points)} points, emitting polygon_created signal")
        self.polygon_created.emit(annotation)
        self._reset_state()
        self.status_message.emit(f"{self._label}: polygon created! Draw a box or click to start again")

    def _remove_last_prompt(self):
        """Remove the most recently added prompt (point or box)."""
        if not self._prompt_history:
            return

        kind = self._prompt_history.pop()
        if kind == "box":
            self._remove_box()
        else:
            points = self._positive_points if kind == "pos" else self._negative_points
            if points:
                points.pop()
            # Markers are added in the same order as point prompts
            if self._point_markers:
                marker = self._point_markers.pop()
                if isValid(marker):
                    self._scene.removeItem(marker)

        if self._positive_points or self._box:
            self._schedule_inference()
        else:
            # Nothing left that describes an object: drop the stale preview
            self._inference_request_counter += 1
            self._debounce_timer.stop()
            self._candidates.clear()
            self._candidate_pixel_areas.clear()
            self._current_candidate_idx = 0
            self._clear_preview()

    def _cancel(self):
        """Cancel and reset state."""
        self._reset_state()

    def _reset_state(self):
        """Reset all state."""
        # Increment session counter to invalidate in-flight inference results
        self._inference_request_counter += 1

        # Stop any pending debounce timer
        self._debounce_timer.stop()

        self._positive_points.clear()
        self._negative_points.clear()
        self._box = None
        self._prompt_history.clear()
        self._candidates.clear()
        self._candidate_pixel_areas.clear()
        self._current_candidate_idx = 0
        self._left_pressed = False
        self._drawing_box = False

        # Clear visuals - check isValid to avoid RuntimeError on already-deleted C++ objects
        for marker in self._point_markers:
            if isValid(marker):
                self._scene.removeItem(marker)
        self._point_markers.clear()

        if self._box_item and isValid(self._box_item):
            self._scene.removeItem(self._box_item)
        self._box_item = None

        self._clear_preview()
