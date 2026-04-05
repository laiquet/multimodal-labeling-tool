"""
SAM-powered smart polygon tool.
"""
from PySide6.QtCore import Qt, QPointF, Signal, QTimer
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
    SAM-powered polygon creation tool.
    
    Inputs:
    - Left click: positive point
    - Right click or Alt+click: negative point  
    - Shift+drag: box prompt
    
    Workflow:
    1. User adds positive/negative clicks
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
    
    def __init__(self, parent=None):
        super().__init__(ToolType.SMART_POLYGON, parent)
        
        # Prompt state
        self._positive_points: List[Tuple[float, float]] = []
        self._negative_points: List[Tuple[float, float]] = []
        self._box: Optional[Tuple[float, float, float, float]] = None
        
        # Visual markers
        self._point_markers: List[QGraphicsEllipseItem] = []
        self._box_item: Optional[QGraphicsRectItem] = None
        self._mask_preview: Optional[QGraphicsPathItem] = None
        
        # Box drawing state
        self._drawing_box = False
        self._box_start = QPointF()
        
        # Mask candidates
        self._candidates: List[List[Tuple[float, float]]] = []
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
            "Smart Polygon: Left=positive, Right=negative, Shift+drag=box, Tab=cycle, Enter=accept"
        )
    
    def on_deactivate(self):
        # Auto-accept current candidate if there's one selected
        if self._candidates:
            print("[SAM] Auto-accepting current candidate on tool switch")
            self._accept_current()
        else:
            self._cancel()
        self._debounce_timer.stop()
    
    def on_image_changing(self):
        """Auto-accept current candidate before image switch."""
        if self._candidates:
            print("[SAM] Auto-accepting current candidate on image switch")
            self._accept_current()
        else:
            self._cancel()
        self._debounce_timer.stop()
    
    def mouse_press(self, event: QMouseEvent, scene_pos: QPointF):
        x, y = scene_pos.x(), scene_pos.y()
        
        # Box prompt with Shift+Left
        if event.button() == Qt.LeftButton and event.modifiers() & Qt.ShiftModifier:
            self._drawing_box = True
            self._box_start = scene_pos
            return
        
        # Positive point - auto-accept previous candidate if exists
        if event.button() == Qt.LeftButton:
            # Auto-accept current candidate if we have one (enables rapid successive annotation)
            if self._candidates:
                print("[SAM] Auto-accepting previous candidate on new click")
                self._accept_current()
            
            # Now add the new point for the next object
            self._positive_points.append((x, y))
            self._add_point_marker(x, y, positive=True)
            self._schedule_inference()
        
        # Negative point (adds to current prompts for refining the same object)
        elif event.button() == Qt.RightButton:
            self._negative_points.append((x, y))
            self._add_point_marker(x, y, positive=False)
            self._schedule_inference()
    
    def mouse_move(self, event: QMouseEvent, scene_pos: QPointF):
        if self._drawing_box:
            self._update_box_preview(scene_pos)
    
    def mouse_release(self, event: QMouseEvent, scene_pos: QPointF):
        if self._drawing_box and event.button() == Qt.LeftButton:
            self._drawing_box = False
            self._finalize_box(scene_pos)
            self._schedule_inference()
    
    def key_press(self, event: QKeyEvent):
        if event.key() == Qt.Key_Tab:
            self._cycle_candidate()
        
        elif event.key() == Qt.Key_Return or event.key() == Qt.Key_Enter:
            self._accept_current()
        
        elif event.key() == Qt.Key_Backspace:
            self._remove_last_point()
        
        elif event.key() == Qt.Key_Escape:
            self._cancel()
            self.status_message.emit("Smart polygon cancelled")
    
    def cancel(self):
        self._cancel()
    
    def get_current_session(self) -> int:
        """Get current session ID for tracking stale results."""
        return self._inference_request_counter
    
    def set_mask_candidates(self, candidates: List[List[Tuple[float, float]]], session_id: int = -1):
        """Set mask candidates from SAM inference.
        
        Args:
            candidates: List of polygon point lists
            session_id: Session ID when inference was requested. If -1, always accept.
                        If provided, only accept if matches current session.
        """
        # Ignore stale results from previous sessions
        if session_id != -1 and session_id != self._inference_request_counter:
            print(f"[SAM] Ignoring stale result from session {session_id}, current is {self._inference_request_counter}")
            return
        
        self._candidates = candidates
        self._current_candidate_idx = 0
        if candidates:
            self._show_candidate(0)
            self.status_message.emit(
                f"SAM: {len(candidates)} candidates - Tab to cycle, Enter to accept"
            )
    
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
    
    def _update_box_preview(self, current_pos: QPointF):
        """Update box preview during drag."""
        x1, y1 = self._box_start.x(), self._box_start.y()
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
        x1, y1 = self._box_start.x(), self._box_start.y()
        x2, y2 = end_pos.x(), end_pos.y()
        
        x = min(x1, x2)
        y = min(y1, y2)
        w = abs(x2 - x1)
        h = abs(y2 - y1)
        
        if w > 5 and h > 5:  # Minimum box size
            self._box = (x, y, w, h)
    
    def _schedule_inference(self):
        """Schedule debounced inference."""
        self._debounce_timer.start(self.DEBOUNCE_MS)
    
    def _trigger_inference(self):
        """Trigger SAM inference with current prompts."""
        if not self._positive_points and not self._box:
            return
        
        prompt = SamPrompt(
            positive_points=self._positive_points.copy(),
            negative_points=self._negative_points.copy(),
            box=self._box
        )
        self.inference_requested.emit(prompt)
        self.status_message.emit("SAM: Running inference...")
    
    def _show_candidate(self, index: int):
        """Show a candidate polygon preview."""
        if not self._candidates or index >= len(self._candidates):
            return
        
        from PySide6.QtGui import QPainterPath
        
        points = self._candidates[index]
        if len(points) < 3:
            return
        
        # Remove old preview
        if self._mask_preview:
            self._scene.removeItem(self._mask_preview)
        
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
    
    def _cycle_candidate(self):
        """Cycle through mask candidates."""
        if not self._candidates:
            return
        
        self._current_candidate_idx = (self._current_candidate_idx + 1) % len(self._candidates)
        self._show_candidate(self._current_candidate_idx)
        self.status_message.emit(
            f"SAM: Candidate {self._current_candidate_idx + 1}/{len(self._candidates)}"
        )
    
    def _accept_current(self):
        """Accept the current candidate as a polygon."""
        if not self._candidates:
            self.status_message.emit("No mask to accept")
            return
        
        points = self._candidates[self._current_candidate_idx]
        if len(points) < 3:
            self.status_message.emit("Invalid polygon")
            return
        
        annotation = PolygonAnnotation(
            class_id=self._class_id,
            class_name=self._class_name,
            color=self._color,
            source=AnnotationSource.SAM,
            points=points
        )
        
        print(f"[SAM] Creating polygon with {len(points)} points, emitting polygon_created signal")
        self.polygon_created.emit(annotation)
        self._reset_state()
        self.status_message.emit("Smart polygon created! Add new points to start again")
    
    def _remove_last_point(self):
        """Remove the last added point."""
        if self._positive_points:
            self._positive_points.pop()
        elif self._negative_points:
            self._negative_points.pop()
        
        if self._point_markers:
            marker = self._point_markers.pop()
            self._scene.removeItem(marker)
        
        self._schedule_inference()
    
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
        self._candidates.clear()
        self._current_candidate_idx = 0
        self._drawing_box = False
        
        # Clear visuals - check isValid to avoid RuntimeError on already-deleted C++ objects
        for marker in self._point_markers:
            if isValid(marker):
                self._scene.removeItem(marker)
        self._point_markers.clear()
        
        if self._box_item and isValid(self._box_item):
            self._scene.removeItem(self._box_item)
        self._box_item = None
        
        if self._mask_preview and isValid(self._mask_preview):
            self._scene.removeItem(self._mask_preview)
        self._mask_preview = None
