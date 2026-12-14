"""
QGraphicsView with smooth zoom/pan for the annotation canvas.
"""
from PySide6.QtWidgets import QGraphicsView, QToolButton
from PySide6.QtCore import Qt, Signal, QPointF, QRectF
from PySide6.QtGui import (
    QPainter, QWheelEvent, QMouseEvent, QKeyEvent, QTransform, QPen, QColor
)

from typing import Optional


class CanvasView(QGraphicsView):
    """
    View with smooth zoom anchored at cursor and pan support.
    """
    
    # Signals
    zoom_changed = Signal(float)  # zoom percentage
    mouse_scene_pos = Signal(float, float)  # x, y in image coords
    
    # Tool event signals
    tool_mouse_press = Signal(object, object)  # event, scene_pos
    tool_mouse_move = Signal(object, object)  # event, scene_pos
    tool_mouse_release = Signal(object, object)  # event, scene_pos
    tool_mouse_double_click = Signal(object, object)  # event, scene_pos
    tool_key_press = Signal(object)  # QKeyEvent
    
    # Image navigation (overlay arrow buttons)
    prev_image_requested = Signal()
    next_image_requested = Signal()
    
    # Zoom limits
    MIN_ZOOM = 0.1
    MAX_ZOOM = 50.0
    ZOOM_FACTOR = 1.15
    
    def __init__(self, scene, parent=None):
        super().__init__(scene, parent)
        
        self._zoom_level = 1.0
        self._panning = False
        self._pan_start = QPointF()
        self._space_held = False
        
        # Rotation preview / alignment grid (straighten mode)
        self._preview_angle: Optional[float] = None
        self._preview_frame: Optional[tuple] = None  # (w, h) of output image
        self._grid_visible = False
        self._grid_spacing = 48  # px in viewport coordinates

        # Crosshair through the cursor (helps placing box corners on object edges)
        self._crosshair = False
        self._cursor_pos: Optional[QPointF] = None
        
        # High quality rendering
        self.setRenderHints(
            QPainter.Antialiasing |
            QPainter.SmoothPixmapTransform |
            QPainter.TextAntialiasing
        )
        
        self.setTransformationAnchor(QGraphicsView.NoAnchor)
        self.setResizeAnchor(QGraphicsView.NoAnchor)
        self.setDragMode(QGraphicsView.NoDrag)
        self.setViewportUpdateMode(QGraphicsView.FullViewportUpdate)
        
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        
        self._setup_nav_buttons()

        from .minimap import MiniMap
        self.minimap = MiniMap(self)
    
    def set_crosshair_visible(self, visible: bool):
        self._crosshair = visible
        self.viewport().update()

    def leaveEvent(self, event):
        self._cursor_pos = None
        if self._crosshair:
            self.viewport().update()
        super().leaveEvent(event)
    
    @property
    def zoom_level(self) -> float:
        return self._zoom_level
    
    def zoom_to(self, factor: float, center: Optional[QPointF] = None):
        """Zoom to a specific factor, optionally centered at a point."""
        factor = max(self.MIN_ZOOM, min(self.MAX_ZOOM, factor))
        
        if center is None:
            center = self.mapToScene(self.viewport().rect().center())
        
        # Get the scene position before zoom
        old_pos = center
        
        # Calculate scale change
        scale_change = factor / self._zoom_level
        self._zoom_level = factor
        
        # Apply the new transform
        self.setTransform(self.transform().scale(scale_change, scale_change))
        
        # Get new position and adjust scroll to keep center point stationary
        new_pos = self.mapToScene(self.mapFromScene(old_pos))
        delta = new_pos - old_pos
        
        self.horizontalScrollBar().setValue(
            int(self.horizontalScrollBar().value() - delta.x())
        )
        self.verticalScrollBar().setValue(
            int(self.verticalScrollBar().value() - delta.y())
        )
        
        self.zoom_changed.emit(self._zoom_level * 100)
    
    def zoom_in(self):
        """Zoom in by standard factor."""
        self.zoom_to(self._zoom_level * self.ZOOM_FACTOR)
    
    def zoom_out(self):
        """Zoom out by standard factor."""
        self.zoom_to(self._zoom_level / self.ZOOM_FACTOR)
    
    def fit_in_view(self):
        """Fit the entire scene in the view."""
        if self.scene() and not self.scene().sceneRect().isEmpty():
            self.fitInView(self.scene().sceneRect(), Qt.KeepAspectRatio)
            # Update zoom level from current transform
            self._zoom_level = self.transform().m11()
            self.zoom_changed.emit(self._zoom_level * 100)
    
    def reset_zoom(self):
        """Reset to 100% zoom."""
        self.resetTransform()
        self._zoom_level = 1.0
        self.zoom_changed.emit(100.0)
    
    def wheelEvent(self, event: QWheelEvent):
        """Handle mouse wheel for zooming."""
        if event.modifiers() & Qt.ControlModifier:
            # Pass to scroll
            super().wheelEvent(event)
            return
        
        # Zoom at cursor position
        cursor_scene_pos = self.mapToScene(event.position().toPoint())
        
        if event.angleDelta().y() > 0:
            new_zoom = self._zoom_level * self.ZOOM_FACTOR
        else:
            new_zoom = self._zoom_level / self.ZOOM_FACTOR
        
        self.zoom_to(new_zoom, cursor_scene_pos)
    
    def mousePressEvent(self, event: QMouseEvent):
        """Handle mouse press for panning."""
        if event.button() == Qt.MiddleButton or (
            event.button() == Qt.LeftButton and self._space_held
        ):
            self._panning = True
            self._pan_start = event.position()
            self.setCursor(Qt.ClosedHandCursor)
            event.accept()
            return
        
        # Forward to tool
        scene_pos = self.mapToScene(event.position().toPoint())
        self.tool_mouse_press.emit(event, scene_pos)
        
        super().mousePressEvent(event)
    
    def mouseMoveEvent(self, event: QMouseEvent):
        """Handle mouse move for panning and position tracking."""
        scene_pos = self.mapToScene(event.position().toPoint())
        self.mouse_scene_pos.emit(scene_pos.x(), scene_pos.y())
        self._cursor_pos = event.position()
        if self._crosshair:
            self.viewport().update()
        
        if self._panning:
            delta = event.position() - self._pan_start
            self._pan_start = event.position()
            
            self.horizontalScrollBar().setValue(
                int(self.horizontalScrollBar().value() - delta.x())
            )
            self.verticalScrollBar().setValue(
                int(self.verticalScrollBar().value() - delta.y())
            )
            event.accept()
            return
        
        # Forward to tool
        self.tool_mouse_move.emit(event, scene_pos)
        
        super().mouseMoveEvent(event)
    
    def mouseReleaseEvent(self, event: QMouseEvent):
        """Handle mouse release."""
        if event.button() == Qt.MiddleButton or (
            event.button() == Qt.LeftButton and self._panning
        ):
            self._panning = False
            self.setCursor(Qt.ArrowCursor if not self._space_held else Qt.OpenHandCursor)
            event.accept()
            return
        
        # Forward to tool
        scene_pos = self.mapToScene(event.position().toPoint())
        self.tool_mouse_release.emit(event, scene_pos)
        
        super().mouseReleaseEvent(event)
    
    def mouseDoubleClickEvent(self, event: QMouseEvent):
        """Handle mouse double-click."""
        scene_pos = self.mapToScene(event.position().toPoint())
        self.tool_mouse_double_click.emit(event, scene_pos)
        super().mouseDoubleClickEvent(event)
    
    def keyPressEvent(self, event: QKeyEvent):
        """Handle key press."""
        if event.key() == Qt.Key_Space and not event.isAutoRepeat():
            self._space_held = True
            self.setCursor(Qt.OpenHandCursor)
            event.accept()
            return
        
        # Forward key events to tools
        # The tool handler may accept the event to prevent further propagation
        event.setAccepted(False)
        self.tool_key_press.emit(event)
        
        # Only propagate to base class (undo stack shortcuts etc.) if tool didn't handle it
        if not event.isAccepted():
            super().keyPressEvent(event)
    
    def keyReleaseEvent(self, event: QKeyEvent):
        """Handle key release."""
        if event.key() == Qt.Key_Space and not event.isAutoRepeat():
            self._space_held = False
            if not self._panning:
                self.setCursor(Qt.ArrowCursor)
            event.accept()
            return
        
        super().keyReleaseEvent(event)
    
    # Navigation buttons -----------------------------------------------------
    
    NAV_BUTTON_SIZE = (44, 88)
    NAV_BUTTON_MARGIN = 12
    
    def _setup_nav_buttons(self):
        """Create the previous/next arrows overlaid on the left/right edges."""
        style = (
            "QToolButton { background: rgba(0, 0, 0, 90); color: rgba(255, 255, 255, 200);"
            " border: none; border-radius: 8px; font-size: 40px; font-weight: bold; }"
            "QToolButton:hover { background: rgba(0, 0, 0, 170); color: white; }"
            "QToolButton:pressed { background: rgba(255, 255, 255, 60); }"
        )
        self._prev_button = QToolButton(self.viewport())
        self._prev_button.setText("\u2039")  # single left-pointing angle quote
        self._prev_button.setToolTip("Previous image (Left / A)")
        self._prev_button.clicked.connect(self.prev_image_requested)
        
        self._next_button = QToolButton(self.viewport())
        self._next_button.setText("\u203a")
        self._next_button.setToolTip("Next image (Right / D)")
        self._next_button.clicked.connect(self.next_image_requested)
        
        for button in (self._prev_button, self._next_button):
            button.setStyleSheet(style)
            button.setFixedSize(*self.NAV_BUTTON_SIZE)
            button.setCursor(Qt.PointingHandCursor)
            # Keep keyboard focus on the canvas so tool shortcuts keep working
            button.setFocusPolicy(Qt.NoFocus)
            button.hide()
    
    def set_navigation_state(self, has_prev: bool, has_next: bool):
        """Show only the arrows that lead somewhere."""
        self._prev_button.setVisible(has_prev)
        self._next_button.setVisible(has_next)
        self._position_nav_buttons()
    
    def _position_nav_buttons(self):
        vp = self.viewport().rect()
        w, h = self.NAV_BUTTON_SIZE
        y = vp.center().y() - h // 2
        self._prev_button.move(vp.left() + self.NAV_BUTTON_MARGIN, y)
        self._next_button.move(vp.right() - w - self.NAV_BUTTON_MARGIN, y)
    
    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._position_nav_buttons()
        self.minimap.refresh()
    
    # Rotation preview -------------------------------------------------------
    
    @property
    def is_previewing_rotation(self) -> bool:
        return self._preview_angle is not None
    
    def set_preview_rotation(self, angle: float, frame: Optional[tuple] = None):
        """
        Show the image rotated by `angle` degrees clockwise without touching
        the image data. `frame` is the (width, height) of the output image in
        image pixels; area outside it is shaded. None means no shading.
        """
        self._preview_angle = angle
        self._preview_frame = frame
        self.setTransform(QTransform().rotate(angle))
        if self.scene() and not self.scene().sceneRect().isEmpty():
            self.fitInView(self.scene().sceneRect(), Qt.KeepAspectRatio)
        self._zoom_level = self._current_scale()
        self.zoom_changed.emit(self._zoom_level * 100)
        self.viewport().update()
    
    def clear_preview_rotation(self):
        """Leave rotation preview and restore an unrotated, fitted view."""
        self._preview_angle = None
        self._preview_frame = None
        self.resetTransform()
        self.fit_in_view()
        self.viewport().update()
    
    def set_grid_visible(self, visible: bool):
        """Show/hide a screen-aligned grid that helps line things up with the axes."""
        self._grid_visible = visible
        self.viewport().update()
    
    @property
    def grid_visible(self) -> bool:
        return self._grid_visible
    
    def _current_scale(self) -> float:
        t = self.transform()
        return (t.m11() ** 2 + t.m12() ** 2) ** 0.5
    
    def drawForeground(self, painter: QPainter, rect: QRectF):
        super().drawForeground(painter, rect)
        if self._crosshair and self._cursor_pos is not None:
            painter.save()
            painter.resetTransform()
            painter.setRenderHint(QPainter.Antialiasing, False)
            vp = self.viewport().rect()
            x, y = int(self._cursor_pos.x()), int(self._cursor_pos.y())
            for color, offset in ((QColor(0, 0, 0, 120), 1), (QColor(255, 255, 255, 170), 0)):
                pen = QPen(color, 1, Qt.DashLine)
                painter.setPen(pen)
                painter.drawLine(x + offset, 0, x + offset, vp.height())
                painter.drawLine(0, y + offset, vp.width(), y + offset)
            painter.restore()
        if not (self._grid_visible or self._preview_frame):
            return
        
        painter.save()
        painter.resetTransform()  # Draw in viewport pixels
        painter.setRenderHint(QPainter.Antialiasing, False)
        vp = self.viewport().rect()
        
        if self._preview_frame and self.scene():
            # Shade everything outside the output image
            w, h = self._preview_frame
            scale = self._current_scale()
            centre = self.mapFromScene(self.scene().sceneRect().center())
            frame = QRectF(0, 0, w * scale, h * scale)
            frame.moveCenter(QPointF(centre))
            shade = QColor(0, 0, 0, 140)
            vpf = QRectF(vp)
            painter.fillRect(QRectF(vpf.left(), vpf.top(), vpf.width(), frame.top() - vpf.top()), shade)
            painter.fillRect(QRectF(vpf.left(), frame.bottom(), vpf.width(), vpf.bottom() - frame.bottom()), shade)
            painter.fillRect(QRectF(vpf.left(), frame.top(), frame.left() - vpf.left(), frame.height()), shade)
            painter.fillRect(QRectF(frame.right(), frame.top(), vpf.right() - frame.right(), frame.height()), shade)
            painter.setPen(QPen(QColor(255, 255, 255, 220), 1))
            painter.drawRect(frame)
        
        if self._grid_visible:
            step = self._grid_spacing
            cx, cy = vp.center().x(), vp.center().y()
            # Dark outline under light line so the grid is visible on any image
            for color, offset in ((QColor(0, 0, 0, 90), 1), (QColor(255, 255, 255, 110), 0)):
                painter.setPen(QPen(color, 1))
                x = cx % step
                while x < vp.width():
                    painter.drawLine(int(x) + offset, 0, int(x) + offset, vp.height())
                    x += step
                y = cy % step
                while y < vp.height():
                    painter.drawLine(0, int(y) + offset, vp.width(), int(y) + offset)
                    y += step
            # Emphasize centre axes
            painter.setPen(QPen(QColor(255, 210, 0, 200), 1))
            painter.drawLine(cx, 0, cx, vp.height())
            painter.drawLine(0, cy, vp.width(), cy)
        
        painter.restore()
    
    def map_to_image(self, view_pos: QPointF) -> QPointF:
        """Map view coordinates to image (scene) coordinates."""
        return self.mapToScene(view_pos.toPoint())
