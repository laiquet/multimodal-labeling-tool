"""
QGraphicsScene for the annotation canvas.
"""
from PySide6.QtWidgets import QGraphicsScene
from PySide6.QtCore import Qt, Signal, QPointF, QPoint
from PySide6.QtGui import QPixmap, QImage, QImageReader, QColor, QTransform, QFont

from typing import Callable, Dict, Optional, List, Tuple

from .items import PolygonItem, PointItem, VertexHandle, BBoxItem, OBBItem, KeypointItem, KeypointDot
from ..models import (
    PolygonAnnotation, BBoxAnnotation, OBBAnnotation, KeypointAnnotation, PolylineAnnotation, PointAnnotation,
)


def _read_oriented_qimage(path: str) -> QImage:
    reader = QImageReader(path)
    reader.setAutoTransform(True)
    return reader.read()


_HIGH_DEPTH_FORMATS = {
    QImage.Format_Grayscale16, QImage.Format_RGBA64, QImage.Format_RGBX64,
    QImage.Format_RGBA64_Premultiplied,
}


def load_oriented_pixmap(path: str) -> QPixmap:
    """
    Load an image the way it is meant to be displayed: with its EXIF
    orientation applied, like OpenCV, SAM and Ultralytics read it. (A plain
    QPixmap(path) ignores the tag, so phone photos would come out turned.)
    Null pixmap on failure.
    """
    reader = QImageReader(path)
    reader.setAutoTransform(True)
    image = reader.read()
    return QPixmap.fromImage(image) if not image.isNull() else QPixmap()


class CanvasScene(QGraphicsScene):
    """
    Scene for displaying image and annotation overlays.
    Coordinates: scene coords == image pixel coords.
    """
    
    # Signals
    annotation_selected = Signal(str)  # annotation_id
    annotation_deselected = Signal()
    vertex_moved = Signal(str, int, float, float)  # ann_id, vertex_idx, x, y
    vertex_drag_started = Signal(str)  # ann_id (before the first move)
    vertex_drag_finished = Signal(str)  # ann_id
    annotation_hovered = Signal(str)  # annotation_id
    keypoint_moved = Signal(str, int, float, float)  # ann_id, keypoint index, x, y
    keypoint_clicked = Signal(str, int)  # ann_id, keypoint index
    keypoint_context_requested = Signal(str, int, object)  # ann_id, keypoint index, screen QPoint

    def __init__(self, parent=None):
        super().__init__(parent)

        self._image_item = None
        self._image_width = 0
        self._image_height = 0

        # Display adjustments (view only; see display_adjust.py)
        from .display_adjust import DisplaySettings
        self._display = DisplaySettings()
        self._image_path = ""
        self._base_pixmap: Optional[QPixmap] = None   # As read, 8-bit
        self._source_array = None                      # Raw pixels, loaded when adjustments need them
        self._high_depth = False
        self._onion_item = None

        # Maps annotation_id -> graphics item
        self._polygon_items: Dict[str, PolygonItem] = {}
        self._bbox_items: Dict[str, BBoxItem] = {}
        self._obb_items: Dict[str, OBBItem] = {}
        self._keypoint_items: Dict[str, KeypointItem] = {}
        self._vertex_handles: Dict[str, List[VertexHandle]] = {}

        self._selected_annotation_id: Optional[str] = None
        self._show_vertices = True
        self._show_keypoint_names = False
        # class_id -> KeypointSchema (names, skeleton); set by the main window
        self._schema_provider: Callable = lambda class_id: None

        self.setBackgroundBrush(QColor("#2D2D2D"))

    def set_schema_provider(self, provider: Callable):
        """provider(class_id) -> KeypointSchema or None, for keypoint names and skeleton lines."""
        self._schema_provider = provider
    
    def load_image(self, image_path: str) -> bool:
        """Load and display an image (EXIF orientation applied, display adjustments on top)."""
        qimage = _read_oriented_qimage(image_path)
        if qimage.isNull():
            return False
        
        self.clear_all()
        self._image_path = image_path
        self._high_depth = qimage.format() in _HIGH_DEPTH_FORMATS
        self._base_pixmap = QPixmap.fromImage(qimage)
        self._source_array = None
        
        self._image_item = self.addPixmap(self._base_pixmap)
        self._image_item.setZValue(-100)
        self._image_item.setTransformationMode(Qt.SmoothTransformation)
        self._image_width = qimage.width()
        self._image_height = qimage.height()
        
        self.setSceneRect(0, 0, self._image_width, self._image_height)
        if self._high_depth or not self._display.is_identity:
            self._render_display()
        return True

    # -- display adjustments ---------------------------------------------
    @property
    def display_settings(self):
        return self._display

    @property
    def is_high_depth(self) -> bool:
        return self._high_depth

    def source_array(self):
        """Raw pixels of the current image (any bit depth, EXIF-oriented), or None."""
        if self._source_array is None and self._image_path:
            import cv2
            from ..io.image_io import imread
            self._source_array = imread(self._image_path, cv2.IMREAD_UNCHANGED)
        return self._source_array

    def set_display_settings(self, settings):
        """Change what the canvas shows (never the file). Re-renders the current image."""
        self._display = settings
        if self._image_item is not None:
            self._render_display()

    def _render_display(self):
        if self._image_item is None:
            return
        if self._display.is_identity and not self._high_depth:
            self._image_item.setPixmap(self._base_pixmap)
            return
        array = self.source_array()
        if array is None:
            self._image_item.setPixmap(self._base_pixmap)
            return
        from .display_adjust import apply, to_qimage
        shown = apply(array, self._display)
        self._image_item.setPixmap(QPixmap.fromImage(to_qimage(shown)))

    # -- onion skin --------------------------------------------------------
    def set_onion_image(self, image_path: Optional[str], opacity: float = 0.35):
        """Show another image (e.g. the previous one) faintly over the current one; None hides it."""
        if self._onion_item is not None:
            self.removeItem(self._onion_item)
            self._onion_item = None
        if not image_path or self._image_item is None:
            return
        pixmap = load_oriented_pixmap(image_path)
        if pixmap.isNull():
            return
        if (pixmap.width(), pixmap.height()) != (self._image_width, self._image_height):
            pixmap = pixmap.scaled(self._image_width, self._image_height,
                                   Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
        self._onion_item = self.addPixmap(pixmap)
        self._onion_item.setZValue(-99)
        self._onion_item.setOpacity(max(0.0, min(1.0, opacity)))
        self._onion_item.setAcceptedMouseButtons(Qt.NoButton)
    
    def show_unavailable_image(self, image_path: str, reason: str):
        """Replace everything with a message: the image could not be loaded."""
        self.clear_all()
        self._image_width = self._image_height = 0
        text = self.addText(f"Image not available ({reason}):\n{image_path}\n\n"
                            "Its annotations are kept but not shown.", QFont("Segoe UI", 12))
        text.setDefaultTextColor(QColor("#E0E0E0"))
        rect = text.boundingRect()
        self.setSceneRect(rect.adjusted(-40, -40, 40, 40))

    def load_image_from_array(self, image_array, width: int, height: int):
        """Load image from numpy array (for SAM integration)."""
        # Assumes RGB format
        image = QImage(image_array.data, width, height, 
                       width * 3, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(image)
        
        self.clear_all()
        self._image_item = self.addPixmap(pixmap)
        self._image_item.setZValue(-100)
        self._image_width = width
        self._image_height = height
        self.setSceneRect(0, 0, width, height)
    
    def clear_all(self):
        """Clear all items from scene."""
        self.clear()
        self._image_item = None
        self._onion_item = None
        self._image_path = ""
        self._base_pixmap = None
        self._source_array = None
        self._high_depth = False
        self._polygon_items.clear()
        self._bbox_items.clear()
        self._obb_items.clear()
        self._keypoint_items.clear()
        self._vertex_handles.clear()
        self._selected_annotation_id = None

    def clear_annotations(self):
        """Clear only annotation items, keep image."""
        for item in list(self._polygon_items.values()):
            self.removeItem(item)
        for item in list(self._bbox_items.values()):
            self.removeItem(item)
        for item in list(self._obb_items.values()):
            self.removeItem(item)
        for item in list(self._keypoint_items.values()):
            self.removeItem(item)
        for handles in list(self._vertex_handles.values()):
            for h in handles:
                self.removeItem(h)

        self._polygon_items.clear()
        self._bbox_items.clear()
        self._obb_items.clear()
        self._keypoint_items.clear()
        self._vertex_handles.clear()
        self._selected_annotation_id = None
    
    @property
    def image_size(self) -> Tuple[int, int]:
        return (self._image_width, self._image_height)
    
    def add_polygon(self, annotation: PolygonAnnotation):
        """Add a polygon annotation to the scene."""
        if annotation.id in self._polygon_items:
            self.remove_polygon(annotation.id)
        
        # Check if annotation is proposed (for dashed style)
        is_proposed = getattr(annotation, 'is_proposed', False)
        
        if isinstance(annotation, PointAnnotation):
            item = PointItem(annotation.id, annotation.x, annotation.y, annotation.color, proposed=is_proposed)
        else:  # Polygons (with holes) and open polylines
            item = PolygonItem(
                annotation.id,
                annotation.points,
                annotation.color,
                proposed=is_proposed,
                holes=getattr(annotation, "holes", None),
                closed=not isinstance(annotation, PolylineAnnotation),
            )
        item.set_locked(annotation.locked)
        item.set_visible_state(annotation.visible)
        self.addItem(item)
        self._polygon_items[annotation.id] = item
        
        if annotation.id == self._selected_annotation_id:
            self._show_vertex_handles(annotation)
    
    def remove_polygon(self, annotation_id: str):
        """Remove a polygon from the scene."""
        if annotation_id in self._polygon_items:
            self.removeItem(self._polygon_items[annotation_id])
            del self._polygon_items[annotation_id]
        self._hide_vertex_handles(annotation_id)
    
    def update_polygon(self, annotation: PolygonAnnotation):
        """Update an existing polygon."""
        if annotation.id in self._polygon_items:
            item = self._polygon_items[annotation.id]
            item.set_points(annotation.outline(), getattr(annotation, "holes", None))
            item.set_color(annotation.color)
            item.set_locked(annotation.locked)
            item.set_visible_state(annotation.visible)
            
            if annotation.id == self._selected_annotation_id:
                self._update_vertex_handles(annotation)
    
    def add_bbox(self, annotation: BBoxAnnotation):
        """Add a bounding box annotation to the scene."""
        if isinstance(annotation, KeypointAnnotation):
            self.add_keypoints(annotation)
            return
        if annotation.id in self._bbox_items:
            self.remove_bbox(annotation.id)
        
        item = BBoxItem(
            annotation.id,
            annotation.x, annotation.y,
            annotation.width, annotation.height,
            annotation.color
        )
        item.set_locked(annotation.locked)
        item.set_visible_state(annotation.visible)
        self.addItem(item)
        self._bbox_items[annotation.id] = item
        
        if annotation.id == self._selected_annotation_id:
            self._show_vertex_handles(annotation)
    
    def remove_bbox(self, annotation_id: str):
        """Remove a bounding box (or keypoint instance) from the scene."""
        if annotation_id in self._bbox_items:
            self.removeItem(self._bbox_items[annotation_id])
            del self._bbox_items[annotation_id]
        if annotation_id in self._keypoint_items:
            self.removeItem(self._keypoint_items.pop(annotation_id))
        self._hide_vertex_handles(annotation_id)

    def update_bbox(self, annotation: BBoxAnnotation):
        """Update an existing bounding box."""
        if isinstance(annotation, KeypointAnnotation):
            self.update_keypoints(annotation)
            return
        if annotation.id in self._bbox_items:
            item = self._bbox_items[annotation.id]
            item.set_rect_coords(annotation.x, annotation.y, 
                                annotation.width, annotation.height)
            item.set_color(annotation.color)
            item.set_locked(annotation.locked)
            item.set_visible_state(annotation.visible)
            
            if annotation.id == self._selected_annotation_id:
                self._update_vertex_handles(annotation)
    
    def add_obb(self, annotation: OBBAnnotation):
        """Add an oriented bounding box annotation to the scene."""
        if annotation.id in self._obb_items:
            self.remove_obb(annotation.id)
        
        item = OBBItem(
            annotation.id,
            annotation.points,
            annotation.color
        )
        item.set_locked(annotation.locked)
        item.set_visible_state(annotation.visible)
        self.addItem(item)
        self._obb_items[annotation.id] = item
        
        if annotation.id == self._selected_annotation_id:
            self._show_vertex_handles(annotation)
    
    def remove_obb(self, annotation_id: str):
        """Remove an oriented bounding box from the scene."""
        if annotation_id in self._obb_items:
            self.removeItem(self._obb_items[annotation_id])
            del self._obb_items[annotation_id]
        self._hide_vertex_handles(annotation_id)
    
    def update_obb(self, annotation: OBBAnnotation):
        """Update an existing oriented bounding box."""
        if annotation.id in self._obb_items:
            item = self._obb_items[annotation.id]
            item.set_points(annotation.points)
            item.set_color(annotation.color)
            item.set_locked(annotation.locked)
            item.set_visible_state(annotation.visible)
            
            if annotation.id == self._selected_annotation_id:
                self._update_vertex_handles(annotation)
    
    # Keypoint instances ----------------------------------------------------

    def add_keypoints(self, annotation: KeypointAnnotation):
        """Add a keypoint instance (box, skeleton and points) to the scene."""
        if annotation.id in self._keypoint_items:
            self.removeItem(self._keypoint_items.pop(annotation.id))
        item = KeypointItem(annotation, self._schema_provider(annotation.class_id))
        item.set_locked(annotation.locked)
        item.set_visible_state(annotation.visible)
        item.set_show_names(self._show_keypoint_names)
        self.addItem(item)
        self._keypoint_items[annotation.id] = item
        if annotation.id == self._selected_annotation_id:
            item.set_selected(True)
            item.set_editable(True)
            self._show_vertex_handles(annotation)

    def update_keypoints(self, annotation: KeypointAnnotation):
        item = self._keypoint_items.get(annotation.id)
        if item is None:
            return
        item.set_data(annotation, self._schema_provider(annotation.class_id))
        item.set_locked(annotation.locked)
        item.set_visible_state(annotation.visible)
        if annotation.id == self._selected_annotation_id:
            self._update_vertex_handles(annotation)

    def keypoint_item(self, annotation_id: str) -> Optional[KeypointItem]:
        return self._keypoint_items.get(annotation_id)

    def set_show_keypoint_names(self, show: bool):
        """Name tags on every keypoint (otherwise only on the selected instance)."""
        self._show_keypoint_names = show
        for item in self._keypoint_items.values():
            item.set_show_names(show)

    def highlight_keypoint(self, annotation_id: Optional[str], index: Optional[int]):
        """Gold ring on one keypoint (e.g. the next one to place); None clears."""
        for ann_id, item in self._keypoint_items.items():
            item.set_highlight(index if ann_id == annotation_id else None)

    def on_keypoint_moved(self, annotation_id: str, index: int, x: float, y: float):
        self.keypoint_moved.emit(annotation_id, index, x, y)

    def on_keypoint_clicked(self, annotation_id: str, index: int):
        self.keypoint_clicked.emit(annotation_id, index)

    def on_keypoint_context(self, annotation_id: str, index: int, screen_pos: QPoint):
        self.keypoint_context_requested.emit(annotation_id, index, screen_pos)

    def keypoint_dot_at(self, scene_pos: QPointF) -> Optional[KeypointDot]:
        """The keypoint dot under scene_pos, if any (accounts for the view's zoom)."""
        for item in self.items(scene_pos, Qt.IntersectsItemShape, Qt.DescendingOrder, self._device_transform()):
            if isinstance(item, KeypointDot):
                return item
        return None

    def _device_transform(self) -> QTransform:
        """Needed to hit-test items that keep their size on screen (keypoint dots)."""
        views = self.views()
        return views[0].viewportTransform() if views else QTransform()

    def select_annotation(self, annotation_id: Optional[str]):
        """Select an annotation, showing vertex handles if polygon."""
        # Deselect previous
        if self._selected_annotation_id:
            if self._selected_annotation_id in self._polygon_items:
                self._polygon_items[self._selected_annotation_id].set_selected(False)
            if self._selected_annotation_id in self._bbox_items:
                self._bbox_items[self._selected_annotation_id].set_selected(False)
            if self._selected_annotation_id in self._obb_items:
                self._obb_items[self._selected_annotation_id].set_selected(False)
            if self._selected_annotation_id in self._keypoint_items:
                item = self._keypoint_items[self._selected_annotation_id]
                item.set_selected(False)
                item.set_editable(False)
            self._hide_vertex_handles(self._selected_annotation_id)

        self._selected_annotation_id = annotation_id

        # Select new
        if annotation_id:
            if annotation_id in self._polygon_items:
                self._polygon_items[annotation_id].set_selected(True)
            if annotation_id in self._bbox_items:
                self._bbox_items[annotation_id].set_selected(True)
            if annotation_id in self._obb_items:
                self._obb_items[annotation_id].set_selected(True)
            if annotation_id in self._keypoint_items:
                item = self._keypoint_items[annotation_id]
                item.set_selected(True)
                item.set_editable(True)
            self.annotation_selected.emit(annotation_id)
        else:
            self.annotation_deselected.emit()
    
    def _get_annotation_corner_points(self, annotation):
        """Get corner points for any annotation type."""
        if isinstance(annotation, BBoxAnnotation):
            # 4 corners: TL, TR, BR, BL
            x, y, w, h = annotation.x, annotation.y, annotation.width, annotation.height
            return [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
        elif isinstance(annotation, (OBBAnnotation, PolygonAnnotation, PolylineAnnotation)):
            return annotation.points
        elif isinstance(annotation, PointAnnotation):
            return [(annotation.x, annotation.y)]
        return []
    
    def _show_vertex_handles(self, annotation):
        """Show vertex handles for an annotation (polygon, bbox, or obb)."""
        if not self._show_vertices:
            return
        
        points = self._get_annotation_corner_points(annotation)
        if not points:
            return
        
        self._hide_vertex_handles(annotation.id)
        handles = []
        for i, (x, y) in enumerate(points):
            handle = VertexHandle(annotation.id, i, x, y, annotation.color)
            self.addItem(handle)
            handles.append(handle)
        self._vertex_handles[annotation.id] = handles
    
    def _hide_vertex_handles(self, annotation_id: str):
        """Hide vertex handles for an annotation."""
        if annotation_id in self._vertex_handles:
            for handle in self._vertex_handles[annotation_id]:
                self.removeItem(handle)
            del self._vertex_handles[annotation_id]
    
    def _update_vertex_handles(self, annotation):
        """Update vertex handle positions."""
        points = self._get_annotation_corner_points(annotation)
        if not points:
            return
        
        if annotation.id not in self._vertex_handles:
            self._show_vertex_handles(annotation)
            return
        
        handles = self._vertex_handles[annotation.id]
        # Handle count changed - recreate
        if len(handles) != len(points):
            self._show_vertex_handles(annotation)
            return
        
        for i, (x, y) in enumerate(points):
            handles[i].setPos(x, y)
    
    def on_vertex_moved(self, annotation_id: str, vertex_index: int, x: float, y: float):
        """Called when a vertex handle is moved."""
        self.vertex_moved.emit(annotation_id, vertex_index, x, y)

    def on_vertex_drag_started(self, annotation_id: str):
        self.vertex_drag_started.emit(annotation_id)

    def on_vertex_drag_finished(self, annotation_id: str):
        self.vertex_drag_finished.emit(annotation_id)
    
    def get_annotation_at(self, scene_pos: QPointF) -> Optional[str]:
        """Find annotation at scene position."""
        items = self.items(scene_pos, Qt.IntersectsItemShape, Qt.DescendingOrder, self._device_transform())
        for item in items:
            if isinstance(item, (PolygonItem, PointItem, BBoxItem, OBBItem, KeypointItem, KeypointDot)):
                return item.annotation_id
        return None
    
    def set_show_vertices(self, show: bool):
        """Toggle vertex handle visibility."""
        self._show_vertices = show
        if not show:
            for ann_id in list(self._vertex_handles.keys()):
                self._hide_vertex_handles(ann_id)
