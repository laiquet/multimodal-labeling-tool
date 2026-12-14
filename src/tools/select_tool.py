"""
Select tool for selecting and editing annotations.
Supports: selection, vertex dragging, add vertex, remove vertex.
"""
from PySide6.QtCore import Qt, QPointF, Signal
from PySide6.QtGui import QMouseEvent, QKeyEvent
import math

from .base_tool import BaseTool, ToolType


class SelectTool(BaseTool):
    """
    Tool for selecting, moving, and editing annotations.
    
    Features:
    - Click polygon to select and show vertex handles
    - Drag vertex handles to move vertices
    - Double-click on polygon edge to add vertex
    - Right-click or Delete key on vertex to remove it
    """
    
    selection_changed = Signal(str)  # annotation_id or empty
    vertex_added = Signal(str, int, float, float)  # ann_id, insert_index, x, y
    vertex_removed = Signal(str, int)  # ann_id, vertex_index
    
    def __init__(self, parent=None):
        super().__init__(ToolType.SELECT, parent)
        
        self._selected_id = None
        self._hovered_vertex_idx = -1
    
    def on_activate(self):
        self.cursor_changed.emit(Qt.ArrowCursor)
        self.status_message.emit(
            "Select: Click=select, Dbl-click edge=add vertex, Right-click vertex=remove"
        )
    
    def on_deactivate(self):
        self._selected_id = None
        self._hovered_vertex_idx = -1
    
    def mouse_press(self, event: QMouseEvent, scene_pos: QPointF):
        if event.button() == Qt.LeftButton:
            # Try to find annotation at click position
            ann_id = self._scene.get_annotation_at(scene_pos)
            
            if ann_id:
                self._selected_id = ann_id
                self._scene.select_annotation(ann_id)
                self.selection_changed.emit(ann_id)
                self.status_message.emit(
                    "Selected: Drag handles to edit, Dbl-click=add vertex"
                )
            else:
                # Deselect
                self._selected_id = None
                self._scene.select_annotation(None)
                self.selection_changed.emit("")
                self.status_message.emit("Select: Click to select")
        
        elif event.button() == Qt.RightButton:
            # Check if right-clicking on a vertex to remove it
            vertex_info = self._get_vertex_at(scene_pos)
            if vertex_info:
                ann_id, vertex_idx = vertex_info
                self.vertex_removed.emit(ann_id, vertex_idx)
                self.status_message.emit(f"Removed vertex {vertex_idx}")
    
    def mouse_move(self, event: QMouseEvent, scene_pos: QPointF):
        # Vertex handles handle their own dragging
        pass
    
    def mouse_release(self, event: QMouseEvent, scene_pos: QPointF):
        pass
    
    def mouse_double_click(self, event: QMouseEvent, scene_pos: QPointF):
        """Handle double-click to add vertex on edge."""
        if event.button() != Qt.LeftButton:
            return
        
        if not self._selected_id:
            return
        
        # Find nearest edge and insert point
        edge_info = self._find_nearest_edge(scene_pos)
        if edge_info:
            insert_idx, x, y = edge_info
            self.vertex_added.emit(self._selected_id, insert_idx, x, y)
            self.status_message.emit(f"Added vertex at index {insert_idx}")
    
    def key_press(self, event: QKeyEvent):
        if event.key() == Qt.Key_Delete:
            # Try to delete hovered/selected vertex, or whole annotation
            if self._hovered_vertex_idx >= 0 and self._selected_id:
                self.vertex_removed.emit(self._selected_id, self._hovered_vertex_idx)
            elif self._selected_id:
                # Delete whole annotation - emit empty to let main window handle
                pass
        elif event.key() == Qt.Key_Escape:
            self._scene.select_annotation(None)
            self._selected_id = None
            self.selection_changed.emit("")
    
    def _get_vertex_at(self, scene_pos: QPointF, threshold: float = 10.0):
        """
        Check if there's a vertex handle near the position.
        Returns (annotation_id, vertex_index) or None.
        """
        from ..canvas.items import VertexHandle
        
        items = self._scene.items(scene_pos)
        for item in items:
            if isinstance(item, VertexHandle):
                return (item.annotation_id, item.vertex_index)
        
        # Check nearby with threshold
        for ann_id, handles in self._scene._vertex_handles.items():
            for handle in handles:
                hpos = handle.pos()
                dist = math.sqrt((hpos.x() - scene_pos.x())**2 + 
                                 (hpos.y() - scene_pos.y())**2)
                if dist < threshold:
                    return (ann_id, handle.vertex_index)
        
        return None
    
    def _find_nearest_edge(self, scene_pos: QPointF, threshold: float = 15.0):
        """
        Find the nearest polygon edge to insert a vertex.
        Returns (insert_index, x, y) or None.
        """
        if not self._selected_id:
            return None
        
        # Get polygon points from scene
        if self._selected_id not in self._scene._polygon_items:
            return None
        
        polygon_item = self._scene._polygon_items[self._selected_id]
        points = getattr(polygon_item, "_points", None)
        
        if not points or len(points) < 2:
            return None  # Points have no edges
        
        # Find nearest edge
        min_dist = float('inf')
        best_edge = None
        best_point = None
        
        closed = getattr(polygon_item, "_closed", True)
        for i in range(len(points) if closed else len(points) - 1):
            p1 = points[i]
            p2 = points[(i + 1) % len(points)]
            
            # Project click onto edge
            proj_point, dist = self._point_to_segment(
                scene_pos.x(), scene_pos.y(),
                p1[0], p1[1], p2[0], p2[1]
            )
            
            if dist < min_dist and dist < threshold:
                min_dist = dist
                best_edge = i + 1  # Insert after this index
                best_point = proj_point
        
        if best_point:
            return (best_edge, best_point[0], best_point[1])
        return None
    
    @staticmethod
    def _point_to_segment(px, py, x1, y1, x2, y2):
        """
        Project point onto line segment.
        Returns ((proj_x, proj_y), distance).
        """
        dx = x2 - x1
        dy = y2 - y1
        
        if dx == 0 and dy == 0:
            return ((x1, y1), math.sqrt((px - x1)**2 + (py - y1)**2))
        
        t = max(0, min(1, ((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy)))
        
        proj_x = x1 + t * dx
        proj_y = y1 + t * dy
        
        dist = math.sqrt((px - proj_x)**2 + (py - proj_y)**2)
        return ((proj_x, proj_y), dist)
