"""
Undo/Redo commands using QUndoStack.
"""
from PySide6.QtGui import QUndoCommand
from typing import List, Tuple, Optional, Callable


class AddVertexCommand(QUndoCommand):
    """Command to add a vertex to a polygon."""
    
    def __init__(self, annotation_id: str, vertex_index: int, 
                 point: Tuple[float, float], update_callback: Callable):
        super().__init__(f"Add vertex to polygon")
        self.annotation_id = annotation_id
        self.vertex_index = vertex_index
        self.point = point
        self.update_callback = update_callback
    
    def redo(self):
        self.update_callback("add_vertex", self.annotation_id, 
                            self.vertex_index, self.point)
    
    def undo(self):
        self.update_callback("remove_vertex", self.annotation_id, 
                            self.vertex_index, None)


class MoveVertexCommand(QUndoCommand):
    """Command to move a polygon vertex."""
    
    def __init__(self, annotation_id: str, vertex_index: int,
                 old_point: Tuple[float, float], new_point: Tuple[float, float],
                 update_callback: Callable):
        super().__init__(f"Move vertex")
        self.annotation_id = annotation_id
        self.vertex_index = vertex_index
        self.old_point = old_point
        self.new_point = new_point
        self.update_callback = update_callback
    
    def redo(self):
        self.update_callback("move_vertex", self.annotation_id,
                            self.vertex_index, self.new_point)
    
    def undo(self):
        self.update_callback("move_vertex", self.annotation_id,
                            self.vertex_index, self.old_point)
    
    def mergeWith(self, other):
        """Merge consecutive moves of same vertex."""
        if not isinstance(other, MoveVertexCommand):
            return False
        if (other.annotation_id != self.annotation_id or 
            other.vertex_index != self.vertex_index):
            return False
        self.new_point = other.new_point
        return True
    
    def id(self):
        return 1  # Enable merging


class InsertVertexCommand(QUndoCommand):
    """Command to insert a vertex on an edge."""
    
    def __init__(self, annotation_id: str, edge_index: int,
                 point: Tuple[float, float], update_callback: Callable):
        super().__init__(f"Insert vertex")
        self.annotation_id = annotation_id
        self.edge_index = edge_index
        self.point = point
        self.update_callback = update_callback
    
    def redo(self):
        self.update_callback("insert_vertex", self.annotation_id,
                            self.edge_index + 1, self.point)
    
    def undo(self):
        self.update_callback("remove_vertex", self.annotation_id,
                            self.edge_index + 1, None)


class DeleteVertexCommand(QUndoCommand):
    """Command to delete a polygon vertex."""
    
    def __init__(self, annotation_id: str, vertex_index: int,
                 point: Tuple[float, float], update_callback: Callable):
        super().__init__(f"Delete vertex")
        self.annotation_id = annotation_id
        self.vertex_index = vertex_index
        self.point = point
        self.update_callback = update_callback
    
    def redo(self):
        self.update_callback("remove_vertex", self.annotation_id,
                            self.vertex_index, None)
    
    def undo(self):
        self.update_callback("insert_vertex", self.annotation_id,
                            self.vertex_index, self.point)


class CreatePolygonCommand(QUndoCommand):
    """Command to create a new polygon."""
    
    def __init__(self, annotation, update_callback: Callable):
        super().__init__(f"Create polygon")
        self.annotation = annotation
        self.update_callback = update_callback
    
    def redo(self):
        self.update_callback("create_polygon", self.annotation)
    
    def undo(self):
        self.update_callback("delete_polygon", self.annotation.id)


class DeletePolygonCommand(QUndoCommand):
    """Command to delete a polygon."""
    
    def __init__(self, annotation, update_callback: Callable):
        super().__init__(f"Delete polygon")
        self.annotation = annotation
        self.update_callback = update_callback
    
    def redo(self):
        self.update_callback("delete_polygon", self.annotation.id)
    
    def undo(self):
        self.update_callback("create_polygon", self.annotation)


class ChangeClassCommand(QUndoCommand):
    """Command to change annotation class."""
    
    def __init__(self, annotation_id: str, 
                 old_class: Tuple[int, str, str],  # id, name, color
                 new_class: Tuple[int, str, str],
                 update_callback: Callable):
        super().__init__(f"Change class")
        self.annotation_id = annotation_id
        self.old_class = old_class
        self.new_class = new_class
        self.update_callback = update_callback
    
    def redo(self):
        self.update_callback("change_class", self.annotation_id, self.new_class)
    
    def undo(self):
        self.update_callback("change_class", self.annotation_id, self.old_class)


class CreateBBoxCommand(QUndoCommand):
    """Command to create a bounding box."""
    
    def __init__(self, annotation, update_callback: Callable):
        super().__init__(f"Create bounding box")
        self.annotation = annotation
        self.update_callback = update_callback
    
    def redo(self):
        self.update_callback("create_bbox", self.annotation)
    
    def undo(self):
        self.update_callback("delete_bbox", self.annotation.id)


class DeleteBBoxCommand(QUndoCommand):
    """Command to delete a bounding box."""
    
    def __init__(self, annotation, update_callback: Callable):
        super().__init__(f"Delete bounding box")
        self.annotation = annotation
        self.update_callback = update_callback
    
    def redo(self):
        self.update_callback("delete_bbox", self.annotation.id)
    
    def undo(self):
        self.update_callback("create_bbox", self.annotation)


class CreateOBBCommand(QUndoCommand):
    """Command to create an oriented bounding box."""
    
    def __init__(self, annotation, update_callback: Callable):
        super().__init__(f"Create oriented bounding box")
        self.annotation = annotation
        self.update_callback = update_callback
    
    def redo(self):
        self.update_callback("create_obb", self.annotation)
    
    def undo(self):
        self.update_callback("delete_obb", self.annotation.id)


class DeleteOBBCommand(QUndoCommand):
    """Command to delete an oriented bounding box."""
    
    def __init__(self, annotation, update_callback: Callable):
        super().__init__(f"Delete oriented bounding box")
        self.annotation = annotation
        self.update_callback = update_callback
    
    def redo(self):
        self.update_callback("delete_obb", self.annotation.id)
    
    def undo(self):
        self.update_callback("create_obb", self.annotation)


class AcceptProposalCommand(QUndoCommand):
    """Command to accept a proposed annotation."""
    
    def __init__(self, annotation, update_callback: Callable):
        super().__init__(f"Accept proposal")
        self.annotation = annotation
        self.update_callback = update_callback
    
    def redo(self):
        self.update_callback("accept_proposal", self.annotation.id)
    
    def undo(self):
        self.update_callback("unaccept_proposal", self.annotation.id)


class RejectProposalCommand(QUndoCommand):
    """Command to reject (delete) a proposed annotation."""
    
    def __init__(self, annotation, update_callback: Callable):
        super().__init__(f"Reject proposal")
        self.annotation = annotation
        self.update_callback = update_callback
    
    def redo(self):
        self.update_callback("reject_proposal", self.annotation)
    
    def undo(self):
        self.update_callback("restore_proposal", self.annotation)


class AcceptAllProposalsCommand(QUndoCommand):
    """Command to accept all proposed annotations."""
    
    def __init__(self, annotations: list, update_callback: Callable):
        super().__init__(f"Accept all proposals")
        self.annotations = annotations
        self.update_callback = update_callback
    
    def redo(self):
        for ann in self.annotations:
            self.update_callback("accept_proposal", ann.id)
    
    def undo(self):
        for ann in self.annotations:
            self.update_callback("unaccept_proposal", ann.id)


class RejectAllProposalsCommand(QUndoCommand):
    """Command to reject all proposed annotations."""
    
    def __init__(self, annotations: list, update_callback: Callable):
        super().__init__(f"Reject all proposals")
        self.annotations = annotations
        self.update_callback = update_callback
    
    def redo(self):
        for ann in self.annotations:
            self.update_callback("reject_proposal", ann)
    
    def undo(self):
        for ann in self.annotations:
            self.update_callback("restore_proposal", ann)
