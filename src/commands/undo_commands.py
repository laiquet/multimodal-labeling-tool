"""
Undo/Redo commands using QUndoStack.
"""
from PySide6.QtGui import QUndoCommand
from typing import Tuple, Optional, Callable


class AddVertexCommand(QUndoCommand):
    """Command to add a vertex to a polygon."""
    
    def __init__(self, annotation_id: str, vertex_index: int, 
                 point: Tuple[float, float], update_callback: Callable):
        super().__init__("Add vertex to polygon")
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
        super().__init__("Move vertex")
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
        super().__init__("Insert vertex")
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
        super().__init__("Delete vertex")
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
        super().__init__("Create polygon")
        self.annotation = annotation
        self.update_callback = update_callback
    
    def redo(self):
        self.update_callback("create_polygon", self.annotation)
    
    def undo(self):
        self.update_callback("delete_polygon", self.annotation.id)


class DeletePolygonCommand(QUndoCommand):
    """Command to delete a polygon."""
    
    def __init__(self, annotation, update_callback: Callable):
        super().__init__("Delete polygon")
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
        super().__init__("Change class")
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
        super().__init__("Create bounding box")
        self.annotation = annotation
        self.update_callback = update_callback
    
    def redo(self):
        self.update_callback("create_bbox", self.annotation)
    
    def undo(self):
        self.update_callback("delete_bbox", self.annotation.id)


class DeleteBBoxCommand(QUndoCommand):
    """Command to delete a bounding box."""
    
    def __init__(self, annotation, update_callback: Callable):
        super().__init__("Delete bounding box")
        self.annotation = annotation
        self.update_callback = update_callback
    
    def redo(self):
        self.update_callback("delete_bbox", self.annotation.id)
    
    def undo(self):
        self.update_callback("create_bbox", self.annotation)


class CreateKeypointsCommand(CreateBBoxCommand):
    """Create a keypoint instance (handled like a box: the scene draws its points too)."""

    def __init__(self, annotation, update_callback: Callable):
        super().__init__(annotation, update_callback)
        self.setText("Create keypoint instance")


class DeleteKeypointsCommand(DeleteBBoxCommand):
    """Delete a keypoint instance."""

    def __init__(self, annotation, update_callback: Callable):
        super().__init__(annotation, update_callback)
        self.setText("Delete keypoint instance")


class KeypointSchemaCommand(QUndoCommand):
    """
    Undo/redo a change to a class's keypoint schema together with the
    instances it remapped. Already applied when pushed.

    instances: [(annotation, keypoints_before, keypoints_after)] snapshots
    (tuples of (x, y, visibility)).
    """

    def __init__(self, class_def, before, after, instances: list, apply_callback: Callable,
                 text: str = "Edit keypoint schema"):
        super().__init__(text)
        self.class_def = class_def
        self.before = before
        self.after = after
        self.instances = instances
        self.apply_callback = apply_callback
        self._applied = True
        self.project_wide = True  # A schema belongs to a class, not to one image

    def redo(self):
        if self._applied:
            self._applied = False
            return
        self.class_def.keypoints = self.after
        for ann, _, after in self.instances:
            ann.restore_keypoints(after)
        self.apply_callback(self.class_def)

    def undo(self):
        self.class_def.keypoints = self.before
        for ann, before, _ in self.instances:
            ann.restore_keypoints(before)
        self.apply_callback(self.class_def)


class CreateOBBCommand(QUndoCommand):
    """Command to create an oriented bounding box."""
    
    def __init__(self, annotation, update_callback: Callable):
        super().__init__("Create oriented bounding box")
        self.annotation = annotation
        self.update_callback = update_callback
    
    def redo(self):
        self.update_callback("create_obb", self.annotation)
    
    def undo(self):
        self.update_callback("delete_obb", self.annotation.id)


class DeleteOBBCommand(QUndoCommand):
    """Command to delete an oriented bounding box."""
    
    def __init__(self, annotation, update_callback: Callable):
        super().__init__("Delete oriented bounding box")
        self.annotation = annotation
        self.update_callback = update_callback
    
    def redo(self):
        self.update_callback("delete_obb", self.annotation.id)
    
    def undo(self):
        self.update_callback("create_obb", self.annotation)


class AcceptProposalCommand(QUndoCommand):
    """Command to accept a proposed annotation."""
    
    def __init__(self, annotation, update_callback: Callable):
        super().__init__("Accept proposal")
        self.annotation = annotation
        self.update_callback = update_callback
    
    def redo(self):
        self.update_callback("accept_proposal", self.annotation.id)
    
    def undo(self):
        self.update_callback("unaccept_proposal", self.annotation.id)


class RejectProposalCommand(QUndoCommand):
    """Command to reject (delete) a proposed annotation."""
    
    def __init__(self, annotation, update_callback: Callable):
        super().__init__("Reject proposal")
        self.annotation = annotation
        self.update_callback = update_callback
    
    def redo(self):
        self.update_callback("reject_proposal", self.annotation)
    
    def undo(self):
        self.update_callback("restore_proposal", self.annotation)


class AcceptAllProposalsCommand(QUndoCommand):
    """Command to accept all proposed annotations."""
    
    def __init__(self, annotations: list, update_callback: Callable):
        super().__init__("Accept all proposals")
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
        super().__init__("Reject all proposals")
        self.annotations = annotations
        self.update_callback = update_callback
    
    def redo(self):
        for ann in self.annotations:
            self.update_callback("reject_proposal", ann)
    
    def undo(self):
        for ann in self.annotations:
            self.update_callback("restore_proposal", ann)


class EditGeometryCommand(QUndoCommand):
    """
    Undo/redo a change to a shape's geometry (vertex drag, vertex added or
    removed, brush stroke). The change is already applied when pushed, so the
    first redo() does nothing.
    """

    def __init__(self, annotation, before: dict, after: dict, apply_callback: Callable,
                 text: str = "Edit shape"):
        super().__init__(text)
        self.annotation = annotation
        self.before = before
        self.after = after
        self.apply_callback = apply_callback
        self._applied = True

    def redo(self):
        if self._applied:
            self._applied = False
            return
        self.apply_callback(self.annotation, self.after)

    def undo(self):
        self.apply_callback(self.annotation, self.before)


class SetTrackIdsCommand(QUndoCommand):
    """Undo/redo assigning object ids (tracking across images)."""

    def __init__(self, changes: list, apply_callback: Callable, text: str = "Link object ids"):
        """changes: [(annotation, old_id, new_id)], already applied when pushed."""
        super().__init__(text)
        self.changes = changes
        self.apply_callback = apply_callback
        self._applied = True

    def redo(self):
        if self._applied:
            self._applied = False
            return
        for ann, _, new in self.changes:
            ann.track_id = new
        self.apply_callback()

    def undo(self):
        for ann, old, _ in self.changes:
            ann.track_id = old
        self.apply_callback()


class RotateImageCommand(QUndoCommand):
    """
    Command to rotate an image file on disk and transform its annotations.

    The rotated pixels are computed up-front; this command only swaps the
    encoded file bytes and annotation lists, so undo restores the exact
    original file contents.
    """
    
    def __init__(self, image_entry, description: str,
                 before_bytes: bytes, after_bytes: bytes,
                 before_size: Tuple[int, int], after_size: Tuple[int, int],
                 matrix, update_callback: Callable):
        super().__init__(description)
        self.image_entry = image_entry
        self.before_bytes = before_bytes
        self.after_bytes = after_bytes
        self.before_size = before_size
        self.after_size = after_size
        self.matrix = matrix
        self.update_callback = update_callback
        self.before_annotations: Optional[list] = None
        self.dropped = 0
    
    def redo(self):
        from ..io.image_transform import transform_annotations, write_bytes_atomic
        
        entry = self.image_entry
        try:
            write_bytes_atomic(entry.path, self.after_bytes)
        except Exception as e:
            self.setObsolete(True)  # Removed from the stack by QUndoStack
            self.update_callback("rotate_failed", entry, str(e))
            return
        
        self.before_annotations = list(entry.annotations)
        new_w, new_h = self.after_size
        entry.annotations, self.dropped = transform_annotations(
            self.before_annotations, self.matrix, new_w, new_h)
        entry.width, entry.height = new_w, new_h
        entry.dirty = True
        self.update_callback("image_rotated", entry, self.dropped)
    
    def undo(self):
        from ..io.image_transform import write_bytes_atomic
        
        entry = self.image_entry
        try:
            write_bytes_atomic(entry.path, self.before_bytes)
        except Exception as e:
            self.update_callback("rotate_failed", entry, str(e))
            return
        
        if self.before_annotations is not None:
            entry.annotations = list(self.before_annotations)
        entry.width, entry.height = self.before_size
        entry.dirty = True
        self.update_callback("image_rotated", entry, 0)


class DeleteClassCommand(QUndoCommand):
    """
    Delete a class and every annotation that uses it, across the project.
    Undo puts the class and the annotations back where they were.
    """

    def __init__(self, project, class_id: int, apply_callback: Callable):
        super().__init__("Delete class")
        self.project_wide = True
        self.project = project
        self.class_id = class_id
        self.apply_callback = apply_callback
        self.class_index = next(i for i, c in enumerate(project.classes) if c.id == class_id)
        self.class_def = project.classes[self.class_index]
        # [(image, [(position, annotation), ...])]
        self.removed = [
            (img, [(i, a) for i, a in enumerate(img.annotations) if a.class_id == class_id])
            for img in project.images
        ]
        self.removed = [(img, anns) for img, anns in self.removed if anns]

    @property
    def num_annotations(self) -> int:
        return sum(len(anns) for _, anns in self.removed)

    def redo(self):
        for img, anns in self.removed:
            gone = {id(a) for _, a in anns}
            img.annotations = [a for a in img.annotations if id(a) not in gone]
            img.dirty = True
        self.project.classes = [c for c in self.project.classes if c.id != self.class_id]
        self.apply_callback()

    def undo(self):
        if any(c.id == self.class_id for c in self.project.classes):
            # A class added since took the id: give the restored class a free one
            new_id = max(c.id for c in self.project.classes) + 1
            self.class_def.id = new_id
            for _, anns in self.removed:
                for _, ann in anns:
                    ann.class_id = new_id
            self.class_id = new_id
        for img, anns in self.removed:
            for pos, ann in anns:  # Ascending positions: each insert lands where it was
                img.annotations.insert(min(pos, len(img.annotations)), ann)
            img.dirty = True
        self.project.classes.insert(min(self.class_index, len(self.project.classes)), self.class_def)
        self.apply_callback()


class SetValueCommand(QUndoCommand):
    """
    Generic undoable change: apply(after) on redo, apply(before) on undo.
    For attribute values, image tags, class attribute definitions, scales...
    project_wide=True for changes not tied to the current image.
    """

    def __init__(self, text: str, apply: Callable, before, after, project_wide: bool = False):
        super().__init__(text)
        self.apply = apply
        self.before = before
        self.after = after
        if project_wide:
            self.project_wide = True

    def redo(self):
        self.apply(self.after)

    def undo(self):
        self.apply(self.before)
