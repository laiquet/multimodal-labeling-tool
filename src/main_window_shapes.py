"""
Edit → Shape: polygon editing operations on the selected shape.

- Merge with overlapping shapes of the same class (union)
- Subtract overlapping shapes from the selected one
- Cut the selected shape out of the shapes it overlaps (makes holes)
- Split along a drawn line
- Fill holes, simplify, smooth

The operations work on masks (shape_ops), one undo step each.
"""
import logging

from .io import shape_ops
from .models import PolygonAnnotation, OBBAnnotation, BBoxAnnotation, KeypointAnnotation
from .tools import ToolType

log = logging.getLogger(__name__)


def _is_area_shape(ann) -> bool:
    return isinstance(ann, (PolygonAnnotation, OBBAnnotation, BBoxAnnotation)) and not isinstance(
        ann, KeypointAnnotation)


class ShapeOpsMixin:
    def _setup_shape_ops(self):
        menu = self._edit_menu.addMenu("Shape")
        self._shape_menu = menu
        self._add_action(menu, "Merge with Overlapping (Same Class)", self._merge_selected, "Ctrl+Alt+M")
        self._add_action(menu, "Subtract Overlapping Shapes", self._subtract_from_selected, "Ctrl+Alt+S")
        self._add_action(menu, "Cut Out of Overlapping Shapes", self._cut_selected_out)
        self._add_action(menu, "Split Along a Line", self._start_split, "Ctrl+Alt+X")
        menu.addSeparator()
        self._add_action(menu, "Fill Holes", self._fill_holes_selected)
        self._add_action(menu, "Simplify Outline", self._simplify_selected)
        self._add_action(menu, "Smooth Outline", self._smooth_selected)

    # ------------------------------------------------------------------
    def _selected_area_shape(self):
        ann = self._selected_annotation()
        if ann is None:
            self._update_status("Select a shape first")
            return None
        if not _is_area_shape(ann):
            self._update_status("This works on polygons and boxes")
            return None
        return ann

    def _overlapping(self, ann, same_class: bool):
        image = self._project.current_image
        out = []
        for other in image.labels:
            if other is ann or not _is_area_shape(other):
                continue
            if same_class and other.class_id != ann.class_id:
                continue
            if shape_ops.iou(ann, other) > 0:
                out.append(other)
        return out

    def _replace_shapes(self, removed, added, text: str):
        """One undo step: create `added`, then delete `removed`."""
        if not added and not removed:
            return
        self._undo_stack.beginMacro(text)
        for ann in added:
            self._undo_stack.push(self._create_command(ann))
        for ann in removed:
            self._undo_stack.push(self._delete_command(ann))
        self._undo_stack.endMacro()
        if added:
            self._scene.select_annotation(added[0].id)

    @staticmethod
    def _keep_identity(source, pieces):
        """Pieces keep who made the source; the first keeps its review state too."""
        for piece in pieces:
            piece.created_by = source.created_by
            piece.label_status = source.label_status
        if pieces:
            pieces[0].reviewed_by = source.reviewed_by
        return pieces

    # ------------------------------------------------------------------
    def _merge_selected(self):
        ann = self._selected_area_shape()
        if ann is None:
            return
        others = self._overlapping(ann, same_class=True)
        if not others:
            self._update_status("No overlapping shapes of the same class to merge with")
            return
        merged = self._keep_identity(ann, shape_ops.merge([ann] + others))
        self._replace_shapes([ann] + others, merged, "Merge shapes")
        self._update_status(f"Merged {len(others) + 1} shapes")

    def _subtract_from_selected(self):
        ann = self._selected_area_shape()
        if ann is None:
            return
        others = self._overlapping(ann, same_class=False)
        if not others:
            self._update_status("Nothing overlaps the selected shape")
            return
        pieces = self._keep_identity(ann, shape_ops.subtract(ann, others))
        self._replace_shapes([ann], pieces, "Subtract shapes")
        self._update_status("Nothing was left of the shape" if not pieces
                            else f"Subtracted {len(others)} shape(s)")

    def _cut_selected_out(self):
        ann = self._selected_area_shape()
        if ann is None:
            return
        others = self._overlapping(ann, same_class=False)
        if not others:
            self._update_status("The selected shape doesn't overlap other shapes")
            return
        removed, added = [], []
        for other in others:
            removed.append(other)
            added += self._keep_identity(other, shape_ops.subtract(other, [ann]))
        self._undo_stack.beginMacro("Cut out shape")
        for new in added:
            self._undo_stack.push(self._create_command(new))
        for old in removed:
            self._undo_stack.push(self._delete_command(old))
        self._undo_stack.endMacro()
        self._scene.select_annotation(ann.id)
        self._update_status(f"Cut out of {len(others)} shape(s)")

    def _start_split(self):
        ann = self._selected_area_shape()
        if ann is None:
            return
        self._split_target_id = ann.id
        self._set_tool(ToolType.CUT_LINE)

    def _on_cut_line_drawn(self, points):
        target_id = getattr(self, "_split_target_id", None)
        self._split_target_id = None
        image = self._project.current_image if self._project else None
        ann = image.get_annotation(target_id) if image and target_id else None
        self._set_tool(ToolType.SELECT)
        if ann is None:
            self._update_status("Select a shape, then Edit → Shape → Split Along a Line")
            return
        pieces = shape_ops.split(ann, points)
        if len(pieces) < 2:
            self._update_status("The line doesn't cut the shape in two")
            self._scene.select_annotation(ann.id)
            return
        self._replace_shapes([ann], self._keep_identity(ann, pieces), "Split shape")
        self._update_status(f"Split into {len(pieces)} pieces")

    # ------------------------------------------------------------------
    def _reshape_selected(self, make, text: str):
        """Replace the selected polygon's outline in place (keeps its id): one undo step."""
        ann = self._selected_annotation()
        if not isinstance(ann, PolygonAnnotation):
            self._update_status("Select a polygon first")
            return
        result = make(ann)
        before = self._geometry_snapshot(ann)
        ann.points, ann.holes = list(result.points), [list(h) for h in result.holes]
        ann.mask_area = None
        ann.touch()
        self._project.current_image.dirty = True
        self._scene_update(ann)
        self._scene._show_vertex_handles(ann)
        self._properties_panel.refresh_geometry()
        self._record_geometry_edit(ann, before, text)
        self._update_save_state(clean=False)
        self._annotation_panel.set_annotations(self._project.current_image.annotations)

    def _fill_holes_selected(self):
        ann = self._selected_annotation()
        if isinstance(ann, PolygonAnnotation) and not ann.holes:
            self._update_status("The polygon has no holes")
            return
        self._reshape_selected(shape_ops.fill_holes, "Fill holes")

    def _simplify_selected(self):
        self._reshape_selected(lambda a: shape_ops.simplify(a, 1.0), "Simplify outline")

    def _smooth_selected(self):
        self._reshape_selected(lambda a: shape_ops.smooth(a, 2), "Smooth outline")
