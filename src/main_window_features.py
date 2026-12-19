"""
Main window features added on top of the core annotator:

- Workflow: recent projects, dark mode, COCO export, Images panel
- Editing: undo for vertex edits, mask brush, convert shapes, copy labels from
  the previous image, object ids across images
- Review: mark reviewed, accept/reject proposals and go to the next image,
  label checks, annotator comparison, dataset statistics
- Measurement: scale calibration (mm per pixel)
- Automation: batch auto-labelling, propagating a shape to the next images
  with SAM, training YOLO

Kept in a mixin so main_window.py stays readable. MainWindow calls the
_setup_* / _on_* hooks below from its own setup and event handlers.
"""
from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt, QTimer, QPointF
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QApplication, QDockWidget, QInputDialog, QMessageBox, QProgressDialog,
)

from .commands import (
    CreatePolygonCommand, DeletePolygonCommand, CreateBBoxCommand, DeleteBBoxCommand,
    CreateOBBCommand, DeleteOBBCommand, EditGeometryCommand, SetTrackIdsCommand,
    AcceptAllProposalsCommand, RejectAllProposalsCommand,
    CreateKeypointsCommand, DeleteKeypointsCommand,
)
from .io import shape_ops, tracking
from .models import (
    PolygonAnnotation, BBoxAnnotation, OBBAnnotation, LabelStatus, AnnotationSource, ClassDefinition,
    KeypointAnnotation, Keypoint, PolylineAnnotation, PointAnnotation, image_scale,
)
from .models.attributes import current_annotator

# Shapes drawn and stored on the canvas like polygons (scene.add_polygon / Create/DeletePolygonCommand)
_POINT_SHAPES = (PolygonAnnotation, PolylineAnnotation, PointAnnotation)
from .tools import ToolType

MAX_RECENT = 10


class FeaturesMixin:
    """Expects the attributes MainWindow sets up (_project, _scene, _undo_stack, panels, ...)."""

    # ------------------------------------------------------------------
    # Setup hooks (called by MainWindow)
    # ------------------------------------------------------------------

    def _setup_feature_menus(self):
        """Menu entries for the added features. Needs the menus stored in _setup_menus."""
        # File: recent projects, COCO export
        self._recent_menu = self._file_menu.addMenu("Recent Projects")
        self._file_menu.insertMenu(self._file_save_action, self._recent_menu)
        self._file_menu.insertSeparator(self._file_save_action)
        self._recent_menu.aboutToShow.connect(self._rebuild_recent_menu)

        coco = self._export_menu.addAction("COCO JSON...")
        coco.triggered.connect(self._export_coco)

        # Edit
        e = self._edit_menu
        e.addSeparator()
        self._add_action(e, "Copy Labels from Previous Image", self._copy_labels_from_previous, "Ctrl+Shift+V")
        convert = e.addMenu("Convert Selected Shape")
        self._add_action(convert, "To Bounding Box", lambda: self._convert_selected(shape_ops.to_bbox))
        self._add_action(convert, "To Oriented Box", lambda: self._convert_selected(shape_ops.to_obb))
        self._add_action(convert, "To Polygon", lambda: self._convert_selected(shape_ops.to_polygon))
        self._add_action(convert, "To Keypoint Instance", self._convert_selected_to_keypoints)
        e.addSeparator()
        self._add_action(e, "Link Object IDs from Previous Image", self._link_ids_from_previous, "Ctrl+Shift+L")

        # View
        self._view_menu.addSeparator()
        self._dark_action = self._add_action(self._view_menu, "Dark Mode", self._toggle_dark_mode)
        self._dark_action.setCheckable(True)

        # Review
        r = self.menuBar().addMenu("&Review")
        self._review_menu = r
        self.menuBar().insertMenu(self._plot_menu.menuAction(), r)
        self._add_action(r, "Toggle Image Reviewed", self._toggle_reviewed, "M")
        self._add_action(r, "Accept Proposals && Next", self._accept_and_next, "Y")
        self._add_action(r, "Reject Proposals && Next", self._reject_and_next, "N")
        r.addSeparator()
        self._add_action(r, "Check Labels...", self._show_label_checks)
        self._add_action(r, "Compare Annotators...", self._show_agreement)

        # Data
        d = self._data_menu
        d.addSeparator()
        self._add_action(d, "Dataset Statistics...", self._show_stats)
        self._add_action(d, "Batch Auto-Label...", self._show_batch_label)
        self._add_action(d, "Train YOLO...", self._show_train)
        self._add_action(d, "Training Studio...", self._show_training_studio)

        # Measure
        m = self.menuBar().addMenu("&Measure")
        self._measure_menu = m
        self.menuBar().insertMenu(self._sam_menu.menuAction(), m)
        self._add_action(m, "Calibrate Scale (Draw Known Distance)", lambda: self._set_tool(ToolType.CALIBRATE))
        self._add_action(m, "Set Scale...", self._set_scale_dialog)
        self._add_action(m, "Clear Scale", lambda: self._apply_scale(0.0))

        # SAM
        self._sam_menu.addSeparator()
        self._add_action(self._sam_menu, "Propagate Selected Shape to Next Images...", self._propagate_selected)

    def _add_action(self, menu, text, slot, shortcut: Optional[str] = None) -> QAction:
        action = menu.addAction(text)
        if shortcut:
            action.setShortcut(shortcut)
        action.triggered.connect(slot)
        return action

    def _setup_images_dock(self, dock_features):
        from .widgets.images_panel import ImagesPanel
        self._images_dock = QDockWidget("Images", self)
        self._images_dock.setObjectName("ImagesDock")
        self._images_dock.setFeatures(dock_features)
        self._images_dock.setAllowedAreas(Qt.AllDockWidgetAreas)
        self._images_panel = ImagesPanel()
        self._images_dock.setWidget(self._images_panel)
        self.addDockWidget(Qt.LeftDockWidgetArea, self._images_dock)
        self._images_panel.image_activated.connect(self._go_to_image)
        self._images_panel.review_requested.connect(self._start_proposal_review)
        self._view_menu.addAction(self._images_dock.toggleViewAction())

        # Rebuilding the list on every vertex drag would be wasteful: batch refreshes
        self._images_refresh_timer = QTimer(self)
        self._images_refresh_timer.setSingleShot(True)
        self._images_refresh_timer.setInterval(250)
        self._images_refresh_timer.timeout.connect(self._images_panel.refresh)

    def _connect_feature_signals(self):
        self._scene.vertex_drag_started.connect(self._on_vertex_drag_started)
        self._scene.vertex_drag_finished.connect(self._on_vertex_drag_finished)
        brush = self._tools[ToolType.BRUSH]
        brush.mask_edited.connect(self._on_brush_mask_edited)
        brush.target_pick_requested.connect(self._on_brush_pick)
        self._tools[ToolType.CALIBRATE].line_drawn.connect(self._on_calibration_line)
        self._properties_panel.track_id_changed.connect(self._on_track_id_edited)
        self._drag_before = {}

    def _restore_feature_state(self):
        # The app starts dark (app.py); switch to light only if the user chose it
        dark = self._settings.value("darkMode", True, type=bool)
        self._dark_action.setChecked(dark)
        if not dark:
            self._apply_dark_mode(False)

    # ------------------------------------------------------------------
    # Hooks from MainWindow events
    # ------------------------------------------------------------------

    def _on_project_changed_features(self):
        """A project was opened or created."""
        if self._project:
            self._images_panel.set_images(self._project.images, self._project.current_image_index)
            self._properties_panel.set_scale(image_scale(self._project, self._project.current_image))
        else:
            self._images_panel.set_images([])

    def _on_image_loaded_features(self):
        image = self._project.current_image
        self._images_panel.set_current(self._project.current_image_index)
        self._properties_panel.set_scale(image_scale(self._project, image))
        brush = self._tools[ToolType.BRUSH]
        brush.set_image_size(image.width, image.height)
        brush.set_target(None)

    def _on_selection_changed_features(self, ann):
        if self._current_tool is self._tools[ToolType.BRUSH]:
            self._tools[ToolType.BRUSH].set_target(ann)
        self._on_selection_changed_keypoints(ann)

    def _schedule_images_refresh(self):
        if hasattr(self, "_images_refresh_timer"):
            self._images_refresh_timer.start()

    # ------------------------------------------------------------------
    # Scene helpers for any shape type
    # ------------------------------------------------------------------

    def _scene_add(self, ann):
        if isinstance(ann, OBBAnnotation):
            self._scene.add_obb(ann)
        elif isinstance(ann, _POINT_SHAPES):
            self._scene.add_polygon(ann)
        else:
            self._scene.add_bbox(ann)

    def _scene_remove(self, ann):
        if isinstance(ann, OBBAnnotation):
            self._scene.remove_obb(ann.id)
        elif isinstance(ann, _POINT_SHAPES):
            self._scene.remove_polygon(ann.id)
        else:
            self._scene.remove_bbox(ann.id)

    def _scene_update(self, ann):
        if isinstance(ann, OBBAnnotation):
            self._scene.update_obb(ann)
        elif isinstance(ann, _POINT_SHAPES):
            self._scene.update_polygon(ann)
        else:
            self._scene.update_bbox(ann)

    def _create_command(self, ann):
        cls = (CreateOBBCommand if isinstance(ann, OBBAnnotation) else
               CreatePolygonCommand if isinstance(ann, _POINT_SHAPES) else
               CreateKeypointsCommand if isinstance(ann, KeypointAnnotation) else CreateBBoxCommand)
        return cls(ann, self._handle_command)

    def _delete_command(self, ann):
        cls = (DeleteOBBCommand if isinstance(ann, OBBAnnotation) else
               DeletePolygonCommand if isinstance(ann, _POINT_SHAPES) else
               DeleteKeypointsCommand if isinstance(ann, KeypointAnnotation) else DeleteBBoxCommand)
        return cls(ann, self._handle_command)

    def _selected_annotation(self):
        if not self._project or not self._project.current_image or not self._selected_annotation_id:
            return None
        return self._project.current_image.get_annotation(self._selected_annotation_id)

    def _require_image(self) -> bool:
        if not self._project or not self._project.current_image:
            self._update_status("Open an image first")
            return False
        return True

    # ------------------------------------------------------------------
    # Undo for geometry edits
    # ------------------------------------------------------------------

    @staticmethod
    def _geometry_snapshot(ann) -> dict:
        if isinstance(ann, KeypointAnnotation):
            geom = (ann.x, ann.y, ann.width, ann.height, ann.keypoints_snapshot(), ann.auto_box)
        elif isinstance(ann, BBoxAnnotation):
            geom = (ann.x, ann.y, ann.width, ann.height)
        elif isinstance(ann, PointAnnotation):
            geom = (ann.x, ann.y)
        elif isinstance(ann, PolygonAnnotation):
            geom = (list(ann.points), [list(h) for h in ann.holes])
        else:
            geom = list(ann.points)
        return {"geom": geom, "mask_area": ann.mask_area}

    def _apply_geometry(self, ann, snapshot: dict):
        """Restore a snapshot (undo/redo); the annotation may be on another image."""
        if isinstance(ann, KeypointAnnotation):
            ann.x, ann.y, ann.width, ann.height, keypoints, ann.auto_box = snapshot["geom"]
            ann.restore_keypoints(keypoints)
        elif isinstance(ann, BBoxAnnotation):
            ann.x, ann.y, ann.width, ann.height = snapshot["geom"]
        elif isinstance(ann, PointAnnotation):
            ann.x, ann.y = snapshot["geom"]
        elif isinstance(ann, PolygonAnnotation) and isinstance(snapshot["geom"], tuple):
            points, holes = snapshot["geom"]
            ann.points, ann.holes = list(points), [list(h) for h in holes]
        else:
            ann.points = list(snapshot["geom"])
        ann.mask_area = snapshot["mask_area"]
        ann.touch()
        image = self._project.current_image if self._project else None
        if image and image.get_annotation(ann.id) is ann:
            image.dirty = True
            self._scene_update(ann)
            if ann.id == self._selected_annotation_id:
                self._scene._show_vertex_handles(ann)
                self._properties_panel.refresh_geometry()
            self._after_keypoints_changed(ann)
        self._update_save_state(clean=False)

    def _record_geometry_edit(self, ann, before: dict, text: str):
        """Push an undo step for a change already applied to `ann`."""
        after = self._geometry_snapshot(ann)
        if after != before:
            self._undo_stack.push(EditGeometryCommand(ann, before, after, self._apply_geometry, text))

    def _on_vertex_drag_started(self, ann_id: str):
        ann = self._project.current_image.get_annotation(ann_id) if self._project and self._project.current_image else None
        if ann:
            self._drag_before[ann_id] = self._geometry_snapshot(ann)

    def _on_vertex_drag_finished(self, ann_id: str):
        before = self._drag_before.pop(ann_id, None)
        ann = self._project.current_image.get_annotation(ann_id) if self._project and self._project.current_image else None
        if ann and before:
            moved_point = isinstance(ann, KeypointAnnotation) and before["geom"][4] != ann.keypoints_snapshot()
            self._record_geometry_edit(ann, before, "Move keypoint" if moved_point else "Move vertex")

    # ------------------------------------------------------------------
    # Brush
    # ------------------------------------------------------------------

    def _on_brush_pick(self, scene_pos: QPointF):
        ann_id = self._scene.get_annotation_at(scene_pos)
        self._scene.select_annotation(ann_id)  # Emits annotation_selected -> selection hooks
        if not ann_id:
            self._selected_annotation_id = None
            self._tools[ToolType.BRUSH].set_target(None)

    def _on_brush_mask_edited(self, target, points: list, pixels: int):
        if not self._require_image():
            return
        if target is None:
            brush = self._tools[ToolType.BRUSH]
            class_id, class_name, color = brush._class
            ann = PolygonAnnotation(class_id=class_id, class_name=class_name, color=color,
                                    source=AnnotationSource.MANUAL, points=points, mask_area=pixels)
            self._undo_stack.push(CreatePolygonCommand(ann, self._handle_command))
            self._scene.select_annotation(ann.id)
            return
        if not points:
            self._undo_stack.push(self._delete_command(target))
            self._tools[ToolType.BRUSH].set_target(None)
            self._update_status("Brush: shape erased")
            return
        before = self._geometry_snapshot(target)
        target.points = points
        target.mask_area = pixels
        target.touch()
        self._project.current_image.dirty = True
        self._scene_update(target)
        if target.id == self._selected_annotation_id:
            self._scene._show_vertex_handles(target)
            self._properties_panel.refresh_geometry()
        self._record_geometry_edit(target, before, "Brush stroke")
        self._annotation_panel.set_annotations(self._project.current_image.annotations)

    # ------------------------------------------------------------------
    # Shape conversion, copying, object ids
    # ------------------------------------------------------------------

    def _convert_selected(self, convert):
        ann = self._selected_annotation()
        if ann is None:
            self._update_status("Select a shape first")
            return
        if isinstance(ann, PointAnnotation):
            self._update_status("A point can't be converted to another shape")
            return
        new = convert(ann)
        if type(new) is type(ann):
            self._update_status("The shape already has that type")
            return
        # Create first: deleting the class's last shape would otherwise remove the class
        self._undo_stack.beginMacro("Convert shape")
        self._undo_stack.push(self._create_command(new))
        self._undo_stack.push(self._delete_command(ann))
        self._undo_stack.endMacro()
        self._scene.select_annotation(new.id)

    def _copy_labels_from_previous(self):
        if not self._require_image():
            return
        index = self._project.current_image_index
        if index == 0:
            self._update_status("This is the first image")
            return
        source = self._project.images[index - 1].labels
        if not source:
            self._update_status("The previous image has no labels")
            return
        self._undo_stack.beginMacro("Copy labels from previous image")
        for ann in source:
            self._undo_stack.push(self._create_command(shape_ops.duplicate(ann)))
        self._undo_stack.endMacro()
        self._update_status(f"Copied {len(source)} label(s) from the previous image")

    def _link_ids_from_previous(self):
        if not self._require_image():
            return
        index = self._project.current_image_index
        if index == 0:
            self._update_status("This is the first image")
            return
        previous = self._project.images[index - 1]
        current = self._project.current_image
        shapes = previous.labels + current.labels
        before = [(a, a.track_id) for a in shapes]
        result = tracking.link_ids(previous.labels, current.labels, self._project.images)
        changes = [(a, old, a.track_id) for a, old in before if a.track_id != old]
        if changes:
            self._undo_stack.push(SetTrackIdsCommand(changes, self._after_track_change))
            previous.dirty = current.dirty = True
        self._after_track_change()
        self._update_status(f"Object IDs: {result['linked']} linked to the previous image, {result['new']} new")

    def _on_track_id_edited(self, ann_id: str, value):
        ann = self._project.current_image.get_annotation(ann_id) if self._project and self._project.current_image else None
        if ann is None:
            return
        old = ann.track_id
        ann.track_id = value
        self._project.current_image.dirty = True
        self._undo_stack.push(SetTrackIdsCommand([(ann, old, value)], self._after_track_change, "Set object ID"))
        self._after_track_change()

    def _after_track_change(self):
        if self._project and self._project.current_image:
            self._annotation_panel.set_annotations(self._project.current_image.annotations)
        self._properties_panel.refresh_geometry()
        self._update_save_state(clean=False)

    # ------------------------------------------------------------------
    # Review
    # ------------------------------------------------------------------

    def _go_to_image(self, index: int):
        if not self._project or index == self._project.current_image_index:
            return
        if self._current_tool:
            self._current_tool.on_image_changing()
        if self._project.go_to_image(index):
            self._load_current_image()

    def _next_in_review_order(self) -> Optional[int]:
        """Next image in the Images panel's current filter/sort, else the next file."""
        current = self._project.current_image_index
        order = self._images_panel.visible_indices()
        if current in order:
            pos = order.index(current)
            if pos + 1 < len(order):
                return order[pos + 1]
            return None
        later = [i for i in order if i > current]
        if later:
            return later[0]
        return current + 1 if current + 1 < len(self._project.images) else None

    def _toggle_reviewed(self):
        if not self._require_image():
            return
        image = self._project.current_image
        image.reviewed = not image.reviewed
        image.reviewed_by = current_annotator() if image.reviewed else ""
        image.dirty = True
        self._update_save_state(clean=False)
        self._images_panel.refresh()
        self._update_status("Marked as reviewed" if image.reviewed else "Marked as not reviewed")

    def _finish_review(self, accept: bool):
        if not self._require_image():
            return
        target = self._next_in_review_order()  # Before the status (and filtered list) changes
        image = self._project.current_image
        proposals = [a for a in image.annotations if a.is_proposed]
        if proposals:
            cmd_cls = AcceptAllProposalsCommand if accept else RejectAllProposalsCommand
            self._undo_stack.push(cmd_cls(proposals, self._handle_proposal_command))
        image.reviewed = True
        image.reviewed_by = current_annotator()
        image.dirty = True
        self._update_save_state(clean=False)
        self._images_panel.refresh()
        verb = "Accepted" if accept else "Rejected"
        if target is None:
            self._update_status(f"{verb} {len(proposals)} proposal(s). No more images to review.")
            return
        self._go_to_image(target)
        self._update_status(f"{verb} {len(proposals)} proposal(s)")

    def _accept_and_next(self):
        self._finish_review(True)

    def _reject_and_next(self):
        self._finish_review(False)

    def _show_label_checks(self):
        if not self._project or not self._project.images:
            QMessageBox.information(self, "Check Labels", "Open a project or image folder first.")
            return
        from .widgets.label_check_dialog import LabelCheckDialog
        dialog = LabelCheckDialog(self._project, self)
        dialog.setAttribute(Qt.WA_DeleteOnClose)
        dialog.issue_activated.connect(self._go_to_issue)
        self._show_tool_window(dialog)

    def _go_to_issue(self, image_index: int, ann_id: str):
        self._go_to_image(image_index)
        if ann_id and self._project.current_image.get_annotation(ann_id):
            self._scene.select_annotation(ann_id)

    def _show_agreement(self):
        from .widgets.agreement_dialog import AgreementDialog
        dialog = AgreementDialog(self._project, self)
        dialog.setAttribute(Qt.WA_DeleteOnClose)
        dialog.image_activated.connect(self._go_to_image)
        dialog.merge_requested.connect(self._merge_consensus)
        self._show_tool_window(dialog)

    def _show_stats(self):
        if not self._project or not self._project.images:
            QMessageBox.information(self, "Dataset Statistics", "Open a project or image folder first.")
            return
        from .widgets.stats_dialog import StatsDialog
        StatsDialog(self._project, self).exec()

    # ------------------------------------------------------------------
    # Batch auto-labelling and propagation
    # ------------------------------------------------------------------

    def _class_for_name(self, name: str):
        """Project class with this name, created if missing: (id, name, color)."""
        cls = self._project.get_class_by_name(name)
        if cls is None:
            new_id = max((c.id for c in self._project.classes), default=-1) + 1
            cls = ClassDefinition(new_id, name)
            self._project.classes.append(cls)
            self._class_panel.set_classes(self._project.classes)
            self._properties_panel.set_classes(self._project.classes)
        return cls.id, cls.name, cls.color

    def _add_proposals(self, index: int, predictions: list, model_name: str,
                       class_override=None, track_id=None) -> int:
        """Add predictions to an image as proposals. Returns how many were added."""
        if not self._project or not (0 <= index < len(self._project.images)):
            return 0
        image = self._project.images[index]
        is_current = index == self._project.current_image_index
        added = 0
        for p in predictions:
            if class_override:
                class_id, class_name, color = class_override
            elif p.get("class_id", -1) is not None and p.get("class_id", -1) >= 0:
                class_id, class_name, color = self._map_yolo_class(p["class_id"], p["class_name"])
            else:
                class_id, class_name, color = self._class_for_name(p["class_name"])
            fields = dict(class_id=class_id, class_name=class_name, color=color,
                          source=AnnotationSource.YOLO if model_name.startswith("YOLO") else AnnotationSource.SAM,
                          label_status=LabelStatus.PROPOSED, confidence=p.get("confidence"),
                          model_name=model_name, mask_area=p.get("mask_area"), track_id=track_id)
            if p["shape"] == "polygon":
                holes = [list(h) for h in getattr(p["points"], "holes", None) or p.get("holes") or []]
                ann = PolygonAnnotation(points=list(p["points"]), holes=holes, **fields)
            elif p["shape"] == "keypoints":
                x, y, w, h = p["bbox"]
                ann = KeypointAnnotation(x=x, y=y, width=w, height=h, auto_box=False,
                                         keypoints=[Keypoint(*k) for k in p["keypoints"]], **fields)
                self._fit_instance_to_schema(ann, p.get("keypoint_names"))
            else:
                x, y, w, h = p["bbox"]
                ann = BBoxAnnotation(x=x, y=y, width=w, height=h, **fields)
            self._apply_attribute_defaults(ann)
            image.add_annotation(ann)
            if is_current:
                self._scene_add(ann)
            added += 1
        if added:
            image.dirty = True
            if is_current:
                self._annotation_panel.set_annotations(image.annotations)
                self._sam3_panel.set_proposal_count(sum(1 for a in image.annotations if a.is_proposed))
            self._update_save_state(clean=False)
        return added

    def _show_batch_label(self):
        if not self._project or not self._project.images:
            QMessageBox.information(self, "Batch Auto-Label", "Open a project or image folder first.")
            return
        from .widgets.batch_label_dialog import BatchLabelDialog
        from .yolo import YoloService
        dialog = BatchLabelDialog(
            self._project, self._yolo_panel.get_settings, YoloService, self._sam3_text_service,
            self._add_proposals, self,
        )
        dialog.review_requested.connect(self._start_proposal_review)
        dialog.exec()

    def _start_proposal_review(self):
        """Show images with proposals, least confident first, and open the first."""
        from .widgets.images_panel import SORT_UNCERTAIN
        panel = self._images_panel
        self._images_dock.show()
        self._images_dock.raise_()
        panel._filter.setCurrentIndex(2)  # Has proposals
        panel._sort.setCurrentIndex(panel._sort.findData(SORT_UNCERTAIN))
        order = panel.visible_indices()
        if order:
            self._go_to_image(order[0])
        self._update_status("Review: Y = accept & next, N = reject & next, M = toggle reviewed")

    def _propagate_selected(self):
        ann = self._selected_annotation()
        if ann is None:
            QMessageBox.information(self, "Propagate", "Select the shape to follow first.")
            return
        if isinstance(ann, KeypointAnnotation):
            QMessageBox.information(self, "Propagate", "SAM follows outlines, not keypoints: select a polygon "
                                    "or box. (Keypoints can be copied with Edit → Copy Labels from Previous Image.)")
            return
        remaining = len(self._project.images) - self._project.current_image_index - 1
        if remaining <= 0:
            QMessageBox.information(self, "Propagate", "This is the last image.")
            return
        count, ok = QInputDialog.getInt(
            self, "Propagate Shape",
            "Follow this object through how many of the next images?\n"
            "Stops early if the object is lost. Results are proposals to review.",
            min(10, remaining), 1, remaining)
        if not ok:
            return

        service = self._propagation_service()
        if service is None:
            return

        from .workers.batch_worker import BatchPredictWorker, propagate_predictor
        if ann.track_id is None:
            ann.track_id = tracking.next_track_id(self._project.images)
            self._project.current_image.dirty = True
        x0, y0, x1, y1 = shape_ops.bounds(ann)
        predict = propagate_predictor(service, (x0, y0, x1 - x0, y1 - y0))
        predict.seed_area(ann.pixel_area(self._project.current_image.width, self._project.current_image.height))

        start = self._project.current_image_index + 1
        items = [(i, self._project.images[i].path) for i in range(start, start + count)]
        class_info = (ann.class_id, ann.class_name, ann.color)
        progress = QProgressDialog("Following the object...", "Stop", 0, count, self)
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(0)
        state = {"done": 0, "added": 0}

        worker = BatchPredictWorker(items, predict, stop_when_empty=True, parent=self)

        def on_done(index, predictions):
            state["done"] += 1
            state["added"] += self._add_proposals(index, predictions, "SAM propagate",
                                                  class_override=class_info, track_id=ann.track_id)
            progress.setValue(state["done"])

        worker.image_done.connect(on_done)
        worker.failed.connect(lambda msg: QMessageBox.warning(self, "Propagate", msg))
        progress.canceled.connect(worker.requestInterruption)
        worker.finished.connect(progress.close)
        worker.finished.connect(lambda: self._update_status(
            f"Propagated to {state['added']} image(s) as proposals (object ID {ann.track_id})"))
        worker.finished.connect(self._images_panel.refresh)
        worker.finished.connect(worker.deleteLater)
        self._propagate_worker = worker  # Keep a reference while it runs
        worker.start()

    def _propagation_service(self):
        """The loaded SAM 2 model, else SAM 3 point/box (loaded if needed)."""
        if self._sam_manager and self._sam_service.is_loaded:
            return self._sam_service
        if self._sam_settings.checkpoint_path and self._load_sam2_service():
            return self._sam_service
        if self._ensure_sam3_interactive_loaded():
            return self._sam3_interactive_service
        QMessageBox.warning(self, "Propagate", "No SAM model could be loaded. Choose one in SAM → SAM Settings.")
        return None

    def _show_train(self):
        if not self._project or not self._project.images:
            QMessageBox.information(self, "Train YOLO", "Open a project or image folder first.")
            return
        from .widgets.train_dialog import TrainDialog
        dialog = TrainDialog(self._project, self._yolo_panel.set_weights_path, self)
        dialog.classify_requested.connect(self._show_tag_predict)
        dialog.exec()

    # ------------------------------------------------------------------
    # Training Studio (datasets, training, evaluation, registry, inference)
    # ------------------------------------------------------------------

    def _show_training_studio(self):
        studio = getattr(self, "_studio_window", None)
        if studio is None:
            from .widgets.studio import StudioHost, StudioWindow
            host = StudioHost(
                get_project=lambda: self._project,
                project_path=lambda: self._project_file_path,
                go_to_image=self._studio_go_to_image,
                add_proposals=lambda i, preds, name, class_override=None:
                    self._add_proposals(i, preds, name, class_override),
                set_yolo_weights=self._yolo_panel.set_weights_path,
                set_sam_checkpoint=self._studio_set_sam_checkpoint,
                open_project=self._studio_open_project,
                project_changed=self._studio_project_changed,
            )
            from PySide6.QtCore import QSettings
            studio = StudioWindow(host, QSettings().value("studio/workspace", "") or None)
            self._studio_window = studio
        studio.show()
        studio.raise_()
        studio.activateWindow()

    def _studio_go_to_image(self, index: int):
        if self._project and 0 <= index < len(self._project.images):
            self._go_to_image(index)
            self.raise_()
            self.activateWindow()

    def _studio_set_sam_checkpoint(self, path: str):
        """Use a (fine-tuned) SAM 2 checkpoint for the Smart (SAM 2) tool; the config follows the file name."""
        self._sam_settings.checkpoint_path = path
        self._sam_settings.sam2_model_cfg = ""
        self._save_sam_settings()
        if not self._load_sam2_service():
            QMessageBox.warning(self, "SAM", "Failed to load the SAM 2 checkpoint. Check the console for details.")

    def _studio_open_project(self, path: str):
        if self._project and not self._confirm_discard():
            return
        self._load_project_from_file(path)

    def _studio_project_changed(self):
        """Classes were renamed/merged/deleted from the Studio."""
        if not self._project:
            return
        for img in self._project.images:
            img.dirty = True
        self._class_panel.set_classes(self._project.classes)
        self._properties_panel.set_classes(self._project.classes)
        if self._project.current_image:
            self._load_current_image()
        self._update_save_state(clean=False)

    # ------------------------------------------------------------------
    # Scale
    # ------------------------------------------------------------------

    def _on_calibration_line(self, x1: float, y1: float, x2: float, y2: float):
        import math
        pixels = math.hypot(x2 - x1, y2 - y1)
        mm, ok = QInputDialog.getDouble(
            self, "Calibrate Scale",
            f"The line is {pixels:.1f} px long.\nHow long is it in reality (mm)?",
            10.0, 0.0001, 1e6, 4)
        if ok and mm > 0:
            image_only = False
            if len(self._project.images) > 1:
                box = QMessageBox(QMessageBox.Question, "Calibrate Scale",
                                  f"Scale: {mm / pixels:.5f} mm per pixel. Use it for:", parent=self)
                all_btn = box.addButton("All Images", QMessageBox.AcceptRole)
                one_btn = box.addButton("This Image Only", QMessageBox.AcceptRole)
                box.addButton(QMessageBox.Cancel)
                box.setDefaultButton(all_btn)
                box.exec()
                if box.clickedButton() not in (all_btn, one_btn):
                    self._set_tool(ToolType.SELECT)
                    return
                image_only = box.clickedButton() is one_btn
            self._apply_scale(mm / pixels, image_only=image_only)
        self._set_tool(ToolType.SELECT)

    def _set_scale_dialog(self):
        if not self._project:
            return
        value, ok = QInputDialog.getDouble(
            self, "Set Scale", "Millimetres per pixel:", self._project.mm_per_pixel or 0.1, 0.0, 1e4, 6)
        if ok:
            self._apply_scale(value)

    def _apply_scale(self, mm_per_pixel: float, image_only: bool = False):
        """Set the project's scale, or (image_only) the current image's own scale; undoable."""
        if not self._project:
            return
        image = self._project.current_image
        if image_only and image is None:
            return
        target = image if image_only else self._project
        before, after = target.mm_per_pixel, (mm_per_pixel or (None if image_only else 0.0))

        def apply(value, target=target):
            target.mm_per_pixel = value
            if target is not self._project:
                target.dirty = True
            self._properties_panel.set_scale(image_scale(self._project, self._project.current_image))
            self._update_save_state(clean=False)
        from .commands import SetValueCommand
        self._undo_stack.push(SetValueCommand("Set scale", apply, before, after, project_wide=not image_only))
        where = "this image" if image_only else "the project"
        if mm_per_pixel > 0:
            self._update_status(f"Scale for {where}: {mm_per_pixel:.5f} mm per pixel "
                                f"({1 / mm_per_pixel:.2f} px per mm)")
        else:
            self._update_status(f"Scale cleared for {where}")

    # ------------------------------------------------------------------
    # Recent projects and dark mode
    # ------------------------------------------------------------------

    def _remember_recent(self, path: str):
        if not path:
            return
        path = str(Path(path).resolve())
        recent = [p for p in self._recent_projects() if p != path]
        self._settings.setValue("recentProjects", [path] + recent[:MAX_RECENT - 1])

    def _recent_projects(self) -> list:
        value = self._settings.value("recentProjects", [])
        if isinstance(value, str):  # QSettings returns a bare string for one-item lists
            value = [value]
        return [p for p in (value or []) if p]

    def _rebuild_recent_menu(self):
        self._recent_menu.clear()
        recent = self._recent_projects()
        self._add_startup_menu()
        self._recent_menu.addSeparator()
        if not recent:
            self._recent_menu.addAction("(none)").setEnabled(False)
            return
        for path in recent:
            action = self._recent_menu.addAction(Path(path).name)
            action.setToolTip(path)
            action.setStatusTip(path)
            action.setEnabled(Path(path).exists())
            action.triggered.connect(lambda _=False, p=path: self._open_recent(p))
        self._recent_menu.addSeparator()
        self._recent_menu.addAction("Clear List").triggered.connect(
            lambda: self._settings.setValue("recentProjects", []))

    def _add_startup_menu(self):
        """Recent Projects > When the App Starts: ask / reopen / start empty."""
        from PySide6.QtGui import QActionGroup
        key = self.STARTUP_REOPEN_KEY
        current = self._settings.value(key, "ask", type=str)
        menu = self._recent_menu.addMenu("When the App Starts")
        group = QActionGroup(menu)
        for mode, text in (("ask", "Ask Whether to Reopen the Last Project"),
                           ("always", "Reopen the Last Project"), ("never", "Start Empty")):
            action = menu.addAction(text)
            action.setCheckable(True)
            action.setChecked(current == mode)
            group.addAction(action)
            action.triggered.connect(lambda _=False, m=mode: self._settings.setValue(key, m))

    def _open_recent(self, path: str):
        if self._project and not self._confirm_discard():
            return
        self._load_project_from_file(path)

    def _toggle_dark_mode(self, checked: bool):
        self._apply_dark_mode(checked)
        self._settings.setValue("darkMode", checked)

    def _apply_dark_mode(self, dark: bool):
        from .app import apply_theme
        apply_theme(QApplication.instance(), dark)
