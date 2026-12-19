"""
Keypoint (pose / landmark) annotation in the main window:

- Keypoints tool, Keypoints panel, keypoint schema per class
- Editing with undo: place, move (drag), visibility, delete, fit box
- Exports: YOLO Pose, COCO keypoints, CVAT XML, Datumaro, JSON, CSV
- Import of YOLO Pose labels

Kept in a mixin like main_window_features.py; MainWindow calls the
_setup_* hooks and the scene / tools / panels emit into the handlers here.
"""
from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication, QDockWidget, QFileDialog, QInputDialog, QMenu, QMessageBox,
)

from .commands import CreateKeypointsCommand, KeypointSchemaCommand
from .io import shape_ops
from .models import (
    KeypointAnnotation, KeypointSchema, Keypoint, NOT_LABELED, OCCLUDED, VISIBLE, VISIBILITY_NAMES,
    AnnotationSource,
)
from .models.keypoints import schema_mapping_by_name
from .tools import ToolType


class KeypointsMixin:
    """Expects the attributes MainWindow sets up (_project, _scene, _tools, _undo_stack, panels, ...)."""

    # ------------------------------------------------------------------
    # Setup (called by MainWindow)
    # ------------------------------------------------------------------

    def _setup_keypoint_dock(self, dock_features):
        from .widgets.keypoint_widgets import KeypointPanel
        self._keypoint_dock = QDockWidget("Keypoints", self)
        self._keypoint_dock.setObjectName("KeypointsDock")
        self._keypoint_dock.setFeatures(dock_features)
        self._keypoint_dock.setAllowedAreas(Qt.AllDockWidgetAreas)
        self._keypoint_panel = KeypointPanel()
        self._keypoint_dock.setWidget(self._keypoint_panel)
        self.addDockWidget(Qt.RightDockWidgetArea, self._keypoint_dock)

    def _setup_keypoint_menus(self):
        export = self._export_menu
        export.addSeparator()
        self._add_action(export, "YOLO Pose (Keypoints)...", self._export_yolo_pose)
        self._add_action(export, "CVAT XML 1.1...", lambda: self._export_keypoints("cvat"))
        self._add_action(export, "Datumaro...", lambda: self._export_keypoints("datumaro"))
        self._add_action(export, "Keypoints JSON...", lambda: self._export_keypoints("json"))
        self._add_action(export, "Keypoints CSV...", lambda: self._export_keypoints("csv"))
        self._add_action(self._import_menu, "YOLO Pose Labels...", self._import_yolo_pose_labels)

        menu = QMenu("&Keypoints", self)
        self.menuBar().insertMenu(self._view_menu.menuAction(), menu)
        self._add_action(menu, "Keypoints Tool", lambda: self._set_tool(ToolType.KEYPOINT))
        self._add_action(menu, "Keypoint Schema for Class...", lambda: self._edit_keypoint_schema(), "Ctrl+K")
        self._add_action(menu, "Fit Box to Keypoints", self._fit_selected_box)
        self._add_action(menu, "Mirror Selected Instance", lambda: self._mirror_instance(self._selected_annotation()))
        self._add_action(menu, "Convert Selected Shape to Keypoint Instance", self._convert_selected_to_keypoints)
        menu.addSeparator()
        self._show_kp_names_action = self._add_action(menu, "Show All Keypoint Names", self._toggle_keypoint_names)
        self._show_kp_names_action.setCheckable(True)
        menu.addSeparator()
        self._add_action(menu, "Export YOLO Pose (for training)...", self._export_yolo_pose)
        self._keypoints_menu = menu

    def _connect_keypoint_signals(self):
        provider = self._schema_of
        self._scene.set_schema_provider(provider)
        tool = self._tools[ToolType.KEYPOINT]
        tool.set_schema_provider(provider)
        tool.set_annotation_lookup(self._current_annotation)
        tool.instance_created.connect(self._on_keypoint_instance_created)
        tool.keypoint_placed.connect(self._on_keypoint_placed)
        tool.keypoint_cleared.connect(lambda ann, i: self._set_keypoint_visibility(ann, i, NOT_LABELED))
        tool.schema_missing.connect(self._on_schema_missing)
        tool.pick_requested.connect(self._on_keypoint_pick)
        tool.next_keypoint_changed.connect(self._on_next_keypoint)

        self._scene.keypoint_moved.connect(self._on_keypoint_moved)
        self._scene.keypoint_clicked.connect(lambda ann_id, i: self._keypoint_panel.select_keypoint(i))
        self._scene.keypoint_context_requested.connect(self._on_keypoint_context)
        self._scene.annotation_deselected.connect(lambda: self._show_keypoint_class_preview())

        panel = self._keypoint_panel
        panel.visibility_changed.connect(
            lambda ann_id, i, v: self._set_keypoint_visibility(self._current_annotation(ann_id), i, v))
        panel.clear_requested.connect(
            lambda ann_id, i: self._set_keypoint_visibility(self._current_annotation(ann_id), i, NOT_LABELED))
        panel.place_requested.connect(self._arm_keypoint)
        panel.fit_box_requested.connect(lambda ann_id: self._fit_box(self._current_annotation(ann_id)))
        panel.mirror_requested.connect(lambda ann_id: self._mirror_instance(self._current_annotation(ann_id)))
        panel.edit_schema_requested.connect(lambda: self._edit_keypoint_schema())
        panel.keypoint_selected.connect(lambda ann_id, i: self._scene.highlight_keypoint(ann_id, i))
        self._class_panel.keypoint_schema_requested.connect(self._edit_keypoint_schema)

        show = self._settings.value("showKeypointNames", False, type=bool)
        self._show_kp_names_action.setChecked(show)
        self._scene.set_show_keypoint_names(show)
        self._show_keypoint_class_preview()

    # ------------------------------------------------------------------
    # Lookups
    # ------------------------------------------------------------------

    def _schema_of(self, class_id) -> Optional[KeypointSchema]:
        return self._project.keypoint_schema(class_id) if self._project else None

    def _current_annotation(self, ann_id):
        image = self._project.current_image if self._project else None
        return image.get_annotation(ann_id) if image and ann_id else None

    def _current_class(self):
        return self._class_panel.get_selected_class() if self._project else None

    # ------------------------------------------------------------------
    # Selection and panel
    # ------------------------------------------------------------------

    def _on_selection_changed_keypoints(self, ann):
        tool = self._tools[ToolType.KEYPOINT]
        if isinstance(ann, KeypointAnnotation):
            self._keypoint_panel.set_instance(ann, self._schema_of(ann.class_id))
            if self._current_tool is tool and tool.target is not ann:
                tool.set_target(ann)
        else:
            self._show_keypoint_class_preview()

    def _show_keypoint_class_preview(self):
        """Nothing (or no keypoint instance) selected: show the current class's keypoints."""
        cls = self._current_class()
        self._keypoint_panel.set_instance(None, cls.keypoints if cls else None, cls.name if cls else "")

    def _after_keypoints_changed(self, ann):
        if isinstance(ann, KeypointAnnotation) and self._keypoint_panel.annotation is ann:
            self._keypoint_panel.refresh()

    def _on_next_keypoint(self, ann, index: int):
        self._scene.highlight_keypoint(ann.id if ann else None, index if index >= 0 else None)
        panel = self._keypoint_panel
        if ann is not None and panel.annotation is not ann:
            panel.set_instance(ann, self._schema_of(ann.class_id))
        if ann is None and panel.annotation is not None:
            panel.set_next(-1)  # A new instance starts with the next click
            return
        panel.set_next(index)

    def _toggle_keypoint_names(self, checked: bool):
        self._scene.set_show_keypoint_names(checked)
        self._settings.setValue("showKeypointNames", checked)

    # ------------------------------------------------------------------
    # Tool events
    # ------------------------------------------------------------------

    def _on_keypoint_instance_created(self, ann: KeypointAnnotation):
        if not self._project or not self._project.current_image:
            return
        self._undo_stack.push(CreateKeypointsCommand(ann, self._handle_command))
        self._scene.select_annotation(ann.id)

    def _on_keypoint_placed(self, ann, index: int, x: float, y: float, visibility: int):
        name = self._keypoint_name(ann, index)

        def place(a):
            a.keypoints[index] = Keypoint(x, y, visibility)
        self._edit_keypoints(ann, f"Place keypoint {name}", place)

    def _on_schema_missing(self, class_id: int):
        if self._edit_keypoint_schema(class_id):
            self._tools[ToolType.KEYPOINT].set_class(*self._class_info(class_id))

    def _class_info(self, class_id):
        cls = self._project.get_class_by_id(class_id)
        return (cls.id, cls.name, cls.color) if cls else (class_id, str(class_id), "#45B7D1")

    def _on_keypoint_pick(self, scene_pos):
        ann = self._current_annotation(self._scene.get_annotation_at(scene_pos))
        if isinstance(ann, KeypointAnnotation):
            self._scene.select_annotation(ann.id)
            self._tools[ToolType.KEYPOINT].set_target(ann)
        else:
            self._update_status("Ctrl+click a keypoint instance to continue it")

    def _arm_keypoint(self, index: int):
        """Place / move keypoint `index` of the panel's instance with the next click."""
        ann = self._keypoint_panel.annotation
        if ann is None:
            return
        if self._current_tool is not self._tools[ToolType.KEYPOINT]:
            self._set_tool(ToolType.KEYPOINT)
        self._tools[ToolType.KEYPOINT].set_target(ann, index)
        self._canvas.setFocus()

    # ------------------------------------------------------------------
    # Edits (all undoable)
    # ------------------------------------------------------------------

    def _keypoint_name(self, ann, index: int) -> str:
        schema = self._schema_of(ann.class_id)
        return schema.names[index] if schema and index < len(schema.names) else f"point {index + 1}"

    def _edit_keypoints(self, ann, text: str, mutate):
        """Change an instance on the current image as one undo step; refit an automatic box."""
        image = self._project.current_image if self._project else None
        if not isinstance(ann, KeypointAnnotation) or image is None or image.get_annotation(ann.id) is not ann:
            return
        before = self._geometry_snapshot(ann)
        mutate(ann)
        if ann.auto_box:
            ann.fit_box(image.width, image.height)
        ann.touch()
        image.dirty = True
        self._scene.update_keypoints(ann)
        if ann.id == self._selected_annotation_id:
            self._properties_panel.refresh_geometry()
        self._after_keypoints_changed(ann)
        self._record_geometry_edit(ann, before, text)
        self._annotation_panel.set_annotations(image.annotations)
        self._annotation_panel.select_annotation(self._selected_annotation_id or "")
        self._update_save_state(clean=False)

    def _set_keypoint_visibility(self, ann, index: int, visibility: int):
        if not isinstance(ann, KeypointAnnotation) or not (0 <= index < len(ann.keypoints)):
            return
        kp = ann.keypoints[index]
        if visibility != NOT_LABELED and not kp.labeled:
            self._arm_keypoint(index)  # Needs a position first
            return
        name = self._keypoint_name(ann, index)

        def change(a):
            if visibility == NOT_LABELED:
                a.keypoints[index] = Keypoint()
            else:
                a.keypoints[index].visibility = visibility
        text = f"Delete keypoint {name}" if visibility == NOT_LABELED else \
            f"Mark {name} {VISIBILITY_NAMES[visibility]}"
        self._edit_keypoints(ann, text, change)

    def _on_keypoint_moved(self, ann_id: str, index: int, x: float, y: float):
        """A dot is being dragged (the drag as a whole is one undo step)."""
        ann = self._current_annotation(ann_id)
        if not isinstance(ann, KeypointAnnotation) or not (0 <= index < len(ann.keypoints)):
            return
        kp = ann.keypoints[index]
        if (kp.x, kp.y) == (x, y):
            return
        kp.x, kp.y = x, y
        image = self._project.current_image
        if ann.auto_box:
            ann.fit_box(image.width, image.height)
        ann.touch()
        image.dirty = True
        self._scene.update_keypoints(ann)
        if ann.id == self._selected_annotation_id:
            self._properties_panel.refresh_geometry()
        self._after_keypoints_changed(ann)
        self._update_save_state(clean=False)

    def _fit_box(self, ann):
        if not isinstance(ann, KeypointAnnotation):
            return
        if ann.num_labeled == 0:
            self._update_status("Place some keypoints first")
            return

        def fit(a):
            a.auto_box = True
        self._edit_keypoints(ann, "Fit box to keypoints", fit)

    def _mirror_instance(self, ann):
        """Flip left-right inside the box; left/right keypoints swap (through the schema's mirror partners)."""
        if not isinstance(ann, KeypointAnnotation):
            self._update_status("Select a keypoint instance first")
            return
        from .models.keypoints import mirror_keypoints
        schema = self._schema_of(ann.class_id)
        flip = schema.flip_idx if schema else []

        def mirror(a):
            a.keypoints = mirror_keypoints(a.keypoints, (a.x, a.y, a.width, a.height), flip)
        self._edit_keypoints(ann, "Mirror keypoints", mirror)

    def _fit_selected_box(self):
        ann = self._selected_annotation()
        if not isinstance(ann, KeypointAnnotation):
            self._update_status("Select a keypoint instance first")
            return
        self._fit_box(ann)

    def _on_keypoint_context(self, ann_id: str, index: int, screen_pos):
        ann = self._current_annotation(ann_id)
        if not isinstance(ann, KeypointAnnotation) or not (0 <= index < len(ann.keypoints)):
            return
        if ann_id != self._selected_annotation_id:
            self._scene.select_annotation(ann_id)
        self._keypoint_panel.select_keypoint(index)
        kp = ann.keypoints[index]
        menu = QMenu(self)
        title = menu.addAction(f"{index + 1}  {self._keypoint_name(ann, index)}")
        title.setEnabled(False)
        menu.addSeparator()
        for value, text in ((VISIBLE, "Visible"), (OCCLUDED, "Occluded")):
            action = menu.addAction(text)
            action.setCheckable(True)
            action.setChecked(kp.visibility == value)
            action.triggered.connect(lambda _=False, v=value: self._set_keypoint_visibility(ann, index, v))
        menu.addSeparator()
        menu.addAction("Move with Next Click").triggered.connect(lambda: self._arm_keypoint(index))
        menu.addAction("Delete Point").triggered.connect(
            lambda: self._set_keypoint_visibility(ann, index, NOT_LABELED))
        menu.exec(screen_pos)

    # ------------------------------------------------------------------
    # Schemas
    # ------------------------------------------------------------------

    def _edit_keypoint_schema(self, class_id: Optional[int] = None) -> bool:
        """Edit (or define) a class's keypoints; existing instances are remapped. Returns True if changed."""
        if not self._project:
            return False
        if class_id is None:
            ann = self._selected_annotation()
            if isinstance(ann, KeypointAnnotation):
                class_id = ann.class_id
            else:
                cls = self._current_class()
                class_id = cls.id if cls else None
        cls = self._project.get_class_by_id(class_id) if class_id is not None else None
        if cls is None:
            QMessageBox.information(self, "Keypoint Schema", "Create or select a class first.")
            return False

        from .widgets.keypoint_widgets import KeypointSchemaDialog
        instances = [a for img in self._project.images for a in img.annotations
                     if isinstance(a, KeypointAnnotation) and a.class_id == cls.id]
        others = {c.name: c.keypoints for c in self._project.classes
                  if c.keypoints is not None and c.id != cls.id}
        dialog = KeypointSchemaDialog(cls.name, cls.keypoints, others, len(instances), self,
                                      example=self._schema_example(cls.id))
        if dialog.exec() != KeypointSchemaDialog.Accepted:
            return False

        before = cls.keypoints
        after = None if dialog.removed else dialog.schema()
        changes = []
        if after is not None:
            mapping = dialog.mapping()
            for ann in instances:
                old = ann.keypoints_snapshot()
                if before is None:
                    ann.resize_keypoints(after.num_keypoints)  # Points so far stay in order
                else:
                    ann.remap_keypoints(mapping)
                new = ann.keypoints_snapshot()
                if new != old:
                    changes.append((ann, old, new))
        cls.keypoints = after
        text = f"Keypoint schema of {cls.name}"
        self._undo_stack.push(KeypointSchemaCommand(cls, before, after, changes, self._after_schema_change, text))
        self._after_schema_change(cls)
        return True

    def _schema_example(self, class_id: int):
        """
        (image path, instance) to plot the class's keypoints on in the schema
        editor: the selected instance, else the one with the most keypoints
        placed (the current image first). None when the class has none yet.
        """
        selected = self._selected_annotation()
        if isinstance(selected, KeypointAnnotation) and selected.class_id == class_id and selected.num_labeled:
            return self._project.current_image.path, selected
        best, best_key = None, None
        current = self._project.current_image
        for img in self._project.images:
            for ann in img.annotations:
                if isinstance(ann, KeypointAnnotation) and ann.class_id == class_id and ann.num_labeled:
                    key = (ann.num_labeled, img is current, not ann.is_proposed)
                    if best_key is None or key > best_key:
                        best, best_key = (img.path, ann), key
        return best

    def _after_schema_change(self, cls):
        """Redraw and refresh everything that shows the class's keypoints."""
        for img in self._project.images:
            if any(isinstance(a, KeypointAnnotation) and a.class_id == cls.id for a in img.annotations):
                img.dirty = True
        image = self._project.current_image
        if image:
            image.dirty = True
            for ann in image.annotations:
                if isinstance(ann, KeypointAnnotation) and ann.class_id == cls.id:
                    self._scene.update_keypoints(ann)
        self._class_panel.set_classes(self._project.classes)
        selected = self._selected_annotation()
        if isinstance(selected, KeypointAnnotation):
            self._keypoint_panel.set_instance(selected, self._schema_of(selected.class_id))
        else:
            self._show_keypoint_class_preview()
        tool = self._tools[ToolType.KEYPOINT]
        tool.set_class(*tool._class)  # Re-announce the next keypoint
        self._update_save_state(clean=False)

    def _remap_instance_to_class(self, ann, old_class_id: int):
        """An instance changed class: keep keypoints with the same name in the new class's schema."""
        if not isinstance(ann, KeypointAnnotation):
            return
        new = self._schema_of(ann.class_id)
        if new is None:
            self._update_status(f"'{ann.class_name}' has no keypoint schema: the keypoints were kept as they are")
            return
        old = self._schema_of(old_class_id)
        if old is not None and [n.lower() for n in old.names] == [n.lower() for n in new.names]:
            return
        if old is None:
            ann.resize_keypoints(new.num_keypoints)
        else:
            ann.remap_keypoints(schema_mapping_by_name(old, new))

    def _fit_instance_to_schema(self, ann: KeypointAnnotation, names=None):
        """
        Model predictions: give the class a schema from the model's keypoint
        names when it has none, else pad / trim the points to the schema.
        """
        cls = self._project.get_class_by_id(ann.class_id) if self._project else None
        if cls is None:
            return
        k = len(ann.keypoints)
        if cls.keypoints is None:
            names = list(names) if names and len(names) == k else [f"kp_{i + 1}" for i in range(k)]
            cls.keypoints = KeypointSchema(names=names)
            self._class_panel.set_classes(self._project.classes)
        elif cls.keypoints.num_keypoints != k:
            ann.resize_keypoints(cls.keypoints.num_keypoints)

    def _convert_selected_to_keypoints(self):
        ann = self._selected_annotation()
        if ann is None:
            self._update_status("Select a shape first")
            return
        if isinstance(ann, KeypointAnnotation):
            self._update_status("The shape already is a keypoint instance")
            return
        schema = self._schema_of(ann.class_id)
        if schema is None:
            if not self._edit_keypoint_schema(ann.class_id):
                return
            schema = self._schema_of(ann.class_id)
            if schema is None:
                return
        new = shape_ops.to_keypoints(ann, schema)
        self._undo_stack.beginMacro("Convert to keypoint instance")
        self._undo_stack.push(self._create_command(new))
        self._undo_stack.push(self._delete_command(ann))
        self._undo_stack.endMacro()
        self._scene.select_annotation(new.id)
        self._set_tool(ToolType.KEYPOINT)
        self._tools[ToolType.KEYPOINT].set_target(new)

    # ------------------------------------------------------------------
    # Export / import
    # ------------------------------------------------------------------

    def _commit_tool_work(self):
        if self._current_tool:
            self._current_tool.on_image_changing()

    def _go_to_image_by_name(self, name: str, ann_id=None):
        for i, img in enumerate(self._project.images):
            if img.filename == name:
                self._go_to_issue(i, ann_id or "")
                return

    def _export_yolo_pose(self):
        if not self._project or not self._project.images:
            QMessageBox.information(self, "Export YOLO Pose", "No images to export.")
            return
        self._commit_tool_work()
        from .widgets.keypoint_widgets import PoseExportDialog
        dialog = PoseExportDialog(self._project, "yolo", self)
        dialog.issue_activated.connect(self._go_to_image_by_name)
        if dialog.exec() != PoseExportDialog.Accepted:
            return
        self._export_with_split("Export YOLO Pose", "pose", pose_options=dialog.options)

    def _export_keypoints(self, target: str):
        from .widgets.keypoint_widgets import PoseExportDialog, FORMAT_TITLES
        from .io import keypoint_io
        title = f"Export {FORMAT_TITLES[target]}"
        if not self._confirm_export_labels(title):
            return
        dialog = PoseExportDialog(self._project, target, self)
        dialog.issue_activated.connect(self._go_to_image_by_name)
        if dialog.exec() != PoseExportDialog.Accepted:
            return

        name = self._project.name or "annotations"
        if target == "datumaro":
            path = QFileDialog.getExistingDirectory(self, f"{title} - choose output folder")
        else:
            default, filt = {
                "cvat": ("annotations.xml", "CVAT XML (*.xml)"),
                "json": (f"{name}_keypoints.json", "JSON Files (*.json)"),
                "csv": (f"{name}_keypoints.csv", "CSV Files (*.csv)"),
            }[target]
            path, _ = QFileDialog.getSaveFileName(self, title, default, filt)
        if not path:
            return

        run = {"cvat": keypoint_io.export_cvat_xml, "datumaro": keypoint_io.export_datumaro,
               "json": keypoint_io.export_keypoints_json, "csv": keypoint_io.export_keypoints_csv}[target]
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            counts = run(self._project, path)
        except Exception as e:
            import traceback
            traceback.print_exc()
            QMessageBox.warning(self, title, f"Export failed:\n{e}")
            return
        finally:
            QApplication.restoreOverrideCursor()
        where = str(Path(path) / "annotations" / "default.json") if target == "datumaro" else path
        summary = ", ".join(f"{v} {k}" for k, v in counts.items())
        QMessageBox.information(self, title, f"Exported {summary} to:\n{where}")

    def _import_yolo_pose_labels(self):
        if not self._project or not self._project.current_image:
            QMessageBox.warning(self, "Import", "No image loaded")
            return
        from .io import YOLOExporter
        from .io.keypoint_io import find_pose_yaml, read_pose_yaml, import_yolo_pose, parse_skeleton
        image = self._project.current_image
        title = "Import YOLO Pose Labels"

        label_file = YOLOExporter.find_label_file(image.path)
        if label_file:
            reply = QMessageBox.question(self, title, f"Found label file:\n{label_file}\n\nImport these labels?",
                                         QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel)
            if reply == QMessageBox.Cancel:
                return
            if reply == QMessageBox.No:
                label_file = None
        if not label_file:
            label_file, _ = QFileDialog.getOpenFileName(self, "Select YOLO Pose Label File", "", "Text Files (*.txt)")
            if not label_file:
                return

        yaml_path = find_pose_yaml(label_file)
        info = {"names": {}, "flip_idx": [], "kpt_names": {}}
        if yaml_path:
            info = read_pose_yaml(yaml_path)
            kpt_shape = info["kpt_shape"]
        else:
            text, ok = QInputDialog.getText(
                self, title, "No data.yaml with kpt_shape found next to the labels.\n"
                             "Keypoints per object and values per keypoint (e.g. 17, 3):", text="17, 3")
            if not ok:
                return
            try:
                kpt_shape = [int(v) for v in text.replace(" ", "").split(",")]
                assert len(kpt_shape) == 2 and kpt_shape[0] > 0 and kpt_shape[1] in (2, 3)
            except (ValueError, AssertionError):
                QMessageBox.warning(self, title, "Enter two numbers, e.g. 17, 3")
                return
        try:
            rows = import_yolo_pose(label_file, image.width, image.height, kpt_shape)
        except (OSError, ValueError) as e:
            QMessageBox.warning(self, title, str(e))
            return
        if not rows:
            QMessageBox.information(self, title, "No objects in the label file.")
            return

        k = int(kpt_shape[0])
        annotations, problems = [], set()
        labelmap = YOLOExporter.find_labelmap(label_file) or []
        for row in rows:
            idx = row["class_index"]
            name = info["names"].get(idx) or (labelmap[idx] if idx < len(labelmap) else str(idx))
            class_id, class_name, color = self._class_for_name(name)
            cls = self._project.get_class_by_id(class_id)
            if cls.keypoints is None:
                names = info["kpt_names"].get(idx) or info["kpt_names"].get(str(idx))
                names = [str(n) for n in names] if names and len(names) == k else [f"kp_{i + 1}" for i in range(k)]
                flip = [int(i) for i in info["flip_idx"]] if len(info["flip_idx"]) == k else []
                skeleton = [tuple(e) for e in parse_skeleton(info.get("skeleton"), k)]
                cls.keypoints = KeypointSchema(names=names, flip_idx=flip, skeleton=skeleton)
            elif cls.keypoints.num_keypoints != k:
                problems.add(f"'{cls.name}' has {cls.keypoints.num_keypoints} keypoints, the file has {k}")
                continue
            x, y, w, h = row["box"]
            annotations.append(KeypointAnnotation(
                class_id=class_id, class_name=class_name, color=color, source=AnnotationSource.MANUAL,
                confidence=row["confidence"], x=x, y=y, width=w, height=h, auto_box=False,
                keypoints=[Keypoint(*p) for p in row["keypoints"]]))
        if annotations:
            self._undo_stack.beginMacro("Import YOLO Pose labels")
            for ann in annotations:
                self._undo_stack.push(CreateKeypointsCommand(ann, self._handle_command))
            self._undo_stack.endMacro()
            self._class_panel.set_classes(self._project.classes)
            self._properties_panel.set_classes(self._project.classes)
        message = f"Imported {len(annotations)} keypoint instance(s) (kpt_shape {list(kpt_shape)})"
        if problems:
            message += "\n\nSkipped:\n" + "\n".join(sorted(problems))
        QMessageBox.information(self, title, message)
