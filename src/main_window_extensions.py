"""
Further main-window features, kept out of main_window.py:

- View: image adjustments (display only), minimap, crosshair, onion skin
  (previous image overlaid), jump to the next unlabelled image / image with proposals
- Data: per-class typed attributes, image-level tags, annotator name

MainWindow calls the _setup_extensions / _on_*_extensions hooks.
"""
import json
import logging

from PySide6.QtCore import Qt
from PySide6.QtGui import QShortcut
from PySide6.QtWidgets import QDockWidget, QInputDialog, QLabel, QMessageBox

from .commands import SetValueCommand
from .models.attributes import current_annotator, default_values, set_current_annotator

log = logging.getLogger(__name__)


class ExtensionsMixin:
    """Expects the attributes MainWindow sets up (_project, _scene, _canvas, _settings, menus...)."""

    # ------------------------------------------------------------------
    # Setup hooks
    # ------------------------------------------------------------------
    def _setup_extensions(self):
        dock_features = (QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable
                         | QDockWidget.DockWidgetClosable)
        self._setup_view_extensions(dock_features)
        self._setup_data_extensions(dock_features)
        self._setup_shape_ops()
        self._setup_data_tools()

    def _restore_extension_state(self):
        s = self._settings
        try:
            data = s.value("displaySettings", "")
            if data:
                from .canvas.display_adjust import DisplaySettings
                self._adjust_panel.set_settings(DisplaySettings.from_dict(json.loads(data)), emit=False)
                self._scene.set_display_settings(self._adjust_panel.settings())
        except Exception as e:
            log.warning("Could not restore display settings: %s", e)
        set_current_annotator(s.value("annotatorName", "", type=str))
        self._update_annotator_label()
        self._minimap_action.setChecked(s.value("minimap", True, type=bool))
        self._crosshair_action.setChecked(s.value("crosshair", False, type=bool))

    def _save_extension_state(self):
        s = self._settings
        if self._adjust_panel.keep_for_all_images:
            s.setValue("displaySettings", json.dumps(self._adjust_panel.settings().to_dict()))
        else:
            s.remove("displaySettings")
        s.setValue("minimap", self._minimap_action.isChecked())
        s.setValue("crosshair", self._crosshair_action.isChecked())

    def _on_image_loaded_extensions(self):
        """The current image was (re)loaded into the canvas."""
        if not self._adjust_panel.keep_for_all_images and not self._scene.display_settings.is_identity:
            self._adjust_panel.reset()
        self._adjust_panel.set_high_depth(self._scene.is_high_depth)
        item = self._scene._image_item
        self._canvas.minimap.set_pixmap(item.pixmap() if item is not None else None)
        self._update_onion_skin()
        image = self._project.current_image if self._project else None
        self._tags_panel.set_image_tags(image.tags if image else [], enabled=image is not None)

    def _on_project_changed_extensions(self):
        names = self._project.tag_definitions if self._project else []
        self._tags_panel.set_definitions(names)
        self._images_panel.set_tag_names(names)
        assignees = sorted({img.assigned_to for img in self._project.images if img.assigned_to}) \
            if self._project else []
        self._images_panel.set_assignees(assignees, current_annotator())
        image = self._project.current_image if self._project else None
        self._tags_panel.set_image_tags(image.tags if image else [], enabled=image is not None)

    # ------------------------------------------------------------------
    # View: adjustments, minimap, crosshair, onion skin, jumps
    # ------------------------------------------------------------------
    def _setup_view_extensions(self, dock_features):
        from .widgets.adjust_panel import AdjustPanel
        self._adjust_dock = QDockWidget("Image Adjustments", self)
        self._adjust_dock.setObjectName("AdjustDock")
        self._adjust_dock.setFeatures(dock_features)
        self._adjust_dock.setAllowedAreas(Qt.AllDockWidgetAreas)
        self._adjust_panel = AdjustPanel()
        self._adjust_dock.setWidget(self._adjust_panel)
        self.addDockWidget(Qt.RightDockWidgetArea, self._adjust_dock)
        self.tabifyDockWidget(self._sam3_dock, self._adjust_dock)
        self._annotation_dock.raise_()
        self._adjust_panel.settings_changed.connect(self._scene.set_display_settings)

        v = self._view_menu
        v.addSeparator()
        v.addAction(self._adjust_dock.toggleViewAction())
        self._minimap_action = self._add_toggle(v, "Minimap", self._canvas.minimap.set_enabled, checked=True)
        self._crosshair_action = self._add_toggle(v, "Crosshair", self._canvas.set_crosshair_visible, "X")
        self._onion_action = self._add_toggle(v, "Show Previous Image Faintly (Onion Skin)",
                                              lambda on: self._update_onion_skin(), "Ctrl+Shift+O")

        nav = v.addMenu("Go To")
        self._add_action(nav, "Next Unlabelled Image", lambda: self._jump_to(self._is_unlabelled), "U")
        self._add_action(nav, "Next Image with Proposals", lambda: self._jump_to(self._has_proposals), "J")
        self._add_action(nav, "Previous Unlabelled Image",
                         lambda: self._jump_to(self._is_unlabelled, backwards=True), "Shift+U")
        self._add_action(nav, "Previous Image with Proposals",
                         lambda: self._jump_to(self._has_proposals, backwards=True), "Shift+J")

    def _add_toggle(self, menu, text, slot, shortcut=None, checked=False):
        """Checkable action whose slot also runs on setChecked() (triggered only fires on clicks)."""
        action = menu.addAction(text)
        action.setCheckable(True)
        action.setChecked(checked)
        if shortcut:
            action.setShortcut(shortcut)
        action.toggled.connect(slot)
        return action

    def _update_onion_skin(self):
        path = None
        if (self._onion_action.isChecked() and self._project
                and 0 < self._project.current_image_index < len(self._project.images)):
            path = self._project.images[self._project.current_image_index - 1].path
        self._scene.set_onion_image(path)

    @staticmethod
    def _is_unlabelled(image) -> bool:
        return not image.labels

    @staticmethod
    def _has_proposals(image) -> bool:
        return any(a.is_proposed for a in image.annotations)

    def _next_matching_index(self, predicate, backwards: bool = False):
        if not self._project or not self._project.images:
            return None
        n = len(self._project.images)
        cur = self._project.current_image_index
        step = -1 if backwards else 1
        for k in range(1, n):
            i = (cur + step * k) % n
            if predicate(self._project.images[i]):
                return i
        return None

    def _jump_to(self, predicate, backwards: bool = False):
        index = self._next_matching_index(predicate, backwards)
        if index is None:
            self._update_status("No other image matches")
            return
        self._go_to_image(index)

    # ------------------------------------------------------------------
    # Data: attributes, image tags, annotator
    # ------------------------------------------------------------------
    def _setup_data_extensions(self, dock_features):
        from .widgets.tags_panel import TagsPanel
        self._tags_dock = QDockWidget("Image Tags", self)
        self._tags_dock.setObjectName("TagsDock")
        self._tags_dock.setFeatures(dock_features)
        self._tags_dock.setAllowedAreas(Qt.AllDockWidgetAreas)
        self._tags_panel = TagsPanel()
        self._tags_dock.setWidget(self._tags_panel)
        self.addDockWidget(Qt.LeftDockWidgetArea, self._tags_dock)
        self.tabifyDockWidget(self._images_dock, self._tags_dock)
        self._images_dock.raise_()
        self._view_menu.addAction(self._tags_dock.toggleViewAction())
        self._tags_panel.tags_changed.connect(self._set_current_image_tags)
        self._tags_panel.tag_added.connect(self._add_tag_definition)
        self._tags_panel.tag_removed.connect(self._remove_tag_definition)
        self._tags_panel.tag_renamed.connect(self._rename_tag_definition)
        for i in range(9):
            QShortcut(f"Alt+{i + 1}", self, lambda i=i: self._tags_panel.toggle_index(i))

        self._class_panel.attributes_requested.connect(self._edit_class_attributes)
        self._properties_panel.attribute_changed.connect(self._on_attribute_changed)

        e = self._edit_menu
        e.addSeparator()
        self._add_action(e, "Class Attributes...", lambda: self._edit_class_attributes(None))
        self._add_action(e, "Annotator Name...", self._ask_annotator_name)
        self._annotator_label = QLabel()
        self._annotator_label.setStyleSheet("color: gray; padding: 0 6px;")
        self.statusBar().addPermanentWidget(self._annotator_label)

    # -- annotator --------------------------------------------------------
    def _ask_annotator_name(self):
        name, ok = QInputDialog.getText(
            self, "Annotator Name",
            "Your name or initials. New shapes, accepted proposals and reviewed images\n"
            "record it, so Dataset Statistics can show who did what:",
            text=current_annotator())
        if ok:
            set_current_annotator(name)
            self._settings.setValue("annotatorName", current_annotator())
            self._update_annotator_label()
            self._on_project_changed_extensions()  # "My images" filter follows the name

    def _update_annotator_label(self):
        name = current_annotator()
        self._annotator_label.setText(f"Annotator: {name}" if name else "Annotator: (not set)")
        self._annotator_label.setToolTip("Edit → Annotator Name")

    # -- attributes -------------------------------------------------------
    def _apply_attribute_defaults(self, ann):
        """Fill attributes a new annotation has no value for with the class's defaults."""
        if not self._project:
            return
        cls = self._project.get_class_by_id(ann.class_id)
        if cls and cls.attributes:
            for name, value in default_values(cls.attributes).items():
                ann.attributes.setdefault(name, value)

    def _edit_class_attributes(self, class_id=None):
        if not self._project:
            return
        cls = (self._project.get_class_by_id(class_id) if class_id is not None
               else self._class_panel.get_selected_class())
        if cls is None:
            QMessageBox.information(self, "Class Attributes", "Select a class first.")
            return
        from .widgets.attributes_dialog import AttributesDialog
        dialog = AttributesDialog(cls.name, cls.attributes, self)
        if dialog.exec() != AttributesDialog.Accepted:
            return
        before, after = list(cls.attributes), dialog.attributes()
        if [a.to_dict() for a in before] == [a.to_dict() for a in after]:
            return

        def apply(defs, cls=cls):
            cls.attributes = list(defs)
            self._properties_panel.set_classes(self._project.classes)
            self._properties_panel.set_annotation(self._selected_annotation())
            self._update_save_state(clean=False)
        self._undo_stack.push(SetValueCommand(f"Attributes of {cls.name}", apply, before, after,
                                              project_wide=True))

    def _on_attribute_changed(self, ann_id: str, name: str, value):
        image = self._project.current_image if self._project else None
        ann = image.get_annotation(ann_id) if image else None
        if ann is None:
            return
        before = dict(ann.attributes)
        after = dict(before)
        if value is None:
            after.pop(name, None)
        else:
            after[name] = value

        def apply(values, ann=ann, image=image):
            ann.attributes = dict(values)
            ann.touch()
            image.dirty = True
            if ann.id == self._selected_annotation_id:
                self._properties_panel.set_annotation(ann)
            self._update_save_state(clean=False)
        self._undo_stack.push(SetValueCommand(f"Set {name}", apply, before, after))

    # -- image tags -------------------------------------------------------
    def _set_current_image_tags(self, tags):
        image = self._project.current_image if self._project else None
        if image is None or list(tags) == image.tags:
            return

        def apply(values, image=image):
            image.tags = list(values)
            image.dirty = True
            if image is self._project.current_image:
                self._tags_panel.set_image_tags(image.tags)
            self._update_save_state(clean=False)
        self._undo_stack.push(SetValueCommand("Set image tags", apply, list(image.tags), list(tags)))

    def _tag_snapshot(self):
        return (list(self._project.tag_definitions), [list(img.tags) for img in self._project.images])

    def _apply_tag_snapshot(self, snapshot):
        definitions, per_image = snapshot
        self._project.tag_definitions = list(definitions)
        for img, tags in zip(self._project.images, per_image):
            if img.tags != tags:
                img.tags = list(tags)
                img.dirty = True
        self._on_project_changed_extensions()
        self._images_panel.refresh()
        self._update_save_state(clean=False)

    def _change_tags(self, text: str, change):
        if not self._project:
            return
        before = self._tag_snapshot()
        definitions, per_image = change(*self._tag_snapshot())
        self._undo_stack.push(SetValueCommand(text, self._apply_tag_snapshot, before,
                                              (definitions, per_image), project_wide=True))

    def _add_tag_definition(self, name: str):
        self._change_tags(f"Add tag {name}", lambda defs, per: (defs + [name], per))

    def _remove_tag_definition(self, name: str):
        used = sum(1 for img in self._project.images if name in img.tags)
        if used and QMessageBox.question(
                self, "Remove Tag", f"'{name}' is on {used} image(s). Remove it from the project and "
                f"those images? (Can be undone.)", QMessageBox.Yes | QMessageBox.No) != QMessageBox.Yes:
            return
        self._change_tags(f"Remove tag {name}", lambda defs, per: (
            [d for d in defs if d != name], [[t for t in tags if t != name] for tags in per]))

    def _rename_tag_definition(self, old: str, new: str):
        self._change_tags(f"Rename tag {old}", lambda defs, per: (
            [new if d == old else d for d in defs], [[new if t == old else t for t in tags] for tags in per]))

