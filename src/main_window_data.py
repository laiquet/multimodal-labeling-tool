"""
Data features of the main window, kept out of main_window.py:

- File → Import: Pascal VOC, LabelMe, CVAT XML, COCO (instances + keypoints)
- File → Export → YOLO Tiles: a tiled dataset for small objects in large images
- File → Import → Video Frames; SAM → Propagate with SAM 2 Video
- Data → Retrain & Propose (fine-tune on the reviewed labels, then propose on the rest)
- Review → Find Label Errors with a Model
- Review → Assign Images to Annotators ("My images" filter); Compare Annotators
  → Merge B into the Project (consensus: disagreements become proposals)
- Data → Find Similar Images / Near-Duplicates (CLIP or basic features)
- Data → Suggest Image Tags (YOLO classifier trained on tags in Train YOLO)
- Measure: scale for one image, project measurements CSV, HTML report with
  growth curves of objects followed across images (object IDs)

Each import is one undo step (Edit → Undo puts the project back as it was).
"""
import logging
from pathlib import Path

import numpy as np

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog, QFormLayout, QMessageBox,
    QProgressDialog, QSpinBox,
)

from .commands import SetValueCommand

log = logging.getLogger(__name__)


class DataToolsMixin:
    def _setup_data_tools(self):
        menu = self._import_menu
        menu.addSeparator()
        from .io.importers import FORMATS
        for fmt, text in FORMATS.items():
            self._add_action(menu, text + "...", lambda checked=False, f=fmt: self._import_other_format(f))
        self._add_action(menu, "Video Frames...", self._import_video_frames)
        self._sam_menu.addSeparator()
        self._add_action(self._sam_menu, "Propagate Selected Shape with SAM 2 Video...", self._propagate_video)
        self._export_menu.addSeparator()
        self._add_action(self._export_menu, "YOLO Tiles (Small Objects)...", self._export_tiles)

        self._review_menu.addSeparator()
        self._add_action(self._review_menu, "Accept All Proposals in Project...", self._accept_project_proposals)
        self._add_action(self._review_menu, "Find Label Errors with a Model...", self._show_error_finder)
        self._add_action(self._review_menu, "Assign Images to Annotators...", self._assign_images)
        self._add_action(self._review_menu, "Next Image Assigned to Me", self._next_assigned_image, "Ctrl+J")

        d = self._data_menu
        d.addSeparator()
        self._add_action(d, "Retrain && Propose...", self._retrain_and_propose)
        self._add_action(d, "Find Similar Images / Near-Duplicates...", self._show_similarity)
        self._add_action(d, "Suggest Image Tags with a Classifier...", lambda: self._show_tag_predict(""))

        m = self._measure_menu
        m.addSeparator()
        self._add_action(m, "Set Scale for This Image Only...", self._set_image_scale_dialog)
        self._add_action(m, "Use Project Scale for This Image", lambda: self._apply_scale(0.0, image_only=True))
        m.addSeparator()
        self._add_action(m, "Export Project Measurements (CSV)...", self._export_project_measurements)
        self._add_action(m, "Measurement Report (HTML)...", self._measurement_report)

    # -- project snapshots (undo for project-wide changes) ---------------------
    def _project_snapshot(self):
        p = self._project
        return {
            "classes": [(c, c.keypoints, list(c.attributes)) for c in p.classes],
            "tags": list(p.tag_definitions),
            "images": [(img, list(img.annotations), list(img.tags), img.width, img.height, img.assigned_to)
                       for img in p.images],
            "image_list": list(p.images),
            "current": p.current_image_index,
        }

    def _restore_project_snapshot(self, snap):
        p = self._project
        p.classes = [c for c, _, _ in snap["classes"]]
        for c, keypoints, attributes in snap["classes"]:
            c.keypoints, c.attributes = keypoints, list(attributes)
        p.tag_definitions = list(snap["tags"])
        if "image_list" in snap and p.images != snap["image_list"]:
            p.images = list(snap["image_list"])
            p.current_image_index = min(max(snap["current"], 0), max(len(p.images) - 1, 0))
            self._images_panel.set_images(p.images, p.current_image_index)
        for img, annotations, tags, width, height, assigned_to in snap["images"]:
            if img.annotations != annotations or img.tags != tags or img.assigned_to != assigned_to:
                img.dirty = True
            img.assigned_to = assigned_to
            img.annotations = list(annotations)
            img.labeled = bool(annotations)
            img.tags = list(tags)
            img.width, img.height = width, height
        self._after_project_wide_change()

    def _after_project_wide_change(self):
        """Refresh everything that shows project content (keeps the selected class)."""
        if self._project:
            self._class_panel.set_classes(self._project.classes)
            self._properties_panel.set_classes(self._project.classes)
        self._on_project_changed_features()
        self._on_project_changed_extensions()
        if self._project and self._project.current_image:
            self._load_current_image()
        self._update_save_state(clean=False)

    def _push_project_change(self, text: str, before, after):
        self._undo_stack.push(SetValueCommand(text, self._restore_project_snapshot, before, after,
                                              project_wide=True))

    # -- imports -------------------------------------------------------------------
    def _import_other_format(self, fmt: str):
        # DeepLabCut labels bring their own images: they can start a project
        if fmt != "dlc" and (not self._project or not self._project.images):
            QMessageBox.warning(self, "Import", "Open images first: labels are matched to them by file name.")
            return
        from .io.importers import FORMATS
        default = str(Path(self._project.images[0].path).parent) if self._project and self._project.images else ""
        start = self._settings.value("lastImportDir", default, type=str)
        if fmt in ("voc", "labelme"):
            path = QFileDialog.getExistingDirectory(self, f"Import {FORMATS[fmt]}", start)
        elif fmt == "dlc":
            path, _ = QFileDialog.getOpenFileName(
                self, f"Import {FORMATS[fmt]}", start,
                "DeepLabCut (config.yaml CollectedData*.csv CollectedData*.h5);;All Files (*)")
            if path and not self._project:
                from .models import Project
                self._set_project(Project(name=Path(path).parent.name, root_path=str(Path(path).parent)))
        else:
            pattern = "XML Files (*.xml)" if fmt == "cvat" else "JSON Files (*.json)"
            path, _ = QFileDialog.getOpenFileName(self, f"Import {FORMATS[fmt]}", start, pattern)
        if not path:
            return
        self._settings.setValue("lastImportDir", str(Path(path).parent if Path(path).is_file() else path))
        result = self._run_import(fmt, path)
        if result is None:
            return
        message = result.summary()
        if result.unmatched[:10]:
            message += "\n\nNot in the project:\n" + "\n".join(result.unmatched[:10])
            if len(result.unmatched) > 10:
                message += f"\n... and {len(result.unmatched) - 10} more"
        QMessageBox.information(self, "Import", message)

    def _run_import(self, fmt: str, path: str):
        """Import and record one undo step; returns the ImportResult (None on error)."""
        from .io.importers import import_labels
        before = self._project_snapshot()
        try:
            result = import_labels(self._project, fmt, path)
        except Exception as e:
            log.exception("Import failed")
            self._restore_project_snapshot(before)
            QMessageBox.warning(self, "Import", f"Could not import {path}:\n\n{e}")
            return None
        after = self._project_snapshot()
        self._push_project_change(f"Import {fmt.upper()}", before, after)
        self._update_status(result.summary())
        return result

    # -- tiled export ------------------------------------------------------------------
    def _export_tiles(self):
        if self._project and not any(img.annotations for img in self._project.images):
            QMessageBox.information(self, "Export Tiles", "There are no labels to export.")
            return
        if not self._confirm_export_labels("Export YOLO Tiles"):
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("Export YOLO Tiles")
        form = QFormLayout(dialog)
        tile = QSpinBox()
        tile.setRange(64, 8192)
        tile.setSingleStep(64)
        tile.setValue(self._settings.value("tileSize", 640, type=int))
        form.addRow("Tile size (px):", tile)
        overlap = QDoubleSpinBox()
        overlap.setRange(0.0, 0.5)
        overlap.setSingleStep(0.05)
        overlap.setValue(0.2)
        form.addRow("Overlap:", overlap)
        task = QComboBox()
        task.addItems(["detect", "segment", "obb"])
        form.addRow("Task:", task)
        visible = QDoubleSpinBox()
        visible.setRange(0.0, 1.0)
        visible.setSingleStep(0.05)
        visible.setValue(0.3)
        visible.setToolTip("Labels with less of their area inside a tile are left out of that tile")
        form.addRow("Min. visible part:", visible)
        empty = QDoubleSpinBox()
        empty.setRange(0.0, 1.0)
        empty.setSingleStep(0.05)
        empty.setValue(0.1)
        empty.setToolTip("Share of tiles without labels kept as background examples")
        form.addRow("Keep empty tiles:", empty)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if dialog.exec() != QDialog.Accepted:
            return
        folder = QFileDialog.getExistingDirectory(self, "Export Tiles To")
        if not folder:
            return
        self._settings.setValue("tileSize", tile.value())
        from .io.tiling import export_tiles
        progress = QProgressDialog("Writing tiles...", "Cancel", 0, 100, self)
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(300)

        def step(i, n):
            progress.setMaximum(n)
            progress.setValue(i)
            return not progress.wasCanceled()
        try:
            report = export_tiles(self._project, folder, tile.value(), overlap.value(), task.currentText(),
                                  visible.value(), empty.value(), progress=step)
        except Exception as e:
            log.exception("Tiled export failed")
            QMessageBox.warning(self, "Export Tiles", f"Export failed:\n\n{e}")
            return
        finally:
            progress.close()
        QMessageBox.information(
            self, "Export Tiles",
            f"{report.tiles} tiles with {report.labels} labels from {report.images} images.\n"
            f"{report.dropped_cut} label parts left out (less than {visible.value():.0%} visible); "
            f"{report.empty_tiles_skipped} empty tiles skipped.\n\n{folder}")

    # -- measurements ---------------------------------------------------------------------
    def _set_image_scale_dialog(self):
        if not self._require_image():
            return
        from PySide6.QtWidgets import QInputDialog
        from .models import image_scale
        image = self._project.current_image
        value, ok = QInputDialog.getDouble(
            self, "Scale for This Image", f"Millimetres per pixel for {image.filename}:",
            image_scale(self._project, image) or 0.1, 0.0, 1e4, 6)
        if ok:
            self._apply_scale(value, image_only=True)

    def _measure_with_progress(self, title: str):
        from .io.report import project_measurements
        progress = QProgressDialog("Measuring objects...", "Cancel", 0, len(self._project.images), self)
        progress.setWindowTitle(title)
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(400)

        def step(i, n):
            progress.setValue(i)
            return not progress.wasCanceled()
        try:
            rows = project_measurements(self._project, progress=step)
        finally:
            progress.close()
        return None if progress.wasCanceled() else rows

    def _export_project_measurements(self):
        if not self._project:
            return
        rows = self._measure_with_progress("Export Measurements")
        if rows is None:
            return
        if not rows:
            QMessageBox.information(self, "Export Measurements", "There are no labels to measure.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export Measurements", "measurements.csv", "CSV Files (*.csv)")
        if not path:
            return
        from .io.measure import write_measurements_csv
        try:
            write_measurements_csv(path, rows)
        except OSError as e:
            QMessageBox.warning(self, "Export Measurements", f"Could not write:\n{path}\n\n{e}")
            return
        self._update_status(f"Exported {len(rows)} object(s) to {path}")

    def _measurement_report(self):
        if not self._project:
            return
        rows = self._measure_with_progress("Measurement Report")
        if rows is None:
            return
        if not rows:
            QMessageBox.information(self, "Measurement Report", "There are no labels to measure.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save Measurement Report", "measurement_report.html",
                                              "HTML Files (*.html)")
        if not path:
            return
        from .io.report import write_html_report
        try:
            info = write_html_report(self._project, path, rows)
        except OSError as e:
            QMessageBox.warning(self, "Measurement Report", f"Could not write:\n{path}\n\n{e}")
            return
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices
        QDesktopServices.openUrl(QUrl.fromLocalFile(path))
        self._update_status(f"Report: {info['objects']} objects, {info['tracks']} followed across images -> {path}")

    # -- similarity --------------------------------------------------------------------
    def _app_data_dir(self) -> str:
        from PySide6.QtCore import QStandardPaths
        return QStandardPaths.writableLocation(QStandardPaths.AppDataLocation) or str(Path.home())

    def _show_similarity(self):
        if not self._project or not self._project.images:
            QMessageBox.information(self, "Similar Images", "Open images first.")
            return
        from .widgets.similarity_dialog import SimilarityDialog
        dialog = SimilarityDialog(self._project, self._project.current_image_index, self._app_data_dir(), self)
        dialog.image_activated.connect(self._go_to_image)
        dialog.tag_requested.connect(self._tag_images)
        self._similarity_dialog = dialog
        self._show_tool_window(dialog)

    def _show_tag_predict(self, weights: str = ""):
        if not self._project or not self._project.images:
            QMessageBox.information(self, "Suggest Image Tags", "Open images first.")
            return
        from .widgets.tag_predict_dialog import TagPredictDialog
        device = "cpu" if self._yolo_panel.get_settings().device == "cpu" else ""
        dialog = TagPredictDialog(self._project, weights, device, self)
        dialog.image_activated.connect(self._go_to_image)
        dialog.apply_requested.connect(self._apply_predicted_tags)
        self._tag_predict_dialog = dialog
        self._show_tool_window(dialog)

    def _apply_predicted_tags(self, assignments: dict, replace: bool = False):
        """{image index: tag} from a classifier, as one undo step; new tags get defined."""
        def change(defs, per):
            per = [list(tags) for tags in per]
            defs = list(defs)
            for index, tag in assignments.items():
                if tag not in defs:
                    defs.append(tag)
                if replace:
                    per[index] = [tag]
                elif tag not in per[index]:
                    per[index].append(tag)
            return defs, per
        self._change_tags(f"Apply {len(assignments)} suggested tag(s)", change)

    def _tag_images(self, indices, tag: str):
        """Add `tag` to these images (one undo step), defining it when new."""
        def change(defs, per):
            per = [list(tags) for tags in per]
            for i in indices:
                if tag not in per[i]:
                    per[i].append(tag)
            return (defs + [tag] if tag not in defs else defs), per
        self._change_tags(f"Tag {len(indices)} image(s) {tag}", change)

    # -- model-assisted review ----------------------------------------------------------
    def _show_error_finder(self):
        if not self._project or not self._project.images:
            QMessageBox.information(self, "Find Label Errors", "Open a project first.")
            return
        from .widgets.error_finder_dialog import ErrorFinderDialog
        from .yolo import YoloService
        dialog = ErrorFinderDialog(self._project, self._yolo_panel.get_settings(), YoloService, self)
        dialog.go_to.connect(self._go_to_issue)
        dialog.add_proposals.connect(lambda index, preds: self._add_proposals(index, preds, "YOLO (review)"))
        self._error_finder_dialog = dialog
        self._show_tool_window(dialog)

    def _go_to_issue(self, index: int, annotation_id: str):
        self._go_to_image(index)
        if annotation_id and self._project.current_image and self._project.current_image.get_annotation(
                annotation_id):
            self._scene.select_annotation(annotation_id)

    # -- video -----------------------------------------------------------------------------
    def _import_video_frames(self):
        from .io.video_io import VIDEO_EXTENSIONS, extract_frames, video_info
        start_dir = self._settings.value("lastVideoDir", "", type=str)
        pattern = "Videos (" + " ".join(f"*{e}" for e in VIDEO_EXTENSIONS) + ")"
        path, _ = QFileDialog.getOpenFileName(self, "Import Video Frames", start_dir, pattern)
        if not path:
            return
        self._settings.setValue("lastVideoDir", str(Path(path).parent))
        info = video_info(path)
        if info is None or info.frames <= 0:
            QMessageBox.warning(self, "Import Video", f"Could not read the video:\n{path}")
            return

        dialog = QDialog(self)
        dialog.setWindowTitle("Import Video Frames")
        form = QFormLayout(dialog)
        from PySide6.QtWidgets import QLabel, QLineEdit
        form.addRow(QLabel(f"{Path(path).name}: {info.frames} frames, {info.fps:.1f} fps, "
                           f"{info.width}×{info.height}, {info.seconds:.0f} s"))
        step = QSpinBox()
        step.setRange(1, max(1, info.frames))
        step.setValue(max(1, int(round(info.fps))) if info.fps else 1)
        step.setSuffix(" frame(s)")
        form.addRow("Take every:", step)
        maximum = QSpinBox()
        maximum.setRange(1, max(1, info.frames))
        maximum.setValue(min(info.frames, 500))
        form.addRow("At most:", maximum)
        out_edit = QLineEdit(str(Path(path).with_name(Path(path).stem + "_frames")))
        form.addRow("Save frames to:", out_edit)
        target = QComboBox()
        if self._project:
            target.addItem("Add to the open project", "add")
        target.addItem("Open as a new project", "new")
        form.addRow("Then:", target)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if dialog.exec() != QDialog.Accepted:
            return
        if target.currentData() == "new" and self._project and not self._confirm_discard():
            return

        progress = QProgressDialog("Extracting frames...", "Cancel", 0, maximum.value(), self)
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(300)

        def tick(done, total):
            progress.setValue(done)
            return not progress.wasCanceled()
        try:
            frames = extract_frames(path, out_edit.text(), step=step.value(), max_frames=maximum.value(),
                                    progress=tick)
        except OSError as e:
            QMessageBox.warning(self, "Import Video", str(e))
            return
        finally:
            progress.close()
        if not frames:
            QMessageBox.warning(self, "Import Video", "No frames were extracted.")
            return
        self._add_image_files(frames, new_project=target.currentData() == "new",
                              name=Path(path).stem, root=out_edit.text())
        self._update_status(f"Imported {len(frames)} frame(s) from {Path(path).name}")

    def _add_image_files(self, paths, new_project: bool = False, name: str = "", root: str = ""):
        """Add images to the open project (one undo step), or open them as a new project."""
        from .models import ImageEntry, Project
        if new_project or not self._project:
            project = Project(name=name or "Images", root_path=root)
            project.images = [ImageEntry(path=p) for p in paths]
            self._set_project(project, "", saved=False)
            return
        known = {img.path for img in self._project.images}
        new = [ImageEntry(path=p) for p in paths if p not in known]
        if not new:
            return
        before = self._project_snapshot()
        self._project.images.extend(new)
        after = self._project_snapshot()
        self._push_project_change(f"Add {len(new)} image(s)", before, after)
        self._images_panel.set_images(self._project.images, self._project.current_image_index)

    def _propagate_video(self):
        from .io import shape_ops, tracking
        from .models import KeypointAnnotation, PointAnnotation, PolylineAnnotation
        from .sam.video_propagation import video_predictor_available
        ann = self._selected_annotation()
        if ann is None or isinstance(ann, (KeypointAnnotation, PointAnnotation, PolylineAnnotation)):
            QMessageBox.information(self, "SAM 2 Video", "Select the polygon or box to follow first.")
            return
        if not video_predictor_available():
            QMessageBox.warning(self, "SAM 2 Video", "The sam2 package is not installed (pip install sam2).")
            return
        checkpoint = self._sam_settings.checkpoint_path
        if not checkpoint or not Path(checkpoint).exists():
            QMessageBox.warning(self, "SAM 2 Video", "Choose a SAM 2 checkpoint (.pt) in SAM → SAM Settings.")
            return
        project = self._project
        remaining = len(project.images) - project.current_image_index - 1
        if remaining <= 0:
            QMessageBox.information(self, "SAM 2 Video", "This is the last image.")
            return
        from PySide6.QtWidgets import QInputDialog
        count, ok = QInputDialog.getInt(
            self, "SAM 2 Video",
            "Follow this object through how many of the next images?\n"
            "The images are treated as video frames (same size, in order). Results are proposals.",
            min(30, remaining), 1, remaining)
        if not ok:
            return
        image = project.current_image
        mask = shape_ops.shape_mask(ann, image.width, image.height).astype(bool)
        if not mask.any():
            QMessageBox.warning(self, "SAM 2 Video", "The shape covers no pixels.")
            return
        if ann.track_id is None:
            ann.track_id = tracking.next_track_id(project.images)
            image.dirty = True
        start = project.current_image_index
        indices = list(range(start, start + count + 1))

        propagator = getattr(self, "_video_propagator", None)
        if propagator is None or propagator.checkpoint != checkpoint:
            from .sam.video_propagation import VideoPropagator
            propagator = VideoPropagator(checkpoint, self._sam_settings.device, self._sam_settings.sam2_model_cfg)
            self._video_propagator = propagator
        worker = _VideoWorker(propagator, [project.images[i].path for i in indices], mask, self._sam_settings, self)
        progress = QProgressDialog("Loading SAM 2 and following the object...", "Stop", 0, count, self)
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(0)
        class_info = (ann.class_id, ann.class_name, ann.color)
        state = {"added": 0}

        def on_frame(position, predictions):
            state["added"] += self._add_proposals(indices[position], predictions, "SAM 2 video",
                                                  class_override=class_info, track_id=ann.track_id)
            progress.setValue(position)
        worker.frame_done.connect(on_frame)
        worker.failed.connect(lambda msg: QMessageBox.warning(self, "SAM 2 Video", msg))
        progress.canceled.connect(worker.requestInterruption)
        worker.finished.connect(progress.close)
        worker.finished.connect(lambda: self._update_status(
            f"SAM 2 video: {state['added']} proposal(s) on the next images (object ID {ann.track_id})"))
        worker.finished.connect(self._images_panel.refresh)
        worker.finished.connect(worker.deleteLater)
        self._video_worker = worker
        worker.start()


    # -- bulk accept ---------------------------------------------------------------------
    def _accept_project_proposals(self):
        """Accept the proposals of every image (optionally only the confident ones), one undo step."""
        from PySide6.QtWidgets import QInputDialog
        if not self._project:
            return
        self._commit_tool_work()
        proposals = [(img, a) for img in self._project.images for a in img.annotations if a.is_proposed]
        if not proposals:
            QMessageBox.information(self, "Accept All Proposals", "There are no proposals to accept.")
            return
        images = len({id(img) for img, _ in proposals})
        scored = [a.confidence for _, a in proposals if a.confidence is not None]
        text = (f"{len(proposals)} proposal(s) on {images} image(s) have not been accepted yet. Exports and "
                "training only use accepted labels.\n\nAccepting without looking also accepts the model's "
                "mistakes: Review → Accept Proposals && Next (Y) checks image by image.\n\n"
                "Accept proposals with a model confidence of at least:")
        if scored:
            threshold, ok = QInputDialog.getDouble(self, "Accept All Proposals", text, 0.0, 0.0, 1.0, 2)
            if not ok:
                return
        else:
            if QMessageBox.question(self, "Accept All Proposals", text.rsplit("\n\n", 1)[0] + "\n\nAccept them all?",
                                    QMessageBox.Yes | QMessageBox.No) != QMessageBox.Yes:
                return
            threshold = 0.0
        chosen = [a for _, a in proposals if a.confidence is None or a.confidence >= threshold]
        if not chosen:
            QMessageBox.information(self, "Accept All Proposals", "No proposal reaches that confidence.")
            return
        self._accept_annotations(chosen)
        left = len(proposals) - len(chosen)
        self.statusBar().showMessage(
            f"Accepted {len(chosen)} proposal(s)" + (f"; {left} below {threshold:.2f} left as proposals" if left else "")
            + ". Edit → Undo reverses it.", 8000)

    def _accept_annotations(self, annotations):
        from .models import LabelStatus
        from .models.attributes import current_annotator
        before = [(a, a.label_status, a.reviewed_by) for a in annotations]
        after = [(a, LabelStatus.ACCEPTED, current_annotator()) for a in annotations]

        def apply(state):
            for ann, status, reviewer in state:
                ann.label_status, ann.reviewed_by = status, reviewer
            self._mark_images_with(set(id(a) for a, _, _ in state))
            self._after_project_wide_change()

        self._undo_stack.push(SetValueCommand(f"Accept {len(annotations)} proposal(s)", apply, before, after,
                                              project_wide=True))

    def _mark_images_with(self, ann_ids: set):
        for img in self._project.images:
            if any(id(a) in ann_ids for a in img.annotations):
                img.dirty = True

    # -- teamwork: assignment and consensus ----------------------------------------------
    def _assign_images(self):
        if not self._project or not self._project.images:
            QMessageBox.information(self, "Assign Images", "Open images first.")
            return
        from .widgets.assign_dialog import AssignDialog
        dialog = AssignDialog(self._project, self._images_panel.visible_indices(), self)
        if dialog.exec() != QDialog.Accepted:
            return
        self._set_assignment(dialog.result_assignment())

    def _set_assignment(self, assignment: dict):
        """{image index: annotator ('' = unassign)} as one undo step."""
        if not assignment:
            return
        before = self._project_snapshot()
        for index, name in assignment.items():
            img = self._project.images[index]
            if img.assigned_to != name:
                img.assigned_to = name
                img.dirty = True
        after = self._project_snapshot()
        people = sorted({n for n in assignment.values() if n})
        text = f"Assign {len(assignment)} image(s) to {', '.join(people)}" if people else \
            f"Unassign {len(assignment)} image(s)"
        self._push_project_change(text, before, after)
        self._after_project_wide_change()
        self.statusBar().showMessage(text, 4000)

    def _next_assigned_image(self):
        """Go to the next image assigned to me that isn't reviewed (wraps around)."""
        from .models.attributes import current_annotator
        me = current_annotator()
        if not self._project or not self._project.images:
            return
        if not me:
            QMessageBox.information(self, "Next Assigned Image", "Set your name first: Edit → Annotator Name.")
            return
        n, start = len(self._project.images), self._project.current_image_index
        for step in range(1, n + 1):
            i = (start + step) % n
            img = self._project.images[i]
            if img.assigned_to == me and not img.reviewed:
                self._go_to_image(i)
                return
        self.statusBar().showMessage(f"No unreviewed images assigned to {me}.", 4000)

    def _merge_consensus(self, labels_b: dict, match_iou: float = 0.5, outline_iou: float = 0.8,
                         tag: str = "needs-consensus") -> dict:
        """
        Consensus merge of another annotator's labels (B) into the project (A), one undo step.
        B's extra objects and B's version of disagreeing objects become proposals named after the
        disagreement, so the review queue (Accept/Reject Proposals) settles them.
        """
        from .io.teamwork import plan_consensus
        from .models import LabelStatus
        p = self._project
        by_name = {img.filename: i for i, img in enumerate(p.images)}
        labels_a = {img.filename: list(img.annotations) for img in p.images if img.filename in labels_b}
        plan = plan_consensus(labels_a, labels_b, match_iou, outline_iou)
        before = self._project_snapshot()
        totals = {"agreed": 0, "outline": 0, "class_conflict": 0, "only_a": 0, "only_b": 0, "images": 0}

        def propose(index, ann, why):
            class_id, class_name, color = self._class_for_name(ann.class_name or str(ann.class_id))
            ann.class_id, ann.class_name, ann.color = class_id, class_name, color
            ann.label_status = LabelStatus.PROPOSED
            ann.model_name = f"Annotator B: {why}"
            ann.confidence = None
            p.images[index].add_annotation(ann)

        for item in plan:
            index = by_name.get(item.image)
            if index is None:
                continue
            totals["agreed"] += item.agreed
            for _a, b, overlap in item.outline:
                propose(index, b, f"outline differs (IoU {overlap:.2f})")
            for a, b, _ in item.class_conflict:
                propose(index, b, f"class {b.class_name} vs {a.class_name}")
            for b in item.only_b:
                propose(index, b, "only B")
            for key in ("outline", "class_conflict", "only_a", "only_b"):
                totals[key] += len(getattr(item, key))
            if item.disagreements:
                totals["images"] += 1
                img = p.images[index]
                if tag not in img.tags:
                    img.tags = img.tags + [tag]
                img.dirty = True
        if totals["images"] and tag not in p.tag_definitions:
            p.tag_definitions = p.tag_definitions + [tag]
        after = self._project_snapshot()
        self._push_project_change("Merge annotator B (consensus)", before, after)
        self._after_project_wide_change()
        self.statusBar().showMessage(
            f"Consensus: {totals['agreed']} agree; proposed {totals['only_b']} only-B, {totals['class_conflict']} "
            f"class and {totals['outline']} outline disagreements; {totals['only_a']} only in A. "
            f"{totals['images']} image(s) tagged '{tag}'.", 10000)
        return totals

    # -- retrain & propose ------------------------------------------------------------------
    def _retrain_and_propose(self):
        if not self._project or not self._project.images:
            QMessageBox.information(self, "Retrain & Propose", "Open a project first.")
            return
        from .widgets.train_dialog import TrainDialog
        current = self._yolo_panel.get_settings().weights_path
        dialog = TrainDialog(self._project, self._yolo_panel.set_weights_path, self,
                             retrain_from=current if current and Path(current).exists() else "yolo11n-seg.pt")
        dialog.propose_requested.connect(self._propose_on_unlabelled)
        dialog.classify_requested.connect(self._show_tag_predict)
        dialog.exec()

    def _propose_on_unlabelled(self, weights: str = ""):
        """Batch-predict with the YOLO panel's model on every image without labels or proposals."""
        from .workers.batch_worker import BatchPredictWorker, yolo_predictor
        from .yolo import YoloService
        items = [(i, img.path) for i, img in enumerate(self._project.images) if not img.annotations]
        if not items:
            self._update_status("Every image has labels or proposals already")
            return
        settings = self._yolo_panel.get_settings()
        setup, predict = yolo_predictor(YoloService(settings))
        model_name = f"YOLO {Path(settings.weights_path).name}"
        progress = QProgressDialog("Proposing labels...", "Stop", 0, len(items), self)
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(0)
        state = {"done": 0, "added": 0}
        worker = BatchPredictWorker(items, predict, setup, parent=self)

        def on_image(index, predictions):
            state["done"] += 1
            state["added"] += self._add_proposals(index, predictions, model_name)
            progress.setValue(state["done"])

        def on_finished():
            progress.close()
            self._update_status(f"Proposed {state['added']} label(s) on {state['done']} image(s)")
            self._images_panel.refresh()
            if state["added"]:
                self._start_proposal_review()
        worker.image_done.connect(on_image)
        worker.failed.connect(lambda msg: QMessageBox.warning(self, "Retrain & Propose", msg))
        progress.canceled.connect(worker.requestInterruption)
        worker.finished.connect(on_finished)
        worker.finished.connect(worker.deleteLater)
        self._propose_worker = worker
        worker.start()


class _VideoWorker(QThread):
    frame_done = Signal(int, list)  # Position in the sequence, prediction dicts
    failed = Signal(str)

    def __init__(self, propagator, paths, mask, sam_settings, parent=None):
        super().__init__(parent)
        self._propagator = propagator
        self._paths = paths
        self._mask = mask
        self._settings = sam_settings

    def run(self):
        from .sam.sam_service import mask_to_polygons_with_area
        try:
            error = self._propagator.load()
            if error:
                self.failed.emit(error)
                return
            for position, mask in self._propagator.propagate(
                    self._paths, self._mask, progress=lambda *_: not self.isInterruptionRequested()):
                polygons = mask_to_polygons_with_area(mask.astype(np.float32), self._settings)
                if not polygons:
                    continue  # Object not visible on this frame
                points, pixels = max(polygons, key=lambda p: p[1])
                self.frame_done.emit(position, [dict(shape="polygon", points=points, mask_area=pixels,
                                                     confidence=None, class_id=None, class_name=None)])
        except Exception as e:
            log.exception("SAM 2 video propagation failed")
            self.failed.emit(str(e))
