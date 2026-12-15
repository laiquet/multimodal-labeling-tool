"""
Plot dialog: draw polygon / bbox / OBB labels on images, preview them and
save annotated copies.
"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap, QPainter, QImageReader, QWheelEvent
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QFormLayout, QGroupBox, QRadioButton,
    QButtonGroup, QLineEdit, QPushButton, QFileDialog, QListWidget, QListWidgetItem,
    QSplitter, QGraphicsView, QGraphicsScene, QSpinBox, QDoubleSpinBox, QCheckBox,
    QLabel, QComboBox, QMessageBox, QProgressDialog, QApplication, QWidget,
)

from ..io import label_plotter as lp
from ..io.image_transform import read_image


@dataclass
class PlotEntry:
    """One image in the plot list and the annotations drawn on it."""
    image_path: str
    label_path: Optional[str] = None
    annotations: list = field(default_factory=list)
    error: str = ""
    width: int = 0  # Image size, for pixel areas clipped to the image
    height: int = 0


def _has_content(path: str) -> bool:
    """True if the label file has any non-blank line."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return any(line.strip() for line in f)
    except OSError:
        return False


class _PreviewView(QGraphicsView):
    """Image preview with wheel zoom; double-click fits the image."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setMinimumSize(400, 300)
        self._fit = True

    def set_pixmap(self, pixmap: Optional[QPixmap], keep_zoom: bool = False):
        self.scene().clear()
        if pixmap is None:
            return
        self.scene().addPixmap(pixmap)
        self.scene().setSceneRect(pixmap.rect())
        if not keep_zoom or self._fit:
            self.fit()

    def fit(self):
        self._fit = True
        self.fitInView(self.scene().sceneRect(), Qt.KeepAspectRatio)

    def wheelEvent(self, event: QWheelEvent):
        self._fit = False
        factor = 1.15 if event.angleDelta().y() > 0 else 1 / 1.15
        self.scale(factor, factor)

    def mouseDoubleClickEvent(self, event):
        self.fit()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._fit:
            self.fit()


class PlotDialog(QDialog):
    """Plot labels from files (or the open project) onto images; save the results."""

    SAVE_FORMATS = ["Same as source", ".png", ".jpg"]

    def __init__(self, project=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Plot Labeled Images")
        self.resize(1200, 800)
        self.setWindowFlag(Qt.WindowMaximizeButtonHint, True)

        self._project = project
        self._entries: List[PlotEntry] = []
        self._image_files: List[str] = []  # Explicitly selected files (instead of a folder)
        self._class_colors: Dict[int, str] = {}
        self._use_annotation_colors = False
        self._rendered: Optional[np.ndarray] = None
        self._loaded_image: Optional[np.ndarray] = None
        self._loaded_index = -1
        self._save_dir = ""  # Last folder saved to

        self._setup_ui()
        self._update_source_state()

    # UI -------------------------------------------------------------------

    def _setup_ui(self):
        layout = QVBoxLayout(self)

        # Source
        source_group = QGroupBox("Source")
        source_layout = QVBoxLayout(source_group)

        radios = QHBoxLayout()
        self._files_radio = QRadioButton("Images + label files")
        self._project_radio = QRadioButton("Current project's annotations")
        self._files_radio.setChecked(True)
        self._project_radio.setEnabled(bool(self._project and self._project.images))
        source_buttons = QButtonGroup(self)
        source_buttons.addButton(self._files_radio)
        source_buttons.addButton(self._project_radio)
        source_buttons.buttonToggled.connect(lambda *_: self._update_source_state())
        radios.addWidget(self._files_radio)
        radios.addWidget(self._project_radio)
        radios.addStretch()
        source_layout.addLayout(radios)

        self._files_box = QWidget()
        form = QFormLayout(self._files_box)
        form.setContentsMargins(0, 0, 0, 0)

        images_row = QHBoxLayout()
        self._images_edit = QLineEdit()
        self._images_edit.setPlaceholderText("Folder of images, or pick individual files")
        self._images_edit.textEdited.connect(lambda: self._image_files.clear())
        images_row.addWidget(self._images_edit)
        folder_btn = QPushButton("Folder...")
        folder_btn.clicked.connect(self._browse_images_folder)
        images_row.addWidget(folder_btn)
        files_btn = QPushButton("Files...")
        files_btn.clicked.connect(self._browse_image_files)
        images_row.addWidget(files_btn)
        form.addRow("Images:", images_row)

        labels_row = QHBoxLayout()
        self._labels_edit = QLineEdit()
        self._labels_edit.setPlaceholderText(
            "Optional. Auto: next to the images, ../labels/ or labels/ (.txt YOLO, .json SAM 2)"
        )
        labels_row.addWidget(self._labels_edit)
        labels_btn = QPushButton("Browse...")
        labels_btn.clicked.connect(lambda: self._browse_folder(self._labels_edit, "Select Labels Folder"))
        labels_row.addWidget(labels_btn)
        form.addRow("Labels folder:", labels_row)

        classes_row = QHBoxLayout()
        self._classes_edit = QLineEdit()
        self._classes_edit.setPlaceholderText(
            "Optional. Auto: labelmap.txt / classes.txt near the labels, else class ids"
        )
        classes_row.addWidget(self._classes_edit)
        classes_btn = QPushButton("Browse...")
        classes_btn.clicked.connect(self._browse_class_file)
        classes_row.addWidget(classes_btn)
        form.addRow("Class names:", classes_row)

        source_layout.addWidget(self._files_box)

        load_row = QHBoxLayout()
        load_row.addStretch()
        self._load_btn = QPushButton("Load && Plot")
        self._load_btn.setDefault(True)
        self._load_btn.clicked.connect(self._load)
        load_row.addWidget(self._load_btn)
        source_layout.addLayout(load_row)
        layout.addWidget(source_group)

        # Style
        style_row = QHBoxLayout()
        style_row.addWidget(QLabel("Line width:"))
        self._thickness_spin = QSpinBox()
        self._thickness_spin.setRange(0, 50)
        self._thickness_spin.setSpecialValueText("Auto")
        self._thickness_spin.valueChanged.connect(self._rerender)
        style_row.addWidget(self._thickness_spin)

        style_row.addSpacing(12)
        style_row.addWidget(QLabel("Fill opacity:"))
        self._opacity_spin = QDoubleSpinBox()
        self._opacity_spin.setRange(0.0, 1.0)
        self._opacity_spin.setSingleStep(0.05)
        self._opacity_spin.setValue(0.25)
        self._opacity_spin.valueChanged.connect(self._rerender)
        style_row.addWidget(self._opacity_spin)

        style_row.addSpacing(12)
        self._labels_check = QCheckBox("Show class names")
        self._labels_check.setChecked(True)
        self._labels_check.toggled.connect(self._rerender)
        style_row.addWidget(self._labels_check)

        style_row.addStretch()
        hint = QLabel("Scroll to zoom, drag to pan, double-click to fit")
        hint.setStyleSheet("color: #888;")
        style_row.addWidget(hint)
        layout.addLayout(style_row)

        # Measurements
        measure_row = QHBoxLayout()
        self._dims_check = QCheckBox("Show size lines:")
        self._dims_check.setChecked(True)
        self._dims_check.setToolTip("Draw each object's size across its center")
        self._dims_check.toggled.connect(self._rerender)
        measure_row.addWidget(self._dims_check)

        self._dims_mode_combo = QComboBox()
        self._dims_mode_combo.addItem("Width / height (image axes)", lp.DIMENSIONS_AXIS)
        self._dims_mode_combo.addItem("Length / breadth (along object)", lp.DIMENSIONS_OBJECT)
        self._dims_mode_combo.setToolTip(
            "Image axes: horizontal and vertical extent.\n"
            "Along object: length and breadth of the tightest rotated rectangle, for tilted objects."
        )
        self._dims_mode_combo.currentIndexChanged.connect(self._rerender)
        measure_row.addWidget(self._dims_mode_combo)

        measure_row.addSpacing(12)
        measure_row.addWidget(QLabel("Scale:"))
        self._scale_spin = QDoubleSpinBox()
        self._scale_spin.setDecimals(5)
        self._scale_spin.setRange(0.0, 1000.0)
        self._scale_spin.setSingleStep(0.001)
        self._scale_spin.setSuffix(" mm/px")
        self._scale_spin.setSpecialValueText("Pixels only")
        self._scale_spin.setToolTip(
            "Millimetres per pixel. Set it to label sizes in mm and add mm columns to the CSV.\n"
            "Calibrate in the main window with Measure → Calibrate Scale."
        )
        if self._project is not None:
            self._scale_spin.setValue(getattr(self._project, "mm_per_pixel", 0.0) or 0.0)
        self._scale_spin.valueChanged.connect(self._rerender)
        measure_row.addWidget(self._scale_spin)

        measure_row.addSpacing(12)
        self._appearance_check = QCheckBox("Colour && texture in CSV")
        self._appearance_check.setToolTip(
            "Add mean colour, grey-level spread and GLCM texture of each object to the CSV (slower)"
        )
        measure_row.addWidget(self._appearance_check)
        measure_row.addStretch()
        layout.addLayout(measure_row)

        # Image list + preview
        splitter = QSplitter(Qt.Horizontal)
        self._list = QListWidget()
        self._list.setMinimumWidth(220)
        self._list.currentRowChanged.connect(self._show_entry)
        splitter.addWidget(self._list)
        self._preview = _PreviewView()
        splitter.addWidget(self._preview)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([260, 940])
        layout.addWidget(splitter, 1)

        self._summary_label = QLabel("Choose images and press Load && Plot.")
        self._summary_label.setWordWrap(True)
        layout.addWidget(self._summary_label)

        # Navigation + saving
        buttons = QHBoxLayout()
        self._prev_btn = QPushButton("◀ Previous")
        self._prev_btn.clicked.connect(lambda: self._step(-1))
        buttons.addWidget(self._prev_btn)
        self._next_btn = QPushButton("Next ▶")
        self._next_btn.clicked.connect(lambda: self._step(1))
        buttons.addWidget(self._next_btn)
        buttons.addStretch()

        buttons.addWidget(QLabel("Save as:"))
        self._format_combo = QComboBox()
        self._format_combo.addItems(self.SAVE_FORMATS)
        buttons.addWidget(self._format_combo)
        self._save_current_btn = QPushButton("Save Current...")
        self._save_current_btn.clicked.connect(self._save_current)
        buttons.addWidget(self._save_current_btn)
        self._save_all_btn = QPushButton("Save All...")
        self._save_all_btn.clicked.connect(self._save_all)
        buttons.addWidget(self._save_all_btn)
        self._csv_btn = QPushButton("Export CSV...")
        self._csv_btn.setToolTip("Area, width and height of every object, one row per object")
        self._csv_btn.clicked.connect(self._export_csv)
        buttons.addWidget(self._csv_btn)
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.reject)
        buttons.addWidget(close_btn)
        layout.addLayout(buttons)

        self._update_buttons()

    def _update_source_state(self):
        self._files_box.setEnabled(self._files_radio.isChecked())

    def _update_buttons(self):
        has = bool(self._entries)
        row = self._list.currentRow()
        self._prev_btn.setEnabled(has and row > 0)
        self._next_btn.setEnabled(has and row < len(self._entries) - 1)
        self._save_current_btn.setEnabled(has and row >= 0)
        self._save_all_btn.setEnabled(has)
        self._csv_btn.setEnabled(has)

    # Browsing -------------------------------------------------------------

    def _browse_folder(self, edit: QLineEdit, title: str) -> bool:
        folder = QFileDialog.getExistingDirectory(self, title, edit.text())
        if folder:
            edit.setText(folder)
        return bool(folder)

    def _browse_images_folder(self):
        if self._browse_folder(self._images_edit, "Select Images Folder"):
            self._image_files = []

    def _browse_image_files(self):
        exts = " ".join(f"*{e}" for e in sorted(lp.IMAGE_EXTENSIONS))
        files, _ = QFileDialog.getOpenFileNames(self, "Select Images", self._images_edit.text(),
                                                f"Images ({exts})")
        if files:
            self._image_files = sorted(files)
            self._images_edit.setText(f"{len(files)} file(s) in {Path(files[0]).parent}")

    def _browse_class_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select Class Names File", "",
                                              "Text Files (*.txt);;All Files (*)")
        if path:
            self._classes_edit.setText(path)

    # Loading --------------------------------------------------------------

    def _load(self):
        if self._project_radio.isChecked():
            entries = self._entries_from_project()
        else:
            entries = self._entries_from_files()
        if entries is None:
            return

        self._entries = entries
        self._loaded_index = -1
        self._list.blockSignals(True)
        self._list.clear()
        for entry in entries:
            self._list.addItem(self._list_item(entry))
        self._list.blockSignals(False)
        self._update_summary()
        if entries:
            self._list.setCurrentRow(0)
        else:
            self._preview.set_pixmap(None)
        self._update_buttons()

    def _entries_from_project(self) -> Optional[List[PlotEntry]]:
        self._class_colors = {c.id: c.color for c in self._project.classes}
        self._use_annotation_colors = True
        entries = []
        for img in self._project.images:
            width, height = getattr(img, "width", 0), getattr(img, "height", 0)
            if not (width and height):  # Not opened yet in this session
                size = QImageReader(img.path).size()
                width, height = (size.width(), size.height()) if size.isValid() else (0, 0)
            entries.append(PlotEntry(image_path=img.path, annotations=list(img.annotations),
                                     width=width, height=height))
        return entries

    def _entries_from_files(self) -> Optional[List[PlotEntry]]:
        images = self._image_files
        if not images:
            folder = self._images_edit.text().strip()
            if not folder or not Path(folder).is_dir():
                QMessageBox.warning(self, "Plot", "Choose a folder of images or select image files.")
                return None
            images = lp.list_images(folder)
            if not images:
                QMessageBox.warning(self, "Plot", f"No images found in:\n{folder}")
                return None

        labels_dir = self._labels_edit.text().strip() or None
        if labels_dir and not Path(labels_dir).is_dir():
            QMessageBox.warning(self, "Plot", f"Labels folder not found:\n{labels_dir}")
            return None

        class_names = None
        class_file = self._classes_edit.text().strip()
        if class_file:
            try:
                class_names = lp.read_class_names(class_file)
            except OSError as e:
                QMessageBox.warning(self, "Plot", f"Could not read class names:\n{e}")
                return None

        # Same class ids keep the project's colors when a project is open
        self._class_colors = {c.id: c.color for c in self._project.classes} if self._project else {}
        self._use_annotation_colors = False

        progress = QProgressDialog("Reading labels...", "Cancel", 0, len(images), self)
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(400)

        entries = []
        labelmaps: Dict[str, Optional[List[str]]] = {}  # Per label folder
        for i, image_path in enumerate(images):
            progress.setValue(i)
            if progress.wasCanceled():
                return None
            entry = PlotEntry(image_path=image_path, label_path=lp.find_label(image_path, labels_dir))
            if entry.label_path:
                size = QImageReader(image_path).size()  # Header only, no full decode
                if not size.isValid():
                    entry.error = "unreadable image"
                else:
                    entry.width, entry.height = size.width(), size.height()
                    names = class_names
                    if names is None:
                        folder = str(Path(entry.label_path).parent)
                        if folder not in labelmaps:
                            labelmaps[folder] = lp.find_class_names(entry.label_path)
                        names = labelmaps[folder]
                    try:
                        entry.annotations = lp.load_annotations(
                            entry.label_path, size.width(), size.height(), names)
                    except Exception as e:  # Malformed file: show it, keep going
                        entry.error = f"label error: {e}"
                    else:
                        if not entry.annotations and _has_content(entry.label_path):
                            # Lines were there but none could be read: say so, don't show "(0)"
                            entry.error = "label file could not be read"
            entries.append(entry)
        progress.setValue(len(images))
        return entries

    @staticmethod
    def _list_item(entry: PlotEntry) -> QListWidgetItem:
        name = Path(entry.image_path).name
        if entry.error:
            text, tip = f"{name}  ({entry.error})", entry.error
        elif entry.label_path is None and not entry.annotations:
            text, tip = f"{name}  (no labels)", "No label file found"
        else:
            text = f"{name}  ({len(entry.annotations)})"
            tip = entry.label_path or "Project annotations"
        item = QListWidgetItem(text)
        item.setToolTip(tip)
        if entry.error or (entry.label_path is None and not entry.annotations):
            item.setForeground(Qt.gray)
        return item

    def _update_summary(self):
        total = {"polygon": 0, "bbox": 0, "obb": 0, "keypoints": 0}
        unlabeled = errors = 0
        for entry in self._entries:
            for key, n in lp.count_by_type(entry.annotations).items():
                total[key] += n
            if entry.error:
                errors += 1
            elif entry.label_path is None and not entry.annotations:
                unlabeled += 1
        text = (f"{len(self._entries)} image(s): {total['polygon']} polygon(s), "
                f"{total['bbox']} box(es), {total['obb']} oriented box(es)")
        if total["keypoints"]:
            text += f", {total['keypoints']} keypoint instance(s)"
        if unlabeled:
            text += f" · {unlabeled} without labels"
        if errors:
            text += f" · {errors} with errors"
        self._summary_label.setText(text)

    # Preview --------------------------------------------------------------

    def _style(self) -> lp.PlotStyle:
        return lp.PlotStyle(
            thickness=self._thickness_spin.value(),
            fill_opacity=self._opacity_spin.value(),
            show_labels=self._labels_check.isChecked(),
            show_dimensions=self._dims_check.isChecked(),
            dimension_mode=self._dims_mode_combo.currentData(),
            mm_per_pixel=self._scale_spin.value(),
        )

    def _render_entry(self, entry: PlotEntry, image: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
        if image is None:
            image = read_image(entry.image_path)
            if image is None:
                return None
        skeletons = ({c.id: c.keypoints.skeleton for c in self._project.classes if c.keypoints}
                     if self._project else {})
        return lp.render(image, entry.annotations, self._style(),
                         self._class_colors, self._use_annotation_colors, skeletons)

    def _show_entry(self, row: int, keep_zoom: bool = False):
        self._update_buttons()
        if not (0 <= row < len(self._entries)):
            return
        entry = self._entries[row]
        if row != self._loaded_index:
            self._loaded_image = read_image(entry.image_path)
            self._loaded_index = row
        if self._loaded_image is None:
            self._rendered = None
            self._preview.set_pixmap(None)
            self._summary_label.setText(f"Could not read image: {entry.image_path}")
            return
        self._rendered = self._render_entry(entry, self._loaded_image)
        self._preview.set_pixmap(self._to_pixmap(self._rendered), keep_zoom)

    def _rerender(self, *_):
        if self._entries:
            self._show_entry(self._list.currentRow(), keep_zoom=True)

    @staticmethod
    def _to_pixmap(bgr: np.ndarray) -> QPixmap:
        h, w = bgr.shape[:2]
        image = QImage(bgr.data, w, h, bgr.strides[0], QImage.Format_BGR888)
        return QPixmap.fromImage(image.copy())  # Copy: the array may be freed

    def _step(self, delta: int):
        row = self._list.currentRow() + delta
        if 0 <= row < len(self._entries):
            self._list.setCurrentRow(row)

    # Saving ---------------------------------------------------------------

    def _output_name(self, image_path: str) -> str:
        fmt = self._format_combo.currentText()
        src = Path(image_path)
        return src.name if fmt == self.SAVE_FORMATS[0] else src.stem + fmt

    def _check_output_dir(self, folder: str, entries: List[PlotEntry]) -> bool:
        """Never overwrite the source images."""
        out = Path(folder).resolve()
        clashes = [e for e in entries
                   if (out / self._output_name(e.image_path)).resolve() == Path(e.image_path).resolve()]
        if clashes:
            QMessageBox.warning(
                self, "Save",
                "This folder contains the original images and saving would overwrite them.\n"
                "Choose a different folder."
            )
            return False
        existing = sum((out / self._output_name(e.image_path)).exists() for e in entries)
        if existing:
            reply = QMessageBox.question(
                self, "Save",
                f"{existing} file(s) with the same name already exist in this folder. Overwrite them?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
            )
            return reply == QMessageBox.Yes
        return True

    def _save_current(self):
        row = self._list.currentRow()
        if self._rendered is None or not (0 <= row < len(self._entries)):
            return
        entry = self._entries[row]
        default = str(Path(self._last_save_dir()) / self._output_name(entry.image_path))
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Annotated Image", default,
            "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp)")
        if not path:
            return
        if Path(path).resolve() == Path(entry.image_path).resolve():
            QMessageBox.warning(self, "Save", "Choose a different file; this would overwrite the original image.")
            return
        if lp.save_image(self._rendered, path):
            self._save_dir = str(Path(path).parent)
            self._summary_label.setText(f"Saved {path}")
        else:
            QMessageBox.warning(self, "Save", f"Could not save:\n{path}")

    def _save_all(self):
        folder = QFileDialog.getExistingDirectory(self, "Save Annotated Images To", self._last_save_dir())
        if not folder or not self._check_output_dir(folder, self._entries):
            return
        self._save_dir = folder

        progress = QProgressDialog("Saving annotated images...", "Cancel", 0, len(self._entries), self)
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(0)
        saved, failed = 0, []
        for i, entry in enumerate(self._entries):
            progress.setValue(i)
            QApplication.processEvents()
            if progress.wasCanceled():
                break
            rendered = self._render_entry(entry)
            out_path = str(Path(folder) / self._output_name(entry.image_path))
            if rendered is not None and lp.save_image(rendered, out_path):
                saved += 1
            else:
                failed.append(Path(entry.image_path).name)
        progress.setValue(len(self._entries))

        message = f"Saved {saved} of {len(self._entries)} annotated image(s) to:\n{folder}"
        if failed:
            message += f"\n\nFailed ({len(failed)}): " + ", ".join(failed[:10])
            if len(failed) > 10:
                message += ", ..."
        QMessageBox.information(self, "Save", message)

    def _export_csv(self):
        """Write the measurements of every plotted object; the image file name is the id."""
        if not any(lp.is_plotted(a) for e in self._entries for a in e.annotations):
            QMessageBox.information(self, "Export CSV", "There are no objects to measure.")
            return

        default = str(Path(self._last_save_dir()) / "measurements.csv")
        path, _ = QFileDialog.getSaveFileName(self, "Export Measurements", default, "CSV Files (*.csv)")
        if not path:
            return
        if not path.lower().endswith(".csv"):
            path += ".csv"

        scale = self._scale_spin.value()
        appearance = self._appearance_check.isChecked()
        progress = QProgressDialog("Measuring objects...", "Cancel", 0, len(self._entries), self)
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(400)
        rows = []
        for i, entry in enumerate(self._entries):
            progress.setValue(i)
            if progress.wasCanceled():
                return
            image = read_image(entry.image_path) if appearance and entry.annotations else None
            rows += lp.measure(Path(entry.image_path).name, entry.annotations, entry.width, entry.height,
                               mm_per_pixel=scale, image_bgr=image)
        progress.setValue(len(self._entries))
        try:
            lp.write_measurements_csv(path, rows, lp.columns(scale, appearance))
        except OSError as e:  # e.g. the file is open in Excel
            QMessageBox.warning(self, "Export CSV", f"Could not write:\n{path}\n\n{e}")
            return
        self._save_dir = str(Path(path).parent)
        images = len({row["image"] for row in rows})
        self._summary_label.setText(f"Exported {len(rows)} object(s) from {images} image(s) to {path}")

    def _last_save_dir(self) -> str:
        return self._save_dir
