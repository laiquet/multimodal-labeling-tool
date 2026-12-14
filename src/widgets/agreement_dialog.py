"""
Compare Annotators dialog: agreement between two sets of labels for the same images.
"""
import csv
from pathlib import Path
from typing import Dict, List, Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImageReader
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QFormLayout, QLineEdit, QPushButton, QFileDialog,
    QComboBox, QDoubleSpinBox, QLabel, QTableWidget, QTableWidgetItem, QHeaderView,
    QAbstractItemView, QMessageBox,
)

from ..io import label_plotter as lp
from ..io.agreement import compare, report_rows, REPORT_COLUMNS


class AgreementDialog(QDialog):
    image_activated = Signal(int)  # Project image index
    merge_requested = Signal(object, float)  # B's labels {image name: annotations}, match IoU

    def __init__(self, project=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Compare Annotators")
        self.resize(860, 620)
        self._project = project
        self._report = None
        self._name_to_index: Dict[str, int] = {}

        layout = QVBoxLayout(self)
        form = QFormLayout()

        self._images_row, self._images_edit = self._folder_row("Folder with the images")
        form.addRow("Images:", self._images_row)

        self._a_combo = QComboBox()
        if project and project.images:
            self._a_combo.addItem("Current project's annotations", "project")
        self._a_combo.addItem("Labels folder", "folder")
        self._a_combo.currentIndexChanged.connect(self._update_state)
        form.addRow("Annotator A (reference):", self._a_combo)
        self._a_row, self._a_edit = self._folder_row("Labels of annotator A (.txt YOLO or .json SAM 2)")
        form.addRow("", self._a_row)
        self._b_row, self._b_edit = self._folder_row("Labels of annotator B")
        form.addRow("Annotator B:", self._b_row)

        self._iou = QDoubleSpinBox()
        self._iou.setRange(0.05, 1.0)
        self._iou.setSingleStep(0.05)
        self._iou.setValue(0.5)
        self._iou.setToolTip("Two shapes count as the same object when they overlap at least this much (IoU)")
        form.addRow("Same object if overlap ≥:", self._iou)
        layout.addLayout(form)

        run_row = QHBoxLayout()
        run_row.addStretch()
        compare_btn = QPushButton("Compare")
        compare_btn.setDefault(True)
        compare_btn.clicked.connect(self._run)
        run_row.addWidget(compare_btn)
        layout.addLayout(run_row)

        self._summary = QLabel("")
        self._summary.setWordWrap(True)
        layout.addWidget(self._summary)

        self._table = QTableWidget(0, len(REPORT_COLUMNS))
        self._table.setHorizontalHeaderLabels(["Image", "Agree", "Class differs", "Only in A", "Only in B", "Mean IoU"])
        self._table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self._table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self._table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self._table.setSortingEnabled(True)
        self._table.cellDoubleClicked.connect(self._on_double_click)
        layout.addWidget(self._table, 1)

        buttons = QHBoxLayout()
        self._hint = QLabel("Double-click an image to open it." if project else "")
        buttons.addWidget(self._hint)
        buttons.addStretch()
        self._merge_btn = QPushButton("Merge B into the Project...")
        self._merge_btn.setToolTip(
            "Consensus: keep the project's labels (A); add B's objects that A lacks, and B's version of\n"
            "objects the two disagree on, as proposals to accept or reject; tag images with disagreements.")
        self._merge_btn.setEnabled(False)
        self._merge_btn.clicked.connect(self._merge)
        buttons.addWidget(self._merge_btn)
        self._export_btn = QPushButton("Export CSV...")
        self._export_btn.setEnabled(False)
        self._export_btn.clicked.connect(self._export)
        buttons.addWidget(self._export_btn)
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.close)
        buttons.addWidget(close_btn)
        layout.addLayout(buttons)
        self._update_state()

    def _folder_row(self, placeholder: str):
        row = QHBoxLayout()
        edit = QLineEdit()
        edit.setPlaceholderText(placeholder)
        row.addWidget(edit)
        btn = QPushButton("Browse...")
        btn.clicked.connect(lambda: self._browse(edit))
        row.addWidget(btn)
        return row, edit

    def _browse(self, edit: QLineEdit):
        folder = QFileDialog.getExistingDirectory(self, "Select Folder", edit.text())
        if folder:
            edit.setText(folder)

    def _set_row_enabled(self, row, enabled: bool):
        for i in range(row.count()):
            widget = row.itemAt(i).widget()
            if widget:
                widget.setEnabled(enabled)

    def _update_state(self):
        from_project = self._a_combo.currentData() == "project"
        self._set_row_enabled(self._a_row, not from_project)
        self._set_row_enabled(self._images_row, not from_project)
        if from_project:
            self._images_edit.setPlaceholderText("The project's images")

    # Loading -----------------------------------------------------------

    def _image_list(self) -> Optional[List[str]]:
        if self._a_combo.currentData() == "project":
            return [img.path for img in self._project.images]
        folder = self._images_edit.text().strip()
        if not folder or not Path(folder).is_dir():
            QMessageBox.warning(self, "Compare", "Choose the folder with the images.")
            return None
        return lp.list_images(folder)

    @staticmethod
    def _load_folder(images: List[str], labels_dir: str) -> Dict[str, list]:
        result = {}
        names = None
        for path in images:
            label = lp.find_label(path, labels_dir)
            if not label or Path(label).parent.resolve() != Path(labels_dir).resolve():
                continue  # Only labels from this annotator's folder
            size = QImageReader(path).size()
            if not size.isValid():
                continue
            if names is None:
                names = lp.find_class_names(label)
            result[Path(path).name] = lp.load_annotations(label, size.width(), size.height(), names)
        return result

    def _run(self):
        images = self._image_list()
        if images is None:
            return
        b_dir = self._b_edit.text().strip()
        if not b_dir or not Path(b_dir).is_dir():
            QMessageBox.warning(self, "Compare", "Choose the labels folder of annotator B.")
            return
        if self._a_combo.currentData() == "project":
            labels_a = {img.filename: list(img.annotations) for img in self._project.images}
            self._name_to_index = {img.filename: i for i, img in enumerate(self._project.images)}
        else:
            a_dir = self._a_edit.text().strip()
            if not a_dir or not Path(a_dir).is_dir():
                QMessageBox.warning(self, "Compare", "Choose the labels folder of annotator A.")
                return
            labels_a = self._load_folder(images, a_dir)
            self._name_to_index = {}
        labels_b = self._load_folder(images, b_dir)
        self._labels_b = labels_b
        # Only images at least one annotator labelled
        names = set(labels_a) | set(labels_b)
        labels_a = {n: labels_a.get(n, []) for n in names}

        self._report = compare(labels_a, labels_b, self._iou.value())
        r = self._report
        self._summary.setText(
            f"<b>{len(r.images)} image(s)</b>: {r.matched} objects agree, {r.class_mismatch} with a different class, "
            f"{r.only_a} only in A, {r.only_b} only in B.<br>"
            f"Precision {r.precision:.1%} · Recall {r.recall:.1%} · F1 {r.f1:.1%} · "
            f"Mean overlap (IoU) of matched objects {r.mean_iou:.2f}"
        )
        rows = report_rows(r)
        rows.sort(key=lambda row: -(row["class_mismatch"] + row["only_a"] + row["only_b"]))
        self._rows = rows
        self._table.setSortingEnabled(False)
        self._table.setRowCount(len(rows))
        for i, row in enumerate(rows):
            for j, key in enumerate(REPORT_COLUMNS):
                item = QTableWidgetItem()
                item.setData(Qt.DisplayRole, row[key])
                self._table.setItem(i, j, item)
        self._table.setSortingEnabled(True)
        self._export_btn.setEnabled(bool(rows))
        self._merge_btn.setEnabled(self._a_combo.currentData() == "project" and bool(labels_b))

    def _merge(self):
        if QMessageBox.question(
                self, "Merge Annotators",
                f"Merge annotator B's labels into the project ({len(self._labels_b)} image(s))?\n\n"
                "Your labels stay. B's extra objects and B's version of disagreeing objects are added as "
                "proposals, and images with disagreements get the tag 'needs-consensus'. Edit → Undo "
                "reverses it.", QMessageBox.Yes | QMessageBox.No) == QMessageBox.Yes:
            self.merge_requested.emit(self._labels_b, self._iou.value())

    def _on_double_click(self, row: int, _col: int):
        name = self._table.item(row, 0).text()
        if name in self._name_to_index:
            self.image_activated.emit(self._name_to_index[name])

    def _export(self):
        path, _ = QFileDialog.getSaveFileName(self, "Export Agreement", "agreement.csv", "CSV Files (*.csv)")
        if not path:
            return
        try:
            with open(path, "w", newline="", encoding="utf-8-sig") as f:
                writer = csv.DictWriter(f, fieldnames=REPORT_COLUMNS)
                writer.writeheader()
                writer.writerows(self._rows)
        except OSError as e:
            QMessageBox.warning(self, "Export", f"Could not write:\n{path}\n\n{e}")
