"""
Review → Find Label Errors with a Model: runs the YOLO model set in the YOLO
panel over the labelled images and lists likely missed objects, class
disagreements, loose outlines and labels the model doesn't find.
"""
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox, QDialog, QDoubleSpinBox, QFormLayout, QHBoxLayout, QLabel, QProgressBar, QPushButton,
    QTreeWidget, QTreeWidgetItem, QVBoxLayout, QComboBox,
)

from ..io.error_finder import KINDS, MISSED, ReviewSettings, review_image, summarize
from ..workers.batch_worker import BatchPredictWorker, yolo_predictor


class ErrorFinderDialog(QDialog):
    go_to = Signal(int, str)            # image index, annotation id ("" = none)
    add_proposals = Signal(int, list)   # image index, prediction dicts

    def __init__(self, project, yolo_settings, yolo_service_factory, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Find Label Errors with a Model")
        self.resize(860, 600)
        self._project = project
        self._settings = yolo_settings
        self._factory = yolo_service_factory
        self._worker = None
        self._issues = []

        layout = QVBoxLayout(self)
        weights = Path(yolo_settings.weights_path).name if yolo_settings.weights_path else "(none)"
        layout.addWidget(QLabel(f"Model: <b>{weights}</b> (set in the YOLO panel). Compares its predictions "
                                f"with the accepted labels of every labelled image."))
        form = QFormLayout()
        self._match = self._spin(0.5, "Same object when the overlap (IoU) is at least this")
        form.addRow("Match IoU:", self._match)
        self._missed = self._spin(0.5, "Report predictions at least this confident that no label covers")
        form.addRow("Missed if confidence ≥:", self._missed)
        self._unsupported = QCheckBox("Report labels the model doesn't find")
        self._unsupported.setChecked(True)
        form.addRow("", self._unsupported)
        self._scope = QComboBox()
        self._scope.addItems(["Labelled images", "All images"])
        form.addRow("Images:", self._scope)
        layout.addLayout(form)

        row = QHBoxLayout()
        self._run_btn = QPushButton("Run")
        self._run_btn.clicked.connect(self._run)
        row.addWidget(self._run_btn)
        self._filter = QComboBox()
        self._filter.addItem("All kinds", "")
        for kind in KINDS:
            self._filter.addItem(kind, kind)
        self._filter.currentIndexChanged.connect(self._show)
        row.addWidget(self._filter)
        row.addStretch()
        self._add_btn = QPushButton("Add Selected Missed Objects as Proposals")
        self._add_btn.clicked.connect(self._add_selected)
        self._add_btn.setEnabled(False)
        row.addWidget(self._add_btn)
        layout.addLayout(row)

        self._progress = QProgressBar()
        self._progress.hide()
        layout.addWidget(self._progress)
        self._status = QLabel("")
        layout.addWidget(self._status)

        self._tree = QTreeWidget()
        self._tree.setHeaderLabels(["Image", "Kind", "Label class", "Model class", "Confidence", "IoU"])
        self._tree.setRootIsDecorated(False)
        self._tree.setSelectionMode(QTreeWidget.ExtendedSelection)
        self._tree.setSortingEnabled(True)
        self._tree.setColumnWidth(0, 240)
        self._tree.setColumnWidth(1, 150)
        self._tree.itemDoubleClicked.connect(self._activate)
        layout.addWidget(self._tree, 1)

        close = QPushButton("Close")
        close.clicked.connect(self.reject)
        bottom = QHBoxLayout()
        bottom.addStretch()
        bottom.addWidget(close)
        layout.addLayout(bottom)
        if not yolo_settings.weights_path:
            self._run_btn.setEnabled(False)
            self._status.setText("Choose YOLO weights in the YOLO panel first.")

    @staticmethod
    def _spin(value, tip):
        spin = QDoubleSpinBox()
        spin.setRange(0.05, 0.99)
        spin.setSingleStep(0.05)
        spin.setValue(value)
        spin.setToolTip(tip)
        return spin

    def review_settings(self) -> ReviewSettings:
        return ReviewSettings(match_iou=self._match.value(), missed_conf=self._missed.value(),
                              report_unsupported=self._unsupported.isChecked())

    # -- running -----------------------------------------------------------------------
    def _run(self):
        images = self._project.images
        indices = [i for i, img in enumerate(images) if img.labels or self._scope.currentIndex() == 1]
        if not indices:
            self._status.setText("No labelled images.")
            return
        self._issues = []
        self._tree.clear()
        self._class_of = {c.name.lower(): c.id for c in self._project.classes}
        setup, predict = yolo_predictor(self._factory(self._settings))
        self._worker = BatchPredictWorker([(i, images[i].path) for i in indices], predict, setup, parent=self)
        self._worker.image_done.connect(self._on_image)
        self._worker.progress.connect(self._on_progress)
        self._worker.failed.connect(lambda msg: self._status.setText(f"Failed: {msg}"))
        self._worker.finished.connect(self._on_finished)
        self._run_btn.setEnabled(False)
        self._progress.setRange(0, len(indices))
        self._progress.show()
        self._worker.start()

    def _on_progress(self, done, total, path):
        self._progress.setValue(done)
        if path:
            self._status.setText(f"{done}/{total}  {Path(path).name}")

    def _on_image(self, index, predictions):
        self.add_issues(review_image(index, self._project.images[index], predictions, self._class_of,
                                     self.review_settings()))

    def add_issues(self, issues):
        self._issues += issues
        self._show()

    def _on_finished(self):
        self._progress.hide()
        self._run_btn.setEnabled(True)
        counts = summarize(self._issues)
        self._status.setText(" · ".join(f"{k}: {v}" for k, v in counts.items()))
        self._worker = None

    def _show(self):
        wanted = self._filter.currentData()
        self._tree.setSortingEnabled(False)
        self._tree.clear()
        for n, issue in sorted(enumerate(self._issues), key=lambda t: -t[1].score):
            if wanted and issue.kind != wanted:
                continue
            item = QTreeWidgetItem([
                issue.image_name, issue.kind, issue.class_name if issue.kind != MISSED else "",
                issue.model_class, "" if issue.confidence is None else f"{issue.confidence:.2f}",
                "" if issue.iou is None else f"{issue.iou:.2f}"])
            item.setData(0, Qt.UserRole, n)
            self._tree.addTopLevelItem(item)
        self._tree.setSortingEnabled(True)
        self._add_btn.setEnabled(any(i.kind == MISSED for i in self._issues))

    def _activate(self, item, _column):
        issue = self._issues[item.data(0, Qt.UserRole)]
        self.go_to.emit(issue.image_index, issue.annotation_id or "")

    def _add_selected(self):
        by_image = {}
        for item in self._tree.selectedItems():
            issue = self._issues[item.data(0, Qt.UserRole)]
            if issue.kind == MISSED and issue.prediction is not None:
                by_image.setdefault(issue.image_index, []).append(issue.prediction)
        for index, predictions in by_image.items():
            self.add_proposals.emit(index, predictions)
        added = sum(len(v) for v in by_image.values())
        self._status.setText(f"Added {added} proposal(s). Review them with Review → Accept/Reject." if added
                             else "Select rows of kind 'Possibly missed' first.")

    def reject(self):
        if self._worker is not None:
            self._worker.requestInterruption()
            self._worker.wait(10000)
        super().reject()
