"""
Suggest Image Tags (Data menu, or after training a classifier in Train YOLO).

Runs a YOLO classification model over the chosen images in a background
thread and lists its suggestion per image. Ticked rows with enough
confidence become image tags in one undo step (apply_requested).
"""
from pathlib import Path

from PySide6.QtCore import QObject, QThread, Qt, Signal
from PySide6.QtWidgets import (
    QComboBox, QDialog, QDoubleSpinBox, QFileDialog, QHBoxLayout, QLabel, QLineEdit, QProgressBar,
    QPushButton, QTreeWidget, QTreeWidgetItem, QVBoxLayout,
)

from ..io.tag_classifier import TagPrediction, predict_tags

SCOPES = (("untagged", "Images without a tag"), ("all", "All images"))


class _Worker(QObject):
    progress = Signal(int, int)
    finished = Signal(object, str)  # predictions or None, error

    def __init__(self, weights, items, known_tags, device):
        super().__init__()
        self._args = (weights, items, known_tags, device)
        self.cancelled = False

    def run(self):
        weights, items, known, device = self._args
        try:
            preds = predict_tags(weights, items, device=device, known_tags=known,
                                 should_stop=lambda: self.cancelled,
                                 on_progress=lambda d, t: self.progress.emit(d, t))
            self.finished.emit(preds, "")
        except Exception as e:
            self.finished.emit(None, str(e))


class TagPredictDialog(QDialog):
    apply_requested = Signal(object, bool)  # {image index: tag} (object: a dict signal would stringify the keys), replace existing tags
    image_activated = Signal(int)

    def __init__(self, project, weights: str = "", device: str = "", parent=None):
        super().__init__(parent)
        self.setWindowTitle("Suggest Image Tags")
        self.resize(760, 560)
        self._project = project
        self._device = device
        self._thread = None
        self._worker = None
        self._predictions = []

        layout = QVBoxLayout(self)
        row = QHBoxLayout()
        row.addWidget(QLabel("Classifier:"))
        self._weights = QLineEdit(weights)
        self._weights.setPlaceholderText("A YOLO classification model (.pt), e.g. trained in Train YOLO")
        row.addWidget(self._weights, 1)
        browse = QPushButton("Browse...")
        browse.clicked.connect(self._browse)
        row.addWidget(browse)
        layout.addLayout(row)

        row = QHBoxLayout()
        row.addWidget(QLabel("Images:"))
        self._scope = QComboBox()
        for key, label in SCOPES:
            self._scope.addItem(label, key)
        row.addWidget(self._scope)
        row.addWidget(QLabel("Tick suggestions with confidence at least:"))
        self._min_conf = QDoubleSpinBox()
        self._min_conf.setRange(0.0, 1.0)
        self._min_conf.setSingleStep(0.05)
        self._min_conf.setValue(0.6)
        self._min_conf.valueChanged.connect(self._retick)
        row.addWidget(self._min_conf)
        row.addStretch()
        self._run_btn = QPushButton("Predict")
        self._run_btn.clicked.connect(self._run)
        row.addWidget(self._run_btn)
        layout.addLayout(row)

        self._progress = QProgressBar()
        self._progress.hide()
        layout.addWidget(self._progress)
        self._status = QLabel("Choose a classifier and press Predict.")
        self._status.setWordWrap(True)
        layout.addWidget(self._status)

        self._tree = QTreeWidget()
        self._tree.setHeaderLabels(["Image", "Suggested tag", "Confidence", "Current tags", "Runner-up"])
        self._tree.setRootIsDecorated(False)
        self._tree.setSortingEnabled(True)
        self._tree.itemDoubleClicked.connect(
            lambda item, _c: self.image_activated.emit(item.data(0, Qt.UserRole)))
        layout.addWidget(self._tree, 1)

        buttons = QHBoxLayout()
        self._replace = QComboBox()
        self._replace.addItem("Add the tag (keep existing tags)", False)
        self._replace.addItem("Replace the image's tags", True)
        buttons.addWidget(self._replace)
        buttons.addStretch()
        self._apply_btn = QPushButton("Apply Ticked")
        self._apply_btn.setEnabled(False)
        self._apply_btn.clicked.connect(self._apply)
        buttons.addWidget(self._apply_btn)
        close = QPushButton("Close")
        close.clicked.connect(self.reject)
        buttons.addWidget(close)
        layout.addLayout(buttons)

    def _browse(self):
        path, _ = QFileDialog.getOpenFileName(self, "Classification Model", self._weights.text(),
                                              "Model Files (*.pt)")
        if path:
            self._weights.setText(path)

    def items(self):
        scope = self._scope.currentData()
        return [(i, img.path) for i, img in enumerate(self._project.images)
                if (scope == "all" or not img.tags) and Path(img.path).exists()]

    def _run(self):
        weights = self._weights.text().strip()
        if not weights or not Path(weights).exists():
            self._status.setText("Choose an existing classification model (.pt).")
            return
        items = self.items()
        if not items:
            self._status.setText("No images to classify.")
            return
        self._run_btn.setEnabled(False)
        self._progress.setRange(0, len(items))
        self._progress.setValue(0)
        self._progress.show()
        self._status.setText(f"Classifying {len(items)} image(s)...")
        self._thread = QThread(self)
        self._worker = _Worker(weights, items, list(self._project.tag_definitions), self._device)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.progress.connect(lambda done, _t: self._progress.setValue(done))
        self._worker.finished.connect(self._on_finished)
        self._thread.start()

    def _on_finished(self, predictions, error):
        self._thread.quit()
        self._thread.wait()
        self._thread = None
        self._progress.hide()
        self._run_btn.setEnabled(True)
        if predictions is None:
            self._status.setText(f"Prediction failed: {error}")
            return
        self.set_predictions(predictions)

    def set_predictions(self, predictions):
        """Fill the table (also used by tests)."""
        self._predictions = list(predictions)
        self._tree.setSortingEnabled(False)
        self._tree.clear()
        for p in self._predictions:
            img = self._project.images[p.index]
            runner = f"{p.top[1][0]} ({p.top[1][1]:.2f})" if len(p.top) > 1 else ""
            item = QTreeWidgetItem([img.filename, p.tag, f"{p.confidence:.2f}", ", ".join(img.tags), runner])
            item.setData(0, Qt.UserRole, p.index)
            item.setData(1, Qt.UserRole, p.tag)
            item.setData(2, Qt.UserRole, p.confidence)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            self._tree.addTopLevelItem(item)
        self._tree.setSortingEnabled(True)
        self._tree.sortByColumn(2, Qt.DescendingOrder)
        for col in range(5):
            self._tree.resizeColumnToContents(col)
        self._retick()
        new = sorted({p.tag for p in self._predictions} - set(self._project.tag_definitions))
        note = f" New tag(s) will be defined: {', '.join(new)}." if new else ""
        self._status.setText(f"{len(self._predictions)} suggestion(s). Untick any that are wrong, "
                             f"then Apply.{note}")
        self._apply_btn.setEnabled(bool(self._predictions))

    def _retick(self):
        threshold = self._min_conf.value()
        for i in range(self._tree.topLevelItemCount()):
            item = self._tree.topLevelItem(i)
            item.setCheckState(0, Qt.Checked if item.data(2, Qt.UserRole) >= threshold else Qt.Unchecked)

    def ticked(self) -> dict:
        out = {}
        for i in range(self._tree.topLevelItemCount()):
            item = self._tree.topLevelItem(i)
            if item.checkState(0) == Qt.Checked:
                out[item.data(0, Qt.UserRole)] = item.data(1, Qt.UserRole)
        return out

    def _apply(self):
        chosen = self.ticked()
        if chosen:
            self.apply_requested.emit(chosen, bool(self._replace.currentData()))
            self._status.setText(f"Tagged {len(chosen)} image(s). Undo with Ctrl+Z.")

    def reject(self):
        if self._worker is not None:
            self._worker.cancelled = True
        if self._thread is not None:
            self._thread.quit()
            self._thread.wait(10000)
        super().reject()


__all__ = ["TagPredictDialog", "TagPrediction"]
