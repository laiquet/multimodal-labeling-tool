"""
Batch Auto-Label dialog: run YOLO or SAM 3 text prompts over many images.
Results become proposals to review (Review → Accept / Reject & Next).
"""
from pathlib import Path
from typing import Callable, List, Tuple

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QFormLayout, QComboBox, QLineEdit, QDoubleSpinBox,
    QCheckBox, QPushButton, QProgressBar, QLabel, QMessageBox, QStackedWidget, QWidget,
)

from ..models import LabelStatus
from ..workers.batch_worker import BatchPredictWorker, yolo_predictor, sam3_text_predictor

SCOPE_ALL, SCOPE_UNLABELLED, SCOPE_FROM_CURRENT = "all", "unlabelled", "from_current"


def select_images(images, scope: str, current_index: int, skip_with_proposals: bool) -> List[Tuple[int, str]]:
    """(index, path) of the images to process."""
    items = []
    for i, img in enumerate(images):
        if scope == SCOPE_UNLABELLED and any(a.label_status == LabelStatus.ACCEPTED for a in img.annotations):
            continue
        if scope == SCOPE_FROM_CURRENT and i < current_index:
            continue
        if skip_with_proposals and any(a.label_status == LabelStatus.PROPOSED for a in img.annotations):
            continue
        items.append((i, img.path))
    return items


class BatchLabelDialog(QDialog):
    review_requested = Signal()

    def __init__(self, project, yolo_settings_getter: Callable, yolo_service_factory: Callable,
                 sam3_service, add_proposals: Callable[[int, list, str], int], parent=None):
        """
        add_proposals(image index, predictions, model name) -> number of proposals added
        (runs on the GUI thread as results arrive).
        """
        super().__init__(parent)
        self.setWindowTitle("Batch Auto-Label")
        self.resize(560, 360)
        self._project = project
        self._yolo_settings_getter = yolo_settings_getter
        self._yolo_service_factory = yolo_service_factory
        self._sam3_service = sam3_service
        self._add_proposals = add_proposals
        self._worker = None
        self._added = 0
        self._images_done = 0

        layout = QVBoxLayout(self)
        form = QFormLayout()

        self._model_combo = QComboBox()
        self._model_combo.addItem("YOLO (weights from the YOLO panel)", "yolo")
        self._model_combo.addItem("SAM 3 text prompts", "sam3")
        self._model_combo.currentIndexChanged.connect(self._update_model)
        form.addRow("Model:", self._model_combo)

        self._model_stack = QStackedWidget()
        yolo_page = QLabel()
        yolo_page.setWordWrap(True)
        self._yolo_label = yolo_page
        self._model_stack.addWidget(yolo_page)
        sam3_page = QWidget()
        sam3_form = QFormLayout(sam3_page)
        sam3_form.setContentsMargins(0, 0, 0, 0)
        self._prompt_edit = QLineEdit()
        self._prompt_edit.setPlaceholderText("e.g. fish, spot   (comma-separated; each prompt becomes a class)")
        sam3_form.addRow("Prompts:", self._prompt_edit)
        self._conf_spin = QDoubleSpinBox()
        self._conf_spin.setRange(0.0, 1.0)
        self._conf_spin.setSingleStep(0.05)
        self._conf_spin.setValue(sam3_service.settings.confidence)
        sam3_form.addRow("Confidence:", self._conf_spin)
        self._model_stack.addWidget(sam3_page)
        form.addRow("", self._model_stack)

        self._scope_combo = QComboBox()
        self._scope_combo.addItem("All images", SCOPE_ALL)
        self._scope_combo.addItem("Images without accepted labels", SCOPE_UNLABELLED)
        self._scope_combo.addItem("From the current image onward", SCOPE_FROM_CURRENT)
        self._scope_combo.setCurrentIndex(1)
        form.addRow("Images:", self._scope_combo)

        self._skip_check = QCheckBox("Skip images that already have proposals")
        self._skip_check.setChecked(True)
        form.addRow("", self._skip_check)
        layout.addLayout(form)

        self._progress = QProgressBar()
        self._progress.setValue(0)
        layout.addWidget(self._progress)
        self._status = QLabel("Results are added as proposals; nothing is accepted automatically.")
        self._status.setWordWrap(True)
        layout.addWidget(self._status)
        layout.addStretch()

        buttons = QHBoxLayout()
        self._review_btn = QPushButton("Review Proposals")
        self._review_btn.setToolTip("Show images with proposals, least confident first")
        self._review_btn.setEnabled(False)
        self._review_btn.clicked.connect(self._review)
        buttons.addWidget(self._review_btn)
        buttons.addStretch()
        self._start_btn = QPushButton("Start")
        self._start_btn.setDefault(True)
        self._start_btn.clicked.connect(self._start)
        buttons.addWidget(self._start_btn)
        self._cancel_btn = QPushButton("Cancel")
        self._cancel_btn.setEnabled(False)
        self._cancel_btn.clicked.connect(self._cancel)
        buttons.addWidget(self._cancel_btn)
        self._close_btn = QPushButton("Close")
        self._close_btn.clicked.connect(self.close)
        buttons.addWidget(self._close_btn)
        layout.addLayout(buttons)
        self._update_model()

    def _update_model(self):
        is_yolo = self._model_combo.currentData() == "yolo"
        self._model_stack.setCurrentIndex(0 if is_yolo else 1)
        if is_yolo:
            weights = self._yolo_settings_getter().weights_path
            self._yolo_label.setText(f"Weights: {weights}" if weights else
                                     "No YOLO weights set. Choose them in the YOLO panel first.")

    def _start(self):
        items = select_images(self._project.images, self._scope_combo.currentData(),
                              self._project.current_image_index, self._skip_check.isChecked())
        if not items:
            QMessageBox.information(self, "Batch Auto-Label", "No images match the selection.")
            return

        if self._model_combo.currentData() == "yolo":
            settings = self._yolo_settings_getter()
            if not settings.weights_path:
                QMessageBox.warning(self, "Batch Auto-Label", "Choose YOLO weights in the YOLO panel first.")
                return
            setup, predict = yolo_predictor(self._yolo_service_factory(settings))
            self._model_name = f"YOLO {Path(settings.weights_path).name}"
        else:
            prompts = [p.strip() for p in self._prompt_edit.text().split(",") if p.strip()]
            if not prompts:
                QMessageBox.warning(self, "Batch Auto-Label", "Enter at least one text prompt.")
                return
            self._sam3_service.settings.confidence = self._conf_spin.value()
            setup, predict = sam3_text_predictor(self._sam3_service, prompts)
            self._model_name = "SAM3 text"

        self._added = 0
        self._images_done = 0
        self._progress.setRange(0, len(items))
        self._progress.setValue(0)
        self._status.setText("Loading model...")
        self._set_running(True)
        self._worker = BatchPredictWorker(items, predict, setup, parent=self)
        self._worker.image_done.connect(self._on_image_done)
        self._worker.progress.connect(self._on_progress)
        self._worker.failed.connect(self._on_failed)
        self._worker.finished.connect(self._on_finished)
        self._worker.start()

    def _on_image_done(self, index: int, predictions: list):
        self._added += self._add_proposals(index, predictions, self._model_name)
        self._images_done += 1

    def _on_progress(self, done: int, total: int, path: str):
        self._progress.setValue(done)
        if path:
            self._status.setText(f"{done + 1} / {total}: {Path(path).name} · {self._added} proposal(s) so far")

    def _on_failed(self, message: str):
        QMessageBox.warning(self, "Batch Auto-Label", message)

    def _on_finished(self):
        self._set_running(False)
        cancelled = self._worker is not None and self._worker.isInterruptionRequested()
        self._status.setText(
            f"{'Stopped' if cancelled else 'Done'}: {self._added} proposal(s) on {self._images_done} image(s). "
            "Review them with Accept & Next (Y) / Reject & Next (N)."
        )
        self._review_btn.setEnabled(self._added > 0)

    def _set_running(self, running: bool):
        self._start_btn.setEnabled(not running)
        self._cancel_btn.setEnabled(running)
        self._close_btn.setEnabled(not running)
        self._model_combo.setEnabled(not running)
        self._scope_combo.setEnabled(not running)

    def _cancel(self):
        if self._worker:
            self._worker.requestInterruption()
            self._status.setText("Stopping after the current image...")

    def _review(self):
        self.review_requested.emit()
        self.close()

    def closeEvent(self, event):
        if self._worker and self._worker.isRunning():
            event.ignore()  # Finish or cancel first
            return
        super().closeEvent(event)
