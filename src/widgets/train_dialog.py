"""
Train YOLO dialog: export the project as a train/val/test dataset, train an
Ultralytics YOLO model in a separate process, and hand the result back for
auto-labelling.

Retrain & Propose (the labelling loop): fine-tune from the model in use on
the reviewed labels, then the main window proposes labels for the images
that have none yet (propose_requested).
"""
import csv
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Callable

from PySide6.QtCore import QProcess, QProcessEnvironment, Qt, QTimer, Signal
from PySide6.QtGui import QTextCursor, QFont
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QFormLayout, QComboBox, QLineEdit, QPushButton,
    QSpinBox, QPlainTextEdit, QLabel, QFileDialog, QMessageBox, QProgressDialog, QApplication,
    QTabWidget, QWidget, QProgressBar, QCheckBox,
)

from ..io.dataset_split import SplitSettings, export_split, ExportCancelled, exportable_images

APP_ROOT = Path(__file__).resolve().parents[2]  # Folder containing src/

TASKS = {  # task -> (label, export format, default starting weights)
    "segment": ("Segmentation (polygons)", "segment", "yolo11n-seg.pt"),
    "detect": ("Detection (boxes)", "detect", "yolo11n.pt"),
    "obb": ("Oriented boxes", "obb", "yolo11n-obb.pt"),
    "pose": ("Pose / keypoints", "pose", "yolo11n-pose.pt"),
    "classify": ("Classification (image tags)", "classify", "yolo11n-cls.pt"),
}


def reviewed_subset(project):
    """A shallow copy of the project with only the images marked reviewed."""
    import copy
    subset = copy.copy(project)
    subset.images = [img for img in project.images if img.reviewed]
    return subset


class TrainDialog(QDialog):
    propose_requested = Signal(str)  # Trained weights: propose labels on the unlabelled images
    classify_requested = Signal(str)  # Trained classifier: suggest tags for the other images

    def __init__(self, project, use_weights: Callable[[str], None], parent=None, retrain_from: str = ""):
        """
        use_weights(path): called when the user picks the trained model for auto-labelling.
        retrain_from: weights to fine-tune (Retrain & Propose); sets up the loop's defaults.
        """
        super().__init__(parent)
        self.setWindowTitle("Retrain && Propose" if retrain_from else "Train YOLO")
        self._retrain_from = retrain_from
        self.resize(1000, 820)
        self._project = project
        self._use_weights = use_weights
        self._process = None
        self._best_weights = ""

        layout = QVBoxLayout(self)
        self._intro = QLabel()
        self._intro.setWordWrap(True)
        layout.addWidget(self._intro)

        form = QFormLayout()
        self._task_combo = QComboBox()
        for key, (label, _, _) in TASKS.items():
            self._task_combo.addItem(label, key)
        self._task_combo.currentIndexChanged.connect(self._task_changed)
        form.addRow("Task:", self._task_combo)

        model_row = QHBoxLayout()
        self._model_edit = QLineEdit()
        self._model_edit.setToolTip("Official name (downloaded automatically, needs internet) or a local .pt to fine-tune")
        model_row.addWidget(self._model_edit)
        browse = QPushButton("Browse...")
        browse.clicked.connect(self._browse_model)
        model_row.addWidget(browse)
        form.addRow("Start from:", model_row)

        self._epochs = QSpinBox()
        self._epochs.setRange(1, 5000)
        self._epochs.setValue(100)
        form.addRow("Epochs:", self._epochs)
        self._imgsz = QSpinBox()
        self._imgsz.setRange(64, 4096)
        self._imgsz.setSingleStep(32)
        self._imgsz.setValue(640)
        form.addRow("Image size:", self._imgsz)
        self._batch = QSpinBox()
        self._batch.setRange(-1, 512)
        self._batch.setValue(16)
        self._batch.setSpecialValueText("Auto")
        self._batch.setMinimum(-1)
        form.addRow("Batch size:", self._batch)
        self._device = QComboBox()
        self._device.addItems(["0", "cpu"])
        self._device.setToolTip("0 = first GPU")
        form.addRow("Device:", self._device)

        out_row = QHBoxLayout()
        default_out = Path(project.root_path or APP_ROOT) / "runs" / "train"
        self._out_edit = QLineEdit(str(default_out))
        out_row.addWidget(self._out_edit)
        out_btn = QPushButton("Browse...")
        out_btn.clicked.connect(self._browse_out)
        out_row.addWidget(out_btn)
        form.addRow("Output folder:", out_row)
        self._reviewed_only = QCheckBox("Only images marked reviewed")
        self._reviewed_only.setToolTip("Train on labels someone checked (Review → Toggle Image Reviewed)")
        self._reviewed_only.toggled.connect(self._task_changed)
        form.addRow("", self._reviewed_only)
        self._propose_check = QCheckBox("When done: use the model and propose labels on images without labels")
        form.addRow("", self._propose_check)
        from .augment_dialog import AugmentRow
        self._augment_row = AugmentRow(project, self._augment_images, self._n_train, self)
        form.addRow("Augmentation:", self._augment_row)
        form.addRow("", self._augment_row.summary)
        layout.addLayout(form)

        self._progress = QProgressBar()
        self._progress.setFormat("Not started")
        self._progress.setValue(0)
        layout.addWidget(self._progress)

        from .studio.common import Chart, Table
        self._tabs = QTabWidget()
        self._log = QPlainTextEdit()
        self._log.setReadOnly(True)
        self._log.setMaximumBlockCount(5000)
        self._log.setFont(QFont("Consolas", 9))
        self._tabs.addTab(self._log, "Log")
        charts = QWidget()
        grid = QVBoxLayout(charts)
        grid.setContentsMargins(0, 0, 0, 0)
        self._charts = {}
        for row in (("train_loss", "val_loss"), ("metrics", "lr")):
            line = QHBoxLayout()
            for key in row:
                self._charts[key] = Chart()
                self._charts[key].message("Waiting for the first epoch...")
                line.addWidget(self._charts[key])
            grid.addLayout(line)
        self._tabs.addTab(charts, "Charts")
        self._epoch_table = Table([("Epoch", "epoch")])
        self._tabs.addTab(self._epoch_table, "Epochs")
        layout.addWidget(self._tabs, 1)
        self._save_dir = ""
        self._rows_shown = -1
        self._results_timer = QTimer(self)
        self._results_timer.timeout.connect(self._refresh_results)

        buttons = QHBoxLayout()
        self._use_btn = QPushButton("Use Model for Auto-Labelling")
        self._use_btn.setEnabled(False)
        self._use_btn.clicked.connect(self._use)
        buttons.addWidget(self._use_btn)
        buttons.addStretch()
        self._start_btn = QPushButton("Start Training")
        self._start_btn.setDefault(True)
        self._start_btn.clicked.connect(self._start)
        buttons.addWidget(self._start_btn)
        self._stop_btn = QPushButton("Stop")
        self._stop_btn.setEnabled(False)
        self._stop_btn.clicked.connect(self._stop)
        buttons.addWidget(self._stop_btn)
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.close)
        buttons.addWidget(close_btn)
        layout.addLayout(buttons)
        if retrain_from:
            self._epochs.setValue(30)
            self._reviewed_only.setChecked(any(img.reviewed for img in project.images))
            self._propose_check.setChecked(True)
        self._task_changed()

    def _augment_images(self):
        project = self._training_project()
        if self._task_combo.currentData() == "classify":
            from ..io.tag_classifier import classification_images
            return [project.images[i] for i, _ in classification_images(project)]
        return exportable_images(project, include_unlabeled=False, fmt=TASKS[self._task_combo.currentData()][1])

    def _n_train(self) -> int:
        n = len(self._augment_images())
        if self._task_combo.currentData() == "classify":
            return n - int(round(n * 0.2))
        from ..io.dataset_split import split_counts
        return split_counts(n, SplitSettings().ratios)[0]

    def _training_project(self):
        return reviewed_subset(self._project) if self._reviewed_only.isChecked() else self._project

    def _task_changed(self):
        task = self._task_combo.currentData()
        if hasattr(self, "_augment_row"):
            self._augment_row.refresh()
        if task == "classify":
            self._task_changed_classify()
            return
        if self._imgsz.value() == 224:
            self._imgsz.setValue(640)
        self._propose_check.setText("When done: use the model and propose labels on images without labels")
        self._model_edit.setText(self._retrain_from or TASKS[task][2])
        n = len(exportable_images(self._training_project(), include_unlabeled=False, fmt=TASKS[task][1]))
        what = "keypoint instances" if task == "pose" else "labels"
        text = (f"Trains on the {n} image(s) with {what} in this project "
                "(70% train / 20% validation / 10% test). Proposals that weren't accepted are left out.")
        if task == "pose":
            text += (" Keypoints are exported as x, y, visibility; every keypoint class needs the same "
                     "number of keypoints.")
        from ..io.dataset_split import proposals_hint
        hint = proposals_hint(self._training_project())
        if hint:
            text += "\n\n" + hint
        self._intro.setText(text)
        if self._process is None or self._process.state() == QProcess.NotRunning:
            self._start_btn.setEnabled(n > 0)

    def _task_changed_classify(self):
        from ..io.tag_classifier import classification_images
        self._model_edit.setText(TASKS["classify"][2])
        if self._imgsz.value() == 640:
            self._imgsz.setValue(224)
        self._propose_check.setText("When done: suggest tags for the images without one")
        items = classification_images(self._training_project())
        tags = sorted({t for _, t in items})
        self._intro.setText(
            f"Trains an image classifier on the {len(items)} image(s) that carry exactly one tag "
            f"({len(tags)} tag(s): {', '.join(tags[:8])}{'...' if len(tags) > 8 else ''}). "
            "80% train / 20% validation per tag. Tag images with the Tags panel first; at least two "
            "tags are needed.")
        if self._process is None or self._process.state() == QProcess.NotRunning:
            self._start_btn.setEnabled(len(tags) >= 2)

    def _export_classify(self, project, dataset_dir: Path) -> bool:
        from ..io.tag_classifier import ExportCancelled as ClsCancelled, export_classification
        progress = QProgressDialog("Exporting dataset...", "Cancel", 0, len(project.images), self)
        progress.setWindowModality(Qt.WindowModal)

        def on_progress(done, total):
            progress.setMaximum(total)
            progress.setValue(done)
            QApplication.processEvents()
            return not progress.wasCanceled()

        try:
            result = export_classification(project, str(dataset_dir), on_progress=on_progress,
                                           augment=self._augment_row.augment())
        except ClsCancelled:
            return False
        except Exception as e:
            QMessageBox.warning(self, "Train YOLO", f"Dataset export failed:\n{e}")
            return False
        finally:
            progress.close()
        self._append(f"Dataset: {dataset_dir}  (train {result.train}, val {result.val}; "
                     f"classes: {', '.join(result.classes)})\n")
        return True

    def _browse_model(self):
        path, _ = QFileDialog.getOpenFileName(self, "Starting Weights", "", "Model Files (*.pt)")
        if path:
            self._model_edit.setText(path)

    def _browse_out(self):
        folder = QFileDialog.getExistingDirectory(self, "Output Folder", self._out_edit.text())
        if folder:
            self._out_edit.setText(folder)

    def _append(self, text: str):
        self._log.moveCursor(QTextCursor.MoveOperation.End)
        self._log.insertPlainText(text)
        self._log.moveCursor(QTextCursor.MoveOperation.End)

    def _start(self):
        task = self._task_combo.currentData()
        out = Path(self._out_edit.text().strip())
        run_name = datetime.now().strftime("%Y%m%d_%H%M%S")
        dataset_dir = out / f"dataset_{run_name}"

        # 1. Export the dataset
        project = self._training_project()
        if task == "classify":
            if not self._export_classify(project, dataset_dir):
                return
            self._launch(task, dataset_dir, dataset_dir, out, run_name)
            return
        images = exportable_images(project, include_unlabeled=False, fmt=TASKS[task][1])
        progress = QProgressDialog("Exporting dataset...", "Cancel", 0, len(images), self)
        progress.setWindowModality(Qt.WindowModal)

        def on_progress(done, total):
            progress.setValue(done)
            QApplication.processEvents()
            return not progress.wasCanceled()

        try:
            counts = export_split(project, str(dataset_dir), TASKS[task][1],
                                  SplitSettings(augment=self._augment_row.augment()), on_progress)
        except ExportCancelled:
            return
        except Exception as e:
            QMessageBox.warning(self, "Train YOLO", f"Dataset export failed:\n{e}")
            return
        finally:
            progress.close()
        if counts.get("augmented"):
            self._append(f"Augmented: {counts['augmented']} extra training images "
                         f"({self._augment_row.augment().summary()})\n")
        self._append(f"Dataset: {dataset_dir}  (train {counts.get('train', 0)}, "
                     f"val {counts.get('val', 0)}, test {counts.get('test', 0)})\n")
        self._launch(task, dataset_dir, dataset_dir / "data.yaml", out, run_name)

    def _launch(self, task: str, dataset_dir: Path, data: Path, out: Path, run_name: str):
        # 2. Train in a separate process so a crash can't take the app down
        self._trained_task = task
        args = ["-u", "-m", "src.training.train_runner",
                "--data", str(data), "--model", self._model_edit.text().strip(),
                "--epochs", str(self._epochs.value()), "--imgsz", str(self._imgsz.value()),
                "--batch", str(self._batch.value()), "--device", self._device.currentText(),
                "--project", str(out), "--name", run_name]
        self._best_weights = ""
        self._save_dir = str(out / run_name)  # replaced by the runner's SAVE_DIR line
        self._rows_shown = -1
        self._total_epochs = self._epochs.value()
        self._progress.setValue(0)
        self._progress.setFormat("Starting...")
        for chart in self._charts.values():
            chart.message("Waiting for the first epoch...")
        self._epoch_table.set_rows([])
        self._process = QProcess(self)
        self._process.setWorkingDirectory(str(APP_ROOT))
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONIOENCODING", "utf-8")
        self._process.setProcessEnvironment(env)
        self._process.setProcessChannelMode(QProcess.MergedChannels)
        self._process.readyReadStandardOutput.connect(self._read_output)
        self._process.finished.connect(self._finished)
        self._append(f"> {sys.executable} {' '.join(args)}\n")
        self._process.start(sys.executable, args)
        self._set_running(True)
        self._results_timer.start(2000)

    def _read_output(self):
        text = bytes(self._process.readAllStandardOutput()).decode("utf-8", errors="replace")
        text = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", text)  # Terminal colour codes
        # Progress bars redraw with carriage returns; keep only the last state per line
        text = re.sub(r"[^\n]*\r(?!\n)", "", text)
        self._append(text)
        match = re.search(r"BEST_WEIGHTS: (.+)", text)
        if match:
            self._best_weights = match.group(1).strip()
        match = re.search(r"SAVE_DIR: (.+)", text)
        if match:
            self._save_dir = match.group(1).strip()

    def _finished(self, exit_code: int, _status):
        self._set_running(False)
        self._results_timer.stop()
        self._refresh_results()
        if self._best_weights and Path(self._best_weights).exists():
            self._append(f"\nTraining finished. Model: {self._best_weights}\n")
            self._use_btn.setEnabled(True)
            if getattr(self, "_trained_task", "") == "classify":
                self._use_btn.setText("Suggest Tags with this Model")
                if self._propose_check.isChecked():
                    self._append("Suggesting tags for the images without one...\n")
                    self.classify_requested.emit(self._best_weights)
            elif self._propose_check.isChecked():
                self._use_weights(self._best_weights)
                self._append("Proposing labels on the images without labels...\n")
                self.propose_requested.emit(self._best_weights)
        else:
            self._append(f"\nTraining stopped (exit code {exit_code}).\n")

    # -- live results (Ultralytics writes one results.csv row per finished epoch) --------------
    @staticmethod
    def read_results(path: Path):
        """Rows of results.csv as dicts of floats, keys stripped (Ultralytics pads the header)."""
        if not path.exists():
            return []
        rows = []
        try:
            with open(path, newline="", encoding="utf-8") as f:
                for raw in csv.DictReader(f):
                    row = {}
                    for k, v in raw.items():
                        if k is None:
                            continue
                        try:
                            row[k.strip()] = float(v)
                        except (TypeError, ValueError):
                            pass
                    if "epoch" in row:
                        rows.append(row)
        except OSError:  # being rewritten right now; try again on the next tick
            return []
        return rows

    def _refresh_results(self):
        rows = self.read_results(Path(self._save_dir) / "results.csv")
        if len(rows) == self._rows_shown:
            return
        self._rows_shown = len(rows)
        if not rows:
            return
        # Ultralytics counts epochs from 1 in results.csv
        done = int(rows[-1]["epoch"])
        total = max(self._total_epochs, done)
        self._progress.setValue(int(100 * done / total))
        self._progress.setFormat(f"Epoch {done}/{total}")
        keys = list(rows[0])
        xs = [r["epoch"] for r in rows]

        def series(prefix):
            return {k.split("/", 1)[1]: (xs, [r.get(k) for r in rows]) for k in keys if k.startswith(prefix)}

        self._charts["train_loss"].lines(series("train/"), "Training losses")
        self._charts["val_loss"].lines(series("val/"), "Validation losses")
        self._charts["metrics"].lines(series("metrics/"), "Validation metrics")
        self._charts["lr"].lines(series("lr/"), "Learning rate")
        cols = [("Epoch", lambda r: int(r["epoch"]))] + [
            (k.replace("metrics/", "").replace("train/", "train ").replace("val/", "val "), k)
            for k in keys if k not in ("epoch",)]
        self._epoch_table.columns = cols
        self._epoch_table.setColumnCount(len(cols))
        self._epoch_table.setHorizontalHeaderLabels([c[0] for c in cols])
        self._epoch_table.set_rows(rows)

    def _set_running(self, running: bool):
        self._start_btn.setEnabled(not running)
        self._stop_btn.setEnabled(running)

    def _stop(self):
        if self._process and self._process.state() != QProcess.NotRunning:
            self._process.kill()

    def _use(self):
        if getattr(self, "_trained_task", "") == "classify":
            self.classify_requested.emit(self._best_weights)
            return
        self._use_weights(self._best_weights)
        QMessageBox.information(self, "Train YOLO",
                                "The YOLO panel now uses the trained model. Use YOLO predict or "
                                "Data → Batch Auto-Label to label more images with it.")

    def closeEvent(self, event):
        if self._process and self._process.state() != QProcess.NotRunning:
            reply = QMessageBox.question(self, "Train YOLO", "Training is running. Stop it and close?",
                                         QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if reply != QMessageBox.Yes:
                event.ignore()
                return
            self._process.kill()
            self._process.waitForFinished(3000)
        super().closeEvent(event)
