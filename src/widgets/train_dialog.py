"""
Train YOLO dialog: export the project as a train/val/test dataset, train an
Ultralytics YOLO model in a separate process, and hand the result back for
auto-labelling.
"""
import csv
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Callable

from PySide6.QtCore import QProcess, QProcessEnvironment, Qt, QTimer
from PySide6.QtGui import QTextCursor, QFont
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QFormLayout, QComboBox, QLineEdit, QPushButton,
    QSpinBox, QPlainTextEdit, QLabel, QFileDialog, QMessageBox, QProgressDialog, QApplication,
    QTabWidget, QWidget, QProgressBar,
)

from ..io.dataset_split import SplitSettings, export_split, ExportCancelled, exportable_images

APP_ROOT = Path(__file__).resolve().parents[2]  # Folder containing src/

TASKS = {  # task -> (label, export format, default starting weights)
    "segment": ("Segmentation (polygons)", "segment", "yolo11n-seg.pt"),
    "detect": ("Detection (boxes)", "detect", "yolo11n.pt"),
    "obb": ("Oriented boxes", "obb", "yolo11n-obb.pt"),
    "pose": ("Pose / keypoints", "pose", "yolo11n-pose.pt"),
}


class TrainDialog(QDialog):
    def __init__(self, project, use_weights: Callable[[str], None], parent=None):
        """use_weights(path): called when the user picks the trained model for auto-labelling."""
        super().__init__(parent)
        self.setWindowTitle("Train YOLO")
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
        self._task_changed()

    def _task_changed(self):
        task = self._task_combo.currentData()
        self._model_edit.setText(TASKS[task][2])
        n = len(exportable_images(self._project, include_unlabeled=False, fmt=TASKS[task][1]))
        what = "keypoint instances" if task == "pose" else "labels"
        text = (f"Trains on the {n} image(s) with {what} in this project "
                "(70% train / 20% validation / 10% test). Proposals that weren't accepted are left out.")
        if task == "pose":
            text += (" Keypoints are exported as x, y, visibility; every keypoint class needs the same "
                     "number of keypoints.")
        self._intro.setText(text)
        if self._process is None or self._process.state() == QProcess.NotRunning:
            self._start_btn.setEnabled(n > 0)

    def _browse_model(self):
        path, _ = QFileDialog.getOpenFileName(self, "Starting Weights", "", "Model Files (*.pt)")
        if path:
            self._model_edit.setText(path)

    def _browse_out(self):
        folder = QFileDialog.getExistingDirectory(self, "Output Folder", self._out_edit.text())
        if folder:
            self._out_edit.setText(folder)

    def _append(self, text: str):
        self._log.moveCursor(QTextCursor.End)
        self._log.insertPlainText(text)
        self._log.moveCursor(QTextCursor.End)

    def _start(self):
        task = self._task_combo.currentData()
        out = Path(self._out_edit.text().strip())
        run_name = datetime.now().strftime("%Y%m%d_%H%M%S")
        dataset_dir = out / f"dataset_{run_name}"

        # 1. Export the dataset
        images = exportable_images(self._project, include_unlabeled=False, fmt=TASKS[task][1])
        progress = QProgressDialog("Exporting dataset...", "Cancel", 0, len(images), self)
        progress.setWindowModality(Qt.WindowModal)

        def on_progress(done, total):
            progress.setValue(done)
            QApplication.processEvents()
            return not progress.wasCanceled()

        try:
            counts = export_split(self._project, str(dataset_dir), TASKS[task][1], SplitSettings(), on_progress)
        except ExportCancelled:
            return
        except Exception as e:
            QMessageBox.warning(self, "Train YOLO", f"Dataset export failed:\n{e}")
            return
        finally:
            progress.close()
        self._append(f"Dataset: {dataset_dir}  (train {counts.get('train', 0)}, "
                     f"val {counts.get('val', 0)}, test {counts.get('test', 0)})\n")

        # 2. Train in a separate process so a crash can't take the app down
        args = ["-u", "-m", "src.training.train_runner",
                "--data", str(dataset_dir / "data.yaml"), "--model", self._model_edit.text().strip(),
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
