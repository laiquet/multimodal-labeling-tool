"""
Training Studio main window: navigation + pages over one workspace.

The window talks to the annotation tool only through StudioHost callbacks, so
it can also run stand-alone (python main.py studio).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QMainWindow, QStackedWidget, QWidget,
)


@dataclass
class StudioHost:
    """Hooks into the annotation tool (all optional)."""
    get_project: Callable[[], Any] = lambda: None                 # current Project or None
    project_path: Callable[[], str] = lambda: ""                  # its .json path ("" if unsaved)
    go_to_image: Optional[Callable[[int], None]] = None           # open an image in the annotation view
    add_proposals: Optional[Callable[[int, List[Dict[str, Any]], str], int]] = None  # (index, predictions, model)
    set_yolo_weights: Optional[Callable[[str], None]] = None      # activate a detector/segmenter for auto-labelling
    set_sam_checkpoint: Optional[Callable[[str], None]] = None    # activate a SAM 2 checkpoint for the SAM tool
    open_project: Optional[Callable[[str], None]] = None          # open a project file in the annotation tool
    project_changed: Optional[Callable[[], None]] = None          # the project's classes were edited here


PAGES = [
    ("dashboard", "Dashboard"),
    ("datasets", "Datasets"),
    ("train", "Train"),
    ("experiments", "Experiments"),
    ("models", "Models"),
    ("evaluation", "Evaluation"),
    ("inference", "Inference"),
    ("active", "Active learning"),
    ("settings", "Settings"),
]


class StudioWindow(QMainWindow):
    def __init__(self, host: Optional[StudioHost] = None, workspace_dir: Optional[str] = None, parent=None):
        super().__init__(parent)
        from src.studio import Workspace, default_workspace_dir
        from src.studio.jobs.manager import JobManager
        self.host = host or StudioHost()
        self.ws = Workspace(workspace_dir or default_workspace_dir())
        self.jobs = JobManager(self.ws)
        self.setWindowTitle(f"Training Studio — {self.ws.root}")
        self.resize(1400, 900)

        central = QWidget()
        lay = QHBoxLayout(central)
        self.nav = QListWidget()
        self.nav.setFixedWidth(170)
        self.stack = QStackedWidget()
        lay.addWidget(self.nav)
        lay.addWidget(self.stack, 1)
        self.setCentralWidget(central)

        from .pages_data import DashboardPage, DatasetsPage, SettingsPage
        from .pages_train import TrainPage
        from .pages_runs import ExperimentsPage
        from .pages_models import ModelsPage, EvaluationPage
        from .pages_infer import InferencePage, ActiveLearningPage
        classes = {"dashboard": DashboardPage, "datasets": DatasetsPage, "train": TrainPage,
                   "experiments": ExperimentsPage, "models": ModelsPage, "evaluation": EvaluationPage,
                   "inference": InferencePage, "active": ActiveLearningPage, "settings": SettingsPage}
        self.pages: Dict[str, QWidget] = {}
        for key, label in PAGES:
            page = classes[key](self)
            self.pages[key] = page
            self.stack.addWidget(page)
            QListWidgetItem(label, self.nav)
        self.nav.currentRowChanged.connect(self._show_page)

        self.status = QLabel()
        self.statusBar().addWidget(self.status, 1)

        # Scheduler + live refresh: starts queued jobs, detects dead workers, updates visible pages
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(2000)
        self.nav.setCurrentRow(0)
        self._tick()

    # -- navigation ---------------------------------------------------------
    def _show_page(self, row: int):
        self.stack.setCurrentIndex(row)
        page = self.stack.currentWidget()
        if hasattr(page, "refresh"):
            page.refresh()

    def goto(self, key: str):
        keys = [k for k, _ in PAGES]
        self.nav.setCurrentRow(keys.index(key))
        return self.pages[key]

    # -- periodic -------------------------------------------------------------
    def _tick(self):
        try:
            self.jobs.tick()
        except Exception as e:  # a scheduler error must not kill the UI
            self.status.setText(f"Scheduler error: {e}")
            return
        active = self.jobs.list(["queued", "starting", "running"])
        running = [j for j in active if j["status"] != "queued"]
        queued = len(active) - len(running)
        parts = []
        for j in running[:3]:
            pct = int(100 * (j.get("progress") or 0))
            parts.append(f"{j['kind']} {j['id'][-6:]} {pct}% {j.get('message') or ''}".strip())
        txt = " | ".join(parts) if parts else "No running jobs"
        if queued:
            txt += f"   ({queued} queued)"
        self.status.setText(txt)
        page = self.stack.currentWidget()
        if hasattr(page, "live_refresh"):
            page.live_refresh()

    def closeEvent(self, e):
        self.timer.stop()
        running = self.jobs.list(["starting", "running"])
        if running:
            self.statusBar().showMessage(f"{len(running)} job(s) keep running in the background", 3000)
        super().closeEvent(e)
