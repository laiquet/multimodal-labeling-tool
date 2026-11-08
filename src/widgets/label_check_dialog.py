"""
Check Labels dialog: list label problems; double-click one to jump to it.
"""
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QFormLayout, QDoubleSpinBox, QSpinBox,
    QPushButton, QTableWidget, QTableWidgetItem, QHeaderView, QLabel, QAbstractItemView,
)

from ..io.label_checks import CheckSettings, run_checks

SEVERITY_COLORS = {"error": "#E04F5F", "warning": "#F5A623", "info": "#4A90E2"}


class LabelCheckDialog(QDialog):
    """Non-modal: fix issues in the main window and press Run Again."""

    issue_activated = Signal(int, str)  # image index, annotation id ("" for none)

    def __init__(self, project, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Check Labels")
        self.resize(820, 560)
        self._project = project
        self._issues = []

        layout = QVBoxLayout(self)
        form = QFormLayout()
        self._min_area = QDoubleSpinBox()
        self._min_area.setRange(0, 1e6)
        self._min_area.setValue(CheckSettings.min_area)
        self._min_area.setSuffix(" px²")
        form.addRow("Flag shapes smaller than:", self._min_area)
        self._dup_iou = QDoubleSpinBox()
        self._dup_iou.setRange(0.1, 1.0)
        self._dup_iou.setSingleStep(0.05)
        self._dup_iou.setValue(CheckSettings.duplicate_iou)
        form.addRow("Duplicates overlap at least:", self._dup_iou)
        self._rare = QSpinBox()
        self._rare.setRange(0, 100000)
        self._rare.setValue(CheckSettings.rare_class_count)
        form.addRow("Rare classes have fewer than:", self._rare)
        layout.addLayout(form)

        self._summary = QLabel("")
        layout.addWidget(self._summary)

        self._table = QTableWidget(0, 4)
        self._table.setHorizontalHeaderLabels(["Severity", "Problem", "Image", "Details"])
        self._table.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        self._table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self._table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self._table.setSortingEnabled(True)
        self._table.cellDoubleClicked.connect(self._on_double_click)
        layout.addWidget(self._table, 1)

        buttons = QHBoxLayout()
        buttons.addWidget(QLabel("Double-click a row to go to it."))
        buttons.addStretch()
        run_btn = QPushButton("Run Again")
        run_btn.clicked.connect(self.run)
        buttons.addWidget(run_btn)
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.close)
        buttons.addWidget(close_btn)
        layout.addLayout(buttons)

        self.run()

    def run(self):
        settings = CheckSettings(min_area=self._min_area.value(), duplicate_iou=self._dup_iou.value(),
                                 rare_class_count=self._rare.value())
        self._issues = run_checks(self._project, settings)
        self._table.setSortingEnabled(False)
        self._table.setRowCount(len(self._issues))
        for row, issue in enumerate(self._issues):
            cells = [issue.severity, issue.kind, issue.image_name or "(project)", issue.message]
            for col, text in enumerate(cells):
                item = QTableWidgetItem(text)
                item.setData(Qt.UserRole, row)
                if col == 0:
                    item.setForeground(QColor(SEVERITY_COLORS.get(issue.severity, "#888")))
                self._table.setItem(row, col, item)
        self._table.setSortingEnabled(True)
        self._table.resizeColumnsToContents()
        counts = {s: sum(i.severity == s for i in self._issues) for s in ("error", "warning", "info")}
        self._summary.setText("No problems found." if not self._issues else
                              f"{counts['error']} error(s), {counts['warning']} warning(s), {counts['info']} note(s)")

    def _on_double_click(self, row: int, _col: int):
        issue = self._issues[self._table.item(row, 0).data(Qt.UserRole)]
        if issue.image_index >= 0:
            self.issue_activated.emit(issue.image_index, issue.annotation_id or "")
