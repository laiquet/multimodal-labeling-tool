"""
Review → Assign Images to Annotators: share the images between people,
round robin or in consecutive blocks, and see everyone's progress.
Each annotator filters the Images panel by "My images".
"""
from PySide6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QFormLayout, QHeaderView, QLabel, QLineEdit, QTableWidget,
    QTableWidgetItem, QVBoxLayout,
)

from ..io.teamwork import ASSIGN_MODES, assign, workload

SCOPES = (("unassigned", "Images not assigned yet"), ("all", "All images (reassign)"),
          ("shown", "Images shown in the Images panel"), ("clear", "Clear the assignment of all images"))


class AssignDialog(QDialog):
    def __init__(self, project, shown_indices, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Assign Images to Annotators")
        self.resize(520, 460)
        self._project = project
        self._shown = list(shown_indices)
        layout = QVBoxLayout(self)

        self._table = QTableWidget(0, 4)
        self._table.setHorizontalHeaderLabels(["Annotator", "Assigned", "Labelled", "Reviewed"])
        self._table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self._table.setEditTriggers(QTableWidget.NoEditTriggers)
        layout.addWidget(QLabel("Current assignment:"))
        layout.addWidget(self._table, 1)
        self._fill_table()

        form = QFormLayout()
        known = sorted({img.assigned_to for img in project.images if img.assigned_to})
        self._names = QLineEdit(", ".join(known))
        self._names.setPlaceholderText("e.g. anna, ben, chris (names as set in Edit → Annotator Name)")
        form.addRow("Annotators:", self._names)
        self._scope = QComboBox()
        for key, label in SCOPES:
            self._scope.addItem(label, key)
        self._scope.currentIndexChanged.connect(self._update_preview)
        form.addRow("Images:", self._scope)
        self._mode = QComboBox()
        for key, label in ASSIGN_MODES.items():
            self._mode.addItem(label, key)
        form.addRow("Split:", self._mode)
        layout.addLayout(form)
        self._preview = QLabel()
        layout.addWidget(self._preview)
        self._names.textChanged.connect(self._update_preview)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("Assign")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        self._ok = buttons.button(QDialogButtonBox.Ok)
        layout.addWidget(buttons)
        self._update_preview()

    def _fill_table(self):
        rows = sorted(workload(self._project.images).items(), key=lambda kv: (kv[0] == "", kv[0]))
        self._table.setRowCount(len(rows))
        for r, (name, counts) in enumerate(rows):
            values = [name or "(unassigned)", counts["assigned"], counts["labelled"], counts["reviewed"]]
            for c, v in enumerate(values):
                self._table.setItem(r, c, QTableWidgetItem(str(v)))

    def annotators(self):
        return [n.strip() for n in self._names.text().split(",") if n.strip()]

    def indices(self):
        scope = self._scope.currentData()
        if scope == "unassigned":
            return [i for i, img in enumerate(self._project.images) if not img.assigned_to]
        if scope == "shown":
            return list(self._shown)
        return list(range(len(self._project.images)))

    def result_assignment(self) -> dict:
        """{image index: annotator ('' clears)} for the chosen options."""
        if self._scope.currentData() == "clear":
            return {i: "" for i in self.indices()}
        return assign(self.indices(), self.annotators(), self._mode.currentData())

    def _update_preview(self, *_):
        n, names = len(self.indices()), self.annotators()
        if self._scope.currentData() == "clear":
            self._preview.setText(f"{n} image(s) will be unassigned.")
            self._ok.setEnabled(n > 0)
            self._names.setEnabled(False)
            return
        self._names.setEnabled(True)
        ok = n > 0 and bool(names)
        self._preview.setText(f"{n} image(s) shared between {len(names)} annotator(s): about "
                              f"{n // max(1, len(names))} each." if ok else
                              "Enter at least one annotator." if n else "No images in this selection.")
        self._ok.setEnabled(ok)
