"""
Define a class's attributes: name, type, choices, default, required.
"""
from typing import List

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QTableWidget, QTableWidgetItem, QComboBox, QPushButton,
    QDialogButtonBox, QLabel, QMessageBox, QHeaderView, QCheckBox, QWidget,
)

from ..models.attributes import AttributeDef, KINDS

KIND_LABELS = {"bool": "Yes / no", "choice": "Choice", "int": "Whole number", "float": "Number", "text": "Text"}


class AttributesDialog(QDialog):
    def __init__(self, class_name: str, attributes: List[AttributeDef], parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Attributes of '{class_name}'")
        self.resize(640, 360)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(
            "Each annotation of this class can carry these values (e.g. occluded: yes/no, "
            "side: left/right, quality: 1–5). Edit them in the Properties panel; they are exported "
            "to COCO, CVAT, Datumaro and the measurements CSV."))
        self._table = QTableWidget(0, 5)
        self._table.setHorizontalHeaderLabels(["Name", "Type", "Choices (comma separated)", "Default", "Required"])
        self._table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        layout.addWidget(self._table)
        row = QHBoxLayout()
        add = QPushButton("Add")
        add.clicked.connect(lambda: self._add_row(AttributeDef(name=self._free_name())))
        remove = QPushButton("Remove")
        remove.clicked.connect(self._remove_row)
        row.addWidget(add)
        row.addWidget(remove)
        row.addStretch()
        layout.addLayout(row)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self._result: List[AttributeDef] = []
        for a in attributes:
            self._add_row(a)

    def _free_name(self) -> str:
        names = {self._table.item(r, 0).text() for r in range(self._table.rowCount()) if self._table.item(r, 0)}
        i = 1
        while f"attribute_{i}" in names:
            i += 1
        return f"attribute_{i}"

    def _add_row(self, a: AttributeDef):
        r = self._table.rowCount()
        self._table.insertRow(r)
        self._table.setItem(r, 0, QTableWidgetItem(a.name))
        kind = QComboBox()
        for k in KINDS:
            kind.addItem(KIND_LABELS[k], k)
        kind.setCurrentIndex(KINDS.index(a.kind))
        self._table.setCellWidget(r, 1, kind)
        self._table.setItem(r, 2, QTableWidgetItem(", ".join(a.choices)))
        self._table.setItem(r, 3, QTableWidgetItem("" if a.default is None else str(a.default)))
        box = QWidget()
        bl = QHBoxLayout(box)
        bl.setContentsMargins(0, 0, 0, 0)
        bl.setAlignment(Qt.AlignCenter)
        check = QCheckBox()
        check.setChecked(a.required)
        bl.addWidget(check)
        self._table.setCellWidget(r, 4, box)

    def _remove_row(self):
        r = self._table.currentRow()
        if r >= 0:
            self._table.removeRow(r)

    def _accept(self):
        result, seen = [], set()
        try:
            for r in range(self._table.rowCount()):
                name = (self._table.item(r, 0).text() if self._table.item(r, 0) else "").strip()
                if not name:
                    raise ValueError(f"Row {r + 1}: the attribute needs a name")
                if name in seen:
                    raise ValueError(f"Two attributes are called '{name}'")
                seen.add(name)
                kind = self._table.cellWidget(r, 1).currentData()
                choices_text = self._table.item(r, 2).text() if self._table.item(r, 2) else ""
                choices = [c.strip() for c in choices_text.split(",") if c.strip()] if kind == "choice" else []
                default = self._table.item(r, 3).text().strip() if self._table.item(r, 3) else ""
                required = self._table.cellWidget(r, 4).findChild(QCheckBox).isChecked()
                result.append(AttributeDef(name=name, kind=kind, choices=choices,
                                           default=default or None, required=required))
        except ValueError as e:
            QMessageBox.warning(self, "Attributes", str(e))
            return
        self._result = result
        self.accept()

    def attributes(self) -> List[AttributeDef]:
        return self._result
