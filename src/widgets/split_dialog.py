"""
Dialog for choosing train / validation / test split percentages on export.
"""
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QFormLayout, QSpinBox, QCheckBox,
    QPushButton, QDialogButtonBox, QLabel
)

from ..io.dataset_split import SplitSettings, split_counts, DEFAULT_RATIOS


class SplitDialog(QDialog):
    """
    Ask for train/val/test percentages (must total 100%), a random seed and
    whether unannotated images are included. Shows the resulting image counts.
    """

    def __init__(self, title: str, num_labeled: int, num_total: int,
                 settings: SplitSettings, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumWidth(360)
        self._num_labeled = num_labeled
        self._num_total = num_total

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Split images and labels into training, validation and test sets:"))

        form = QFormLayout()
        self._spins = []
        for label, value in zip(("Training:", "Validation:", "Testing:"), settings.ratios):
            spin = QSpinBox()
            spin.setRange(0, 100)
            spin.setSuffix(" %")
            spin.setValue(int(value))
            spin.valueChanged.connect(self._update_summary)
            form.addRow(label, spin)
            self._spins.append(spin)

        self._seed_spin = QSpinBox()
        self._seed_spin.setRange(0, 999999)
        self._seed_spin.setValue(settings.seed)
        self._seed_spin.setToolTip("Same seed + same images = same split every time")
        form.addRow("Random seed:", self._seed_spin)

        self._unlabeled_check = QCheckBox(
            f"Include images without annotations ({num_total - num_labeled})")
        self._unlabeled_check.setToolTip("Exported with empty label files (background images)")
        self._unlabeled_check.setChecked(settings.include_unlabeled)
        self._unlabeled_check.setEnabled(num_total > num_labeled)
        self._unlabeled_check.toggled.connect(self._update_summary)
        form.addRow("", self._unlabeled_check)
        layout.addLayout(form)

        reset_row = QHBoxLayout()
        reset_row.addStretch()
        reset_btn = QPushButton("Reset to 70 / 20 / 10")
        reset_btn.clicked.connect(self._reset)
        reset_row.addWidget(reset_btn)
        layout.addLayout(reset_row)

        self._summary = QLabel()
        self._summary.setWordWrap(True)
        layout.addWidget(self._summary)

        self._buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self._buttons.button(QDialogButtonBox.Ok).setText("Export")
        self._buttons.accepted.connect(self.accept)
        self._buttons.rejected.connect(self.reject)
        layout.addWidget(self._buttons)

        self._update_summary()

    @property
    def ratios(self):
        return tuple(s.value() for s in self._spins)

    @property
    def settings(self) -> SplitSettings:
        return SplitSettings(
            ratios=self.ratios,
            seed=self._seed_spin.value(),
            include_unlabeled=self._unlabeled_check.isChecked(),
        )

    def _reset(self):
        for spin, value in zip(self._spins, DEFAULT_RATIOS):
            spin.setValue(value)

    def _update_summary(self):
        total_pct = sum(self.ratios)
        n = self._num_total if self._unlabeled_check.isChecked() else self._num_labeled
        ok_button = self._buttons.button(QDialogButtonBox.Ok)

        if total_pct != 100:
            self._summary.setText(f"<b style='color:#d9534f'>Total is {total_pct}% — it must be 100%.</b>")
            ok_button.setEnabled(False)
            return
        if self.ratios[0] == 0:
            self._summary.setText("<b style='color:#d9534f'>Training split cannot be 0%.</b>")
            ok_button.setEnabled(False)
            return
        if n == 0:
            self._summary.setText("<b style='color:#d9534f'>No annotated images to export.</b>")
            ok_button.setEnabled(False)
            return

        train, val, test = split_counts(n, self.ratios)
        self._summary.setText(
            f"{n} images → <b>train {train}</b> · <b>val {val}</b> · <b>test {test}</b>")
        ok_button.setEnabled(True)
