"""
Dialog for straightening (fine-angle rotation) of the current image.
"""
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QFormLayout, QSlider, QDoubleSpinBox,
    QComboBox, QCheckBox, QPushButton, QDialogButtonBox, QLabel
)
from PySide6.QtCore import Qt, Signal

from ..io.image_transform import RotationMode


class StraightenDialog(QDialog):
    """
    Pick a rotation angle in [-45, 45] degrees with live canvas preview.

    Emits preview_changed whenever the angle or mode changes so the canvas
    can show the rotated image under a screen-aligned grid.
    """

    preview_changed = Signal(float, object)  # angle, RotationMode
    grid_toggled = Signal(bool)

    MAX_ANGLE = 45.0
    SLIDER_STEPS_PER_DEGREE = 10  # 0.1 degree resolution

    MODES = [
        (RotationMode.EXPAND, "Expand canvas (keep all pixels)"),
        (RotationMode.CROP, "Crop to remove empty corners"),
        (RotationMode.KEEP, "Keep original size"),
    ]

    def __init__(self, initial_angle: float = 0.0,
                 mode: RotationMode = RotationMode.EXPAND,
                 show_grid: bool = True, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Straighten Image")
        self.setMinimumWidth(380)

        layout = QVBoxLayout(self)

        hint = QLabel(
            "Rotate until the image lines up with the grid.\n"
            "Positive = clockwise. Arrow keys nudge by 0.1°."
        )
        hint.setStyleSheet("color: gray;")
        layout.addWidget(hint)

        # Angle slider + spinbox
        angle_row = QHBoxLayout()
        self._slider = QSlider(Qt.Horizontal)
        steps = int(self.MAX_ANGLE * self.SLIDER_STEPS_PER_DEGREE)
        self._slider.setRange(-steps, steps)
        self._slider.setSingleStep(1)
        self._slider.setPageStep(self.SLIDER_STEPS_PER_DEGREE)
        self._slider.setTickInterval(5 * self.SLIDER_STEPS_PER_DEGREE)
        self._slider.setTickPosition(QSlider.TicksBelow)
        angle_row.addWidget(self._slider, 1)

        self._spin = QDoubleSpinBox()
        self._spin.setRange(-self.MAX_ANGLE, self.MAX_ANGLE)
        self._spin.setDecimals(1)
        self._spin.setSingleStep(0.1)
        self._spin.setSuffix("°")
        angle_row.addWidget(self._spin)

        reset_btn = QPushButton("Reset")
        reset_btn.clicked.connect(lambda: self._spin.setValue(0.0))
        angle_row.addWidget(reset_btn)
        layout.addLayout(angle_row)

        form = QFormLayout()
        self._mode_combo = QComboBox()
        for m, label in self.MODES:
            self._mode_combo.addItem(label, m)
        self._mode_combo.setCurrentIndex(
            next((i for i, (m, _) in enumerate(self.MODES) if m == mode), 0))
        form.addRow("Output:", self._mode_combo)

        self._grid_check = QCheckBox("Show alignment grid")
        self._grid_check.setChecked(show_grid)
        form.addRow("", self._grid_check)
        layout.addLayout(form)

        note = QLabel(
            "Apply overwrites the image file (original kept in "
            "'.original_images'). Undo with Ctrl+Z."
        )
        note.setWordWrap(True)
        note.setStyleSheet("color: gray; font-size: 11px;")
        layout.addWidget(note)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("Apply")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        # Wiring
        self._slider.valueChanged.connect(self._on_slider_changed)
        self._spin.valueChanged.connect(self._on_spin_changed)
        self._mode_combo.currentIndexChanged.connect(lambda _: self._emit_preview())
        self._grid_check.toggled.connect(self.grid_toggled)

        self._spin.setValue(max(-self.MAX_ANGLE, min(self.MAX_ANGLE, initial_angle)))
        self._spin.setFocus()

    @property
    def angle(self) -> float:
        return round(self._spin.value(), 1)

    @property
    def mode(self) -> RotationMode:
        return self._mode_combo.currentData()

    @property
    def show_grid(self) -> bool:
        return self._grid_check.isChecked()

    def _on_slider_changed(self, value: int):
        angle = value / self.SLIDER_STEPS_PER_DEGREE
        if abs(self._spin.value() - angle) > 1e-6:
            self._spin.setValue(angle)

    def _on_spin_changed(self, value: float):
        slider_value = int(round(value * self.SLIDER_STEPS_PER_DEGREE))
        if self._slider.value() != slider_value:
            self._slider.blockSignals(True)
            self._slider.setValue(slider_value)
            self._slider.blockSignals(False)
        self._emit_preview()

    def _emit_preview(self):
        self.preview_changed.emit(self.angle, self.mode)

    def showEvent(self, event):
        super().showEvent(event)
        # Emit once shown so the canvas preview matches the initial values
        self._emit_preview()
        self.grid_toggled.emit(self.show_grid)
