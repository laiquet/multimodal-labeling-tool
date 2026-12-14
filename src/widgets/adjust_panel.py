"""
Image Adjustments panel: brightness, contrast, gamma, CLAHE, invert and the
16-bit display window. Changes only what the canvas shows.
"""
from PySide6.QtCore import Qt, Signal, QTimer
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QFormLayout, QSlider, QCheckBox, QDoubleSpinBox, QPushButton,
    QHBoxLayout, QLabel, QGroupBox,
)

from ..canvas.display_adjust import DisplaySettings


def _slider(lo, hi, value):
    s = QSlider(Qt.Horizontal)
    s.setRange(lo, hi)
    s.setValue(value)
    return s


class AdjustPanel(QWidget):
    settings_changed = Signal(object)  # DisplaySettings

    def __init__(self, parent=None):
        super().__init__(parent)
        self._updating = False
        layout = QVBoxLayout(self)

        form = QFormLayout()
        self._brightness = _slider(-100, 100, 0)       # /100
        self._contrast = _slider(10, 400, 100)         # /100
        self._gamma = _slider(10, 500, 100)            # /100
        self._labels = {}
        for name, slider in (("Brightness", self._brightness), ("Contrast", self._contrast),
                             ("Gamma", self._gamma)):
            row = QHBoxLayout()
            row.addWidget(slider)
            value = QLabel()
            value.setMinimumWidth(36)
            row.addWidget(value)
            self._labels[slider] = value
            form.addRow(name, row)
            slider.valueChanged.connect(self._changed)
            slider.setToolTip("Double-click the label to reset")

        self._clahe = QCheckBox("Local contrast (CLAHE)")
        self._clahe.setToolTip("Brings out faint detail in dark or low-contrast areas")
        self._clahe_clip = QDoubleSpinBox()
        self._clahe_clip.setRange(0.5, 10.0)
        self._clahe_clip.setSingleStep(0.5)
        self._clahe_clip.setValue(2.0)
        clahe_row = QHBoxLayout()
        clahe_row.addWidget(self._clahe)
        clahe_row.addWidget(QLabel("strength"))
        clahe_row.addWidget(self._clahe_clip)
        form.addRow(clahe_row)
        self._invert = QCheckBox("Invert")
        form.addRow(self._invert)
        for w in (self._clahe, self._invert):
            w.toggled.connect(self._changed)
        self._clahe_clip.valueChanged.connect(self._changed)
        layout.addLayout(form)

        # 16-bit display window
        self._window_box = QGroupBox("Display window (16-bit image)")
        wl = QFormLayout(self._window_box)
        self._auto_window = QCheckBox("Automatic (0.5–99.5 percentile)")
        self._auto_window.setChecked(True)
        self._low = _slider(0, 1000, 0)
        self._high = _slider(0, 1000, 1000)
        wl.addRow(self._auto_window)
        wl.addRow("Low", self._low)
        wl.addRow("High", self._high)
        self._auto_window.toggled.connect(self._changed)
        self._low.valueChanged.connect(self._changed)
        self._high.valueChanged.connect(self._changed)
        layout.addWidget(self._window_box)
        self._window_box.setVisible(False)

        self._keep = QCheckBox("Keep for all images")
        self._keep.setChecked(True)
        self._keep.setToolTip("Off: every image opens unadjusted")
        layout.addWidget(self._keep)
        reset = QPushButton("Reset")
        reset.clicked.connect(self.reset)
        layout.addWidget(reset)
        note = QLabel("Only changes what you see: SAM, YOLO and exports use the original image.")
        note.setWordWrap(True)
        note.setStyleSheet("color: gray;")
        layout.addWidget(note)
        layout.addStretch()

        # Re-rendering big images on every slider step would lag: debounce
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(60)
        self._timer.timeout.connect(lambda: self.settings_changed.emit(self.settings()))
        self._update_labels()

    @property
    def keep_for_all_images(self) -> bool:
        return self._keep.isChecked()

    def set_high_depth(self, high: bool):
        self._window_box.setVisible(high)

    def settings(self) -> DisplaySettings:
        window = None
        if not self._auto_window.isChecked():
            low, high = self._low.value() / 1000, self._high.value() / 1000
            window = (min(low, high), max(low, high, min(low, high) + 0.001))
        return DisplaySettings(
            brightness=self._brightness.value() / 100, contrast=self._contrast.value() / 100,
            gamma=self._gamma.value() / 100, clahe=self._clahe.isChecked(),
            clahe_clip=self._clahe_clip.value(), invert=self._invert.isChecked(), window=window)

    def set_settings(self, s: DisplaySettings, emit: bool = False):
        self._updating = True
        try:
            self._brightness.setValue(round(s.brightness * 100))
            self._contrast.setValue(round(s.contrast * 100))
            self._gamma.setValue(round(s.gamma * 100))
            self._clahe.setChecked(s.clahe)
            self._clahe_clip.setValue(s.clahe_clip)
            self._invert.setChecked(s.invert)
            self._auto_window.setChecked(s.window is None)
            if s.window is not None:
                self._low.setValue(round(s.window[0] * 1000))
                self._high.setValue(round(s.window[1] * 1000))
        finally:
            self._updating = False
        self._update_labels()
        if emit:
            self.settings_changed.emit(self.settings())

    def reset(self):
        self.set_settings(DisplaySettings(), emit=True)

    def _update_labels(self):
        self._labels[self._brightness].setText(f"{self._brightness.value():+d}")
        self._labels[self._contrast].setText(f"{self._contrast.value() / 100:.2f}")
        self._labels[self._gamma].setText(f"{self._gamma.value() / 100:.2f}")
        manual = not self._auto_window.isChecked()
        self._low.setEnabled(manual)
        self._high.setEnabled(manual)

    def _changed(self, *_):
        self._update_labels()
        if not self._updating:
            self._timer.start()
