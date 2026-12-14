"""
Augmentation dialog: Roboflow-style geometric and photometric transforms that
extend the training set, with a live preview of augmented samples and their
labels drawn on them.

Used by Train YOLO and by the export-with-split dialogs. The choice is
remembered (QSettings "augmentSettings").
"""
import json
from typing import List, Optional

import numpy as np
from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QGridLayout, QGroupBox,
    QHBoxLayout, QLabel, QPushButton, QScrollArea, QSpinBox, QVBoxLayout, QWidget,
)

from ..io.augmentation import PRESETS, AugmentSettings, augment, rng_for

SETTINGS_KEY = "augmentSettings"
PREVIEWS = 5


def _qsettings() -> QSettings:
    return QSettings("ImageAnnotator", "ImageAnnotator")


def load_saved() -> AugmentSettings:
    """The last augmentation chosen (inactive until the user picks something)."""
    raw = _qsettings().value(SETTINGS_KEY, "", type=str)
    try:
        return AugmentSettings.from_dict(json.loads(raw)) if raw else AugmentSettings(copies=2)
    except ValueError:
        return AugmentSettings(copies=2)


def save(settings: AugmentSettings):
    _qsettings().setValue(SETTINGS_KEY, json.dumps(settings.to_dict()))


ENABLED_KEY = "augmentEnabled"


class AugmentRow(QWidget):
    """'Extend the training set' checkbox + summary + Configure... (Train YOLO, split export)."""

    def __init__(self, project, images_fn, n_train_fn, parent=None):
        super().__init__(parent)
        self._project = project
        self._images_fn = images_fn          # -> images the preview samples from
        self._n_train_fn = n_train_fn        # -> number of training images (for the summary)
        self._settings = load_saved()
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.check = QCheckBox("Extend the training set with augmented copies")
        self.check.setChecked(_qsettings().value(ENABLED_KEY, False, type=bool))
        self.check.toggled.connect(self._update)
        lay.addWidget(self.check)
        self.configure_btn = QPushButton("Configure...")
        self.configure_btn.clicked.connect(self.configure)
        lay.addWidget(self.configure_btn)
        lay.addStretch()
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.summary.setStyleSheet("color: #888;")
        self._update()

    def configure(self):
        dialog = AugmentDialog(self._project, self._settings, self._images_fn(), self._n_train_fn(), self)
        if dialog.exec() == QDialog.Accepted:
            self._settings = dialog.settings()
            self.check.setChecked(self._settings.active)
            self._update()

    def _update(self, *_):
        _qsettings().setValue(ENABLED_KEY, self.check.isChecked())
        if not self.check.isChecked():
            self.summary.setText("")
        elif not self._settings.active:
            self.summary.setText("Nothing chosen yet: Configure...")
        else:
            n = self._n_train_fn()
            extra = f" Training images: {n} → {n * (1 + self._settings.copies)}." if n else ""
            self.summary.setText(self._settings.summary() + "." + extra)

    def refresh(self):
        self._update()

    def augment(self) -> Optional[AugmentSettings]:
        """The settings when the box is ticked and something is chosen, else None."""
        return self._settings if self.check.isChecked() and self._settings.active else None


def _pixmap(bgr: np.ndarray, size: int) -> QPixmap:
    rgb = np.ascontiguousarray(bgr[..., ::-1])
    h, w = rgb.shape[:2]
    image = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()
    return QPixmap.fromImage(image).scaled(size, size, Qt.KeepAspectRatio, Qt.SmoothTransformation)


class AugmentDialog(QDialog):
    """
    settings(): the chosen AugmentSettings. `images` are the project images
    the preview samples from (the training images, ideally).
    """

    def __init__(self, project, settings: Optional[AugmentSettings] = None, images: Optional[List] = None,
                 n_train: int = 0, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Augmentation (Extend the Training Set)")
        self.resize(1180, 760)
        self._project = project
        self._images = [img for img in (images if images is not None else project.images) if img.labels] or \
            list(images if images is not None else project.images)
        self._n_train = n_train
        self._preview_index = 0
        self._shuffle = 0
        self._cache = {}
        self._loading = False

        outer = QHBoxLayout(self)
        left = QWidget()
        form_layout = QVBoxLayout(left)
        form_layout.setContentsMargins(0, 0, 0, 0)

        top = QFormLayout()
        self._preset = QComboBox()
        self._preset.addItem("Presets...", None)
        for name in PRESETS:
            self._preset.addItem(name, name)
        self._preset.currentIndexChanged.connect(self._apply_preset)
        top.addRow("Start from:", self._preset)
        self._copies = self._spin(1, 50, 1, "Augmented copies made of each training image, besides the "
                                             "original (Roboflow: outputs per training example)", suffix=" ×")
        top.addRow("Outputs per image:", self._copies)
        self._seed = self._spin(0, 999999, 1, "Same seed and settings = the same augmented dataset")
        top.addRow("Random seed:", self._seed)
        form_layout.addLayout(top)

        geo = QGroupBox("Geometric (labels move with the image)")
        g = QFormLayout(geo)
        flips = QHBoxLayout()
        self._flip_h, self._flip_v = QCheckBox("Horizontal"), QCheckBox("Vertical")
        for c in (self._flip_h, self._flip_v):
            c.toggled.connect(self._changed)
            flips.addWidget(c)
        flips.addStretch()
        g.addRow("Flip:", flips)
        rots = QHBoxLayout()
        self._rot90 = {}
        for key, text in (("cw", "Clockwise"), ("ccw", "Counter-clockwise"), ("180", "Upside down")):
            self._rot90[key] = QCheckBox(text)
            self._rot90[key].toggled.connect(self._changed)
            rots.addWidget(self._rot90[key])
        rots.addStretch()
        g.addRow("90° rotate:", rots)
        self._crop = self._dspin(0, 90, 5, "%", "Zoom in by cutting away up to this share of the image "
                                                "(a random part is kept and scaled back up)")
        g.addRow("Crop (max zoom):", self._crop)
        self._rotation = self._dspin(0, 180, 5, "°", "Rotate by a random angle within ± this; corners are "
                                                     "filled black. Boxes become the box around the rotated "
                                                     "box (polygons stay exact)")
        g.addRow("Rotation ±:", self._rotation)
        shear = QHBoxLayout()
        self._shear_h = self._dspin(0, 45, 5, "° horizontal")
        self._shear_v = self._dspin(0, 45, 5, "° vertical")
        shear.addWidget(self._shear_h)
        shear.addWidget(self._shear_v)
        g.addRow("Shear ±:", shear)
        self._mosaic = self._dspin(0, 100, 10, "% of outputs", "Join the image with three other training "
                                                              "images in a 2 × 2 grid (helps small objects)")
        g.addRow("Mosaic:", self._mosaic)
        form_layout.addWidget(geo)

        photo = QGroupBox("Photometric (image only)")
        p = QFormLayout(photo)
        self._grayscale = self._dspin(0, 100, 5, "% of outputs")
        p.addRow("Grayscale:", self._grayscale)
        self._hue = self._dspin(0, 180, 5, "°")
        p.addRow("Hue ±:", self._hue)
        self._saturation = self._dspin(0, 100, 5, "%")
        p.addRow("Saturation ±:", self._saturation)
        self._brightness = self._dspin(0, 100, 5, "%", "Make the image brighter or darker")
        p.addRow("Brightness ±:", self._brightness)
        self._exposure = self._dspin(0, 100, 5, "%", "Like changing the camera exposure: highlights clip, "
                                                     "shadows lift")
        p.addRow("Exposure ±:", self._exposure)
        self._blur = self._dspin(0, 25, 0.5, " px", "Gaussian blur up to this radius")
        p.addRow("Blur up to:", self._blur)
        self._motion = self._dspin(0, 50, 1, " px", "Camera / subject motion streaks up to this length")
        p.addRow("Motion blur up to:", self._motion)
        self._noise = self._dspin(0, 25, 0.5, "% of pixels", "Random-colour pixels")
        p.addRow("Noise up to:", self._noise)
        cut = QHBoxLayout()
        self._cut_count = self._spin(0, 20, 1, "Black rectangles per output (labels are kept)", suffix=" boxes")
        self._cut_size = self._dspin(1, 50, 1, "% size")
        cut.addWidget(self._cut_count)
        cut.addWidget(self._cut_size)
        p.addRow("Cutout:", cut)
        form_layout.addWidget(photo)

        self._summary = QLabel()
        self._summary.setWordWrap(True)
        form_layout.addWidget(self._summary)
        form_layout.addStretch()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(left)
        scroll.setMinimumWidth(430)
        outer.addWidget(scroll)

        right = QVBoxLayout()
        bar = QHBoxLayout()
        bar.addWidget(QLabel("Preview (labels drawn on the augmented images):"))
        bar.addStretch()
        another = QPushButton("Another Image")
        another.clicked.connect(self._next_image)
        bar.addWidget(another)
        shuffle = QPushButton("Shuffle")
        shuffle.setToolTip("Draw new random values")
        shuffle.clicked.connect(self._reshuffle)
        bar.addWidget(shuffle)
        right.addLayout(bar)
        grid = QGridLayout()
        self._tiles = []
        for i in range(PREVIEWS + 1):
            box = QVBoxLayout()
            image = QLabel()
            image.setAlignment(Qt.AlignCenter)
            image.setMinimumSize(220, 180)
            image.setStyleSheet("background: #222;")
            caption = QLabel()
            caption.setWordWrap(True)
            caption.setStyleSheet("color: #999; font-size: 10px;")
            box.addWidget(image, 1)
            box.addWidget(caption)
            grid.addLayout(box, i // 3, i % 3)
            self._tiles.append((image, caption))
        right.addLayout(grid, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self._off_btn = buttons.addButton("No Augmentation", QDialogButtonBox.ResetRole)
        self._off_btn.clicked.connect(self._clear)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        right.addWidget(buttons)
        outer.addLayout(right, 1)

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(250)
        self._timer.timeout.connect(self._refresh_preview)
        self.set_settings(settings or load_saved())

    # -- widgets --------------------------------------------------------------------
    def _spin(self, lo, hi, step, tip="", suffix=""):
        s = QSpinBox()
        s.setRange(lo, hi)
        s.setSingleStep(step)
        s.setSuffix(suffix)
        s.setToolTip(tip)
        s.valueChanged.connect(self._changed)
        return s

    def _dspin(self, lo, hi, step, suffix="", tip=""):
        s = QDoubleSpinBox()
        s.setRange(lo, hi)
        s.setSingleStep(step)
        s.setDecimals(1)
        s.setSuffix(suffix)
        s.setToolTip(tip)
        s.valueChanged.connect(self._changed)
        return s

    # -- settings -----------------------------------------------------------------------
    def set_settings(self, s: AugmentSettings):
        self._loading = True
        self._copies.setValue(max(1, s.copies))
        self._seed.setValue(s.seed)
        self._flip_h.setChecked(s.flip_h)
        self._flip_v.setChecked(s.flip_v)
        for key, box in self._rot90.items():
            box.setChecked(key in s.rot90)
        for widget, value in ((self._crop, s.crop), (self._rotation, s.rotation), (self._shear_h, s.shear_h),
                              (self._shear_v, s.shear_v), (self._mosaic, s.mosaic), (self._grayscale, s.grayscale),
                              (self._hue, s.hue), (self._saturation, s.saturation), (self._brightness, s.brightness),
                              (self._exposure, s.exposure), (self._blur, s.blur), (self._motion, s.motion_blur),
                              (self._noise, s.noise), (self._cut_size, s.cutout_size)):
            widget.setValue(value)
        self._cut_count.setValue(s.cutout_count)
        self._loading = False
        self._changed()

    def settings(self) -> AugmentSettings:
        return AugmentSettings(
            copies=self._copies.value(), seed=self._seed.value(),
            flip_h=self._flip_h.isChecked(), flip_v=self._flip_v.isChecked(),
            rot90=[k for k, b in self._rot90.items() if b.isChecked()],
            crop=self._crop.value(), rotation=self._rotation.value(), shear_h=self._shear_h.value(),
            shear_v=self._shear_v.value(), mosaic=self._mosaic.value(), grayscale=self._grayscale.value(),
            hue=self._hue.value(), saturation=self._saturation.value(), brightness=self._brightness.value(),
            exposure=self._exposure.value(), blur=self._blur.value(), motion_blur=self._motion.value(),
            noise=self._noise.value(), cutout_count=self._cut_count.value(), cutout_size=self._cut_size.value())

    def _apply_preset(self):
        name = self._preset.currentData()
        if name:
            preset = PRESETS[name]
            self.set_settings(AugmentSettings.from_dict({**preset.to_dict(), "seed": self._seed.value()}))
        self._preset.blockSignals(True)
        self._preset.setCurrentIndex(0)
        self._preset.blockSignals(False)

    def _clear(self):
        self.set_settings(AugmentSettings(copies=self._copies.value(), seed=self._seed.value()))

    def _changed(self, *_):
        if self._loading:
            return
        s = self.settings()
        text = s.summary()
        if self._n_train and s.active:
            text += (f"<br><b>Training images: {self._n_train} → {self._n_train * (1 + s.copies)}</b> "
                     f"({self._n_train} original + {self._n_train * s.copies} augmented). "
                     "Validation and test images are not augmented.")
        if s.active and (s.rotation > 0 or s.shear_h > 0 or s.shear_v > 0) and any(
                type(a).__name__ == "BBoxAnnotation" for img in self._images[:50] for a in img.labels):
            text += ("<br><span style='color:#c90'>Rotation and shear make plain boxes the box around the "
                     "turned box (a little loose); polygons and oriented boxes stay exact.</span>")
        self._summary.setText(text)
        self._timer.start()

    # -- preview -----------------------------------------------------------------------------
    def _next_image(self):
        if self._images:
            self._preview_index = (self._preview_index + 1) % len(self._images)
            self._refresh_preview()

    def _reshuffle(self):
        self._shuffle += 1
        self._refresh_preview()

    def _load(self, image):
        if image.path not in self._cache:
            from ..io.image_io import imread
            from ..io.label_plotter import to_bgr8
            data = imread(image.path)
            self._cache[image.path] = None if data is None else to_bgr8(data)
            if len(self._cache) > 12:
                self._cache.pop(next(iter(self._cache)))
        return self._cache[image.path]

    def preview_samples(self):
        """[(bgr image, annotations, caption)]: the original, then PREVIEWS augmented samples."""
        if not self._images:
            return []
        image = self._images[self._preview_index % len(self._images)]
        pixels = self._load(image)
        if pixels is None:
            return []
        s = self.settings()
        classes = {c.id: c for c in self._project.classes}
        out = [(pixels, list(image.labels), f"Original · {image.filename}")]
        for k in range(PREVIEWS):
            rng = rng_for(s, self._preview_index + 7919 * self._shuffle, k)

            def others(rng=rng):
                other = self._images[int(rng.integers(0, len(self._images)))]
                data = self._load(other)
                return None if data is None else (data, list(other.labels))

            if not s.steps():
                break
            sample = augment(pixels, image.labels, s, rng, classes, others if len(self._images) > 1 else None)
            caption = ", ".join(sample.steps) or "(no change drawn this time)"
            if sample.dropped:
                caption += f" · {sample.dropped} object(s) left the image"
            out.append((sample.image, sample.annotations, caption))
        return out

    def _refresh_preview(self):
        from ..io.label_plotter import PlotStyle, render
        style = PlotStyle(show_dimensions=False, fill_opacity=0.2)
        samples = self.preview_samples()
        for i, (label, caption) in enumerate(self._tiles):
            if i < len(samples):
                bgr, anns, text = samples[i]
                drawn = render(bgr, anns, style, use_annotation_colors=True)
                label.setPixmap(_pixmap(drawn, max(200, label.width() - 4)))
                caption.setText(text)
            else:
                label.clear()
                caption.setText("" if i else "No labelled images to preview.")

    def accept(self):
        save(self.settings())
        super().accept()
