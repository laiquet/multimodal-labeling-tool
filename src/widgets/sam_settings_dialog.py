"""
SAM Settings dialog with separate SAM 2 and SAM 3 sections.
"""
from pathlib import Path

from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QFormLayout, QWidget, QTabWidget,
    QLabel, QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QCheckBox,
    QPushButton, QFileDialog, QGroupBox, QMessageBox
)

from ..sam import SamSettings, Sam3TextSettings

SAM2_WEIGHTS_URL = "https://github.com/facebookresearch/sam2#model-description"
SAM3_WEIGHTS_URL = "https://huggingface.co/facebook/sam3"


class SamSettingsDialog(QDialog):
    """Dialog for configuring SAM 2 (Smart tool) and SAM 3 (text + point/box) settings."""

    def __init__(self, sam2_settings: SamSettings, sam3_settings: Sam3TextSettings, parent=None):
        super().__init__(parent)
        self.settings = sam2_settings
        self.sam3_settings = sam3_settings
        self.setWindowTitle("SAM Settings")
        self.setMinimumWidth(520)
        self._setup_ui()
        self._load_settings()

    def _setup_ui(self):
        layout = QVBoxLayout(self)

        self._tabs = QTabWidget()
        self._tabs.addTab(self._build_sam2_tab(), "SAM 2")
        self._tabs.addTab(self._build_sam3_tab(), "SAM 3")
        layout.addWidget(self._tabs)

        # Buttons
        btn_layout = QHBoxLayout()
        btn_layout.addStretch()

        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        btn_layout.addWidget(cancel_btn)

        ok_btn = QPushButton("OK")
        ok_btn.setDefault(True)
        ok_btn.clicked.connect(self._accept)
        btn_layout.addWidget(ok_btn)

        layout.addLayout(btn_layout)

    # Shared building blocks -------------------------------------------------

    def _checkpoint_row(self, placeholder: str, title: str, filter_: str) -> tuple:
        """Line edit + Browse button for a checkpoint path."""
        row = QHBoxLayout()
        edit = QLineEdit()
        edit.setPlaceholderText(placeholder)
        row.addWidget(edit)

        browse_btn = QPushButton("Browse...")
        browse_btn.clicked.connect(lambda: self._browse_checkpoint(edit, title, filter_))
        row.addWidget(browse_btn)
        return row, edit

    @staticmethod
    def _link_label(text: str, url: str) -> QLabel:
        label = QLabel(f'{text} <a href="{url}">{url}</a>')
        label.setOpenExternalLinks(True)
        label.setWordWrap(True)
        label.setStyleSheet("color: #888; font-size: 11px;")
        return label

    @staticmethod
    def _device_combo() -> QComboBox:
        combo = QComboBox()
        combo.addItems(["cuda", "cpu"])
        return combo

    @staticmethod
    def _post_processing_groups(layout: QVBoxLayout, top_k_label: str) -> dict:
        """Inference + polygon conversion groups. Returns the created widgets by name."""
        w = {}

        inference_group = QGroupBox("Inference")
        inference_layout = QFormLayout(inference_group)

        w["threshold"] = QDoubleSpinBox()
        w["threshold"].setRange(0.0, 1.0)
        w["threshold"].setSingleStep(0.05)
        w["threshold"].setDecimals(2)
        inference_layout.addRow("Mask Threshold:", w["threshold"])

        w["min_area"] = QSpinBox()
        w["min_area"].setRange(0, 10000)
        w["min_area"].setSuffix(" px²")
        inference_layout.addRow("Min Area:", w["min_area"])

        w["top_k"] = QSpinBox()
        w["top_k"].setRange(1, 10)
        inference_layout.addRow(top_k_label, w["top_k"])

        layout.addWidget(inference_group)

        polygon_group = QGroupBox("Polygon Conversion")
        polygon_layout = QFormLayout(polygon_group)

        w["epsilon"] = QDoubleSpinBox()
        w["epsilon"].setRange(0.0, 20.0)
        w["epsilon"].setSingleStep(0.5)
        w["epsilon"].setDecimals(1)
        polygon_layout.addRow("Simplification:", w["epsilon"])

        w["max_vertices"] = QSpinBox()
        w["max_vertices"].setRange(3, 500)
        polygon_layout.addRow("Max Vertices:", w["max_vertices"])

        w["keep_holes"] = QCheckBox("Keep holes (at least Min Area pixels)")
        w["keep_holes"].setToolTip("Masks with holes (rings, gaps) become polygons with holes")
        polygon_layout.addRow("", w["keep_holes"])

        layout.addWidget(polygon_group)
        return w

    # Tabs -------------------------------------------------------------------

    def _build_sam2_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)

        model_group = QGroupBox("Model (Smart (SAM 2) tool)")
        model_layout = QFormLayout(model_group)

        row, self._checkpoint_edit = self._checkpoint_row(
            "Path to SAM 2 (.pt) or SAM (.pth) checkpoint, official or fine-tuned",
            "Select SAM 2 Checkpoint", "Model Files (*.pt *.pth)"
        )
        model_layout.addRow("Checkpoint:", row)

        self._sam2_cfg_edit = QLineEdit()
        self._sam2_cfg_edit.setPlaceholderText("Auto-detect, e.g. configs/sam2.1/sam2.1_hiera_b+.yaml")
        self._sam2_cfg_edit.setToolTip(
            "Only needed when a fine-tuned checkpoint's filename doesn't say its size "
            "and you want to load it with the sam2 library. Leave empty to auto-detect."
        )
        model_layout.addRow("Config (optional):", self._sam2_cfg_edit)

        self._model_type_combo = QComboBox()
        self._model_type_combo.addItems(["vit_h", "vit_l", "vit_b"])
        self._model_type_combo.setToolTip("Only used for original SAM (.pth) checkpoints")
        model_layout.addRow("SAM 1 Model Type:", self._model_type_combo)

        self._device_combo_sam2 = self._device_combo()
        model_layout.addRow("Device:", self._device_combo_sam2)

        model_layout.addRow(self._link_label("Official weights:", SAM2_WEIGHTS_URL))
        layout.addWidget(model_group)

        self._sam2_widgets = self._post_processing_groups(layout, "Top-K Candidates:")
        layout.addStretch()
        return tab

    def _build_sam3_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)

        model_group = QGroupBox("Model (SAM3 text prompts and Smart (SAM 3) tool)")
        model_layout = QFormLayout(model_group)

        row, self._sam3_checkpoint_edit = self._checkpoint_row(
            "Path to SAM 3 checkpoint (.pt), official or fine-tuned",
            "Select SAM 3 Checkpoint", "Model Files (*.pt)"
        )
        model_layout.addRow("Checkpoint:", row)

        name_note = QLabel("The filename must contain \"sam3\" (e.g. sam3_finetuned.pt).")
        name_note.setStyleSheet("color: #888; font-size: 11px;")
        model_layout.addRow(name_note)

        self._device_combo_sam3 = self._device_combo()
        model_layout.addRow("Device:", self._device_combo_sam3)

        self._half_check = QCheckBox("Use FP16 for text prompts (faster on GPU)")
        model_layout.addRow("", self._half_check)

        model_layout.addRow(self._link_label("Official weights (access request required):", SAM3_WEIGHTS_URL))
        layout.addWidget(model_group)

        self._sam3_widgets = self._post_processing_groups(layout, "Top-K Candidates (point/box):")

        tile_group = QGroupBox("Tiles (text prompts on large images, small objects)")
        tile_layout = QFormLayout(tile_group)
        self._sam3_tile = QSpinBox()
        self._sam3_tile.setRange(0, 8192)
        self._sam3_tile.setSingleStep(128)
        self._sam3_tile.setSpecialValueText("Off (whole image)")
        self._sam3_tile.setSuffix(" px")
        self._sam3_tile.setToolTip("Run text prompts on overlapping tiles of this size, plus once on the whole "
                                   "image, and merge objects cut by tile edges. Slower; finds small objects.")
        tile_layout.addRow("Tile size:", self._sam3_tile)
        self._sam3_overlap = QDoubleSpinBox()
        self._sam3_overlap.setRange(0.0, 0.5)
        self._sam3_overlap.setSingleStep(0.05)
        tile_layout.addRow("Overlap:", self._sam3_overlap)
        layout.addWidget(tile_group)
        layout.addStretch()
        return tab

    # Load / save -------------------------------------------------------------

    @staticmethod
    def _set_combo(combo: QComboBox, text: str):
        idx = combo.findText(text)
        if idx >= 0:
            combo.setCurrentIndex(idx)

    @staticmethod
    def _load_post_processing(w: dict, s):
        w["threshold"].setValue(s.mask_threshold)
        w["min_area"].setValue(s.min_area)
        w["top_k"].setValue(s.top_k_candidates)
        w["epsilon"].setValue(s.simplification_epsilon)
        w["max_vertices"].setValue(s.max_vertices)
        w["keep_holes"].setChecked(getattr(s, "keep_holes", True))

    @staticmethod
    def _save_post_processing(w: dict, s):
        s.mask_threshold = w["threshold"].value()
        s.min_area = w["min_area"].value()
        s.top_k_candidates = w["top_k"].value()
        s.simplification_epsilon = w["epsilon"].value()
        s.max_vertices = w["max_vertices"].value()
        s.keep_holes = w["keep_holes"].isChecked()

    def _load_settings(self):
        """Load current settings into UI."""
        s2 = self.settings
        self._checkpoint_edit.setText(s2.checkpoint_path)
        self._sam2_cfg_edit.setText(s2.sam2_model_cfg)
        self._set_combo(self._model_type_combo, s2.model_type)
        self._set_combo(self._device_combo_sam2, s2.device)
        self._load_post_processing(self._sam2_widgets, s2)

        s3 = self.sam3_settings
        self._sam3_checkpoint_edit.setText(s3.checkpoint_path)
        self._set_combo(self._device_combo_sam3, s3.device)
        self._half_check.setChecked(s3.half)
        self._load_post_processing(self._sam3_widgets, s3)
        self._sam3_tile.setValue(getattr(s3, "tile_size", 0))
        self._sam3_overlap.setValue(getattr(s3, "tile_overlap", 0.2))

    def _browse_checkpoint(self, edit: QLineEdit, title: str, filter_: str):
        """Browse for checkpoint file."""
        start = str(Path(edit.text()).parent) if edit.text() else ""
        path, _ = QFileDialog.getOpenFileName(self, title, start, filter_)
        if path:
            edit.setText(path)

    def _validate(self) -> bool:
        """Check edited checkpoint paths before saving.

        Unchanged paths are not checked, so a missing SAM 3 checkpoint
        doesn't block saving SAM 2 settings (and vice versa).
        """
        checks = [
            (0, "SAM 2", self._checkpoint_edit.text().strip(), self.settings.checkpoint_path),
            (1, "SAM 3", self._sam3_checkpoint_edit.text().strip(), self.sam3_settings.checkpoint_path),
        ]
        for tab, name, path, old_path in checks:
            if path and path != old_path and not Path(path).is_file():
                self._tabs.setCurrentIndex(tab)
                QMessageBox.warning(self, "SAM Settings", f"{name} checkpoint not found:\n{path}")
                return False

        sam3_path, sam3_old = checks[1][2], checks[1][3]
        if sam3_path and sam3_path != sam3_old and "sam3" not in Path(sam3_path).stem.lower():
            self._tabs.setCurrentIndex(1)
            QMessageBox.warning(
                self, "SAM Settings",
                "The SAM 3 checkpoint filename must contain \"sam3\" so the correct "
                "model architecture is used.\n\nRename the file (e.g. sam3_finetuned.pt) "
                "and select it again."
            )
            return False
        return True

    def _accept(self):
        """Save settings and close."""
        if not self._validate():
            return

        s2 = self.settings
        s2.checkpoint_path = self._checkpoint_edit.text().strip()
        s2.sam2_model_cfg = self._sam2_cfg_edit.text().strip()
        s2.model_type = self._model_type_combo.currentText()
        s2.device = self._device_combo_sam2.currentText()
        self._save_post_processing(self._sam2_widgets, s2)

        s3 = self.sam3_settings
        s3.checkpoint_path = self._sam3_checkpoint_edit.text().strip()
        s3.device = self._device_combo_sam3.currentText()
        s3.half = self._half_check.isChecked()
        self._save_post_processing(self._sam3_widgets, s3)
        s3.tile_size = self._sam3_tile.value()
        s3.tile_overlap = self._sam3_overlap.value()
        self.accept()

    def get_settings(self) -> SamSettings:
        """Return the configured SAM 2 settings."""
        return self.settings

    def get_sam3_settings(self) -> Sam3TextSettings:
        """Return the configured SAM 3 settings."""
        return self.sam3_settings
