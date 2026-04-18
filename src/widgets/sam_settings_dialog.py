"""
SAM Settings dialog.
"""
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QFormLayout,
    QLabel, QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox,
    QPushButton, QFileDialog, QGroupBox
)
from PySide6.QtCore import Qt

from ..sam import SamSettings


class SamSettingsDialog(QDialog):
    """Dialog for configuring SAM settings."""
    
    def __init__(self, settings: SamSettings, parent=None):
        super().__init__(parent)
        self.settings = settings
        self.setWindowTitle("SAM Settings")
        self.setMinimumWidth(450)
        self._setup_ui()
        self._load_settings()
    
    def _setup_ui(self):
        layout = QVBoxLayout(self)
        
        # Model settings group
        model_group = QGroupBox("Model")
        model_layout = QFormLayout(model_group)
        
        # Checkpoint path
        path_layout = QHBoxLayout()
        self._checkpoint_edit = QLineEdit()
        self._checkpoint_edit.setPlaceholderText("Path to SAM checkpoint (.pth / .pt)")
        path_layout.addWidget(self._checkpoint_edit)
        
        browse_btn = QPushButton("Browse...")
        browse_btn.clicked.connect(self._browse_checkpoint)
        path_layout.addWidget(browse_btn)
        model_layout.addRow("Checkpoint:", path_layout)
        
        # Model type
        self._model_type_combo = QComboBox()
        self._model_type_combo.addItems(["vit_h", "vit_l", "vit_b"])
        model_layout.addRow("Model Type:", self._model_type_combo)
        
        # Device
        self._device_combo = QComboBox()
        self._device_combo.addItems(["cuda", "cpu"])
        model_layout.addRow("Device:", self._device_combo)
        
        layout.addWidget(model_group)
        
        # Inference settings group
        inference_group = QGroupBox("Inference")
        inference_layout = QFormLayout(inference_group)
        
        # Mask threshold
        self._threshold_spin = QDoubleSpinBox()
        self._threshold_spin.setRange(0.0, 1.0)
        self._threshold_spin.setSingleStep(0.05)
        self._threshold_spin.setDecimals(2)
        inference_layout.addRow("Mask Threshold:", self._threshold_spin)
        
        # Min area
        self._min_area_spin = QSpinBox()
        self._min_area_spin.setRange(0, 10000)
        self._min_area_spin.setSuffix(" px²")
        inference_layout.addRow("Min Area:", self._min_area_spin)
        
        # Top-K candidates
        self._top_k_spin = QSpinBox()
        self._top_k_spin.setRange(1, 10)
        inference_layout.addRow("Top-K Candidates:", self._top_k_spin)
        
        layout.addWidget(inference_group)
        
        # Polygon settings group
        polygon_group = QGroupBox("Polygon Conversion")
        polygon_layout = QFormLayout(polygon_group)
        
        # Simplification epsilon
        self._epsilon_spin = QDoubleSpinBox()
        self._epsilon_spin.setRange(0.0, 20.0)
        self._epsilon_spin.setSingleStep(0.5)
        self._epsilon_spin.setDecimals(1)
        polygon_layout.addRow("Simplification:", self._epsilon_spin)
        
        # Max vertices
        self._max_vertices_spin = QSpinBox()
        self._max_vertices_spin.setRange(3, 500)
        polygon_layout.addRow("Max Vertices:", self._max_vertices_spin)
        
        layout.addWidget(polygon_group)
        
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
    
    def _load_settings(self):
        """Load current settings into UI."""
        self._checkpoint_edit.setText(self.settings.checkpoint_path)
        
        idx = self._model_type_combo.findText(self.settings.model_type)
        if idx >= 0:
            self._model_type_combo.setCurrentIndex(idx)
        
        idx = self._device_combo.findText(self.settings.device)
        if idx >= 0:
            self._device_combo.setCurrentIndex(idx)
        
        self._threshold_spin.setValue(self.settings.mask_threshold)
        self._min_area_spin.setValue(self.settings.min_area)
        self._top_k_spin.setValue(self.settings.top_k_candidates)
        self._epsilon_spin.setValue(self.settings.simplification_epsilon)
        self._max_vertices_spin.setValue(self.settings.max_vertices)
    
    def _browse_checkpoint(self):
        """Browse for checkpoint file."""
        path, _ = QFileDialog.getOpenFileName(
            self, "Select SAM Checkpoint", "", "Model Files (*.pth *.pt)"
        )
        if path:
            self._checkpoint_edit.setText(path)
    
    def _accept(self):
        """Save settings and close."""
        self.settings.checkpoint_path = self._checkpoint_edit.text()
        self.settings.model_type = self._model_type_combo.currentText()
        self.settings.device = self._device_combo.currentText()
        self.settings.mask_threshold = self._threshold_spin.value()
        self.settings.min_area = self._min_area_spin.value()
        self.settings.top_k_candidates = self._top_k_spin.value()
        self.settings.simplification_epsilon = self._epsilon_spin.value()
        self.settings.max_vertices = self._max_vertices_spin.value()
        self.accept()
    
    def get_settings(self) -> SamSettings:
        """Return the configured settings."""
        return self.settings
