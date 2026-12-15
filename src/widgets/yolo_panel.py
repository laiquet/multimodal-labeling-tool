"""
YOLO Panel - Settings dock widget for YOLO auto-labeling.
"""
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QFormLayout,
    QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox,
    QPushButton, QFileDialog, QGroupBox, QCheckBox, QProgressBar
)
from PySide6.QtCore import Signal

from typing import Dict, List
from ..yolo import YoloSettings


class YoloPanel(QWidget):
    """
    Panel for YOLO prediction settings and controls.
    """
    
    # Signals
    predict_requested = Signal()
    accept_all_requested = Signal()
    reject_all_requested = Signal()
    accept_selected_requested = Signal()
    reject_selected_requested = Signal()
    settings_changed = Signal(object)  # YoloSettings
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self._settings = YoloSettings()
        self._class_mapping: Dict[int, int] = {}  # model class -> project class
        self._project_classes: List[tuple] = []  # [(id, name, color), ...]
        self._setup_ui()
        self._load_settings()
    
    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(5, 5, 5, 5)
        layout.setSpacing(5)
        
        # Model settings group
        model_group = QGroupBox("Model")
        model_layout = QFormLayout(model_group)
        model_layout.setSpacing(4)
        
        # Weights path
        path_layout = QHBoxLayout()
        self._weights_edit = QLineEdit()
        self._weights_edit.setPlaceholderText("YOLO weights (.pt)")
        self._weights_edit.textChanged.connect(self._on_settings_changed)
        path_layout.addWidget(self._weights_edit)
        
        browse_btn = QPushButton("...")
        browse_btn.setFixedWidth(30)
        browse_btn.clicked.connect(self._browse_weights)
        path_layout.addWidget(browse_btn)
        model_layout.addRow("Weights:", path_layout)
        
        # Device
        self._device_combo = QComboBox()
        self._device_combo.addItems(["cuda", "cpu"])
        self._device_combo.currentTextChanged.connect(self._on_settings_changed)
        model_layout.addRow("Device:", self._device_combo)
        
        # Precision
        self._fp16_check = QCheckBox("FP16 (faster)")
        self._fp16_check.stateChanged.connect(self._on_settings_changed)
        model_layout.addRow("Precision:", self._fp16_check)
        
        layout.addWidget(model_group)
        
        # Inference settings group
        inference_group = QGroupBox("Inference")
        inference_layout = QFormLayout(inference_group)
        inference_layout.setSpacing(4)
        
        # Confidence threshold
        self._conf_spin = QDoubleSpinBox()
        self._conf_spin.setRange(0.0, 1.0)
        self._conf_spin.setSingleStep(0.05)
        self._conf_spin.setDecimals(2)
        self._conf_spin.setValue(0.25)
        self._conf_spin.valueChanged.connect(self._on_settings_changed)
        inference_layout.addRow("Confidence:", self._conf_spin)
        
        # IoU threshold
        self._iou_spin = QDoubleSpinBox()
        self._iou_spin.setRange(0.0, 1.0)
        self._iou_spin.setSingleStep(0.05)
        self._iou_spin.setDecimals(2)
        self._iou_spin.setValue(0.45)
        self._iou_spin.valueChanged.connect(self._on_settings_changed)
        inference_layout.addRow("IoU (NMS):", self._iou_spin)
        
        # Max detections
        self._max_det_spin = QSpinBox()
        self._max_det_spin.setRange(1, 1000)
        self._max_det_spin.setValue(300)
        self._max_det_spin.valueChanged.connect(self._on_settings_changed)
        inference_layout.addRow("Max Dets:", self._max_det_spin)
        
        # Output type
        self._output_combo = QComboBox()
        self._output_combo.addItems(["both", "bbox", "polygon"])
        self._output_combo.currentTextChanged.connect(self._on_settings_changed)
        inference_layout.addRow("Output:", self._output_combo)
        
        layout.addWidget(inference_group)
        
        # Polygon settings
        poly_group = QGroupBox("Polygon")
        poly_layout = QFormLayout(poly_group)
        poly_layout.setSpacing(4)
        
        self._epsilon_spin = QDoubleSpinBox()
        self._epsilon_spin.setRange(0.0, 20.0)
        self._epsilon_spin.setSingleStep(0.1)
        self._epsilon_spin.setValue(0.2)  # Lower = more detail
        self._epsilon_spin.valueChanged.connect(self._on_settings_changed)
        poly_layout.addRow("Simplify:", self._epsilon_spin)
        
        self._max_verts_spin = QSpinBox()
        self._max_verts_spin.setRange(3, 2000)
        self._max_verts_spin.setValue(1000)  # Higher = finer polygons
        self._max_verts_spin.valueChanged.connect(self._on_settings_changed)
        poly_layout.addRow("Max Verts:", self._max_verts_spin)
        
        layout.addWidget(poly_group)

        # Tiled inference (large images, small objects)
        tile_group = QGroupBox("Tiles (small objects)")
        tile_layout = QFormLayout(tile_group)
        tile_layout.setSpacing(4)
        self._tile_spin = QSpinBox()
        self._tile_spin.setRange(0, 4096)
        self._tile_spin.setSingleStep(64)
        self._tile_spin.setSpecialValueText("off")
        self._tile_spin.setSuffix(" px")
        self._tile_spin.setToolTip("Run the model on overlapping tiles of this size and merge the results "
                                   "(SAHI-style). Finds small objects in large images. 0 = off.")
        self._tile_spin.valueChanged.connect(self._on_settings_changed)
        tile_layout.addRow("Tile size:", self._tile_spin)
        self._tile_overlap_spin = QDoubleSpinBox()
        self._tile_overlap_spin.setRange(0.0, 0.5)
        self._tile_overlap_spin.setSingleStep(0.05)
        self._tile_overlap_spin.valueChanged.connect(self._on_settings_changed)
        tile_layout.addRow("Overlap:", self._tile_overlap_spin)
        self._tile_full_check = QCheckBox("Also the whole image")
        self._tile_full_check.setToolTip("One extra pass on the full image, for objects larger than a tile")
        self._tile_full_check.toggled.connect(self._on_settings_changed)
        tile_layout.addRow("", self._tile_full_check)
        layout.addWidget(tile_group)
        
        # Progress bar (hidden by default)
        self._progress_bar = QProgressBar()
        self._progress_bar.setVisible(False)
        layout.addWidget(self._progress_bar)
        
        # Action buttons
        btn_layout = QVBoxLayout()
        
        self._predict_btn = QPushButton("🎯 Predict (Ctrl+Y)")
        self._predict_btn.clicked.connect(self.predict_requested.emit)
        btn_layout.addWidget(self._predict_btn)
        
        self._reject_all_btn = QPushButton("✗ Reject All Proposals")
        self._reject_all_btn.setToolTip("Reject all proposals (Ctrl+Shift+R)")
        self._reject_all_btn.clicked.connect(self.reject_all_requested.emit)
        btn_layout.addWidget(self._reject_all_btn)
        
        layout.addLayout(btn_layout)
        
        # Spacer
        layout.addStretch()
    
    def _load_settings(self):
        """Load settings into UI (each field's change signal would otherwise copy the half-loaded form back)."""
        self._loading = True
        try:
            self._fill_form()
        finally:
            self._loading = False

    def _fill_form(self):
        self._weights_edit.setText(self._settings.weights_path)
        
        idx = self._device_combo.findText(self._settings.device)
        if idx >= 0:
            self._device_combo.setCurrentIndex(idx)
        
        self._fp16_check.setChecked(self._settings.half_precision)
        self._conf_spin.setValue(self._settings.confidence_threshold)
        self._iou_spin.setValue(self._settings.iou_threshold)
        self._max_det_spin.setValue(self._settings.max_detections)
        
        idx = self._output_combo.findText(self._settings.output_type)
        if idx >= 0:
            self._output_combo.setCurrentIndex(idx)
        
        self._epsilon_spin.setValue(self._settings.simplification_epsilon)
        self._max_verts_spin.setValue(self._settings.max_vertices)
        self._tile_spin.setValue(self._settings.tile_size)
        self._tile_overlap_spin.setValue(self._settings.tile_overlap)
        self._tile_full_check.setChecked(self._settings.tile_full_image)
    
    def _browse_weights(self):
        """Browse for weights file."""
        path, _ = QFileDialog.getOpenFileName(
            self, "Select YOLO Weights", "", "Model Files (*.pt *.pth)"
        )
        if path:
            self._weights_edit.setText(path)
    
    def _on_settings_changed(self):
        """Update settings from UI."""
        if getattr(self, "_loading", False):
            return
        self._settings.weights_path = self._weights_edit.text()
        self._settings.device = self._device_combo.currentText()
        self._settings.half_precision = self._fp16_check.isChecked()
        self._settings.confidence_threshold = self._conf_spin.value()
        self._settings.iou_threshold = self._iou_spin.value()
        self._settings.max_detections = self._max_det_spin.value()
        self._settings.output_type = self._output_combo.currentText()
        self._settings.simplification_epsilon = self._epsilon_spin.value()
        self._settings.max_vertices = self._max_verts_spin.value()
        self._settings.tile_size = self._tile_spin.value()
        self._settings.tile_overlap = self._tile_overlap_spin.value()
        self._settings.tile_full_image = self._tile_full_check.isChecked()
        
        self.settings_changed.emit(self._settings)
    
    def get_settings(self) -> YoloSettings:
        """Return current settings."""
        return self._settings
    
    def set_settings(self, settings: YoloSettings):
        """Set settings from external source."""
        self._settings = settings
        self._load_settings()
        self.settings_changed.emit(self._settings)
    
    def set_weights_path(self, path: str):
        """Use these weights for prediction (e.g. a model just trained in the app)."""
        self._weights_edit.setText(path)

    def set_predicting(self, predicting: bool):
        """Update UI based on prediction state."""
        self._predict_btn.setEnabled(not predicting)
        self._progress_bar.setVisible(predicting)
        if predicting:
            self._progress_bar.setRange(0, 0)  # Indeterminate
    
    def set_project_classes(self, classes: list):
        """Set project classes for mapping."""
        self._project_classes = [(c.id, c.name, c.color) for c in classes]
