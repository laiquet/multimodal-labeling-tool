"""
SAM3 Text Prompt Dialog for entering text prompts for segmentation.
"""
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QFormLayout,
    QLabel, QLineEdit, QDoubleSpinBox, QPushButton, 
    QGroupBox, QProgressBar
)
from PySide6.QtCore import Qt, Signal


class Sam3TextDialog(QDialog):
    """Dialog for entering text prompts for SAM3 segmentation."""
    
    # Emitted when user wants to run inference
    inference_requested = Signal(list, float)  # text_prompts, confidence
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("SAM3 Text Segmentation")
        self.setMinimumWidth(400)
        self._setup_ui()
    
    def _setup_ui(self):
        layout = QVBoxLayout(self)
        
        # Instructions
        info_label = QLabel(
            "Enter a text prompt to find and segment all matching objects.\n"
            "Examples: 'person', 'car', 'dog with collar'"
        )
        info_label.setWordWrap(True)
        info_label.setStyleSheet("color: #666; font-style: italic;")
        layout.addWidget(info_label)
        
        # Text prompt group
        prompt_group = QGroupBox("Text Prompt")
        prompt_layout = QFormLayout(prompt_group)
        
        self._prompt_edit = QLineEdit()
        self._prompt_edit.setPlaceholderText("Enter object description...")
        self._prompt_edit.returnPressed.connect(self._on_apply)
        prompt_layout.addRow("Prompt:", self._prompt_edit)
        
        layout.addWidget(prompt_group)
        
        # Settings group
        settings_group = QGroupBox("Settings")
        settings_layout = QFormLayout(settings_group)
        
        # Confidence threshold
        self._confidence_spin = QDoubleSpinBox()
        self._confidence_spin.setRange(0.0, 1.0)
        self._confidence_spin.setSingleStep(0.05)
        self._confidence_spin.setDecimals(2)
        self._confidence_spin.setValue(0.25)
        self._confidence_spin.setToolTip("Minimum confidence for detection (lower = more detections)")
        settings_layout.addRow("Confidence:", self._confidence_spin)
        
        layout.addWidget(settings_group)
        
        # Progress bar (hidden initially)
        self._progress_bar = QProgressBar()
        self._progress_bar.setRange(0, 0)  # Indeterminate
        self._progress_bar.setVisible(False)
        layout.addWidget(self._progress_bar)
        
        # Status label
        self._status_label = QLabel("")
        self._status_label.setStyleSheet("color: #666;")
        layout.addWidget(self._status_label)
        
        # Buttons
        btn_layout = QHBoxLayout()
        btn_layout.addStretch()
        
        self._cancel_btn = QPushButton("Cancel")
        self._cancel_btn.clicked.connect(self.reject)
        btn_layout.addWidget(self._cancel_btn)
        
        self._apply_btn = QPushButton("Apply")
        self._apply_btn.setDefault(True)
        self._apply_btn.clicked.connect(self._on_apply)
        btn_layout.addWidget(self._apply_btn)
        
        layout.addLayout(btn_layout)
    
    def _on_apply(self):
        """Handle apply button click."""
        prompt = self._prompt_edit.text().strip()
        
        if not prompt:
            self._status_label.setText("Please enter a text prompt")
            self._status_label.setStyleSheet("color: red;")
            return
        
        # Parse prompts (comma-separated for multiple)
        prompts = [p.strip() for p in prompt.split(",") if p.strip()]
        confidence = self._confidence_spin.value()
        
        # Show progress
        self._progress_bar.setVisible(True)
        self._apply_btn.setEnabled(False)
        self._status_label.setText("Processing...")
        self._status_label.setStyleSheet("color: #666;")
        
        # Emit signal
        self.inference_requested.emit(prompts, confidence)
    
    def set_status(self, message: str, is_error: bool = False):
        """Update status message."""
        self._status_label.setText(message)
        self._status_label.setStyleSheet(f"color: {'red' if is_error else '#666'};")
    
    def set_progress(self, visible: bool):
        """Show/hide progress indicator."""
        self._progress_bar.setVisible(visible)
        self._apply_btn.setEnabled(not visible)
    
    def on_inference_complete(self, success: bool, message: str = ""):
        """Called when inference completes."""
        self._progress_bar.setVisible(False)
        self._apply_btn.setEnabled(True)
        
        if success:
            self.accept()
        else:
            self.set_status(message or "Inference failed", is_error=True)
    
    def get_prompts(self) -> list:
        """Get the entered text prompts."""
        prompt = self._prompt_edit.text().strip()
        return [p.strip() for p in prompt.split(",") if p.strip()]
    
    def get_confidence(self) -> float:
        """Get the confidence threshold."""
        return self._confidence_spin.value()
