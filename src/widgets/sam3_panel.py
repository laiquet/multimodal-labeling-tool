"""
SAM3 Panel - Dock widget for SAM3 text, point and box segmentation.
"""
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QFormLayout,
    QLabel, QLineEdit, QDoubleSpinBox, QPushButton, 
    QGroupBox, QProgressBar
)
from PySide6.QtCore import Signal


class Sam3Panel(QWidget):
    """
    Panel for SAM3 segmentation: text prompts, plus point/box prompts on the canvas.
    """

    # Signals
    predict_requested = Signal(list, float)  # text_prompts, confidence
    interactive_tool_requested = Signal()  # activate the SAM3 point/box canvas tool
    accept_all_requested = Signal()
    reject_all_requested = Signal()
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self._proposal_count = 0
        self._setup_ui()
    
    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(5, 5, 5, 5)
        layout.setSpacing(5)
        
        # Info label
        info_label = QLabel(
            "Text prompts segment every matching object (separate multiple prompts with commas).\n"
            "Point and box prompts segment a single object."
        )
        info_label.setWordWrap(True)
        info_label.setStyleSheet("color: #666; font-size: 11px;")
        layout.addWidget(info_label)
        
        # Prompt group
        prompt_group = QGroupBox("Text Prompt")
        prompt_layout = QVBoxLayout(prompt_group)
        prompt_layout.setSpacing(4)
        
        self._prompt_edit = QLineEdit()
        self._prompt_edit.setPlaceholderText("e.g., person, car, dog")
        self._prompt_edit.returnPressed.connect(self._on_predict_clicked)
        prompt_layout.addWidget(self._prompt_edit)
        
        # Examples
        examples_label = QLabel("Examples: person, car with red color, dog wearing collar")
        examples_label.setWordWrap(True)
        examples_label.setStyleSheet("color: #888; font-size: 10px; font-style: italic;")
        prompt_layout.addWidget(examples_label)
        
        layout.addWidget(prompt_group)

        # Point / box prompt group
        interactive_group = QGroupBox("Point && Box Prompt")
        interactive_layout = QVBoxLayout(interactive_group)
        interactive_layout.setSpacing(4)

        interactive_help = QLabel(
            "Segment one object on the canvas:\n"
            "Drag = box, Left click = positive point,\n"
            "Right click = negative point, Shift+click = refine,\n"
            "Tab = next candidate, Enter = accept, Backspace = undo prompt"
        )
        interactive_help.setWordWrap(True)
        interactive_help.setStyleSheet("color: #888; font-size: 10px;")
        interactive_layout.addWidget(interactive_help)

        self._interactive_btn = QPushButton("🖱 Point / Box Tool")
        self._interactive_btn.setToolTip("Activate the SAM3 point/box tool (Shift+S)")
        self._interactive_btn.clicked.connect(self.interactive_tool_requested.emit)
        interactive_layout.addWidget(self._interactive_btn)

        layout.addWidget(interactive_group)

        # Settings group
        settings_group = QGroupBox("Settings")
        settings_layout = QFormLayout(settings_group)
        settings_layout.setSpacing(4)
        
        # Confidence threshold
        self._conf_spin = QDoubleSpinBox()
        self._conf_spin.setRange(0.0, 1.0)
        self._conf_spin.setSingleStep(0.05)
        self._conf_spin.setDecimals(2)
        self._conf_spin.setValue(0.25)
        self._conf_spin.setToolTip("Minimum confidence for detection (lower = more detections)")
        settings_layout.addRow("Text confidence:", self._conf_spin)
        
        layout.addWidget(settings_group)
        
        # Progress bar (hidden by default)
        self._progress_bar = QProgressBar()
        self._progress_bar.setVisible(False)
        layout.addWidget(self._progress_bar)
        
        # Status label
        self._status_label = QLabel("")
        self._status_label.setWordWrap(True)
        self._status_label.setStyleSheet("color: #666; font-size: 11px;")
        layout.addWidget(self._status_label)
        
        # Action buttons
        btn_layout = QVBoxLayout()
        
        self._predict_btn = QPushButton("🎯 Segment Text Prompt")
        self._predict_btn.clicked.connect(self._on_predict_clicked)
        btn_layout.addWidget(self._predict_btn)
        
        # Accept/Reject buttons (in a row)
        proposal_btn_layout = QHBoxLayout()
        
        self._accept_btn = QPushButton("✓ Accept All")
        self._accept_btn.setToolTip("Accept all SAM3 proposals as annotations")
        self._accept_btn.clicked.connect(self.accept_all_requested.emit)
        self._accept_btn.setEnabled(False)
        proposal_btn_layout.addWidget(self._accept_btn)
        
        self._reject_btn = QPushButton("✗ Reject All")
        self._reject_btn.setToolTip("Reject all SAM3 proposals")
        self._reject_btn.clicked.connect(self.reject_all_requested.emit)
        self._reject_btn.setEnabled(False)
        proposal_btn_layout.addWidget(self._reject_btn)
        
        btn_layout.addLayout(proposal_btn_layout)
        layout.addLayout(btn_layout)
        
        # Spacer
        layout.addStretch()
    
    def _on_predict_clicked(self):
        """Handle predict button click."""
        prompt = self._prompt_edit.text().strip()
        
        if not prompt:
            self.set_status("Please enter a text prompt", is_error=True)
            return
        
        # Parse prompts (comma-separated)
        prompts = [p.strip() for p in prompt.split(",") if p.strip()]
        confidence = self._conf_spin.value()
        
        # Emit signal
        self.predict_requested.emit(prompts, confidence)
    
    def set_status(self, message: str, is_error: bool = False):
        """Update status message."""
        self._status_label.setText(message)
        self._status_label.setStyleSheet(f"color: {'red' if is_error else '#666'}; font-size: 11px;")
    
    def set_predicting(self, predicting: bool):
        """Update UI based on prediction state."""
        self._predict_btn.setEnabled(not predicting)
        self._progress_bar.setVisible(predicting)
        if predicting:
            self._progress_bar.setRange(0, 0)  # Indeterminate
            self.set_status("Processing...")
    
    def set_proposal_count(self, count: int):
        """Update the proposal count and enable/disable buttons."""
        self._proposal_count = count
        has_proposals = count > 0
        self._accept_btn.setEnabled(has_proposals)
        self._reject_btn.setEnabled(has_proposals)
        if has_proposals:
            self._accept_btn.setText(f"✓ Accept All ({count})")
            self._reject_btn.setText(f"✗ Reject All ({count})")
        else:
            self._accept_btn.setText("✓ Accept All")
            self._reject_btn.setText("✗ Reject All")
    
    def get_prompts(self) -> list:
        """Get the entered text prompts."""
        prompt = self._prompt_edit.text().strip()
        return [p.strip() for p in prompt.split(",") if p.strip()]
    
    def get_confidence(self) -> float:
        """Get the confidence threshold."""
        return self._conf_spin.value()

    def set_confidence(self, value: float):
        self._conf_spin.setValue(value)
