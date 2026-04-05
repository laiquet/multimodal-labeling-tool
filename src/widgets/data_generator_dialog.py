"""
Data Generator Dialog.

Dialog for configuring and running spot analysis data generation.
"""
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QFormLayout,
    QLabel, QLineEdit, QPushButton, QFileDialog, 
    QGroupBox, QProgressBar, QMessageBox
)
from PySide6.QtCore import Qt

from ..workers import DataGeneratorWorker


class DataGeneratorDialog(QDialog):
    """Dialog for generating spot analysis data from images and YOLO labels."""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Data Generation")
        self.setMinimumWidth(550)
        self._worker = None
        self._setup_ui()
    
    def _setup_ui(self):
        layout = QVBoxLayout(self)
        
        # Input directories group
        input_group = QGroupBox("Input Directories")
        input_layout = QFormLayout(input_group)
        
        # Images directory
        images_layout = QHBoxLayout()
        self._images_edit = QLineEdit()
        self._images_edit.setPlaceholderText("Path to images directory")
        images_layout.addWidget(self._images_edit)
        
        images_browse_btn = QPushButton("Browse...")
        images_browse_btn.clicked.connect(self._browse_images)
        images_layout.addWidget(images_browse_btn)
        input_layout.addRow("Images Directory:", images_layout)
        
        # Labels directory
        labels_layout = QHBoxLayout()
        self._labels_edit = QLineEdit()
        self._labels_edit.setPlaceholderText("Path to YOLO labels directory")
        labels_layout.addWidget(self._labels_edit)
        
        labels_browse_btn = QPushButton("Browse...")
        labels_browse_btn.clicked.connect(self._browse_labels)
        labels_layout.addWidget(labels_browse_btn)
        input_layout.addRow("Labels Directory:", labels_layout)
        
        layout.addWidget(input_group)
        
        # Output directory group
        output_group = QGroupBox("Output")
        output_layout = QFormLayout(output_group)
        
        output_dir_layout = QHBoxLayout()
        self._output_edit = QLineEdit()
        self._output_edit.setPlaceholderText("Path to save output CSV files")
        output_dir_layout.addWidget(self._output_edit)
        
        output_browse_btn = QPushButton("Browse...")
        output_browse_btn.clicked.connect(self._browse_output)
        output_dir_layout.addWidget(output_browse_btn)
        output_layout.addRow("Output Directory:", output_dir_layout)
        
        layout.addWidget(output_group)
        
        # Progress group
        progress_group = QGroupBox("Progress")
        progress_layout = QVBoxLayout(progress_group)
        
        self._progress_bar = QProgressBar()
        self._progress_bar.setRange(0, 100)
        self._progress_bar.setValue(0)
        progress_layout.addWidget(self._progress_bar)
        
        self._status_label = QLabel("Ready")
        self._status_label.setAlignment(Qt.AlignCenter)
        progress_layout.addWidget(self._status_label)
        
        layout.addWidget(progress_group)
        
        # Buttons
        btn_layout = QHBoxLayout()
        btn_layout.addStretch()
        
        self._cancel_btn = QPushButton("Cancel")
        self._cancel_btn.clicked.connect(self._on_cancel)
        btn_layout.addWidget(self._cancel_btn)
        
        self._generate_btn = QPushButton("Generate Data")
        self._generate_btn.setDefault(True)
        self._generate_btn.clicked.connect(self._start_generation)
        btn_layout.addWidget(self._generate_btn)
        
        layout.addLayout(btn_layout)
    
    def _browse_images(self):
        """Browse for images directory."""
        path = QFileDialog.getExistingDirectory(
            self, "Select Images Directory", ""
        )
        if path:
            self._images_edit.setText(path)
    
    def _browse_labels(self):
        """Browse for labels directory."""
        path = QFileDialog.getExistingDirectory(
            self, "Select Labels Directory", ""
        )
        if path:
            self._labels_edit.setText(path)
    
    def _browse_output(self):
        """Browse for output directory."""
        path = QFileDialog.getExistingDirectory(
            self, "Select Output Directory", ""
        )
        if path:
            self._output_edit.setText(path)
    
    def _validate_inputs(self) -> bool:
        """Validate input fields."""
        import os
        
        images_dir = self._images_edit.text().strip()
        labels_dir = self._labels_edit.text().strip()
        output_dir = self._output_edit.text().strip()
        
        if not images_dir:
            QMessageBox.warning(self, "Validation Error", "Please select an images directory.")
            return False
        
        if not os.path.isdir(images_dir):
            QMessageBox.warning(self, "Validation Error", f"Images directory does not exist: {images_dir}")
            return False
        
        if not labels_dir:
            QMessageBox.warning(self, "Validation Error", "Please select a labels directory.")
            return False
        
        if not os.path.isdir(labels_dir):
            QMessageBox.warning(self, "Validation Error", f"Labels directory does not exist: {labels_dir}")
            return False
        
        if not output_dir:
            QMessageBox.warning(self, "Validation Error", "Please select an output directory.")
            return False
        
        return True
    
    def _start_generation(self):
        """Start the data generation process."""
        if not self._validate_inputs():
            return
        
        images_dir = self._images_edit.text().strip()
        labels_dir = self._labels_edit.text().strip()
        output_dir = self._output_edit.text().strip()
        
        # Disable UI during processing
        self._generate_btn.setEnabled(False)
        self._images_edit.setEnabled(False)
        self._labels_edit.setEnabled(False)
        self._output_edit.setEnabled(False)
        
        # Create and start worker
        self._worker = DataGeneratorWorker(images_dir, labels_dir, output_dir, self)
        self._worker.progress.connect(self._on_progress)
        self._worker.finished_success.connect(self._on_success)
        self._worker.finished_error.connect(self._on_error)
        self._worker.start()
        
        self._status_label.setText("Processing...")
    
    def _on_progress(self, current: int, total: int, message: str):
        """Handle progress updates."""
        self._progress_bar.setValue(current)
        self._status_label.setText(message)
    
    def _on_success(self, spotwise_path: str, global_path: str):
        """Handle successful completion."""
        self._enable_ui()
        self._progress_bar.setValue(100)
        self._status_label.setText("Complete!")
        
        QMessageBox.information(
            self, "Success",
            f"Data generation complete!\n\n"
            f"Spotwise data: {spotwise_path}\n"
            f"Global data: {global_path}"
        )
    
    def _on_error(self, error_message: str):
        """Handle error during processing."""
        self._enable_ui()
        self._progress_bar.setValue(0)
        self._status_label.setText("Error")
        
        QMessageBox.critical(
            self, "Error",
            f"Data generation failed:\n\n{error_message}"
        )
    
    def _on_cancel(self):
        """Handle cancel button."""
        if self._worker and self._worker.isRunning():
            self._worker.cancel()
            self._worker.wait(2000)  # Wait up to 2 seconds
            self._enable_ui()
            self._status_label.setText("Cancelled")
        else:
            self.reject()
    
    def _enable_ui(self):
        """Re-enable UI after processing."""
        self._generate_btn.setEnabled(True)
        self._images_edit.setEnabled(True)
        self._labels_edit.setEnabled(True)
        self._output_edit.setEnabled(True)
        self._worker = None
    
    def closeEvent(self, event):
        """Handle dialog close."""
        if self._worker and self._worker.isRunning():
            self._worker.cancel()
            self._worker.wait(2000)
        super().closeEvent(event)
