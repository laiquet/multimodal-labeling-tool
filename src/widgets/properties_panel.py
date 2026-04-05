"""
Properties panel for selected annotation.
"""
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QFormLayout, QLabel, QComboBox,
    QLineEdit, QTextEdit, QCheckBox, QDoubleSpinBox
)
from PySide6.QtCore import Qt, Signal

from typing import Optional, List, Union
from ..models import PolygonAnnotation, BBoxAnnotation, AnnotationSource, ClassDefinition


class PropertiesPanel(QWidget):
    """
    Panel showing properties of the selected annotation.
    Allows editing class, notes, etc.
    """
    
    class_changed = Signal(str, int)  # annotation_id, new_class_id
    notes_changed = Signal(str, str)  # annotation_id, notes
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self._annotation = None
        self._classes: List[ClassDefinition] = []
        self._setup_ui()
    
    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        
        form = QFormLayout()
        form.setSpacing(8)
        
        # Type
        self._type_label = QLabel("-")
        form.addRow("Type:", self._type_label)
        
        # Class selector
        self._class_combo = QComboBox()
        self._class_combo.currentIndexChanged.connect(self._on_class_changed)
        form.addRow("Class:", self._class_combo)
        
        # Source
        self._source_label = QLabel("-")
        form.addRow("Source:", self._source_label)
        
        # Confidence (for SAM)
        self._confidence_spin = QDoubleSpinBox()
        self._confidence_spin.setRange(0, 1)
        self._confidence_spin.setDecimals(2)
        self._confidence_spin.setEnabled(False)
        form.addRow("Confidence:", self._confidence_spin)
        
        # Area
        self._area_label = QLabel("-")
        form.addRow("Area:", self._area_label)
        
        # Vertices (for polygon)
        self._vertices_label = QLabel("-")
        form.addRow("Vertices:", self._vertices_label)
        
        layout.addLayout(form)
        
        # Notes
        layout.addWidget(QLabel("Notes:"))
        self._notes_edit = QTextEdit()
        self._notes_edit.setMaximumHeight(80)
        self._notes_edit.textChanged.connect(self._on_notes_changed)
        layout.addWidget(self._notes_edit)
        
        layout.addStretch()
        
        # No selection label
        self._no_selection_label = QLabel("No annotation selected")
        self._no_selection_label.setAlignment(Qt.AlignCenter)
        self._no_selection_label.setStyleSheet("color: gray;")
        layout.addWidget(self._no_selection_label)
    
    def set_classes(self, classes: List[ClassDefinition]):
        """Set available classes for the combo box."""
        self._classes = classes
        self._class_combo.clear()
        for cls in classes:
            self._class_combo.addItem(cls.name, cls.id)
    
    def set_annotation(self, annotation: Optional[Union[PolygonAnnotation, BBoxAnnotation]]):
        """Set the annotation to display."""
        self._annotation = annotation
        
        if annotation is None:
            self._show_empty()
            return
        
        self._no_selection_label.hide()
        
        # Type
        if isinstance(annotation, PolygonAnnotation):
            self._type_label.setText("Polygon")
            self._vertices_label.setText(str(annotation.num_vertices))
        else:
            self._type_label.setText("Bounding Box")
            self._vertices_label.setText("-")
        
        # Class
        for i in range(self._class_combo.count()):
            if self._class_combo.itemData(i) == annotation.class_id:
                self._class_combo.setCurrentIndex(i)
                break
        
        # Source
        self._source_label.setText(annotation.source.value)
        
        # Confidence
        if annotation.confidence is not None:
            self._confidence_spin.setValue(annotation.confidence)
        else:
            self._confidence_spin.setValue(0)
        
        # Area
        self._area_label.setText(f"{annotation.area:.1f} px²")
        
        # Notes
        self._notes_edit.blockSignals(True)
        self._notes_edit.setPlainText(annotation.notes)
        self._notes_edit.blockSignals(False)
    
    def _show_empty(self):
        """Show empty state."""
        self._type_label.setText("-")
        self._source_label.setText("-")
        self._area_label.setText("-")
        self._vertices_label.setText("-")
        self._confidence_spin.setValue(0)
        self._notes_edit.clear()
        self._no_selection_label.show()
    
    def _on_class_changed(self, index: int):
        """Handle class selection change."""
        if self._annotation is None:
            return
        
        new_class_id = self._class_combo.itemData(index)
        if new_class_id != self._annotation.class_id:
            self.class_changed.emit(self._annotation.id, new_class_id)
    
    def _on_notes_changed(self):
        """Handle notes change."""
        if self._annotation is None:
            return
        
        self.notes_changed.emit(self._annotation.id, self._notes_edit.toPlainText())
