"""
Properties panel for selected annotation.
"""
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QFormLayout, QLabel, QComboBox,
    QTextEdit, QDoubleSpinBox, QSpinBox, QGroupBox, QLineEdit
)
from PySide6.QtCore import Qt, Signal

from typing import Optional, List, Union
from ..models import (
    PolygonAnnotation, BBoxAnnotation, OBBAnnotation, KeypointAnnotation, ClassDefinition,
)


class PropertiesPanel(QWidget):
    """
    Panel showing properties of the selected annotation.
    Allows editing class, notes, etc.
    """
    
    class_changed = Signal(str, int)  # annotation_id, new_class_id
    notes_changed = Signal(str, str)  # annotation_id, notes
    track_id_changed = Signal(str, object)  # annotation_id, new id or None
    attribute_changed = Signal(str, str, object)  # annotation_id, attribute name, value (None = unset)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._annotation = None
        self._classes: List[ClassDefinition] = []
        self._image_size = (0, 0)  # Clips pixel counts to the image
        self._mm_per_pixel = 0.0  # > 0: also show sizes in mm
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
        self._area_label.setToolTip("Geometric area of the outline (shoelace formula)")
        form.addRow("Area:", self._area_label)

        # Pixel count (exact SAM mask pixels when available)
        self._pixel_area_label = QLabel("-")
        self._pixel_area_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        form.addRow("Pixel area:", self._pixel_area_label)

        # Size along the image axes and along the object
        self._size_label = QLabel("-")
        self._size_label.setToolTip("Width × height along the image axes")
        self._size_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        form.addRow("Size:", self._size_label)
        self._length_label = QLabel("-")
        self._length_label.setToolTip("Length × breadth along the object (tightest rotated rectangle) and its angle")
        self._length_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        form.addRow("Length:", self._length_label)

        # Vertices (for polygon)
        self._vertices_label = QLabel("-")
        form.addRow("Vertices:", self._vertices_label)

        # Same physical object across images
        self._track_spin = QSpinBox()
        self._track_spin.setRange(0, 10_000_000)
        self._track_spin.setSpecialValueText("none")
        self._track_spin.setToolTip("Object ID: the same number on several images marks the same object "
                                    "(set automatically with Edit → Link Object IDs from Previous Image)")
        self._track_spin.editingFinished.connect(self._on_track_changed)
        form.addRow("Object ID:", self._track_spin)

        # Who made / accepted it
        self._made_by_label = QLabel("-")
        self._made_by_label.setWordWrap(True)
        self._made_by_label.setToolTip("Annotator name when the shape was made (Edit → Annotator Name), "
                                       "and who accepted it if it was a model proposal")
        form.addRow("Made by:", self._made_by_label)

        layout.addLayout(form)

        # Attributes defined by the class (rebuilt for each annotation)
        self._attr_box = QGroupBox("Attributes")
        self._attr_form = QFormLayout(self._attr_box)
        layout.addWidget(self._attr_box)
        self._attr_box.hide()
        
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
        # Rebuilding the list must not look like the user picked another class
        self._class_combo.blockSignals(True)
        self._class_combo.clear()
        for cls in classes:
            self._class_combo.addItem(cls.name, cls.id)
        if self._annotation is not None:
            index = self._class_combo.findData(self._annotation.class_id)
            if index >= 0:
                self._class_combo.setCurrentIndex(index)
        self._class_combo.blockSignals(False)
    
    def set_annotation(self, annotation: Optional[Union[PolygonAnnotation, BBoxAnnotation]]):
        """Set the annotation to display."""
        self._annotation = annotation
        
        if annotation is None:
            self._show_empty()
            return
        
        self._no_selection_label.hide()
        
        # Type
        kind = type(annotation).__name__
        if kind == "PolylineAnnotation":
            self._type_label.setText("Line")
            self._vertices_label.setText(str(len(annotation.points)))
        elif kind == "PointAnnotation":
            self._type_label.setText("Point")
            self._vertices_label.setText("-")
        elif isinstance(annotation, PolygonAnnotation):
            self._type_label.setText("Polygon" + (f" ({len(annotation.holes)} holes)" if annotation.holes else ""))
            self._vertices_label.setText(str(annotation.num_vertices))
        elif isinstance(annotation, OBBAnnotation):
            self._type_label.setText("Oriented Box")
            self._vertices_label.setText("-")
        elif isinstance(annotation, KeypointAnnotation):
            self._type_label.setText("Keypoints (box below)")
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
        self.refresh_geometry()

        # Notes
        self._notes_edit.blockSignals(True)
        self._notes_edit.setPlainText(annotation.notes)
        self._notes_edit.blockSignals(False)

        made = annotation.created_by or "?"
        if annotation.model_name:
            made += f" ({annotation.model_name})"
        if annotation.reviewed_by:
            made += f", accepted by {annotation.reviewed_by}"
        self._made_by_label.setText(made if (annotation.created_by or annotation.reviewed_by
                                             or annotation.model_name) else "-")
        self._rebuild_attributes()

    def _rebuild_attributes(self):
        """Editors for the attributes of the selected annotation's class."""
        while self._attr_form.rowCount():
            self._attr_form.removeRow(0)
        ann = self._annotation
        cls = next((c for c in self._classes if ann is not None and c.id == ann.class_id), None)
        defs = cls.attributes if cls else []
        # Values the class no longer defines are still shown (read-only) so nothing is hidden
        extra = [k for k in (ann.attributes if ann else {}) if not any(d.name == k for d in defs)]
        if not defs and not extra:
            self._attr_box.hide()
            return
        self._attr_box.show()
        for d in defs:
            value = ann.attributes.get(d.name)
            label = d.name + (" *" if d.required else "")
            if d.kind in ("bool", "choice"):
                combo = QComboBox()
                combo.addItem("—", None)
                options = [("Yes", True), ("No", False)] if d.kind == "bool" else [(c, c) for c in d.choices]
                for text, data in options:
                    combo.addItem(text, data)
                index = combo.findData(value) if value is not None else 0
                combo.setCurrentIndex(max(0, index))
                combo.currentIndexChanged.connect(
                    lambda _i, c=combo, n=d.name: self._emit_attribute(n, c.currentData()))
                self._attr_form.addRow(label, combo)
            else:
                edit = QLineEdit("" if value is None else str(value))
                edit.setPlaceholderText({"int": "whole number", "float": "number", "text": ""}[d.kind])
                edit.editingFinished.connect(
                    lambda e=edit, attr=d: self._on_attribute_text(attr, e))
                self._attr_form.addRow(label, edit)
        for k in extra:
            shown = QLabel(f"{ann.attributes[k]!r} (not defined for this class)")
            shown.setStyleSheet("color: gray;")
            self._attr_form.addRow(k, shown)

    def _on_attribute_text(self, attr, edit: QLineEdit):
        if self._annotation is None:
            return
        try:
            value = attr.coerce(edit.text().strip())
        except ValueError as e:
            edit.setStyleSheet("background: #5a2020;")
            edit.setToolTip(str(e))
            return
        edit.setStyleSheet("")
        edit.setToolTip("")
        if self._annotation.attributes.get(attr.name) != value:
            self._emit_attribute(attr.name, value)

    def _emit_attribute(self, name: str, value):
        if self._annotation is not None:
            self.attribute_changed.emit(self._annotation.id, name, value)
    
    def refresh_geometry(self):
        """Update the shape-derived fields after the annotation's points changed."""
        from ..io.measure import dimensions, oriented_dimensions

        annotation = self._annotation
        if annotation is None:
            return
        s = self._mm_per_pixel
        mm2 = lambda px2: f"  ({px2 * s * s:,.2f} mm²)" if s > 0 else ""
        mm = lambda px: f"{px * s:.2f} mm" if s > 0 else f"{px:.1f} px"

        if type(annotation).__name__ == "PolylineAnnotation":
            self._area_label.setText(f"length {mm(annotation.length)}")
        elif type(annotation).__name__ == "PointAnnotation":
            self._area_label.setText(f"at ({annotation.x:.1f}, {annotation.y:.1f})")
        else:
            self._area_label.setText(f"{annotation.area:.1f} px²{mm2(annotation.area)}")
        if isinstance(annotation, PolygonAnnotation):
            self._vertices_label.setText(str(annotation.num_vertices))
        elif isinstance(annotation, KeypointAnnotation):
            self._vertices_label.setText(f"{annotation.num_labeled}/{len(annotation.keypoints)} keypoints")

        pixels = annotation.pixel_area(*self._image_size)
        if annotation.mask_area is not None:
            self._pixel_area_label.setText(f"{pixels:,} px (SAM mask){mm2(pixels)}")
            self._pixel_area_label.setToolTip(
                "Exact number of pixels in the SAM mask this shape was traced from"
            )
        else:
            self._pixel_area_label.setText(f"{pixels:,} px{mm2(pixels)}")
            self._pixel_area_label.setToolTip(
                "Number of image pixels whose centers lie inside the shape"
            )

        width, height = dimensions(annotation)
        self._size_label.setText(f"{mm(width)} × {mm(height)}")
        length, breadth, angle, _ = oriented_dimensions(annotation)
        self._length_label.setText(f"{mm(length)} × {mm(breadth)}  at {angle:.0f}°")

        self._track_spin.blockSignals(True)
        self._track_spin.setValue(annotation.track_id or 0)
        self._track_spin.blockSignals(False)

    def set_image_size(self, width: int, height: int):
        """Size of the current image, used to clip pixel counts."""
        self._image_size = (width, height)

    def set_scale(self, mm_per_pixel: float):
        """Millimetres per pixel (0 = pixels only)."""
        self._mm_per_pixel = mm_per_pixel or 0.0
        self.refresh_geometry()

    def _on_track_changed(self):
        if self._annotation is None:
            return
        value = self._track_spin.value() or None
        if value != self._annotation.track_id:
            self.track_id_changed.emit(self._annotation.id, value)

    def _show_empty(self):
        """Show empty state."""
        self._type_label.setText("-")
        self._source_label.setText("-")
        self._area_label.setText("-")
        self._pixel_area_label.setText("-")
        self._pixel_area_label.setToolTip("")
        self._size_label.setText("-")
        self._length_label.setText("-")
        self._track_spin.blockSignals(True)
        self._track_spin.setValue(0)
        self._track_spin.blockSignals(False)
        self._vertices_label.setText("-")
        self._confidence_spin.setValue(0)
        self._notes_edit.clear()
        self._made_by_label.setText("-")
        while self._attr_form.rowCount():
            self._attr_form.removeRow(0)
        self._attr_box.hide()
        self._no_selection_label.show()
    
    def _on_class_changed(self, index: int):
        """Handle class selection change."""
        if self._annotation is None:
            return
        
        new_class_id = self._class_combo.itemData(index)
        if new_class_id is not None and new_class_id != self._annotation.class_id:
            self.class_changed.emit(self._annotation.id, new_class_id)
    
    def _on_notes_changed(self):
        """Handle notes change."""
        if self._annotation is None:
            return
        
        self.notes_changed.emit(self._annotation.id, self._notes_edit.toPlainText())
