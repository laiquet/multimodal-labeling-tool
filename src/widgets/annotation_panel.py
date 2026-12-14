"""
Annotation list panel widget.
"""
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QTreeWidget, QTreeWidgetItem,
    QPushButton, QHBoxLayout, QMenu, QLabel
)
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPixmap

from typing import List, Union
from collections import Counter
from ..models import PolygonAnnotation, BBoxAnnotation, OBBAnnotation, KeypointAnnotation


class AnnotationPanel(QWidget):
    """
    Panel for listing annotations in the current image.
    Shows annotation type, class, with visibility/lock toggles.
    """
    
    annotation_selected = Signal(str)  # annotation_id
    annotation_visibility_changed = Signal(str, bool)  # id, visible
    annotation_lock_changed = Signal(str, bool)  # id, locked
    delete_requested = Signal(str)  # annotation_id
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self._annotations: List[Union[PolygonAnnotation, BBoxAnnotation]] = []
        self._setup_ui()
    
    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)
        
        # Summary label for class-wise counts
        self._summary_label = QLabel("No annotations")
        self._summary_label.setWordWrap(True)
        self._summary_label.setStyleSheet("font-size: 11px; color: #888;")
        layout.addWidget(self._summary_label)
        
        # Tree widget for annotations
        self._tree = QTreeWidget()
        self._tree.setHeaderLabels(["Annotation", "Class", "V", "L"])
        self._tree.setColumnWidth(0, 100)
        self._tree.setColumnWidth(1, 60)
        self._tree.setColumnWidth(2, 24)
        self._tree.setColumnWidth(3, 24)
        self._tree.setAlternatingRowColors(True)
        self._tree.itemClicked.connect(self._on_item_clicked)
        self._tree.setContextMenuPolicy(Qt.CustomContextMenu)
        self._tree.customContextMenuRequested.connect(self._show_context_menu)
        layout.addWidget(self._tree)
        
        # Buttons
        btn_layout = QHBoxLayout()
        
        self._show_all_btn = QPushButton("Show All")
        self._show_all_btn.clicked.connect(self._show_all)
        btn_layout.addWidget(self._show_all_btn)
        
        self._hide_all_btn = QPushButton("Hide All")
        self._hide_all_btn.clicked.connect(self._hide_all)
        btn_layout.addWidget(self._hide_all_btn)
        
        layout.addLayout(btn_layout)
    
    def set_annotations(self, annotations: List[Union[PolygonAnnotation, BBoxAnnotation]]):
        """Set the list of annotations for current image."""
        self._annotations = annotations
        self._rebuild_tree()
        self._update_summary()
    
    def _rebuild_tree(self):
        """Rebuild the tree widget."""
        self._tree.clear()
        
        for ann in self._annotations:
            item = QTreeWidgetItem()
            
            # Type icon
            kind = type(ann).__name__
            if kind == "PolylineAnnotation":
                type_str = f"Line ({len(ann.points)}v)"
            elif kind == "PointAnnotation":
                type_str = "Point"
            elif isinstance(ann, PolygonAnnotation):
                type_str = f"Polygon ({ann.num_vertices}v" + (f", {len(ann.holes)} holes)" if ann.holes else ")")
            elif isinstance(ann, KeypointAnnotation):
                type_str = f"Keypoints ({ann.num_labeled}/{len(ann.keypoints)})"
            elif isinstance(ann, OBBAnnotation):
                type_str = "OBB"
            else:
                type_str = "BBox"
            item.setText(0, type_str)
            
            # Class with color
            item.setText(1, ann.class_name)
            pixmap = QPixmap(12, 12)
            pixmap.fill(QColor(ann.color))
            item.setIcon(1, QIcon(pixmap))
            
            # Visibility
            item.setText(2, "👁" if ann.visible else "○")
            
            # Lock
            item.setText(3, "🔒" if ann.locked else "○")
            
            item.setData(0, Qt.UserRole, ann.id)
            self._tree.addTopLevelItem(item)
    
    def _update_summary(self):
        """Update the summary label with class-wise counts."""
        if not self._annotations:
            self._summary_label.setText("No annotations")
            return
        
        # Count by class
        class_counts = Counter(ann.class_name for ann in self._annotations)
        total = len(self._annotations)
        
        # Format summary
        parts = [f"{name}: {count}" for name, count in sorted(class_counts.items())]
        summary = f"Total: {total} | " + ", ".join(parts)
        self._summary_label.setText(summary)
    def _on_item_clicked(self, item: QTreeWidgetItem, column: int):
        """Handle item click."""
        ann_id = item.data(0, Qt.UserRole)
        
        if column == 2:  # Visibility
            ann = self._get_annotation(ann_id)
            if ann:
                ann.visible = not ann.visible
                item.setText(2, "👁" if ann.visible else "○")
                self.annotation_visibility_changed.emit(ann_id, ann.visible)
        
        elif column == 3:  # Lock
            ann = self._get_annotation(ann_id)
            if ann:
                ann.locked = not ann.locked
                item.setText(3, "🔒" if ann.locked else "○")
                self.annotation_lock_changed.emit(ann_id, ann.locked)
        
        else:  # Selection
            self.annotation_selected.emit(ann_id)
    
    def _show_context_menu(self, pos):
        """Show context menu."""
        item = self._tree.itemAt(pos)
        if not item:
            return
        
        ann_id = item.data(0, Qt.UserRole)
        menu = QMenu(self)
        
        delete_action = menu.addAction("Delete")
        delete_action.triggered.connect(lambda: self.delete_requested.emit(ann_id))
        
        menu.addSeparator()
        
        toggle_vis = menu.addAction("Toggle Visibility")
        toggle_vis.triggered.connect(lambda: self._toggle_visibility(ann_id))
        
        toggle_lock = menu.addAction("Toggle Lock")
        toggle_lock.triggered.connect(lambda: self._toggle_lock(ann_id))
        
        menu.exec(self._tree.mapToGlobal(pos))
    
    def _get_annotation(self, ann_id: str):
        """Get annotation by ID."""
        for ann in self._annotations:
            if ann.id == ann_id:
                return ann
        return None
    
    def _toggle_visibility(self, ann_id: str):
        """Toggle annotation visibility."""
        ann = self._get_annotation(ann_id)
        if ann:
            ann.visible = not ann.visible
            self._rebuild_tree()
            self.annotation_visibility_changed.emit(ann_id, ann.visible)
    
    def _toggle_lock(self, ann_id: str):
        """Toggle annotation lock."""
        ann = self._get_annotation(ann_id)
        if ann:
            ann.locked = not ann.locked
            self._rebuild_tree()
            self.annotation_lock_changed.emit(ann_id, ann.locked)
    
    def _show_all(self):
        """Show all annotations."""
        for ann in self._annotations:
            if not ann.visible:
                ann.visible = True
                self.annotation_visibility_changed.emit(ann.id, True)
        self._rebuild_tree()
    
    def _hide_all(self):
        """Hide all annotations."""
        for ann in self._annotations:
            if ann.visible:
                ann.visible = False
                self.annotation_visibility_changed.emit(ann.id, False)
        self._rebuild_tree()
    
    def select_annotation(self, ann_id: str):
        """Highlight an annotation in the list."""
        for i in range(self._tree.topLevelItemCount()):
            item = self._tree.topLevelItem(i)
            if item.data(0, Qt.UserRole) == ann_id:
                self._tree.setCurrentItem(item)
                break
