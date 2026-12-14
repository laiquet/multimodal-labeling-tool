"""
Class list panel widget.
"""
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QListWidget, QListWidgetItem,
    QPushButton, QLineEdit, QColorDialog, QMenu, QInputDialog
)
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPixmap

from typing import List, Optional
from ..models import ClassDefinition


class ClassPanel(QWidget):
    """
    Panel for managing annotation classes.
    Shows class list with colors, hotkeys, and allows selection.
    """
    
    class_selected = Signal(int, str, str)  # class_id, name, color
    class_added = Signal(object)  # ClassDefinition
    class_removed = Signal(int)  # class_id
    class_modified = Signal(object)  # ClassDefinition
    keypoint_schema_requested = Signal(int)  # class_id
    attributes_requested = Signal(int)  # class_id

    def __init__(self, parent=None):
        super().__init__(parent)
        self._classes: List[ClassDefinition] = []
        self._current_class_id = 0
        self._setup_ui()
    
    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)
        
        # Search box
        self._search = QLineEdit()
        self._search.setPlaceholderText("Search classes...")
        self._search.textChanged.connect(self._filter_list)
        layout.addWidget(self._search)
        
        # Class list
        self._list = QListWidget()
        self._list.setAlternatingRowColors(True)
        self._list.itemClicked.connect(self._on_item_clicked)
        self._list.itemDoubleClicked.connect(self._on_item_double_clicked)
        self._list.setContextMenuPolicy(Qt.CustomContextMenu)
        self._list.customContextMenuRequested.connect(self._show_context_menu)
        layout.addWidget(self._list)
        
        # Buttons
        btn_layout = QHBoxLayout()
        
        self._add_btn = QPushButton("+")
        self._add_btn.setMaximumWidth(30)
        self._add_btn.clicked.connect(self._add_class)
        btn_layout.addWidget(self._add_btn)
        
        self._remove_btn = QPushButton("-")
        self._remove_btn.setMaximumWidth(30)
        self._remove_btn.clicked.connect(self._remove_class)
        btn_layout.addWidget(self._remove_btn)
        
        btn_layout.addStretch()
        layout.addLayout(btn_layout)
    
    def set_classes(self, classes: List[ClassDefinition]):
        """Set the list of classes."""
        self._classes = classes
        self._rebuild_list()
        
        if classes and self._current_class_id >= 0:
            self._select_by_id(self._current_class_id)
    
    def _rebuild_list(self):
        """Rebuild the list widget."""
        self._list.clear()
        filter_text = self._search.text().lower()
        
        for cls in self._classes:
            if filter_text and filter_text not in cls.name.lower():
                continue
            
            item = QListWidgetItem()
            
            # Create color icon
            pixmap = QPixmap(16, 16)
            pixmap.fill(QColor(cls.color))
            item.setIcon(QIcon(pixmap))
            
            # Text with id and hotkey
            text = f"[{cls.id}] {cls.name}"
            if cls.hotkey:
                text += f" [{cls.hotkey}]"
            if cls.keypoints is not None:
                text += f"  · {cls.keypoints.num_keypoints} keypoints"
                item.setToolTip("Keypoints: " + ", ".join(cls.keypoints.names))
            item.setText(text)
            
            item.setData(Qt.UserRole, cls.id)
            self._list.addItem(item)
    
    def _filter_list(self, text: str):
        """Filter classes by search text."""
        self._rebuild_list()
    
    def _on_item_clicked(self, item: QListWidgetItem):
        """Handle class selection."""
        class_id = item.data(Qt.UserRole)
        self._current_class_id = class_id
        
        for cls in self._classes:
            if cls.id == class_id:
                self.class_selected.emit(cls.id, cls.name, cls.color)
                break
    
    def _on_item_double_clicked(self, item: QListWidgetItem):
        """Edit class on double click."""
        self._edit_class(item)
    
    def _show_context_menu(self, pos):
        """Show context menu for class item."""
        item = self._list.itemAt(pos)
        if not item:
            return
        
        menu = QMenu(self)
        
        edit_action = menu.addAction("Edit")
        edit_action.triggered.connect(lambda: self._edit_class(item))
        
        color_action = menu.addAction("Change Color")
        color_action.triggered.connect(lambda: self._change_color(item))

        class_id = item.data(Qt.UserRole)
        schema_action = menu.addAction("Keypoint Schema...")
        schema_action.triggered.connect(lambda: self.keypoint_schema_requested.emit(class_id))
        attributes_action = menu.addAction("Attributes...")
        attributes_action.triggered.connect(lambda: self.attributes_requested.emit(class_id))

        menu.addSeparator()
        
        delete_action = menu.addAction("Delete")
        delete_action.triggered.connect(self._remove_class)
        
        menu.exec(self._list.mapToGlobal(pos))
    
    def _add_class(self):
        """Add a new class."""
        name, ok = QInputDialog.getText(self, "New Class", "Class name:")
        if ok and name:
            new_id = max((c.id for c in self._classes), default=-1) + 1
            cls = ClassDefinition(new_id, name)
            self._classes.append(cls)
            self._rebuild_list()
            self.class_added.emit(cls)
    
    def _remove_class(self):
        """Remove selected class."""
        item = self._list.currentItem()
        if not item:
            return
        
        class_id = item.data(Qt.UserRole)
        self._classes = [c for c in self._classes if c.id != class_id]
        self._rebuild_list()
        self.class_removed.emit(class_id)
    
    def _edit_class(self, item: QListWidgetItem):
        """Edit class name."""
        class_id = item.data(Qt.UserRole)
        
        for cls in self._classes:
            if cls.id == class_id:
                name, ok = QInputDialog.getText(
                    self, "Edit Class", "Class name:", text=cls.name
                )
                if ok and name:
                    cls.name = name
                    self._rebuild_list()
                    self.class_modified.emit(cls)
                break
    
    def _change_color(self, item: QListWidgetItem):
        """Change class color."""
        class_id = item.data(Qt.UserRole)
        
        for cls in self._classes:
            if cls.id == class_id:
                color = QColorDialog.getColor(QColor(cls.color), self)
                if color.isValid():
                    cls.color = color.name()
                    self._rebuild_list()
                    self.class_modified.emit(cls)
                break
    
    def _select_by_id(self, class_id: int):
        """Select a class by ID."""
        for i in range(self._list.count()):
            item = self._list.item(i)
            if item.data(Qt.UserRole) == class_id:
                self._list.setCurrentItem(item)
                break
    
    def select_by_hotkey(self, key: str) -> bool:
        """Select class by hotkey, return True if found."""
        for cls in self._classes:
            if cls.hotkey == key:
                self._current_class_id = cls.id
                self._select_by_id(cls.id)
                self.class_selected.emit(cls.id, cls.name, cls.color)
                return True
        return False
    
    def get_selected_class(self) -> Optional[ClassDefinition]:
        """Get the currently selected class, or None if no class is selected."""
        for cls in self._classes:
            if cls.id == self._current_class_id:
                return cls
        # Return first class as fallback
        if self._classes:
            return self._classes[0]
        return None
    
    def select_class_by_id(self, class_id: int):
        """Highlight a class by ID without emitting class_selected signal.
        
        Used for syncing the class panel when an annotation is selected,
        without triggering label reassignment feedback loops.
        """
        self._current_class_id = class_id
        # Block signals to prevent feedback loop
        self._list.blockSignals(True)
        self._select_by_id(class_id)
        self._list.blockSignals(False)
