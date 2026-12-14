"""
Image Tags panel: tick the tags that apply to the current image
(e.g. "blurry", "exclude", "night"). Alt+1..9 toggle the first nine tags.
"""
from typing import List

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QCheckBox, QPushButton, QLabel, QScrollArea, QInputDialog,
    QMenu,
)


class TagsPanel(QWidget):
    tags_changed = Signal(list)          # new tag list for the current image
    tag_added = Signal(str)              # new tag name for the project
    tag_removed = Signal(str)            # remove a tag from the project (and every image)
    tag_renamed = Signal(str, str)       # old, new

    def __init__(self, parent=None):
        super().__init__(parent)
        self._definitions: List[str] = []
        self._current: List[str] = []
        self._boxes = {}
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        self._hint = QLabel("No tags yet. Tags describe a whole image (e.g. blurry, exclude, night); "
                            "filter the Images panel by them or train an image classifier on them.")
        self._hint.setWordWrap(True)
        self._hint.setStyleSheet("color: gray;")
        layout.addWidget(self._hint)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        self._inner = QWidget()
        self._list = QVBoxLayout(self._inner)
        self._list.addStretch()
        scroll.setWidget(self._inner)
        layout.addWidget(scroll, 1)
        row = QHBoxLayout()
        add = QPushButton("New Tag...")
        add.clicked.connect(self._ask_new_tag)
        row.addWidget(add)
        row.addStretch()
        layout.addLayout(row)
        self.setEnabled(False)

    def set_definitions(self, names: List[str]):
        self._definitions = list(names)
        self._rebuild()

    def set_image_tags(self, tags, enabled: bool = True):
        self._current = list(tags or [])
        self.setEnabled(enabled)
        for name, box in self._boxes.items():
            box.blockSignals(True)
            box.setChecked(name in self._current)
            box.blockSignals(False)

    def toggle_index(self, index: int):
        """Hotkey: toggle the index-th tag (0-based)."""
        if self.isEnabled() and 0 <= index < len(self._definitions):
            box = self._boxes[self._definitions[index]]
            box.setChecked(not box.isChecked())

    def _rebuild(self):
        for box in self._boxes.values():
            box.deleteLater()
        self._boxes = {}
        for i, name in enumerate(self._definitions):
            text = f"{name}   (Alt+{i + 1})" if i < 9 else name
            box = QCheckBox(text)
            box.setChecked(name in self._current)
            box.toggled.connect(lambda on, n=name: self._on_toggled(n, on))
            box.setContextMenuPolicy(box.contextMenuPolicy().CustomContextMenu)
            box.customContextMenuRequested.connect(lambda pos, n=name, b=box: self._tag_menu(n, b, pos))
            self._list.insertWidget(self._list.count() - 1, box)
            self._boxes[name] = box
        self._hint.setVisible(not self._definitions)

    def _on_toggled(self, name: str, on: bool):
        tags = [t for t in self._current if t != name]
        if on:
            tags.append(name)
        tags.sort(key=lambda t: self._definitions.index(t) if t in self._definitions else len(self._definitions))
        self._current = tags
        self.tags_changed.emit(tags)

    def _ask_new_tag(self):
        name, ok = QInputDialog.getText(self, "New Tag", "Tag name:")
        name = name.strip()
        if ok and name and name not in self._definitions:
            self.tag_added.emit(name)

    def _tag_menu(self, name: str, box, pos):
        menu = QMenu(self)
        rename = menu.addAction("Rename...")
        remove = menu.addAction("Remove from Project...")
        chosen = menu.exec(box.mapToGlobal(pos))
        if chosen is rename:
            new, ok = QInputDialog.getText(self, "Rename Tag", "New name:", text=name)
            new = new.strip()
            if ok and new and new != name and new not in self._definitions:
                self.tag_renamed.emit(name, new)
        elif chosen is remove:
            self.tag_removed.emit(name)
