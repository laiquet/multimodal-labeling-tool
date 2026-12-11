"""
QUndoStack that remembers which image each command was recorded on.

The command callbacks edit the *current* image, so undoing a change after
moving to another image would apply it to the wrong one. This stack records
the image for every entry; MainWindow's Undo/Redo actions first switch to that
image (see image_for_undo / image_for_redo) and then undo/redo.

Commands that are not tied to one image (e.g. deleting a class across the
project) set the attribute ``project_wide = True`` before they are pushed.
"""
from typing import Callable, Dict, Optional

from PySide6.QtGui import QUndoStack


class ImageUndoStack(QUndoStack):
    def __init__(self, current_image: Callable[[], object], parent=None):
        """current_image() returns the ImageEntry new commands belong to (or None)."""
        super().__init__(parent)
        self._current_image = current_image
        self._images: Dict[int, Optional[object]] = {}
        self._macro_depth = 0
        self._macro_image = None

    # -- recording --------------------------------------------------------
    def push(self, cmd):
        image = None if getattr(cmd, "project_wide", False) else self._current_image()
        if self._macro_depth:
            # Children of a macro don't get their own index; the macro takes the image
            if image is not None and self._macro_image is None:
                self._macro_image = image
            super().push(cmd)
            return
        index_before = self.index()
        super().push(cmd)
        if self.index() > index_before:  # Not merged into the previous command, not obsolete
            self._images[self.index() - 1] = image

    def beginMacro(self, text: str):
        if self._macro_depth == 0:
            self._macro_image = None  # Taken from the first image-bound command inside
        self._macro_depth += 1
        super().beginMacro(text)

    def endMacro(self):
        super().endMacro()
        self._macro_depth -= 1
        if self._macro_depth == 0:
            self._images[self.index() - 1] = self._macro_image
            self._macro_image = None

    def clear(self):
        super().clear()
        self._images.clear()
        self._macro_depth = 0
        self._macro_image = None

    # -- lookup -----------------------------------------------------------
    def image_for_undo(self):
        """Image the next undo applies to (None: project-wide or unknown)."""
        return self._images.get(self.index() - 1) if self.canUndo() else None

    def image_for_redo(self):
        return self._images.get(self.index()) if self.canRedo() else None
