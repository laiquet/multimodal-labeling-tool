"""
Find Similar Images / Near-Duplicates (Data menu).

Embeds the project's images (CLIP, or basic colour/layout features) in a
background thread, then lists the images most like the current one, or
groups of near-duplicates. Double-click an entry to open the image.
"""
from pathlib import Path

from PySide6.QtCore import QObject, QThread, Qt, Signal
from PySide6.QtWidgets import (
    QComboBox, QDialog, QDoubleSpinBox, QHBoxLayout, QLabel, QProgressBar, QPushButton, QTabWidget,
    QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget,
)

from ..io.embeddings import Embedder, clip_available, duplicate_groups, near_duplicates, similar


class _Worker(QObject):
    progress = Signal(int, int)
    finished = Signal(object, str)  # vectors (dict) or None, error message

    def __init__(self, embedder: Embedder, paths):
        super().__init__()
        self._embedder = embedder
        self._paths = paths
        self.cancelled = False

    def run(self):
        try:
            vectors = self._embedder.embed_paths(self._paths, progress=self._step)
            self._embedder.save_cache()
            self.finished.emit(vectors, "")
        except Exception as e:  # Model download/load errors end up here
            self.finished.emit(None, str(e))

    def _step(self, done, total):
        self.progress.emit(done, total)
        return not self.cancelled


class SimilarityDialog(QDialog):
    image_activated = Signal(int)      # Project image index
    tag_requested = Signal(list, str)  # Image indices, tag name

    def __init__(self, project, current_index: int, cache_dir: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Similar Images and Near-Duplicates")
        self.resize(720, 560)
        self._project = project
        self._current = current_index
        self._cache_dir = cache_dir
        self._vectors = None
        self._thread = None
        self._worker = None
        self._index = {img.path: i for i, img in enumerate(project.images)}

        layout = QVBoxLayout(self)
        top = QHBoxLayout()
        top.addWidget(QLabel("Features:"))
        self._backend = QComboBox()
        if clip_available():
            self._backend.addItem("CLIP (content; first use downloads ~340 MB)", "clip")
        self._backend.addItem("Basic (colours and layout, fast)", "basic")
        top.addWidget(self._backend, 1)
        self._compute_btn = QPushButton("Compute")
        self._compute_btn.clicked.connect(self._compute)
        top.addWidget(self._compute_btn)
        layout.addLayout(top)
        self._progress = QProgressBar()
        self._progress.hide()
        layout.addWidget(self._progress)
        self._status = QLabel("Compute the image features to start.")
        layout.addWidget(self._status)

        self._tabs = QTabWidget()
        self._similar_tree = self._tree(["Image", "Similarity"])
        self._tabs.addTab(self._similar_tree, "Similar to the Current Image")
        dup_page = QWidget()
        dup_layout = QVBoxLayout(dup_page)
        row = QHBoxLayout()
        row.addWidget(QLabel("Similarity at least:"))
        self._threshold = QDoubleSpinBox()
        self._threshold.setRange(0.5, 1.0)
        self._threshold.setSingleStep(0.01)
        self._threshold.setDecimals(3)
        self._threshold.setValue(0.95)
        self._threshold.valueChanged.connect(self._show_duplicates)
        row.addWidget(self._threshold)
        row.addStretch()
        self._tag_btn = QPushButton("Tag Duplicates...")
        self._tag_btn.setToolTip("Tag every image of a group except the first with 'duplicate'")
        self._tag_btn.clicked.connect(self._tag_duplicates)
        self._tag_btn.setEnabled(False)
        row.addWidget(self._tag_btn)
        dup_layout.addLayout(row)
        self._dup_tree = self._tree(["Group / image", "Labels"])
        dup_layout.addWidget(self._dup_tree)
        self._tabs.addTab(dup_page, "Near-Duplicates")
        layout.addWidget(self._tabs, 1)

        close = QPushButton("Close")
        close.clicked.connect(self.reject)
        bottom = QHBoxLayout()
        bottom.addStretch()
        bottom.addWidget(close)
        layout.addLayout(bottom)
        self._groups = []

    def _tree(self, headers):
        tree = QTreeWidget()
        tree.setHeaderLabels(headers)
        tree.setRootIsDecorated(True)
        tree.itemDoubleClicked.connect(self._activate)
        tree.setColumnWidth(0, 480)
        return tree

    def _activate(self, item, _column):
        index = item.data(0, Qt.UserRole)
        if index is not None:
            self.image_activated.emit(int(index))

    # -- computing -------------------------------------------------------------------
    def _compute(self):
        backend = self._backend.currentData()
        try:
            embedder = Embedder(backend, cache_file=str(Path(self._cache_dir) / f"embeddings_{backend}.npz"))
        except Exception as e:
            self._status.setText(str(e))
            return
        paths = [img.path for img in self._project.images]
        self._compute_btn.setEnabled(False)
        self._progress.setRange(0, len(paths))
        self._progress.show()
        self._status.setText("Computing image features...")
        self._thread = QThread(self)
        self._worker = _Worker(embedder, paths)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.progress.connect(lambda done, total: self._progress.setValue(done))
        self._worker.finished.connect(self._on_finished)
        self._thread.start()

    def _on_finished(self, vectors, error):
        self._thread.quit()
        self._thread.wait()
        self._thread = None
        self._progress.hide()
        self._compute_btn.setEnabled(True)
        if vectors is None:
            self._status.setText(f"Could not compute features: {error}")
            return
        self._vectors = vectors
        self._status.setText(f"{len(vectors)} image(s) compared.")
        self._show_similar()
        self._show_duplicates()

    def set_vectors(self, vectors):
        """For tests and callers that already have vectors."""
        self._on_vectors(vectors)

    def _on_vectors(self, vectors):
        self._vectors = vectors
        self._show_similar()
        self._show_duplicates()

    # -- results ----------------------------------------------------------------------
    def _name(self, path):
        index = self._index.get(path)
        return self._project.images[index].filename if index is not None else Path(path).name

    def _show_similar(self):
        self._similar_tree.clear()
        if not self._vectors or not (0 <= self._current < len(self._project.images)):
            return
        query = self._project.images[self._current].path
        for path, score in similar(self._vectors, query, k=50):
            item = QTreeWidgetItem([self._name(path), f"{score:.3f}"])
            item.setData(0, Qt.UserRole, self._index.get(path))
            self._similar_tree.addTopLevelItem(item)

    def _show_duplicates(self):
        self._dup_tree.clear()
        self._groups = []
        if not self._vectors:
            return
        pairs = near_duplicates(self._vectors, self._threshold.value())
        self._groups = duplicate_groups(pairs)
        for n, group in enumerate(self._groups, 1):
            top = QTreeWidgetItem([f"Group {n}: {len(group)} images", ""])
            for path in group:
                index = self._index.get(path)
                labels = len(self._project.images[index].labels) if index is not None else 0
                child = QTreeWidgetItem([self._name(path), str(labels)])
                child.setData(0, Qt.UserRole, index)
                top.addChild(child)
            top.setExpanded(n <= 20)
            self._dup_tree.addTopLevelItem(top)
        self._tag_btn.setEnabled(bool(self._groups))
        self._tabs.setTabText(1, f"Near-Duplicates ({len(self._groups)})")

    def duplicate_indices(self):
        """Indices of every image in a group except the first (most labelled kept)."""
        out = []
        for group in self._groups:
            indices = [self._index[p] for p in group if p in self._index]
            indices.sort(key=lambda i: -len(self._project.images[i].labels))
            out += indices[1:]
        return sorted(out)

    def _tag_duplicates(self):
        indices = self.duplicate_indices()
        if indices:
            self.tag_requested.emit(indices, "duplicate")
            self._status.setText(f"Tagged {len(indices)} image(s) 'duplicate'. Filter the Images list by the tag.")

    def reject(self):
        if self._worker is not None:
            self._worker.cancelled = True
        if self._thread is not None:
            self._thread.quit()
            self._thread.wait(5000)
        super().reject()
