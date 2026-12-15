"""
Images panel: every image in the project with its labelling status,
filters, sorting (incl. least-confident model output first) and progress.
"""
from typing import List, Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QListWidget, QListWidgetItem, QComboBox,
    QLineEdit, QProgressBar, QLabel,
)

from ..models import LabelStatus

STATUS_TODO, STATUS_PROPOSALS, STATUS_LABELLED, STATUS_REVIEWED = "todo", "proposals", "labelled", "reviewed"
STATUS_STYLE = {  # symbol, colour, description
    STATUS_TODO: ("○", "#9E9E9E", "To do"),
    STATUS_PROPOSALS: ("◐", "#F5A623", "Has unreviewed proposals"),
    STATUS_LABELLED: ("●", "#4A90E2", "Labelled"),
    STATUS_REVIEWED: ("✔", "#2EAD5B", "Reviewed"),
}

FILTERS = [
    ("All images", None),
    ("To do", lambda s: s == STATUS_TODO),
    ("Has proposals", lambda s: s == STATUS_PROPOSALS),
    ("Labelled, not reviewed", lambda s: s in (STATUS_LABELLED, STATUS_PROPOSALS)),
    ("Reviewed", lambda s: s == STATUS_REVIEWED),
    ("Not reviewed", lambda s: s != STATUS_REVIEWED),
]
SORT_FILE, SORT_UNCERTAIN = "file", "uncertain"


def image_status(image) -> str:
    if image.reviewed:
        return STATUS_REVIEWED
    if any(a.label_status == LabelStatus.PROPOSED for a in image.annotations):
        return STATUS_PROPOSALS
    if image.annotations:
        return STATUS_LABELLED
    return STATUS_TODO


def proposal_confidence(image) -> Optional[float]:
    """Mean model confidence of the image's unreviewed proposals (None if there are none)."""
    values = [a.confidence for a in image.annotations
              if a.label_status == LabelStatus.PROPOSED and a.confidence is not None]
    return sum(values) / len(values) if values else None


def uncertainty_order(images) -> List[int]:
    """
    Image indices, least confident model output first: the images where a
    reviewer's correction teaches the model most. Images without scored
    proposals keep their file order at the end.
    """
    scored = [(proposal_confidence(img), i) for i, img in enumerate(images)]
    with_conf = sorted((c, i) for c, i in scored if c is not None)
    return [i for _, i in with_conf] + [i for c, i in scored if c is None]


class ImagesPanel(QWidget):
    image_activated = Signal(int)  # Project image index
    review_requested = Signal()    # "Review N proposals" clicked

    def __init__(self, parent=None):
        super().__init__(parent)
        self._images = []
        self._current = -1
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)

        self._progress = QProgressBar()
        self._progress.setFormat("%v / %m reviewed")
        layout.addWidget(self._progress)
        self._counts = QLabel("")
        self._counts.setStyleSheet("color: #888; font-size: 11px;")
        self._counts.setWordWrap(True)
        self._counts.setToolTip("Labelled = images with accepted labels (what exports and training use).\n"
                                "Proposals from models only count once they are accepted.")
        layout.addWidget(self._counts)
        self._review_link = QLabel()
        self._review_link.setTextFormat(Qt.RichText)
        self._review_link.setStyleSheet("font-size: 11px;")
        self._review_link.setToolTip("Show the images with proposals, least confident first, and open the "
                                     "first.\nY accepts an image's proposals and moves on, N rejects them.")
        self._review_link.linkActivated.connect(lambda _link: self.review_requested.emit())
        self._review_link.hide()
        layout.addWidget(self._review_link)

        row = QHBoxLayout()
        self._filter = QComboBox()
        for name, _ in FILTERS:
            self._filter.addItem(name)
        self._filter.currentIndexChanged.connect(self._rebuild)
        row.addWidget(self._filter)
        self._sort = QComboBox()
        self._sort.addItem("File order", SORT_FILE)
        self._sort.addItem("Least confident first", SORT_UNCERTAIN)
        self._sort.setToolTip(
            "Least confident first: images whose model proposals have the lowest confidence\n"
            "come first, so reviewing them teaches the next model the most (active learning)."
        )
        self._sort.currentIndexChanged.connect(self._rebuild)
        row.addWidget(self._sort)
        layout.addLayout(row)

        self._tag_filter = QComboBox()
        self._tag_filter.setToolTip("Show only images with this tag")
        self._tag_filter.currentIndexChanged.connect(self._rebuild)
        layout.addWidget(self._tag_filter)
        self.set_tag_names([])
        self._me = ""
        self._assign_filter = QComboBox()
        self._assign_filter.setToolTip("Show only images assigned to someone (Review → Assign Images)")
        self._assign_filter.currentIndexChanged.connect(self._rebuild)
        layout.addWidget(self._assign_filter)
        self.set_assignees([])

        self._search = QLineEdit()
        self._search.setPlaceholderText("Filter by file name")
        self._search.setClearButtonEnabled(True)
        self._search.textChanged.connect(self._rebuild)
        layout.addWidget(self._search)

        self._list = QListWidget()
        self._list.itemActivated.connect(self._on_activated)
        self._list.itemClicked.connect(self._on_activated)
        layout.addWidget(self._list, 1)

        legend = "   ".join(f"{sym} {desc}" for sym, _, desc in STATUS_STYLE.values())
        legend_label = QLabel(legend)
        legend_label.setWordWrap(True)
        legend_label.setStyleSheet("color: #888; font-size: 10px;")
        layout.addWidget(legend_label)

    def set_images(self, images, current_index: int = -1):
        self._images = images or []
        self._current = current_index
        self._rebuild()

    def set_tag_names(self, names):
        """Tags offered in the tag filter (the project's tag list)."""
        current = self._tag_filter.currentData()
        self._tag_filter.blockSignals(True)
        self._tag_filter.clear()
        self._tag_filter.addItem("Any tags", None)
        self._tag_filter.addItem("No tags", "")
        for name in names:
            self._tag_filter.addItem(f"Tag: {name}", name)
        index = self._tag_filter.findData(current)
        self._tag_filter.setCurrentIndex(index if index >= 0 else 0)
        self._tag_filter.setVisible(bool(names))
        self._tag_filter.blockSignals(False)

    def set_assignees(self, names, me: str = ""):
        """Annotators offered in the assignment filter; `me` is the current annotator."""
        self._me = me
        current = self._assign_filter.currentData()
        self._assign_filter.blockSignals(True)
        self._assign_filter.clear()
        self._assign_filter.addItem("Anyone's images", None)
        if me:
            self._assign_filter.addItem(f"My images ({me})", me)
        self._assign_filter.addItem("Unassigned", "")
        for name in names:
            if name != me:
                self._assign_filter.addItem(f"Assigned to {name}", name)
        index = self._assign_filter.findData(current)
        self._assign_filter.setCurrentIndex(index if index >= 0 else 0)
        self._assign_filter.setVisible(bool(names))
        self._assign_filter.blockSignals(False)

    def set_current(self, index: int):
        self._current = index
        self._rebuild()

    def refresh(self):
        """Statuses changed (labels added, reviewed, ...)."""
        self._rebuild()

    def visible_indices(self) -> List[int]:
        return [self._list.item(r).data(Qt.UserRole) for r in range(self._list.count())]

    def _rebuild(self, *_):
        images = self._images
        statuses = [image_status(img) for img in images]

        reviewed = statuses.count(STATUS_REVIEWED)
        self._progress.setMaximum(max(1, len(images)))
        self._progress.setValue(reviewed)
        labelled = sum(1 for img in images if img.labels)
        proposals = statuses.count(STATUS_PROPOSALS)
        waiting = sum(1 for img in images for a in img.annotations if a.label_status == LabelStatus.PROPOSED)
        self._counts.setText(f"{len(images)} images · {labelled} labelled · {proposals} with proposals")
        if waiting:
            on = sum(1 for img in images if any(a.label_status == LabelStatus.PROPOSED for a in img.annotations))
            self._review_link.setText(f"<a href='review' style='color:#F5A623'>Review {waiting} proposal(s) "
                                      f"on {on} image(s) →</a>")
        self._review_link.setVisible(bool(waiting))

        order = uncertainty_order(images) if self._sort.currentData() == SORT_UNCERTAIN else range(len(images))
        accept = FILTERS[self._filter.currentIndex()][1]
        needle = self._search.text().strip().lower()
        tag = self._tag_filter.currentData()
        assignee = self._assign_filter.currentData()

        self._list.blockSignals(True)
        self._list.clear()
        current_row = -1
        for index in order:
            img, status = images[index], statuses[index]
            if accept and not accept(status):
                continue
            if needle and needle not in img.filename.lower():
                continue
            if tag is not None and (tag not in img.tags if tag else bool(img.tags)):
                continue
            if assignee is not None and getattr(img, "assigned_to", "") != assignee:
                continue
            symbol, color, desc = STATUS_STYLE[status]
            text = f"{symbol}  {index + 1}. {img.filename}"
            if img.tags:
                text += "   [" + ", ".join(img.tags) + "]"
            if getattr(img, "assigned_to", "") and img.assigned_to != self._me:
                text += f"   → {img.assigned_to}"
            conf = proposal_confidence(img)
            if conf is not None:
                text += f"   ({conf:.2f})"
            item = QListWidgetItem(text)
            item.setData(Qt.UserRole, index)
            item.setForeground(QColor(color))
            item.setToolTip(f"{desc} · {len(img.annotations)} shape(s)"
                            + (f" · assigned to {img.assigned_to}" if getattr(img, "assigned_to", "") else "")
                            + (f" · mean proposal confidence {conf:.2f}" if conf is not None else ""))
            if index == self._current:
                font = item.font()
                font.setBold(True)
                item.setFont(font)
                current_row = self._list.count()
            self._list.addItem(item)
        if current_row >= 0:
            self._list.setCurrentRow(current_row)
            self._list.scrollToItem(self._list.item(current_row))
        self._list.blockSignals(False)

    def _on_activated(self, item: QListWidgetItem):
        index = item.data(Qt.UserRole)
        if index is not None and index != self._current:
            self.image_activated.emit(index)
