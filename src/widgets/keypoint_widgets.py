"""
Keypoint widgets:

- KeypointSchemaDialog: define a class's keypoints (names, order, mirror
  partners for left/right, skeleton lines)
- KeypointPanel: the selected instance's keypoints with their visibility
- PoseExportDialog: export options and the problems found before exporting
"""
from typing import Dict, List, Optional, Tuple

from PySide6.QtCore import Qt, Signal, QTimer
from PySide6.QtGui import QColor, QIcon, QPixmap, QBrush, QPen, QPainter, QPainterPath, QPainterPathStroker
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QGroupBox, QHBoxLayout,
    QHeaderView, QLabel, QListWidget, QMenu, QMessageBox, QPushButton, QRadioButton,
    QTableWidget, QTableWidgetItem, QToolButton, QVBoxLayout, QWidget,
    QGraphicsView, QGraphicsScene, QGraphicsItem, QGraphicsEllipseItem, QGraphicsLineItem,
    QGraphicsRectItem, QGraphicsSimpleTextItem,
)

from ..models import KeypointSchema, VISIBLE, OCCLUDED, NOT_LABELED
from ..models.keypoints import COCO_PERSON, auto_flip_idx, keypoint_color, normalize_layout

VISIBILITY_CHOICES = [(VISIBLE, "Visible"), (OCCLUDED, "Occluded"), (NOT_LABELED, "Not labeled")]


def _swatch(color: str, size: int = 12) -> QIcon:
    pixmap = QPixmap(size, size)
    pixmap.fill(QColor(color))
    return QIcon(pixmap)


# Schema editor ------------------------------------------------------------------

class KeypointSchemaDialog(QDialog):
    """
    Edit the keypoints of one class. Rows remember which existing keypoint
    they came from, so renaming / reordering / removing keypoints updates the
    class's existing instances instead of scrambling them (see mapping()).
    """

    def __init__(self, class_name: str, schema: Optional[KeypointSchema],
                 other_schemas: Dict[str, KeypointSchema], instance_count: int = 0, parent=None,
                 example=None):
        """
        example: (image path, KeypointAnnotation) of this class to plot the
        keypoints on while drawing the skeleton; None = keypoints in a circle.
        """
        super().__init__(parent)
        self.setWindowTitle(f"Keypoint Schema - {class_name}")
        self.resize(1180, 720)
        self._instance_count = instance_count
        self._had_schema = schema is not None
        self.removed = False

        names = list(schema.names) if schema else []
        self._old_names = list(names)
        # Per keypoint: name, index it had before, plot position, template position, placed on purpose?
        template = schema.layout if schema and schema.has_template else [None] * len(names)
        self._rows: List[dict] = [{"name": n, "orig": i, "pos": None, "tpl": template[i], "placed": False}
                                  for i, n in enumerate(names)]
        self._partner: List[Optional[int]] = [None] * len(names)
        if schema and schema.flip_idx:
            for i, j in enumerate(schema.flip_idx):
                if j != i:
                    self._partner[i] = j
        self._edges: List[Tuple[int, int]] = [tuple(e) for e in schema.skeleton] if schema else []

        outer = QHBoxLayout(self)
        left = QWidget()
        layout = QVBoxLayout(left)
        layout.setContentsMargins(0, 0, 0, 0)
        intro = QLabel(
            f"Keypoints of <b>{class_name}</b>, in the order they are placed and exported. "
            "Mirror partners are left/right twins (left_eye ↔ right_eye); YOLO uses them to flip "
            "images during training.")
        intro.setWordWrap(True)
        layout.addWidget(intro)
        if instance_count:
            note = QLabel(f"{instance_count} existing instance(s) are updated: renamed and moved keypoints "
                          "keep their positions, removed ones are deleted, new ones start as not labeled.")
            note.setWordWrap(True)
            note.setStyleSheet("color: #d08a00;")
            layout.addWidget(note)

        presets = QHBoxLayout()
        coco = QPushButton("COCO Person (17)")
        coco.setToolTip("The standard COCO human pose keypoints with skeleton and left/right pairs")
        coco.clicked.connect(lambda: self._load(COCO_PERSON))
        presets.addWidget(coco)
        copy_btn = QToolButton()
        copy_btn.setText("Copy from Class")
        copy_btn.setPopupMode(QToolButton.InstantPopup)
        copy_menu = QMenu(copy_btn)
        for other, other_schema in other_schemas.items():
            copy_menu.addAction(f"{other} ({other_schema.num_keypoints})",
                                lambda s=other_schema: self._load(s))
        copy_btn.setMenu(copy_menu)
        copy_btn.setEnabled(bool(other_schemas))
        presets.addWidget(copy_btn)
        presets.addStretch()
        layout.addLayout(presets)

        # Keypoints table
        self._table = QTableWidget(0, 3)
        self._table.setHorizontalHeaderLabels(["#", "Keypoint name", "Mirror partner"])
        self._table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self._table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self._table.verticalHeader().setVisible(False)
        self._table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self._table.setSelectionMode(QAbstractItemView.SingleSelection)
        self._table.itemChanged.connect(self._on_item_changed)
        layout.addWidget(self._table, 2)

        row_buttons = QHBoxLayout()
        for text, slot in (("Add", self._add), ("Remove", self._remove), ("Move Up", lambda: self._move(-1)),
                           ("Move Down", lambda: self._move(1)), ("Pair Left/Right by Name", self._auto_pairs)):
            btn = QPushButton(text)
            btn.clicked.connect(slot)
            row_buttons.addWidget(btn)
        layout.addLayout(row_buttons)

        self._symmetric = QCheckBox("No left/right keypoints: mirroring an image needs no swaps")
        self._symmetric.setToolTip("Lets YOLO flip images during training even though no pairs are defined")
        self._symmetric.setChecked(bool(schema and schema.flip_idx and not any(p is not None for p in self._partner)))
        layout.addWidget(self._symmetric)

        layout.addWidget(QLabel("Skeleton lines:"))
        self._edge_list = QListWidget()
        self._edge_list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self._edge_list.setMaximumHeight(130)
        layout.addWidget(self._edge_list)

        # Skeleton plot: the keypoints on an example object; click two to connect them
        skeleton = QGroupBox("Skeleton")
        sk_layout = QVBoxLayout(skeleton)
        self._sk_hint = QLabel()
        self._sk_hint.setWordWrap(True)
        sk_layout.addWidget(self._sk_hint)
        self._canvas = SkeletonCanvas(self)
        self._canvas.load_example(example)
        sk_layout.addWidget(self._canvas, 1)
        sk_buttons = QHBoxLayout()
        chain = QPushButton("Chain in Order")
        chain.setToolTip("Connect 1-2, 2-3, ... (e.g. a spine or fin outline)")
        chain.clicked.connect(self._chain)
        sk_buttons.addWidget(chain)
        remove_edge = QPushButton("Remove Selected Lines")
        remove_edge.setToolTip("Remove the lines selected in the list on the left")
        remove_edge.clicked.connect(self._remove_edges)
        sk_buttons.addWidget(remove_edge)
        clear = QPushButton("Clear All Lines")
        clear.clicked.connect(self._clear_edges)
        sk_buttons.addWidget(clear)
        circle = QPushButton("Arrange in Circle")
        circle.setToolTip("Put every keypoint back on a circle (positions here are only for drawing the skeleton)")
        circle.clicked.connect(self._arrange_circle)
        sk_buttons.addWidget(circle)
        sk_buttons.addStretch()
        sk_layout.addLayout(sk_buttons)
        self._use_template = QCheckBox("Use this layout as the skeleton template: with the Keypoints tool, "
                                       "dragging a box drops all keypoints into it")
        self._use_template.setChecked(True)
        sk_layout.addWidget(self._use_template)
        self._template_note = QLabel()
        self._template_note.setWordWrap(True)
        sk_layout.addWidget(self._template_note)

        outer.addWidget(left, 5)
        right = QVBoxLayout()
        right.addWidget(skeleton, 1)
        outer.addLayout(right, 6)
        self._pending: Optional[int] = None  # First keypoint clicked on the plot

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self._remove_schema_btn = buttons.addButton("Remove Keypoints from Class", QDialogButtonBox.DestructiveRole)
        self._remove_schema_btn.setEnabled(self._had_schema and instance_count == 0)
        self._remove_schema_btn.setToolTip("Only possible while the class has no keypoint instances")
        self._remove_schema_btn.clicked.connect(self._remove_schema)
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        right.addWidget(buttons)

        if not self._rows:
            for _ in range(2):
                self._add()
        self._rebuild()

    # State changes -------------------------------------------------------------

    def _load(self, schema: KeypointSchema):
        """Replace the list with a preset; existing keypoints with the same name keep their data."""
        old = {r["name"].lower(): r for r in self._rows}
        rows = []
        for i, n in enumerate(schema.names):
            prev = old.get(n.lower(), {})
            if schema.has_template:  # The preset's own layout
                rows.append({"name": n, "orig": prev.get("orig"), "pos": None,
                             "tpl": schema.layout[i], "placed": False})
            else:
                rows.append({"name": n, "orig": prev.get("orig"), "pos": prev.get("pos"),
                             "tpl": prev.get("tpl"), "placed": prev.get("placed", False)})
        self._rows = rows
        self._pending = None
        if schema.has_template:
            self._canvas.forget_example_positions()
        self._partner = [None] * len(self._rows)
        for i, j in enumerate(schema.flip_idx):
            if j != i:
                self._partner[i] = j
        self._edges = [tuple(e) for e in schema.skeleton]
        self._symmetric.setChecked(bool(schema.flip_idx) and not any(p is not None for p in self._partner))
        self._rebuild()

    def _current(self) -> int:
        return self._table.currentRow()

    def _add(self):
        names = {r["name"].lower() for r in self._rows}
        n = len(self._rows) + 1
        while f"point_{n}" in names:
            n += 1
        self._rows.append({"name": f"point_{n}", "orig": None, "pos": None, "tpl": None, "placed": False})
        self._partner.append(None)
        self._rebuild()
        self._table.setCurrentCell(len(self._rows) - 1, 1)
        self._table.editItem(self._table.item(len(self._rows) - 1, 1))

    def _remove(self):
        i = self._current()
        if i < 0:
            return
        del self._rows[i]
        self._pending = None
        self._partner.pop(i)
        # Its twin loses the partner; later rows shift up by one
        self._partner = [None if p == i else (p - 1 if p is not None and p > i else p) for p in self._partner]
        self._edges = [(a - (a > i), b - (b > i)) for a, b in self._edges if i not in (a, b)]
        self._rebuild()
        self._table.setCurrentCell(min(i, len(self._rows) - 1), 1)

    def _move(self, delta: int):
        i = self._current()
        j = i + delta
        if i < 0 or not (0 <= j < len(self._rows)):
            return
        perm = {i: j, j: i}
        swap = lambda k: perm.get(k, k)
        self._rows[i], self._rows[j] = self._rows[j], self._rows[i]
        if self._pending in (i, j):
            self._pending = swap(self._pending)
        self._partner[i], self._partner[j] = self._partner[j], self._partner[i]
        self._partner = [None if p is None else swap(p) for p in self._partner]
        self._edges = [(swap(a), swap(b)) for a, b in self._edges]
        self._rebuild()
        self._table.setCurrentCell(j, 1)

    def _set_partner(self, i: int, j: Optional[int]):
        for k in (i, j):
            if k is not None and self._partner[k] is not None:
                self._partner[self._partner[k]] = None
                self._partner[k] = None
        if j is not None and j != i:
            self._partner[i] = j
            self._partner[j] = i
        # Called from a partner combo's signal: rebuilding replaces that combo, so wait until it returns
        QTimer.singleShot(0, self._rebuild)

    def _auto_pairs(self):
        flip = auto_flip_idx([r["name"] for r in self._rows])
        found = sum(1 for i, j in enumerate(flip) if j != i) // 2
        self._partner = [j if j != i else None for i, j in enumerate(flip)]
        self._rebuild()
        QMessageBox.information(self, "Mirror Partners",
                                f"Paired {found} left/right keypoint pair(s) by name." if found else
                                "No names differ only by left/right (or l/r).")

    def _on_item_changed(self, item: QTableWidgetItem):
        if item.column() == 1 and 0 <= item.row() < len(self._rows):
            self._rows[item.row()]["name"] = item.text().strip()
            self._refresh_names()

    def toggle_edge(self, a: int, b: int):
        """Connect two keypoints, or disconnect them if they already are."""
        if a == b or not (0 <= a < len(self._rows) and 0 <= b < len(self._rows)):
            return
        existing = [e for e in self._edges if set(e) == {a, b}]
        if existing:
            self._edges.remove(existing[0])
        else:
            self._edges.append((a, b))
        self._refresh_names()

    def node_clicked(self, index: int):
        """Plot click: the first keypoint waits, the second one connects to it (click it again to cancel)."""
        if self._pending is None:
            self._pending = index
        elif self._pending == index:
            self._pending = None
        else:
            a, self._pending = self._pending, None
            self.toggle_edge(a, index)
            return
        self._table.setCurrentCell(index, 1)
        self._refresh_names()

    def edge_clicked(self, a: int, b: int):
        self._pending = None
        self.toggle_edge(a, b)

    def _clear_edges(self):
        self._edges = []
        self._pending = None
        self._refresh_names()

    def _arrange_circle(self):
        for row in self._rows:
            row.update(pos=None, tpl=None, placed=False)
        self._canvas.forget_example_positions()
        self._refresh_names()
        self._canvas.fit()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape and self._pending is not None:
            self._pending = None  # Cancel the half-made line, not the dialog
            self._refresh_names()
            return
        super().keyPressEvent(event)

    def _remove_edges(self):
        rows = sorted({self._edge_list.row(i) for i in self._edge_list.selectedItems()}, reverse=True)
        for r in rows:
            del self._edges[r]
        self._refresh_names()

    def _chain(self):
        for i in range(len(self._rows) - 1):
            if (i, i + 1) not in self._edges and (i + 1, i) not in self._edges:
                self._edges.append((i, i + 1))
        self._refresh_names()

    # View --------------------------------------------------------------------

    def _rebuild(self):
        self._table.blockSignals(True)
        self._table.setRowCount(len(self._rows))
        for i, row in enumerate(self._rows):
            num = QTableWidgetItem(str(i + 1))
            num.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            num.setIcon(_swatch(keypoint_color(i)))
            self._table.setItem(i, 0, num)
            name = QTableWidgetItem(row["name"])
            if row["orig"] is None and self._had_schema:
                name.setToolTip("New keypoint")
            self._table.setItem(i, 1, name)
        self._table.blockSignals(False)
        self._table.resizeColumnToContents(0)
        self._refresh_names()

    def _refresh_names(self):
        names = [f"{i + 1} {r['name']}" for i, r in enumerate(self._rows)]
        for i in range(len(self._rows)):
            # Reuse the row's combo: replaced widgets linger on screen until Qt deletes them
            combo = self._table.cellWidget(i, 2)
            if not isinstance(combo, QComboBox):
                combo = QComboBox()
                combo.activated.connect(lambda _=0, i=i, c=combo: self._set_partner(i, c.currentData()))
                self._table.setCellWidget(i, 2, combo)
            combo.blockSignals(True)
            combo.clear()
            combo.addItem("-", None)
            for j, n in enumerate(names):
                if j != i:
                    combo.addItem(n, j)
            index = combo.findData(self._partner[i]) if self._partner[i] is not None else 0
            combo.setCurrentIndex(max(0, index))
            combo.blockSignals(False)
        self._edge_list.clear()
        for a, b in self._edges:
            self._edge_list.addItem(f"{names[a]}  ↔  {names[b]}")
        self._symmetric.setEnabled(not any(p is not None for p in self._partner))

        if self._pending is not None:
            self._sk_hint.setText(f"Now click the keypoint to connect <b>{names[self._pending]}</b> to "
                                  "(click it again or press Esc to cancel).")
        else:
            where = ("on the example object" if self._canvas.has_example
                     else "(label one object of this class first to see them on its image)")
            self._sk_hint.setText(f"Keypoints {where}. <b>Click two keypoints</b> to connect them; click a "
                                  "line to remove it. Drag keypoints to arrange them (only here: the labels "
                                  "don't change).")
        self._canvas.rebuild()
        self._update_template_note()

    def template_complete(self) -> bool:
        return bool(self._rows) and all(r.get("placed") for r in self._rows)

    def _update_template_note(self):
        missing = [f"{i + 1} {r['name']}" for i, r in enumerate(self._rows) if not r.get("placed")]
        complete = not missing
        self._use_template.setEnabled(complete)
        if complete:
            self._template_note.setStyleSheet("color: #3fae5a;")
            self._template_note.setText("Template ready: this is how the skeleton is dropped into a box you "
                                        "drag around an object (drag right-to-left for one facing the other way).")
        else:
            self._template_note.setStyleSheet("color: #d08a00;")
            shown = ", ".join(missing[:6]) + (" ..." if len(missing) > 6 else "")
            self._template_note.setText(f"No template yet: drag these keypoints to where they belong on the object "
                                        f"- {shown}. (Points from a labelled example count as placed.)")

    # Result --------------------------------------------------------------------

    def schema(self) -> KeypointSchema:
        names = [r["name"].strip() for r in self._rows]
        if any(p is not None for p in self._partner):
            flip = [p if p is not None else i for i, p in enumerate(self._partner)]
        elif self._symmetric.isChecked():
            flip = list(range(len(names)))
        else:
            flip = []
        layout = []
        if self.template_complete() and self._use_template.isChecked():
            layout = normalize_layout([r["pos"] for r in self._rows])
        return KeypointSchema(names=names, skeleton=list(self._edges), flip_idx=flip, layout=layout)

    def mapping(self) -> List[Optional[int]]:
        """For each new keypoint, the index it had before (None = new)."""
        return [r["orig"] for r in self._rows]

    def _accept(self):
        errors = self.schema().validate()
        if errors:
            QMessageBox.warning(self, "Keypoint Schema", "\n".join(errors))
            return
        removed = self.removed_keypoints()
        if self._instance_count and removed:
            reply = QMessageBox.question(
                self, "Keypoint Schema",
                f"{len(removed)} keypoint(s) ({', '.join(removed)}) will be deleted from the class's "
                f"{self._instance_count} instance(s). Continue? (Ctrl+Z undoes it)",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if reply != QMessageBox.Yes:
                return
        self.accept()

    def removed_keypoints(self) -> List[str]:
        """Names of keypoints the class had that no row keeps."""
        kept = {r["orig"] for r in self._rows if r["orig"] is not None}
        return [n for i, n in enumerate(self._old_names) if i not in kept]

    def _remove_schema(self):
        self.removed = True
        self.accept()


class _Node(QGraphicsEllipseItem):
    """A keypoint on the skeleton plot: drag to move, click to connect."""

    R = 7.0

    def __init__(self, canvas: "SkeletonCanvas", index: int, label: str, pending: bool):
        r = self.R + (2 if pending else 0)
        super().__init__(-r, -r, 2 * r, 2 * r)
        self._canvas = canvas
        self.index = index
        self._press = None
        self.setFlag(QGraphicsItem.ItemIsMovable, True)
        self.setFlag(QGraphicsItem.ItemIgnoresTransformations, True)
        self.setFlag(QGraphicsItem.ItemSendsGeometryChanges, True)
        self.setZValue(10)
        self.setCursor(Qt.PointingHandCursor)
        self.setBrush(QBrush(QColor(keypoint_color(index))))
        self.setPen(QPen(QColor("#FFD700") if pending else QColor(0, 0, 0), 3 if pending else 1.5))
        text = QGraphicsSimpleTextItem(label, self)
        text.setBrush(QBrush(QColor("white")))
        text.setPos(r + 3, -r - 2)
        tag = QGraphicsRectItem(text.boundingRect().adjusted(-3, -1, 3, 1), self)
        tag.setPos(text.pos())
        tag.setBrush(QBrush(QColor(20, 20, 20, 200)))
        tag.setPen(QPen(Qt.NoPen))
        tag.setZValue(-1)
        for item in (text, tag):
            item.setAcceptedMouseButtons(Qt.NoButton)

    def itemChange(self, change, value):
        if change == QGraphicsItem.ItemPositionHasChanged:
            self._canvas.node_moved(self.index, value)
        return super().itemChange(change, value)

    def mousePressEvent(self, event):
        self._press = event.screenPos()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        super().mouseReleaseEvent(event)
        if event.button() == Qt.LeftButton and self._press is not None:
            moved = event.screenPos() - self._press
            if abs(moved.x()) + abs(moved.y()) < 4:  # A click, not a drag
                # Rebuilding the plot deletes this item: do it after the event
                QTimer.singleShot(0, lambda i=self.index: self._canvas.dialog.node_clicked(i))
        self._press = None


class _Edge(QGraphicsLineItem):
    """A skeleton line; easy to click at any zoom."""

    def __init__(self, a: int, b: int):
        super().__init__()
        self.a, self.b = a, b
        self.setZValue(5)
        self.setAcceptHoverEvents(True)
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip("Click to remove this line")
        self._style(False)

    def _style(self, hovered: bool):
        pen = QPen(QColor("#ff5555") if hovered else QColor(255, 255, 255, 230), 4 if hovered else 2.5)
        pen.setCosmetic(True)
        self.setPen(pen)

    def shape(self):
        views = self.scene().views() if self.scene() else []
        scale = views[0].transform().m11() if views else 1.0
        path = QPainterPath()
        path.moveTo(self.line().p1())
        path.lineTo(self.line().p2())
        stroker = QPainterPathStroker()
        stroker.setWidth(10 / max(scale, 1e-6))
        return stroker.createStroke(path)

    def hoverEnterEvent(self, event):
        self._style(True)

    def hoverLeaveEvent(self, event):
        self._style(False)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self.scene() is not None:
            dialog = self.scene().views()[0].dialog
            QTimer.singleShot(0, lambda a=self.a, b=self.b: dialog.edge_clicked(a, b))


class SkeletonCanvas(QGraphicsView):
    """
    Plot of a class's keypoints for drawing the skeleton: on a labelled example
    object (its image cropped around it) when there is one, else on a circle.
    Positions are only for this plot; the labels never change here.
    """

    CROP_MAX = 640  # px: the example crop is scaled to fit this

    def __init__(self, dialog: "KeypointSchemaDialog"):
        super().__init__()
        self.dialog = dialog
        self.setScene(QGraphicsScene(self))
        self.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        self.setMinimumSize(380, 320)
        self.setBackgroundBrush(QColor("#2D2D2D"))
        self.setDragMode(QGraphicsView.NoDrag)
        self._pixmap: Optional[QPixmap] = None
        self._example_points: Dict[int, Tuple[float, float]] = {}  # Original keypoint index -> crop position
        self._edges: List[_Edge] = []
        self._fitted = False
        self._building = False
        self._example_box = (0.0, 0.0, 0.0, 0.0)

    @property
    def has_example(self) -> bool:
        return self._pixmap is not None

    def load_example(self, example):
        """example: (image path, KeypointAnnotation) or None."""
        self._pixmap, self._example_points = None, {}
        if not example:
            return
        path, ann = example
        from ..canvas.canvas_scene import load_oriented_pixmap
        image = load_oriented_pixmap(path)
        if image.isNull():
            return
        xs = [ann.x, ann.x + ann.width] + [k.x for k in ann.keypoints if k.labeled]
        ys = [ann.y, ann.y + ann.height] + [k.y for k in ann.keypoints if k.labeled]
        margin = 0.12 * max(max(xs) - min(xs), max(ys) - min(ys), 20)
        x0, y0 = max(0, int(min(xs) - margin)), max(0, int(min(ys) - margin))
        x1, y1 = min(image.width(), int(max(xs) + margin)), min(image.height(), int(max(ys) + margin))
        if x1 - x0 < 2 or y1 - y0 < 2:
            return
        scale = min(self.CROP_MAX / (x1 - x0), self.CROP_MAX / (y1 - y0), 8.0)
        self._pixmap = image.copy(x0, y0, x1 - x0, y1 - y0).scaled(
            round((x1 - x0) * scale), round((y1 - y0) * scale), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self._example_points = {i: ((k.x - x0) * scale, (k.y - y0) * scale)
                                for i, k in enumerate(ann.keypoints) if k.labeled}
        self._example_box = ((ann.x - x0) * scale, (ann.y - y0) * scale, ann.width * scale, ann.height * scale)

    def forget_example_positions(self):
        self._example_points = {}

    def _template_frame(self):
        """Map a saved template position onto the plot: into the example's box, else at 400 px size."""
        templates = [r["tpl"] for r in self.dialog._rows if r.get("tpl") is not None]
        if not templates:
            return None
        if self._pixmap is not None:
            bx, by, bw, bh = self._example_box
            xs, ys = [t[0] for t in templates], [t[1] for t in templates]
            x0, y0 = min(xs), min(ys)
            sx, sy = (max(xs) - x0) or 1.0, (max(ys) - y0) or 1.0
            return lambda t: (bx + (t[0] - x0) / sx * bw, by + (t[1] - y0) / sy * bh)
        return lambda t: (40 + t[0] * 400, 40 + t[1] * 400)

    def _positions(self) -> List[Tuple[float, float]]:
        """
        Where each keypoint is drawn: dragged here > the example object > the
        saved template > beside the image / on a circle. All but the last count
        as placed (they make a template).
        """
        import math
        rows = self.dialog._rows
        frame = self._template_frame()
        result, loose = [], []
        for i, row in enumerate(rows):
            if row.get("pos") is None:
                if row["orig"] in self._example_points:
                    row.update(pos=self._example_points[row["orig"]], placed=True)
                elif row.get("tpl") is not None and frame is not None:
                    row.update(pos=frame(row["tpl"]), placed=True)
            result.append(row.get("pos"))
            if row.get("pos") is None:
                loose.append(i)
        if self._pixmap is not None:
            # Keypoints the example doesn't have: in a column right of the image
            x = self._pixmap.width() + 70
            for n, i in enumerate(loose):
                result[i] = rows[i]["pos"] = (x, 30 + n * 34)
        else:
            k = max(len(rows), 1)
            for i in loose:
                angle = 2 * math.pi * i / k - math.pi / 2
                result[i] = rows[i]["pos"] = (220 + 180 * math.cos(angle), 220 + 180 * math.sin(angle))
        return result

    def rebuild(self):
        self._building = True
        try:
            self._rebuild()
        finally:
            self._building = False

    def _rebuild(self):
        scene = self.scene()
        scene.clear()
        self._edges = []
        if self._pixmap is not None:
            scene.addPixmap(self._pixmap).setZValue(-10)
        positions = self._positions()
        for a, b in self.dialog._edges:
            if a < len(positions) and b < len(positions):
                edge = _Edge(a, b)
                edge.setLine(*positions[a], *positions[b])
                scene.addItem(edge)
                self._edges.append(edge)
        for i, row in enumerate(self.dialog._rows):
            node = _Node(self, i, f"{i + 1} {row['name']}", i == self.dialog._pending)
            node.setPos(*positions[i])
            scene.addItem(node)
        if not self._fitted and self.isVisible():
            self.fit()

    def node_moved(self, index: int, pos):
        rows = self.dialog._rows
        if index < len(rows):
            rows[index]["pos"] = (pos.x(), pos.y())
            if not self._building and not rows[index].get("placed"):
                rows[index]["placed"] = True  # Dragged into place by the user
                self.dialog._update_template_note()
        for edge in self._edges:
            if index in (edge.a, edge.b):
                pa, pb = rows[edge.a]["pos"], rows[edge.b]["pos"]
                edge.setLine(*pa, *pb)

    def fit(self):
        rect = self.scene().itemsBoundingRect().adjusted(-40, -30, 140, 30)
        if not rect.isEmpty():
            self.fitInView(rect, Qt.KeepAspectRatio)
            self._fitted = True

    def showEvent(self, event):
        super().showEvent(event)
        self.fit()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.fit()


# Panel ------------------------------------------------------------------------

class KeypointPanel(QWidget):
    """The selected keypoint instance: every keypoint, its position and visibility."""

    visibility_changed = Signal(str, int, int)  # annotation id, keypoint index, visibility
    place_requested = Signal(int)  # keypoint index to (re)place with the Keypoints tool
    clear_requested = Signal(str, int)  # annotation id, keypoint index
    fit_box_requested = Signal(str)  # annotation id
    mirror_requested = Signal(str)  # annotation id
    edit_schema_requested = Signal()
    keypoint_selected = Signal(str, int)  # annotation id, keypoint index

    def __init__(self, parent=None):
        super().__init__(parent)
        self._ann = None
        self._schema = None
        self._next = -1

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        self._header = QLabel()
        self._header.setWordWrap(True)
        layout.addWidget(self._header)

        self._table = QTableWidget(0, 4)
        self._table.setHorizontalHeaderLabels(["Keypoint", "Visibility", "x", "y"])
        self._table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self._table.verticalHeader().setVisible(False)
        self._table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self._table.setSelectionMode(QAbstractItemView.SingleSelection)
        self._table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self._table.cellDoubleClicked.connect(lambda r, c: self.place_requested.emit(r))
        self._table.currentCellChanged.connect(self._on_current_changed)
        layout.addWidget(self._table, 1)

        row1 = QHBoxLayout()
        self._place_btn = QPushButton("Place / Move")
        self._place_btn.setToolTip("Place the selected keypoint with the next click (Keypoints tool). "
                                   "Double-clicking a row does the same.")
        self._place_btn.clicked.connect(lambda: self._emit_for_row(lambda r: self.place_requested.emit(r)))
        row1.addWidget(self._place_btn)
        self._clear_btn = QPushButton("Delete Point")
        self._clear_btn.setToolTip("Mark the selected keypoint as not labeled")
        self._clear_btn.clicked.connect(lambda: self._emit_for_row(
            lambda r: self.clear_requested.emit(self._ann.id, r)))
        row1.addWidget(self._clear_btn)
        layout.addLayout(row1)
        row2 = QHBoxLayout()
        self._fit_btn = QPushButton("Fit Box to Points")
        self._fit_btn.clicked.connect(lambda: self._ann and self.fit_box_requested.emit(self._ann.id))
        row2.addWidget(self._fit_btn)
        self._mirror_btn = QPushButton("Mirror")
        self._mirror_btn.setToolTip("Flip the keypoints left-right inside the box (for an object facing the "
                                    "other way); left/right keypoints swap")
        self._mirror_btn.clicked.connect(lambda: self._ann and self.mirror_requested.emit(self._ann.id))
        row2.addWidget(self._mirror_btn)
        schema_btn = QPushButton("Edit Schema...")
        schema_btn.clicked.connect(self.edit_schema_requested)
        row2.addWidget(schema_btn)
        layout.addLayout(row2)

        hint = QLabel("Keypoints tool (K): drag a box to drop the class's skeleton template (right-to-left = "
                      "mirrored), or click = visible, Shift+click = occluded, X = skip, "
                      "[ ] = choose point, Backspace = undo point, Enter = next instance. "
                      "Drag points with any tool once the instance is selected; right-click a point for options.")
        hint.setWordWrap(True)
        hint.setStyleSheet("color: gray; font-size: 11px;")
        layout.addWidget(hint)
        self.set_instance(None, None)

    def _emit_for_row(self, fn):
        row = self._table.currentRow()
        if self._ann is not None and row >= 0:
            fn(row)

    def _on_current_changed(self, row, _col, _prev_row, _prev_col):
        if self._ann is not None and row >= 0:
            self.keypoint_selected.emit(self._ann.id, row)

    @property
    def annotation(self):
        return self._ann

    def set_instance(self, ann, schema, class_name: str = ""):
        """Show `ann` (a KeypointAnnotation) or, without one, the schema of the current class."""
        self._ann = ann
        self._schema = schema
        for btn in (self._place_btn, self._clear_btn, self._fit_btn, self._mirror_btn):
            btn.setEnabled(ann is not None)
        self._rebuild()
        if ann is None:
            if schema is None:
                self._header.setText(f"Class <b>{class_name or '-'}</b> has no keypoints. "
                                     "Click <i>Edit Schema</i> to define them.")
            else:
                self._header.setText(f"<b>{class_name}</b>: {schema.num_keypoints} keypoints. Select an "
                                     "instance, or use the Keypoints tool (K) to add one.")

    def set_next(self, index: int):
        """Mark the keypoint the next click places."""
        self._next = index
        self._style_rows()

    def refresh(self):
        """The instance's points changed: update values in place."""
        if self._ann is None:
            return
        if self._table.rowCount() != self._row_count():
            self._rebuild()
            return
        for i in range(self._table.rowCount()):
            self._fill_row(i)
        self._update_header()

    def _names(self) -> List[str]:
        n = self._row_count()
        names = list(self._schema.names) if self._schema else []
        return names[:n] + [f"point {i + 1}" for i in range(len(names), n)]

    def _row_count(self) -> int:
        if self._ann is not None:
            return len(self._ann.keypoints)
        return self._schema.num_keypoints if self._schema else 0

    def _rebuild(self):
        current = self._table.currentRow()
        self._table.blockSignals(True)
        self._table.setRowCount(self._row_count())
        names = self._names()
        for i in range(self._row_count()):
            item = QTableWidgetItem(f"{i + 1}  {names[i]}")
            item.setIcon(_swatch(keypoint_color(i)))
            self._table.setItem(i, 0, item)
            if self._ann is not None:
                # Reuse the row's combo: replaced widgets linger on screen until Qt deletes them
                if not isinstance(self._table.cellWidget(i, 1), QComboBox):
                    combo = QComboBox()
                    for value, text in VISIBILITY_CHOICES:
                        combo.addItem(text, value)
                    combo.activated.connect(lambda _=0, i=i, c=combo: self._on_visibility(i, c.currentData()))
                    self._table.setCellWidget(i, 1, combo)
            else:
                self._table.removeCellWidget(i, 1)
                self._table.setItem(i, 1, QTableWidgetItem(""))
            self._fill_row(i)
        self._table.blockSignals(False)
        self._table.resizeColumnsToContents()
        self._table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        if 0 <= current < self._table.rowCount():
            self._table.setCurrentCell(current, 0)
        self._update_header()
        self._style_rows()

    def _fill_row(self, i: int):
        if self._ann is None:
            for col in (2, 3):
                self._table.setItem(i, col, QTableWidgetItem(""))
            return
        kp = self._ann.keypoints[i]
        combo = self._table.cellWidget(i, 1)
        if combo is not None:
            combo.blockSignals(True)
            combo.setCurrentIndex(combo.findData(kp.visibility))
            combo.blockSignals(False)
        for col, value in ((2, kp.x), (3, kp.y)):
            item = QTableWidgetItem(f"{value:.1f}" if kp.labeled else "-")
            item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            self._table.setItem(i, col, item)
        self._style_rows()

    def _style_rows(self):
        for i in range(self._table.rowCount()):
            item = self._table.item(i, 0)
            if item is None:
                continue
            font = item.font()
            font.setBold(i == self._next)
            item.setFont(font)
            missing = self._ann is not None and not self._ann.keypoints[i].labeled
            item.setForeground(QBrush(QColor("gray")) if missing and i != self._next else QBrush())
            item.setText(f"{'▶ ' if i == self._next else ''}{i + 1}  {self._names()[i]}")

    def _update_header(self):
        if self._ann is None:
            return
        n = len(self._ann.keypoints)
        occluded = self._ann.num_occluded
        text = (f"<b>{self._ann.class_name}</b>: {self._ann.num_labeled}/{n} keypoints labeled"
                + (f" ({occluded} occluded)" if occluded else ""))
        if self._ann.track_id is not None:
            text += f" · object #{self._ann.track_id}"
        if self._ann.is_proposed:
            text += " · <i>proposal</i>"
        text += f"<br>Box: {'follows the points' if self._ann.auto_box else 'drawn'}"
        self._header.setText(text)

    def _on_visibility(self, index: int, value: int):
        if self._ann is None:
            return
        kp = self._ann.keypoints[index]
        if value != NOT_LABELED and not kp.labeled:
            # Needs a position first
            self._fill_row(index)
            self.place_requested.emit(index)
            return
        if value != kp.visibility:
            self.visibility_changed.emit(self._ann.id, index, value)

    def select_keypoint(self, index: int):
        if 0 <= index < self._table.rowCount():
            self._table.blockSignals(True)
            self._table.setCurrentCell(index, 0)
            self._table.blockSignals(False)


# Export dialog --------------------------------------------------------------------

FORMAT_TITLES = {
    "yolo": "YOLO Pose",
    "coco": "COCO JSON (with keypoints)",
    "cvat": "CVAT XML 1.1",
    "datumaro": "Datumaro",
    "json": "Keypoints JSON",
    "csv": "Keypoints CSV",
}


class PoseExportDialog(QDialog):
    """Options for a keypoint export and everything worth knowing before it runs."""

    issue_activated = Signal(str, object)  # image file name, annotation id

    def __init__(self, project, target: str, parent=None):
        super().__init__(parent)
        from ..io.keypoint_io import PoseExportOptions
        self._project = project
        self._target = target
        self.options = PoseExportOptions()
        self.setWindowTitle(f"Export {FORMAT_TITLES.get(target, target)}")
        self.resize(760, 480)

        layout = QVBoxLayout(self)
        if target == "yolo":
            box = QGroupBox("YOLO Pose options")
            box_layout = QVBoxLayout(box)
            self._xyv = QRadioButton("x, y, visibility  (kpt_shape [K, 3], recommended: marks missing points)")
            self._xy = QRadioButton("x, y  (kpt_shape [K, 2])")
            self._xyv.setChecked(True)
            self._flip = QCheckBox("Write flip_idx (left/right pairs, enables flip augmentation)")
            self._flip.setChecked(True)
            for w in (self._xyv, self._xy, self._flip):
                box_layout.addWidget(w)
                (w.toggled.connect(self._validate))
            next_hint = QLabel("Next: choose the train / validation / test split and the output folder.")
            next_hint.setStyleSheet("color: gray;")
            box_layout.addWidget(next_hint)
            layout.addWidget(box)

        self._summary = QLabel()
        self._summary.setWordWrap(True)
        layout.addWidget(self._summary)
        self._table = QTableWidget(0, 3)
        self._table.setHorizontalHeaderLabels(["", "Image", "Problem"])
        self._table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self._table.verticalHeader().setVisible(False)
        self._table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self._table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self._table.cellDoubleClicked.connect(self._activate)
        layout.addWidget(self._table, 1)

        buttons = QDialogButtonBox(QDialogButtonBox.Cancel)
        self._ok = buttons.addButton("Export...", QDialogButtonBox.AcceptRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self._issues = []
        self._validate()

    def _validate(self, *_):
        from ..io.keypoint_io import validate, has_errors, ERROR, WARNING
        if self._target == "yolo":
            self.options.ndim = 3 if self._xyv.isChecked() else 2
            self.options.write_flip_idx = self._flip.isChecked()
        self._issues = validate(self._project, self._target, self.options)
        order = {ERROR: 0, WARNING: 1}
        self._issues.sort(key=lambda i: order.get(i.level, 2))
        self._table.setRowCount(len(self._issues))
        icons = {"error": "✖", "warning": "⚠", "info": "ℹ"}
        colors = {"error": "#e05555", "warning": "#d08a00", "info": "#4A90E2"}
        for r, issue in enumerate(self._issues):
            mark = QTableWidgetItem(icons[issue.level])
            mark.setForeground(QBrush(QColor(colors[issue.level])))
            mark.setToolTip(issue.level)
            self._table.setItem(r, 0, mark)
            self._table.setItem(r, 1, QTableWidgetItem(issue.image or "(all)"))
            self._table.setItem(r, 2, QTableWidgetItem(issue.message))
        self._table.resizeColumnToContents(0)
        self._table.resizeColumnToContents(1)
        errors = sum(1 for i in self._issues if i.level == ERROR)
        warnings = sum(1 for i in self._issues if i.level == WARNING)
        if errors:
            self._summary.setText(f"<b style='color:#e05555'>{errors} problem(s) must be fixed before "
                                  f"exporting.</b> {warnings} warning(s). Double-click a row to open the image.")
        elif warnings:
            self._summary.setText(f"Ready to export, with {warnings} warning(s) to check. "
                                  "Double-click a row to open the image.")
        else:
            self._summary.setText("Ready to export: no problems found.")
        self._ok.setEnabled(not has_errors(self._issues))

    def _activate(self, row: int, _col: int):
        issue = self._issues[row]
        if issue.image:
            self.issue_activated.emit(issue.image, issue.annotation_id)
