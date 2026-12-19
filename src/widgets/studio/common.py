"""
Shared widgets for the Training Studio: background tasks, tables, charts,
image overlays and the schema-driven parameter form.
"""
from __future__ import annotations

import json
import time
import traceback
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
from PySide6.QtCore import QObject, QRunnable, QThreadPool, QTimer, Qt, Signal, Slot
from PySide6.QtGui import QColor, QImage, QPixmap, QPainter, QPen, QBrush, QPolygonF
from PySide6.QtCore import QPointF, QRectF
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QGroupBox, QHBoxLayout, QHeaderView,
    QLabel, QLineEdit, QMessageBox, QPlainTextEdit, QPushButton, QScrollArea, QSpinBox, QTabWidget, QTableWidget,
    QTableWidgetItem, QToolButton, QVBoxLayout, QWidget, QSizePolicy, QDialog, QProgressBar,
)


# ----------------------------------------------------------------- background work

class _Signals(QObject):
    done = Signal(object)
    failed = Signal(str)


class _Task(QRunnable):
    def __init__(self, fn: Callable, *args, **kwargs):
        super().__init__()
        self.fn, self.args, self.kwargs = fn, args, kwargs
        self.signals = _Signals()

    @Slot()
    def run(self):
        try:
            result = self.fn(*self.args, **self.kwargs)
        except Exception as e:  # reported in the UI
            self._emit(self.signals.failed, f"{type(e).__name__}: {e}\n\n{traceback.format_exc(limit=4)}")
            return
        self._emit(self.signals.done, result)

    @staticmethod
    def _emit(signal, value):
        try:
            signal.emit(value)
        except RuntimeError:  # the window that asked was closed meanwhile
            pass


_KEEP: List[_Task] = []


def run_async(fn: Callable, on_done: Optional[Callable[[Any], None]] = None,
              on_error: Optional[Callable[[str], None]] = None, *args, **kwargs):
    """Run fn(*args) on the Qt thread pool; callbacks run on the GUI thread."""
    task = _Task(fn, *args, **kwargs)
    task.setAutoDelete(False)
    _KEEP.append(task)

    def finish(cb, value):
        if task in _KEEP:
            _KEEP.remove(task)
        if cb:
            cb(value)

    task.signals.done.connect(lambda v: finish(on_done, v))
    task.signals.failed.connect(lambda m: finish(on_error or _show_error, m))
    QThreadPool.globalInstance().start(task)
    return task


def _show_error(message: str):
    box = QMessageBox(QMessageBox.Warning, "Training Studio", message.split("\n\n")[0])
    if "\n\n" in message:
        box.setDetailedText(message)
    box.exec()


def error(parent, message: str, details: str = ""):
    box = QMessageBox(QMessageBox.Warning, "Training Studio", message, parent=parent)
    if details:
        box.setDetailedText(details)
    box.exec()


def show_folder(parent, title: str, message: str, folder) -> None:
    """An information message with an Open Folder button."""
    from PySide6.QtCore import QUrl
    from PySide6.QtGui import QDesktopServices
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Information)
    box.setWindowTitle(title)
    box.setText(message)
    open_btn = box.addButton("Open Folder", QMessageBox.ActionRole)
    box.addButton(QMessageBox.Close)
    box.exec()
    if box.clickedButton() is open_btn:
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))


def confirm(parent, message: str, title: str = "Confirm") -> bool:
    return QMessageBox.question(parent, title, message, QMessageBox.Yes | QMessageBox.No,
                                QMessageBox.No) == QMessageBox.Yes


# ----------------------------------------------------------------- formatting

def fmt_time(t: Optional[float]) -> str:
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(t)) if t else ""


def fmt_duration(s: Optional[float]) -> str:
    if s is None or s < 0:
        return ""
    s = int(s)
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}h {m:02d}m" if h else f"{m}m {sec:02d}s"


def fmt_num(v: Any, digits: int = 4) -> str:
    if v is None:
        return "—"
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        if v != v:  # NaN
            return "—"
        return f"{v:.{digits}f}" if abs(v) >= 10 ** -digits or v == 0 else f"{v:.2e}"
    return str(v)


STATUS_COLORS = {"running": "#2a82da", "starting": "#2a82da", "queued": "#b08900", "completed": "#3a9a4a",
                 "failed": "#d0463b", "interrupted": "#d97d1e", "stopped": "#8a8a8a", "cancelled": "#8a8a8a",
                 "created": "#8a8a8a"}


# ----------------------------------------------------------------- tables

class Table(QTableWidget):
    """Read-only table filled from rows of dicts; the row's dict is kept as item data."""

    def __init__(self, columns: Sequence[tuple], parent=None, multi: bool = False):
        """columns: (header, key or callable(row) -> value)."""
        super().__init__(0, len(columns), parent)
        self.columns = list(columns)
        self.setHorizontalHeaderLabels([c[0] for c in columns])
        self.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.setSelectionMode(QAbstractItemView.ExtendedSelection if multi else QAbstractItemView.SingleSelection)
        self.verticalHeader().setVisible(False)
        self.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self.horizontalHeader().setStretchLastSection(True)
        self.setAlternatingRowColors(True)
        self.setSortingEnabled(True)
        self._rows: List[Dict[str, Any]] = []

    def set_rows(self, rows: List[Dict[str, Any]], keep_selection: bool = True):
        selected = {r.get("id") for r in self.selected_rows()} if keep_selection else set()
        self.setSortingEnabled(False)
        self._rows = rows
        self.setRowCount(len(rows))
        for r, row in enumerate(rows):
            for c, (_, key) in enumerate(self.columns):
                value = key(row) if callable(key) else row.get(key)
                item = QTableWidgetItem()
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    item.setData(Qt.DisplayRole, float(value) if isinstance(value, float) else int(value))
                    if isinstance(value, float):
                        item.setText(fmt_num(value))
                else:
                    item.setText("" if value is None else str(value))
                if key == "status" and value in STATUS_COLORS:
                    item.setForeground(QColor(STATUS_COLORS[value]))
                item.setData(Qt.UserRole, r)
                self.setItem(r, c, item)
        self.setSortingEnabled(True)
        if selected:
            for r in range(self.rowCount()):
                it = self.item(r, 0)
                if it and self._rows[it.data(Qt.UserRole)].get("id") in selected:
                    self.selectRow(r)
                    break
        self.resizeColumnsToContents()

    def selected_rows(self) -> List[Dict[str, Any]]:
        out, seen = [], set()
        for it in self.selectedItems():
            idx = it.data(Qt.UserRole)
            if idx is not None and idx not in seen and idx < len(self._rows):
                seen.add(idx)
                out.append(self._rows[idx])
        return out

    def current_row(self) -> Optional[Dict[str, Any]]:
        rows = self.selected_rows()
        return rows[0] if rows else None


def kv_table(data: Dict[str, Any], parent=None) -> QTableWidget:
    t = QTableWidget(0, 2, parent)
    t.setHorizontalHeaderLabels(["Key", "Value"])
    t.verticalHeader().setVisible(False)
    t.horizontalHeader().setStretchLastSection(True)
    t.setEditTriggers(QAbstractItemView.NoEditTriggers)
    fill_kv(t, data)
    return t


def fill_kv(t: QTableWidget, data: Dict[str, Any]):
    t.setRowCount(0)
    for k, v in data.items():
        r = t.rowCount()
        t.insertRow(r)
        t.setItem(r, 0, QTableWidgetItem(str(k)))
        t.setItem(r, 1, QTableWidgetItem(fmt_num(v) if not isinstance(v, (dict, list)) else json.dumps(v)[:300]))
    t.resizeColumnToContents(0)


# ----------------------------------------------------------------- charts

def _plain(v):
    """A numpy scalar / masked value as a plain CSV value."""
    if np.ma.is_masked(v):
        return ""
    return v.item() if hasattr(v, "item") else v


class Chart(QWidget):
    """Matplotlib canvas themed after the Qt palette."""

    def __init__(self, parent=None, height: float = 2.6):
        super().__init__(parent)
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        from matplotlib.figure import Figure
        self.figure = Figure(figsize=(5, height), tight_layout=True)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.canvas)
        self.canvas.setContextMenuPolicy(Qt.CustomContextMenu)
        self.canvas.customContextMenuRequested.connect(self._context_menu)
        self.canvas.setToolTip("Right-click to save this chart as an image or its data as CSV")

    # -- saving ---------------------------------------------------------------
    def _context_menu(self, pos):
        from PySide6.QtWidgets import QMenu
        menu = QMenu(self)
        menu.addAction("Save image...", self.save_image_dialog)
        data = menu.addAction("Save data as CSV...", self.save_csv_dialog)
        data.setEnabled(bool(self.data_rows()[1]))
        menu.exec(self.canvas.mapToGlobal(pos))

    def _title(self) -> str:
        titles = [ax.get_title() for ax in self.figure.axes if ax.get_title()]
        return "_".join(titles)[:60] or "chart"

    def save_image_dialog(self):
        import re
        from PySide6.QtWidgets import QFileDialog
        name = re.sub(r"[^\w\-]+", "_", self._title()).strip("_") or "chart"
        path, _ = QFileDialog.getSaveFileName(self, "Save chart image", f"{name}.png",
                                              "PNG image (*.png);;SVG vector image (*.svg);;PDF (*.pdf)")
        if path:
            try:
                self.save_image(path)
            except Exception as e:
                QMessageBox.warning(self, "Save chart", f"Could not save the image:\n{e}")

    def save_image(self, path: str, dpi: int = 150):
        """The chart as shown (theme colours included), at print resolution."""
        self.figure.savefig(path, dpi=dpi, facecolor=self.figure.get_facecolor())

    def data_rows(self):
        """(header, rows) of everything drawn: one row per point of every line (panel, series, x, y), or one per
        cell of a matrix image (panel, row, column, value)."""
        rows = []
        matrix = False
        for ax in self.figure.axes:
            panel = ax.get_title()
            for line in ax.get_lines():
                label = line.get_label()
                if label.startswith("_"):  # matplotlib's unnamed helper lines (e.g. a threshold marker)
                    label = "marker"
                for x, y in zip(line.get_xdata(), line.get_ydata()):
                    rows.append([panel, label, _plain(x), _plain(y)])
            for patch_set in ax.containers:  # bar charts
                for i, bar in enumerate(patch_set):
                    rows.append([panel, patch_set.get_label() if not str(patch_set.get_label()).startswith("_")
                                 else "bars", i, _plain(bar.get_height())])
            for img in ax.get_images():
                matrix = True
                arr = np.asarray(img.get_array())
                xt = [t.get_text() for t in ax.get_xticklabels()]
                yt = [t.get_text() for t in ax.get_yticklabels()]
                for i in range(arr.shape[0]):
                    for j in range(arr.shape[1]):
                        rows.append([panel, yt[i] if i < len(yt) else i, xt[j] if j < len(xt) else j,
                                     _plain(arr[i, j])])
        header = ["panel", "row", "column", "value"] if matrix else ["panel", "series", "x", "y"]
        return header, rows

    def save_csv_dialog(self):
        import re
        from PySide6.QtWidgets import QFileDialog
        name = re.sub(r"[^\w\-]+", "_", self._title()).strip("_") or "chart"
        path, _ = QFileDialog.getSaveFileName(self, "Save chart data", f"{name}.csv", "CSV (*.csv)")
        if path:
            try:
                self.save_csv(path)
            except Exception as e:
                QMessageBox.warning(self, "Save chart", f"Could not save the data:\n{e}")

    def save_csv(self, path: str):
        import csv
        header, rows = self.data_rows()
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)

    def _theme(self, ax):
        pal = self.palette()
        bg = pal.color(pal.ColorRole.Base).name()
        fg = pal.color(pal.ColorRole.Text).name()
        self.figure.set_facecolor(pal.color(pal.ColorRole.Window).name())
        ax.set_facecolor(bg)
        for s in ax.spines.values():
            s.set_color(fg)
        ax.tick_params(colors=fg, labelsize=8)
        ax.xaxis.label.set_color(fg)
        ax.yaxis.label.set_color(fg)
        ax.title.set_color(fg)
        ax.grid(True, alpha=0.2)
        return fg

    def axes(self, n: int = 1):
        self.figure.clear()
        axs = [self.figure.add_subplot(1, n, i + 1) for i in range(n)]
        for a in axs:
            self._theme(a)
        return axs

    def lines(self, series: Dict[str, tuple], title: str = "", xlabel: str = "epoch", ylabel: str = "",
              logy: bool = False):
        """series: name -> (xs, ys)."""
        (ax,) = self.axes(1)
        fg = self._theme(ax)
        for name, (xs, ys) in series.items():
            if len(xs):
                ax.plot(xs, ys, label=name, marker="." if len(xs) < 40 else None, linewidth=1.4)
        if logy:
            ax.set_yscale("log")
        if xlabel == "epoch":
            from matplotlib.ticker import MaxNLocator
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_title(title, fontsize=9)
        ax.set_xlabel(xlabel, fontsize=8)
        ax.set_ylabel(ylabel, fontsize=8)
        if series:
            leg = ax.legend(fontsize=7, loc="best", framealpha=0.3)
            for t in leg.get_texts():
                t.set_color(fg)
        self.canvas.draw_idle()

    def message(self, text: str):
        (ax,) = self.axes(1)
        ax.axis("off")
        ax.text(0.5, 0.5, text, ha="center", va="center", fontsize=9, wrap=True, color=self.palette().color(
            self.palette().ColorRole.Text).name())
        self.canvas.draw_idle()


# ----------------------------------------------------------------- images

def numpy_to_pixmap(rgb: np.ndarray) -> QPixmap:
    rgb = np.ascontiguousarray(rgb)
    h, w = rgb.shape[:2]
    if rgb.ndim == 2:
        img = QImage(rgb.data, w, h, w, QImage.Format_Grayscale8)
    else:
        img = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888)
    return QPixmap.fromImage(img.copy())


PALETTE = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4", "#f032e6", "#bfef45", "#fabed4",
           "#469990", "#dcbeff", "#9a6324", "#800000", "#aaffc3", "#808000", "#000075"]


def class_color(i: int) -> QColor:
    return QColor(PALETTE[i % len(PALETTE)])


def draw_overlays(pixmap: QPixmap, items: List[Dict[str, Any]]) -> QPixmap:
    """items: {kind: box|polygon|mask|point|keypoints, color, label, xyxy/points/mask/xy, dashed, fill}.

    keypoints: "points" [(x, y, visibility)] (visibility 0 = not found, not drawn) and optional "edges"
    [(a, b)] skeleton lines between point indices."""
    out = QPixmap(pixmap)
    p = QPainter(out)
    p.setRenderHint(QPainter.Antialiasing)
    for it in items:
        color = QColor(it.get("color", "#ffcc00"))
        pen = QPen(color, it.get("width", 2))
        if it.get("dashed"):
            pen.setStyle(Qt.DashLine)
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)
        kind = it["kind"]
        if kind == "box":
            x0, y0, x1, y1 = it["xyxy"]
            p.drawRect(QRectF(x0, y0, x1 - x0, y1 - y0))
            anchor = QPointF(x0, max(10, y0 - 2))
        elif kind == "polygon" and it.get("points"):
            poly = QPolygonF([QPointF(float(x), float(y)) for x, y in it["points"]])
            if it.get("fill", True):
                fill = QColor(color)
                fill.setAlpha(60)
                p.setBrush(QBrush(fill))
            p.drawPolygon(poly)
            anchor = poly.boundingRect().topLeft()
        elif kind == "mask":
            m = it["mask"].astype(bool)
            rgba = np.zeros((*m.shape, 4), np.uint8)
            rgba[m] = (color.red(), color.green(), color.blue(), 90)
            img = QImage(rgba.data, m.shape[1], m.shape[0], 4 * m.shape[1], QImage.Format_RGBA8888)
            p.drawImage(0, 0, img.copy())
            ys, xs = np.nonzero(m)
            anchor = QPointF(float(xs.min()), float(ys.min())) if len(xs) else QPointF(0, 10)
        elif kind == "keypoints":
            pts = it.get("points") or []
            found = {i: (float(q[0]), float(q[1])) for i, q in enumerate(pts) if len(q) < 3 or q[2] > 0}
            for e in it.get("edges") or []:
                if len(e) == 2 and e[0] in found and e[1] in found:
                    p.drawLine(QPointF(*found[e[0]]), QPointF(*found[e[1]]))
            p.setBrush(QBrush(color))
            for x, y in found.values():
                p.drawEllipse(QPointF(x, y), 3.5, 3.5)
            if not found:
                continue
            anchor = QPointF(min(x for x, _ in found.values()), max(10.0, min(y for _, y in found.values()) - 4))
        elif kind == "point":
            x, y = it["xy"]
            p.setBrush(QBrush(color))
            p.drawEllipse(QPointF(x, y), 4, 4)
            anchor = QPointF(x + 5, y)
        else:
            continue
        if it.get("label"):
            p.setPen(QPen(color))
            p.drawText(anchor, it["label"])
    p.end()
    return out


class ImageView(QLabel):
    """Scaled image with click-to-image-coordinate mapping (for interactive prompts)."""
    clicked = Signal(float, float, int)   # x, y in image pixels, button (1 left, 2 right)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(320, 240)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._pix: Optional[QPixmap] = None
        self.setText("No image")

    def set_pixmap(self, pix: Optional[QPixmap]):
        self._pix = pix
        self._rescale()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._rescale()

    def _rescale(self):
        if self._pix is None or self._pix.isNull():
            self.setPixmap(QPixmap())
            return
        self.setPixmap(self._pix.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def mousePressEvent(self, e):
        if self._pix is None or self.pixmap() is None or self.pixmap().isNull():
            return
        shown = self.pixmap().size()
        ox = (self.width() - shown.width()) / 2
        oy = (self.height() - shown.height()) / 2
        x = (e.position().x() - ox) * self._pix.width() / shown.width()
        y = (e.position().y() - oy) * self._pix.height() / shown.height()
        if 0 <= x < self._pix.width() and 0 <= y < self._pix.height():
            self.clicked.emit(x, y, 2 if e.button() == Qt.RightButton else 1)


# ----------------------------------------------------------------- schema-driven parameter form

class ParamForm(QWidget):
    """
    Form generated from a ParamSchema: grouped, basic/advanced, tooltips with
    range + compatibility notes, per-field reset, plus a YAML/JSON editor tab
    that is validated strictly against the same schema.
    """
    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.schema = None
        self._editors: Dict[str, tuple] = {}   # name -> (param, widget, getter, setter)
        self._building = False
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        top = QHBoxLayout()
        self.advanced = QCheckBox("Show advanced settings")
        self.advanced.toggled.connect(self._apply_visibility)
        top.addWidget(self.advanced)
        top.addStretch(1)
        self.reset_all = QPushButton("Reset all to defaults")
        self.reset_all.clicked.connect(self.reset_defaults)
        top.addWidget(self.reset_all)
        lay.addLayout(top)
        self.tabs = QTabWidget()
        lay.addWidget(self.tabs)
        self.form_scroll = QScrollArea()
        self.form_scroll.setWidgetResizable(True)
        self.form_host = QWidget()
        self.form_layout = QVBoxLayout(self.form_host)
        self.form_scroll.setWidget(self.form_host)
        self.tabs.addTab(self.form_scroll, "Form")
        text_tab = QWidget()
        tl = QVBoxLayout(text_tab)
        fmt_row = QHBoxLayout()
        self.fmt = QComboBox()
        self.fmt.addItems(["yaml", "json"])
        self.fmt.currentTextChanged.connect(lambda _: self.refresh_text())
        fmt_row.addWidget(QLabel("Format:"))
        fmt_row.addWidget(self.fmt)
        fmt_row.addStretch(1)
        self.apply_text_btn = QPushButton("Validate && apply")
        self.apply_text_btn.clicked.connect(self.apply_text)
        fmt_row.addWidget(self.apply_text_btn)
        tl.addLayout(fmt_row)
        self.text = QPlainTextEdit()
        self.text.setLineWrapMode(QPlainTextEdit.NoWrap)
        f = self.text.font()
        f.setFamily("Consolas")
        self.text.setFont(f)
        tl.addWidget(self.text)
        self.text_status = QLabel()
        self.text_status.setWordWrap(True)
        tl.addWidget(self.text_status)
        self.tabs.addTab(text_tab, "YAML / JSON")
        self.tabs.currentChanged.connect(lambda i: self.refresh_text() if i == 1 else None)

    def set_schema(self, schema, values: Optional[Dict[str, Any]] = None):
        from src.studio.params import BOOL, CHOICE, FLOAT, INT
        self._building = True
        self.schema = schema
        self._editors.clear()
        while self.form_layout.count():
            w = self.form_layout.takeAt(0).widget()
            if w:
                w.deleteLater()
        values = dict(schema.defaults(), **(values or {}))
        for group, params in schema.groups().items():
            box = QGroupBox(group.replace("_", " ").capitalize())
            form = QFormLayout(box)
            for p in params:
                w, get, set_ = self._make_editor(p, BOOL, CHOICE, FLOAT, INT)
                set_(values.get(p.name, p.default))
                w.setToolTip(p.tooltip())
                row = QWidget()
                rl = QHBoxLayout(row)
                rl.setContentsMargins(0, 0, 0, 0)
                rl.addWidget(w, 1)
                reset = QToolButton()
                reset.setText("↺")
                reset.setToolTip(f"Reset to default ({p.default})")
                reset.clicked.connect(lambda _=False, s=set_, d=p.default: (s(d), self.changed.emit()))
                rl.addWidget(reset)
                label = QLabel(p.label + (f" [{p.unit}]" if p.unit else ""))
                label.setToolTip(p.tooltip())
                form.addRow(label, row)
                self._editors[p.name] = (p, w, get, set_, label, row, box)
            self.form_layout.addWidget(box)
        self.form_layout.addStretch(1)
        self._building = False
        self._apply_visibility()
        self.refresh_text()

    def _make_editor(self, p, BOOL, CHOICE, FLOAT, INT):
        emit = lambda *_: (None if self._building else self.changed.emit())
        if p.type == BOOL:
            w = QCheckBox()
            w.toggled.connect(emit)
            return w, w.isChecked, lambda v: w.setChecked(bool(v))
        if p.type == CHOICE:
            w = QComboBox()
            labels = p.choice_labels or [str(c) for c in p.choices]
            for c, lab in zip(p.choices, labels):
                w.addItem(str(lab), c)
            w.currentIndexChanged.connect(emit)

            def set_choice(v, w=w):
                i = w.findData(v)
                w.setCurrentIndex(max(0, i))
            return w, w.currentData, set_choice
        if p.type in (INT, FLOAT):
            if p.type == INT:
                w = QSpinBox()
                w.setRange(int(p.min if p.min is not None else -10 ** 9), int(p.max if p.max is not None else 10 ** 9))
            else:
                w = QDoubleSpinBox()
                w.setDecimals(p.decimals)
                w.setRange(p.min if p.min is not None else -1e12, p.max if p.max is not None else 1e12)
                w.setSingleStep(p.step or (0.1 if (p.max or 1) > 1 else 0.01))
            if p.nullable:
                w.setSpecialValueText("off / auto")
                w.setMinimum(w.minimum() - (1 if p.type == INT else (p.step or 0.01)))
            w.valueChanged.connect(emit)

            def get_num(w=w, p=p):
                if p.nullable and w.value() == w.minimum():
                    return None
                return int(w.value()) if p.type == INT else float(w.value())

            def set_num(v, w=w, p=p):
                w.setValue(w.minimum() if v is None else v)
            return w, get_num, set_num
        w = QLineEdit()
        w.textChanged.connect(emit)

        def get_text(w=w, p=p):
            t = w.text().strip()
            if not t:
                return None
            try:
                return json.loads(t)
            except ValueError:
                return t
        return w, get_text, lambda v: w.setText("" if v is None else (json.dumps(v) if not isinstance(v, str) else v))

    def _apply_visibility(self):
        show_adv = self.advanced.isChecked()
        boxes = {}
        for p, _w, _get, _set, label, row, box in self._editors.values():
            vis = show_adv or not p.advanced
            label.setVisible(vis)
            row.setVisible(vis)
            boxes[box] = boxes.get(box, False) or vis
        for box, vis in boxes.items():
            box.setVisible(vis)

    def values(self) -> Dict[str, Any]:
        return {name: e[2]() for name, e in self._editors.items()}

    def set_values(self, values: Dict[str, Any]):
        self._building = True
        for k, v in values.items():
            if k in self._editors:
                self._editors[k][3](v)
        self._building = False
        self.refresh_text()
        self.changed.emit()

    def reset_defaults(self):
        if self.schema is not None:
            self.set_values(self.schema.defaults())

    def refresh_text(self):
        from src.studio.params import dump_config
        if self.schema is None:
            return
        diff = self.schema.diff_from_defaults(self.values())
        doc = self.values() if self.advanced.isChecked() else diff
        self.text.setPlainText(dump_config(doc, self.fmt.currentText()))
        self.text_status.setText("Showing all values." if self.advanced.isChecked() else
                                 f"Showing the {len(diff)} value(s) that differ from the defaults.")

    def apply_text(self):
        from src.studio.params import parse_config
        try:
            doc = parse_config(self.text.toPlainText())
        except Exception as e:
            self.text_status.setText(f"<span style='color:#d0463b'>Parse error: {e}</span>")
            return False
        if not isinstance(doc, dict):
            self.text_status.setText("<span style='color:#d0463b'>Expected a mapping of parameter: value</span>")
            return False
        clean, errors = self.schema.validate(doc, fill_defaults=False)
        if errors:
            self.text_status.setText("<span style='color:#d0463b'>" + "<br>".join(errors) + "</span>")
            return False
        self.set_values(clean)
        self.text_status.setText(f"<span style='color:#3a9a4a'>Applied {len(clean)} value(s).</span>")
        return True

    def validate(self) -> tuple:
        return self.schema.validate(self.values())


# ----------------------------------------------------------------- job progress

class JobProgressDialog(QDialog):
    """Non-modal window following one background job: status, progress bar, elapsed time and the live log.

    Closing it does not stop the job (it keeps running in its worker process); "Cancel job" asks the
    worker to stop. When the job completes, a "Show results" button calls on_done(job)."""

    from src.studio.jobs.manager import FINAL as FINISHED

    def __init__(self, parent, jobs, job_id: str, title: str,
                 on_done: Optional[Callable[[Dict[str, Any]], None]] = None, results_label: str = "Show results"):
        super().__init__(parent)
        self.jobs, self.job_id, self.on_done = jobs, job_id, on_done
        self._finished = False
        self.setWindowTitle(title)
        self.setModal(False)
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.resize(720, 460)
        lay = QVBoxLayout(self)
        self.status = QLabel("Queued...")
        self.status.setWordWrap(True)
        lay.addWidget(self.status)
        self.bar = QProgressBar()
        self.bar.setRange(0, 0)  # busy indicator until the worker reports progress
        lay.addWidget(self.bar)
        self.elapsed = QLabel("")
        self.elapsed.setStyleSheet("color: #8a8a8a")
        lay.addWidget(self.elapsed)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.log.setPlaceholderText("The job log appears here once the worker starts.")
        lay.addWidget(self.log, 1)
        buttons = QHBoxLayout()
        self.cancel_btn = QPushButton("Cancel job")
        self.cancel_btn.clicked.connect(self._cancel)
        self.results_btn = QPushButton(results_label)
        self.results_btn.setVisible(False)
        self.results_btn.clicked.connect(self._show_results)
        close = QPushButton("Close (keeps running)")
        close.clicked.connect(self.close)
        self.close_btn = close
        buttons.addWidget(self.cancel_btn)
        buttons.addStretch(1)
        buttons.addWidget(self.results_btn)
        buttons.addWidget(close)
        lay.addLayout(buttons)
        self._log_text = ""
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.poll)
        self.timer.start(700)
        self.poll()

    def poll(self):
        job = self.jobs.get(self.job_id)
        if job is None:
            self.status.setText("The job no longer exists.")
            self.timer.stop()
            return
        st = job["status"]
        frac = float(job.get("progress") or 0)
        msg = job.get("message") or ""
        if st in ("queued", "starting"):
            self.status.setText("Waiting for a free job slot..." if st == "queued" else "Starting the worker...")
        elif st == "running":
            self.status.setText(msg or "Running...")
        if st == "running" and frac > 0:
            self.bar.setRange(0, 1000)
            self.bar.setValue(int(frac * 1000))
        if job.get("started_at"):
            end = job.get("finished_at") or time.time()
            self.elapsed.setText(f"Elapsed: {fmt_duration(end - job['started_at'])}")
        text = self.jobs.read_log(self.job_id, max_bytes=60_000)
        if text != self._log_text:
            sb = self.log.verticalScrollBar()
            at_end = sb.value() >= sb.maximum() - 4
            self._log_text = text
            self.log.setPlainText(text)
            if at_end:
                sb.setValue(sb.maximum())
        if st in self.FINISHED and not self._finished:
            self._finish(job)

    def _finish(self, job):
        self._finished = True
        self.timer.stop()
        self.cancel_btn.setEnabled(False)
        self.close_btn.setText("Close")
        self.bar.setRange(0, 1000)
        st = job["status"]
        if st == "completed":
            self.bar.setValue(1000)
            summary = (job.get("result") or {}).get("summary") or {}
            text = "Finished."
            if summary:
                text += "  " + ",  ".join(f"{k} {fmt_num(v)}" for k, v in summary.items() if v is not None)
            self.status.setText(text)
            if self.on_done:
                self.results_btn.setVisible(True)
                self.results_btn.setDefault(True)
        else:
            err = (job.get("error") or "").strip()
            self.status.setText(f"<span style='color:#d0463b'>{st.capitalize()}.</span> {err}")
            self.status.setTextFormat(Qt.RichText)

    def _cancel(self):
        if confirm(self, "Stop this job?", "Cancel job"):
            self.jobs.cancel(self.job_id)
            self.status.setText("Stopping...")

    def _show_results(self):
        job = self.jobs.get(self.job_id)
        if job and self.on_done:
            self.on_done(job)
