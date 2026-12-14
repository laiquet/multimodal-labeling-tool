"""
Dataset Statistics dialog: objects per class and type, object sizes,
objects per image, labelling progress, work per annotator and image tags.
"""
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QFileDialog, QMessageBox,
    QTableWidget, QTableWidgetItem, QHeaderView,
)

from ..io.dataset_stats import compute


class StatsDialog(QDialog):
    def __init__(self, project, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Dataset Statistics")
        self.resize(1000, 760)
        self._stats = compute(project)

        layout = QVBoxLayout(self)
        s = self._stats
        summary = QLabel(
            f"<b>{s.images}</b> images · <b>{s.labelled_images}</b> labelled · <b>{s.reviewed_images}</b> reviewed · "
            f"<b>{s.objects}</b> objects · <b>{s.proposals}</b> unreviewed proposals"
        )
        layout.addWidget(summary)

        tables = QHBoxLayout()
        if s.per_annotator and set(s.per_annotator) != {""}:
            rows = [(name or "(not recorded)", v["created"], v["reviewed"], v["images_reviewed"])
                    for name, v in s.per_annotator.items()]
            tables.addWidget(self._table(["Annotator", "Labels made", "Labels reviewed", "Images reviewed"], rows))
        if s.per_tag:
            tables.addWidget(self._table(["Image tag", "Images"], list(s.per_tag.items())))
        if tables.count():
            layout.addLayout(tables)

        try:
            from matplotlib.figure import Figure
            from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        except ImportError:
            layout.addWidget(QLabel("Install matplotlib to see charts: pip install matplotlib"))
            self._figure = None
        else:
            self._figure = Figure(figsize=(10, 7), tight_layout=True)
            self._draw(self._figure)
            layout.addWidget(FigureCanvasQTAgg(self._figure), 1)

        buttons = QHBoxLayout()
        buttons.addStretch()
        save_btn = QPushButton("Save Chart...")
        save_btn.setEnabled(self._figure is not None)
        save_btn.clicked.connect(self._save)
        buttons.addWidget(save_btn)
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.accept)
        buttons.addWidget(close_btn)
        layout.addLayout(buttons)

    @staticmethod
    def _table(headers, rows) -> QTableWidget:
        table = QTableWidget(len(rows), len(headers))
        table.setHorizontalHeaderLabels(headers)
        table.verticalHeader().hide()
        table.setEditTriggers(QTableWidget.NoEditTriggers)
        for r, row in enumerate(rows):
            for c, value in enumerate(row):
                table.setItem(r, c, QTableWidgetItem(str(value)))
        table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        table.setMaximumHeight(min(160, 30 + 26 * len(rows)))
        return table

    def _draw(self, fig):
        s = self._stats
        color = "#4A90E2"
        ax1, ax2, ax3, ax4 = fig.subplots(2, 2).ravel()

        names = list(s.per_class) or ["(no classes)"]
        counts = [s.per_class.get(n, 0) for n in names]
        bars = ax1.barh(names[::-1], counts[::-1], color=color)
        ax1.bar_label(bars, padding=3, fontsize=8)
        ax1.set_title("Objects per class")
        ax1.set_xlabel("objects")

        types = {"polygon": "Polygons", "bbox": "Boxes", "obb": "Oriented boxes", "keypoints": "Keypoints"}
        if s.per_type.get("polyline"):
            types["polyline"] = "Lines"
        if s.per_type.get("point"):
            types["point"] = "Points"
        bars = ax2.bar([types[t] for t in types], [s.per_type.get(t, 0) for t in types], color=color)
        ax2.bar_label(bars, padding=3, fontsize=8)
        ax2.set_title("Objects per shape type")

        areas = {n: [v for v in a if v > 0] for n, a in s.areas_per_class.items()}
        areas = {n: a for n, a in areas.items() if a}  # Points and lines have no area
        if areas:
            import numpy as np
            all_areas = np.concatenate([np.asarray(a, dtype=float) for a in areas.values()])
            lo, hi = max(all_areas.min(), 1.0), max(all_areas.max(), 2.0)
            bins = np.logspace(np.log10(lo), np.log10(hi), 30)
            for name, values in areas.items():
                ax3.hist(values, bins=bins, alpha=0.6, label=name)
            ax3.set_xscale("log")
            if len(areas) > 1:
                ax3.legend(fontsize=8)
        ax3.set_title("Object size")
        ax3.set_xlabel("area (px², log scale)")
        ax3.set_ylabel("objects")

        if s.objects_per_image:
            top = max(s.objects_per_image)
            ax4.hist(s.objects_per_image, bins=range(0, top + 2), color=color, align="left", rwidth=0.85)
        ax4.set_title("Objects per image")
        ax4.set_xlabel("objects in the image")
        ax4.set_ylabel("images")

    def _save(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save Chart", "dataset_statistics.png",
                                              "PNG (*.png);;PDF (*.pdf);;SVG (*.svg)")
        if not path:
            return
        try:
            self._figure.savefig(path, dpi=150)
        except OSError as e:
            QMessageBox.warning(self, "Save", f"Could not save:\n{path}\n\n{e}")
