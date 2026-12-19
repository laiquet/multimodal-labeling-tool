"""Model registry and evaluation pages."""
from __future__ import annotations

from src.io.image_io import imread as _imread  # unicode-safe, EXIF orientation applied
from pathlib import Path
from typing import Any, Dict

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout, QInputDialog, QLabel,
    QMessageBox, QPushButton, QSpinBox, QSplitter, QTabWidget, QVBoxLayout, QWidget, QDoubleSpinBox,
)

from .common import (Chart, ImageView, JobProgressDialog, Table, class_color, confirm, draw_overlays, error,
                     fill_kv, fmt_num, fmt_time, kv_table, numpy_to_pixmap, run_async, show_folder)

SUMMARY = ("mAP50_95", "mAP50", "mask_mAP50_95", "f1", "iou_1pt", "iou_box", "noc90")


def _metrics_text(m: Dict[str, Any]) -> str:
    keys = [k for k in (m or {}) if any(k.endswith(s) for s in SUMMARY)]
    return ", ".join(f"{k}={fmt_num(m[k], 3)}" for k in sorted(keys)[:4])


# =============================================================== registry

class ExportDialog(QDialog):
    def __init__(self, parent, adapter, task):
        super().__init__(parent)
        from src.studio.export import format_status
        self.setWindowTitle("Export model")
        f = QFormLayout(self)
        self.fmt = QComboBox()
        self.status = {s["id"]: s for s in format_status(adapter, task)}
        for s in self.status.values():
            label = s["label"] + ("" if s["available"] else "  — unavailable")
            self.fmt.addItem(label, s["id"])
            if not s["available"]:
                self.fmt.model().item(self.fmt.count() - 1).setEnabled(False)
                why = (f"Missing: {', '.join(s['missing'])}. " if s["missing"] else "") + s["note"]
                self.fmt.setItemData(self.fmt.count() - 1, why, Qt.ToolTipRole)
        f.addRow("Format:", self.fmt)
        self.imgsz = QSpinBox()
        self.imgsz.setRange(32, 4096)
        self.imgsz.setSingleStep(32)
        self.imgsz.setValue(640)
        f.addRow("Input size:", self.imgsz)
        self.half = QCheckBox("FP16 (half precision)")
        self.int8 = QCheckBox("INT8 quantisation")
        self.dynamic = QCheckBox("Dynamic input shape")
        self.opset = QSpinBox()
        self.opset.setRange(0, 30)
        self.opset.setSpecialValueText("default")
        for w in (self.half, self.int8, self.dynamic):
            f.addRow(w)
        f.addRow("ONNX opset:", self.opset)
        self.note = QLabel()
        self.note.setWordWrap(True)
        f.addRow(self.note)
        self.fmt.currentIndexChanged.connect(self._update)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        f.addRow(bb)
        for i in range(self.fmt.count()):
            if self.status[self.fmt.itemData(i)]["available"]:
                self.fmt.setCurrentIndex(i)
                break
        self._update()

    def _update(self):
        s = self.status.get(self.fmt.currentData(), {})
        self.half.setEnabled(s.get("half", False))
        self.int8.setEnabled(s.get("int8", False))
        self.dynamic.setEnabled(s.get("dynamic", False))
        self.opset.setEnabled(s.get("opset", False))
        unavailable = [f"{x['label']}: " + (f"missing {', '.join(x['missing'])}. " if x["missing"] else "") +
                       x["note"] for x in self.status.values() if not x["available"]]
        self.note.setText((s.get("note") or "") + ("<br><br><i>Not available here:</i><br>" + "<br>".join(unavailable)
                                                   if unavailable else ""))

    def options(self) -> Dict[str, Any]:
        o = {"imgsz": self.imgsz.value(), "half": self.half.isChecked() and self.half.isEnabled(),
             "int8": self.int8.isChecked() and self.int8.isEnabled(),
             "dynamic": self.dynamic.isChecked() and self.dynamic.isEnabled()}
        if self.opset.isEnabled() and self.opset.value():
            o["opset"] = self.opset.value()
        return o


class ModelsPage(QWidget):
    def __init__(self, win):
        super().__init__()
        self.win = win
        from src.studio.registry import ModelRegistry
        self.reg = ModelRegistry(win.ws)
        lay = QVBoxLayout(self)
        bar = QHBoxLayout()
        self.show_archived = QCheckBox("Show archived")
        self.show_archived.toggled.connect(self.refresh)
        bar.addWidget(self.show_archived)
        bar.addStretch(1)
        for text, fn in (("Import checkpoint...", self._import), ("Add pretrained baseline...", self._baseline)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            bar.addWidget(b)
        lay.addLayout(bar)
        split = QSplitter(Qt.Vertical)
        self.table = Table([("Name", "name"), ("Ver", "version"), ("Family", "adapter"), ("Task", "task"),
                            ("Architecture", "architecture"), ("Origin", "origin"), ("Status", "status"),
                            ("Trusted", lambda r: "yes" if r["trusted"] else "NO"),
                            ("Metrics", lambda r: _metrics_text(r.get("metrics"))),
                            ("Classes", lambda r: len(r.get("classes") or [])),
                            ("Size MB", lambda r: round((r.get("size_bytes") or 0) / 2 ** 20, 1)),
                            ("Created", lambda r: fmt_time(r["created_at"]))], multi=True)
        self.table.itemSelectionChanged.connect(self._show)
        split.addWidget(self.table)
        detail = QWidget()
        dl = QVBoxLayout(detail)
        dl.setContentsMargins(0, 0, 0, 0)
        actions = QHBoxLayout()
        self.buttons = {}
        for key, text, fn in (("activate", "Use for auto-annotation", self._activate),
                              ("eval", "Evaluate...", self._evaluate), ("export", "Export...", self._export),
                              ("infer", "Try in playground", self._playground), ("rename", "Rename / notes...",
                                                                                 self._rename),
                              ("card", "Model card...", self._model_card),
                              ("trust", "Mark trusted...", self._trust), ("archive", "Archive", self._archive),
                              ("delete", "Delete...", self._delete), ("compare", "Compare selected", self._compare)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            actions.addWidget(b)
            self.buttons[key] = b
        actions.addStretch(1)
        dl.addLayout(actions)
        tabs = QTabWidget()
        self.info = kv_table({})
        tabs.addTab(self.info, "Details")
        self.evals = Table([("Split", "split"), ("Kind", "kind"), ("Summary", lambda r: _metrics_text(r["metrics"])),
                            ("Dataset version", "dataset_version_id"), ("Date", lambda r: fmt_time(r["created_at"]))])
        self.evals.doubleClicked.connect(self._open_eval)
        tabs.addTab(self.evals, "Evaluations")
        self.exports = Table([("Format", "format"), ("Status", "status"), ("Message", "message"), ("Path", "path"),
                              ("Date", lambda r: fmt_time(r["created_at"]))])
        tabs.addTab(self.exports, "Exports")
        dl.addWidget(tabs)
        split.addWidget(detail)
        split.setSizes([350, 400])
        lay.addWidget(split)

    def refresh(self):
        self.table.set_rows(self.reg.list(include_archived=self.show_archived.isChecked()))
        self._show()

    def select(self, model_id: str):
        self.refresh()
        for r in range(self.table.rowCount()):
            if self.table._rows[self.table.item(r, 0).data(Qt.UserRole)]["id"] == model_id:
                self.table.selectRow(r)
                break

    def _current(self):
        return self.table.current_row()

    def _show(self):
        from src.studio.export import list_exports
        m = self._current()
        for b in self.buttons.values():
            b.setEnabled(m is not None)
        if not m:
            return
        self.buttons["trust"].setEnabled(not m["trusted"])
        self.buttons["export"].setEnabled(bool(m["trusted"]))
        self.buttons["eval"].setEnabled(bool(m["trusted"]))
        self.buttons["activate"].setEnabled(bool(m["trusted"]))
        info = {k: m.get(k) for k in ("id", "name", "version", "adapter", "task", "architecture", "origin", "status",
                                       "checkpoint_path", "sha256", "experiment_id", "dataset_version_id", "license",
                                       "notes")}
        info["trusted"] = "yes" if m["trusted"] else "NO — not loaded until you confirm its source"
        info["classes"] = ", ".join(m.get("classes") or [])
        for k, v in (m.get("metrics") or {}).items():
            info[f"metric.{k}"] = v
        for k, v in (m.get("preprocessing") or {}).items():
            info[f"preprocessing.{k}"] = v
        fill_kv(self.info, info)
        self.evals.set_rows(self.reg.evaluations(m["id"]))
        self.exports.set_rows(list_exports(self.win.ws, m["id"]))

    # -- actions ---------------------------------------------------------------------
    def _activate(self):
        m = self._current()
        if not m:
            return
        host = self.win.host
        if m["adapter"] == "sam2":
            if not host.set_sam_checkpoint:
                error(self, "Open the Training Studio from the annotation tool to activate models.")
                return
            host.set_sam_checkpoint(m["checkpoint_path"])
        else:
            if not host.set_yolo_weights:
                error(self, "Open the Training Studio from the annotation tool to activate models.")
                return
            host.set_yolo_weights(m["checkpoint_path"])
        self.reg.activate(m["id"])
        self.refresh()
        QMessageBox.information(self, "Model activated",
                                f"{m['name']} v{m['version']} is now used by the annotation tool "
                                f"({'SAM tool' if m['adapter'] == 'sam2' else 'auto-label panel'}). Its predictions "
                                "appear as proposals that you accept or reject.")

    def _evaluate(self):
        m = self._current()
        if not m:
            return
        from src.studio.dataset import DatasetStore
        store = DatasetStore(self.win.ws)
        versions = [(f"{ds['name']} v{v['version']}", v["id"]) for ds in store.list_datasets()
                    for v in store.list_versions(ds["id"])]
        if not versions:
            error(self, "No dataset versions to evaluate on.")
            return
        d = QDialog(self)
        d.setWindowTitle("Evaluate")
        f = QFormLayout(d)
        ver = QComboBox()
        for lab, vid in versions:
            ver.addItem(lab, vid)
        if m.get("dataset_version_id"):
            i = ver.findData(m["dataset_version_id"])
            if i >= 0:
                ver.setCurrentIndex(i)
        split = QComboBox()
        split.addItems(["test", "val", "train", "all"])
        f.addRow("Dataset version:", ver)
        f.addRow("Split:", split)
        conf = QDoubleSpinBox()
        conf.setRange(0.01, 0.99)
        conf.setValue(0.25)
        conf.setToolTip("Operating threshold for precision/recall/F1 and the error viewer (AP uses all scores).")
        if m["adapter"] != "sam2":
            f.addRow("Confidence threshold:", conf)
        clicks = QSpinBox()
        clicks.setRange(1, 20)
        clicks.setValue(5)
        if m["adapter"] == "sam2":
            f.addRow("Max clicks per object:", clicks)
        from src.studio.hardware import detect_devices
        dev = QComboBox()
        for x in detect_devices():
            dev.addItem(x.label, x.id)
        f.addRow("Device:", dev)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(d.accept)
        bb.rejected.connect(d.reject)
        f.addRow(bb)
        if d.exec() != QDialog.Accepted:
            return
        opts = {"conf": conf.value()} if m["adapter"] != "sam2" else {"max_clicks": clicks.value()}
        job = self.win.jobs.submit("evaluate", None, device=dev.currentData(),
                                   payload={"model_id": m["id"], "version_id": ver.currentData(),
                                            "split": split.currentText(), "options": opts})
        self.win.jobs.tick()

        def show(job):
            ev_id = (job.get("result") or {}).get("evaluation_id")
            page = self.win.goto("evaluation")
            if ev_id and page is not None:
                page.select(ev_id)

        JobProgressDialog(self, self.win.jobs, job["id"],
                          f"Evaluating {m['name']} v{m['version']} on {ver.currentText()} ({split.currentText()})",
                          on_done=show).show()

    def _export(self):
        m = self._current()
        if not m:
            return
        from src.studio.adapters import get_adapter
        ad = get_adapter(m["adapter"])
        if not ad.export_formats(m["task"]):
            QMessageBox.information(self, "Export", f"{ad.display_name} models have no export formats here. The "
                                    f"model file is a bundle (its framework's config + weights):\n"
                                    f"{m['checkpoint_path']}")
            return
        d = ExportDialog(self, ad, m["task"])
        if d.exec() != QDialog.Accepted:
            return
        from src.studio.hardware import best_device
        job = self.win.jobs.submit("export", None, device=best_device().id,
                                   payload={"model_id": m["id"], "format": d.fmt.currentData(),
                                            "options": d.options()})
        self.win.jobs.tick()

        def show(_job):
            self.refresh()
            self.select(m["id"])

        JobProgressDialog(self, self.win.jobs, job["id"], f"Exporting {m['name']} v{m['version']} to "
                          f"{d.fmt.currentText()}", on_done=show, results_label="Show in Models").show()

    def _playground(self):
        m = self._current()
        if m:
            self.win.goto("inference").select_model(m["id"])

    def _model_card(self):
        m = self._current()
        if not m:
            return
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices
        from PySide6.QtWidgets import QFileDialog
        from src.studio.model_card import write_model_card
        default = str(self.win.ws.root / "exports" / f"{m['name']}_v{m['version']}_model_card.html")
        Path(default).parent.mkdir(parents=True, exist_ok=True)
        path, _ = QFileDialog.getSaveFileName(self, "Save Model Card", default,
                                              "HTML (*.html);;Markdown (*.md)")
        if not path:
            return
        try:
            write_model_card(self.win.ws, m["id"], path)
        except Exception as e:
            error(self, f"Could not write the model card:\n{e}")
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(path))

    def _rename(self):
        m = self._current()
        if not m:
            return
        name, ok = QInputDialog.getText(self, "Rename", "Name:", text=m["name"])
        if not ok:
            return
        notes, ok = QInputDialog.getMultiLineText(self, "Notes", "Notes:", m.get("notes") or "")
        if ok:
            self.reg.update(m["id"], name=name.strip() or m["name"], notes=notes)
            self.refresh()

    def _trust(self):
        m = self._current()
        if m and confirm(self, "This checkpoint is a pickle that can run code when it is loaded. Only mark it "
                               "trusted if you know where it comes from.\n\nMark as trusted?", "Untrusted checkpoint"):
            self.reg.set_trusted(m["id"], True)
            self.refresh()

    def _archive(self):
        m = self._current()
        if m:
            self.reg.set_status(m["id"], "staged" if m["status"] == "archived" else "archived")
            self.refresh()

    def _delete(self):
        m = self._current()
        if not m:
            return
        if not confirm(self, f"Delete {m['name']} v{m['version']} and its stored checkpoint? Evaluations stay in "
                             "the history. This cannot be undone."):
            return
        self.reg.delete(m["id"], confirm=True)
        self.refresh()

    def _import(self):
        path, _ = QFileDialog.getOpenFileName(self, "Checkpoint", "", "Checkpoints (*.pt *.pth)")
        if not path:
            return
        from src.studio.adapters import list_adapters
        options = [(f"{a.display_name} — {a.capabilities().task_labels.get(t, t)}", a.id, t)
                   for a in list_adapters() for t in a.capabilities().tasks]
        choice, ok = QInputDialog.getItem(self, "Import checkpoint", "Model family and task:",
                                          [o[0] for o in options], 0, False)
        if not ok:
            return
        _, adapter, task = options[[o[0] for o in options].index(choice)]
        arch = ""
        if adapter == "sam2":
            from src.studio.adapters.sam2 import VARIANTS
            arch, ok = QInputDialog.getItem(self, "SAM 2 variant", "Architecture of the checkpoint:",
                                            [v for v in VARIANTS], 0, False)
            if not ok:
                return
        m = self.reg.import_checkpoint(path, adapter, task, architecture=arch)
        msg = f"Imported as {m['name']} v{m['version']}."
        if not m["trusted"]:
            msg += ("\n\nThe file cannot be loaded safely (weights-only) and is marked untrusted. It will not be "
                    "loaded until you mark it trusted.")
        QMessageBox.information(self, "Import", msg)
        self.refresh()

    def _baseline(self):
        from src.studio.adapters import list_adapters
        from src.studio.adapters.external import ExternalPoseAdapter
        options = []
        for a in list_adapters():
            if isinstance(a, ExternalPoseAdapter):
                continue  # trained on the dataset's own keypoints: no ready-made baseline
            for t in a.capabilities().tasks:
                for v in a.variants(t):
                    options.append((f"{a.display_name} — {t} — {v.label}", a.id, t, v.id))
        choice, ok = QInputDialog.getItem(self, "Pretrained baseline", "Official pretrained model (downloaded once "
                                          "if missing):", [o[0] for o in options], 0, False)
        if not ok:
            return
        _, adapter, task, variant = options[[o[0] for o in options].index(choice)]
        run_async(lambda: self.reg.register_pretrained(adapter, task, variant), lambda m: self.select(m["id"]))

    def _compare(self):
        rows = self.table.selected_rows()
        if len(rows) < 2:
            error(self, "Select two or more models (Ctrl+click).")
            return
        data = self.reg.compare([r["id"] for r in rows])
        d = QDialog(self)
        d.setWindowTitle("Compare models")
        d.resize(1000, 600)
        lay = QVBoxLayout(d)
        lay.addWidget(QLabel("Latest evaluation of each model per split (compare models on the same dataset version "
                             "and split)."))
        keys = sorted({k for m in data.get("models", []) for k in (m.get("metrics") or {})
                       if isinstance((m.get("metrics") or {}).get(k), (int, float))})
        cols = [("Metric", "metric")] + [(f"{m['name']} v{m['version']}", m["id"]) for m in data.get("models", [])]
        t = Table(cols)
        t.set_rows([{"metric": k, **{m["id"]: (m.get("metrics") or {}).get(k) for m in data.get("models", [])}}
                    for k in keys])
        lay.addWidget(t)
        d.exec()

    def _open_eval(self):
        ev = self.evals.current_row()
        if ev:
            self.win.goto("evaluation").select(ev["id"])


# =============================================================== evaluation

class EvaluationPage(QWidget):
    def __init__(self, win):
        super().__init__()
        self.win = win
        self._details = None
        self._ev = None
        lay = QVBoxLayout(self)
        split = QSplitter(Qt.Vertical)
        self.table = Table([("Model", lambda r: r.get("_model", "")), ("Split", "split"), ("Kind", "kind"),
                            ("Summary", lambda r: _metrics_text(r["metrics"])),
                            ("Dataset version", "dataset_version_id"), ("Date", lambda r: fmt_time(r["created_at"]))])
        self.table.itemSelectionChanged.connect(self._show)
        top = QWidget()
        tl = QVBoxLayout(top)
        tl.setContentsMargins(0, 0, 0, 0)
        bar = QHBoxLayout()
        bar.addStretch(1)
        self.report_btn = QPushButton("Save report")
        self.report_btn.setToolTip("Write this evaluation's curves (PNG), tables (CSV) and metrics into the run's "
                                   "report folder beside the annotation project. New evaluations are saved there "
                                   "automatically.")
        self.report_btn.clicked.connect(self._save_report)
        bar.addWidget(self.report_btn)
        tl.addLayout(bar)
        tl.addWidget(self.table)
        split.addWidget(top)
        self.tabs = QTabWidget()
        self.summary = kv_table({})
        self.tabs.addTab(self.summary, "Metrics")
        self.per_class = Table([("Class", "name")])
        self.tabs.addTab(self.per_class, "Per class")
        self.curves = Chart(height=3.2)
        self.tabs.addTab(self.curves, "Curves")
        self.confusion = Chart(height=3.6)
        self.tabs.addTab(self.confusion, "Confusion matrix")
        viewer = QWidget()
        vl = QHBoxLayout(viewer)
        left = QVBoxLayout()
        self.only_errors = QCheckBox("Only images with errors")
        self.only_errors.setChecked(True)
        self.only_errors.toggled.connect(self._fill_images)
        left.addWidget(self.only_errors)
        self.images = Table([("Image", "file_name"), ("Errors", lambda r: (r.get("errors") or {}).get("n_errors", 0)
                                                       if "instances" not in r else
                                                       round(float(np.mean([i["iou_1pt"] for i in r["instances"]]))
                                                             if r["instances"] else 1.0, 3))])
        self.images.itemSelectionChanged.connect(self._show_image)
        left.addWidget(self.images)
        b = QPushButton("Open in annotation tool")
        b.setToolTip("Jump to this image in the annotation tool to fix its labels.")
        b.clicked.connect(self._open_in_annotation)
        left.addWidget(b)
        self.legend = QLabel()
        self.legend.setWordWrap(True)
        left.addWidget(self.legend)
        lw = QWidget()
        lw.setLayout(left)
        lw.setMaximumWidth(380)
        vl.addWidget(lw)
        self.view = ImageView()
        vl.addWidget(self.view, 1)
        self.tabs.addTab(viewer, "Error viewer")
        split.addWidget(self.tabs)
        split.setSizes([250, 600])
        lay.addWidget(split)

    def refresh(self):
        rows = self.win.ws.db.query("SELECT * FROM evaluations ORDER BY created_at DESC")
        names = {m["id"]: f"{m['name']} v{m['version']}" for m in self.win.ws.db.query("SELECT * FROM models")}
        for r in rows:
            r["_model"] = names.get(r["model_id"], r["model_id"] or "")
        self.table.set_rows(rows)

    def live_refresh(self):
        n = len(self.win.ws.db.query("SELECT id FROM evaluations"))
        if n != len(self.table._rows):
            self.refresh()

    def select(self, ev_id: str):
        self.refresh()
        for r in range(self.table.rowCount()):
            if self.table._rows[self.table.item(r, 0).data(Qt.UserRole)]["id"] == ev_id:
                self.table.selectRow(r)
                break

    def _show(self):
        from src.studio.evaluation.service import load_details
        ev = self.table.current_row()
        if not ev:
            return
        self._ev = ev
        m = ev["metrics"]
        flat = {k: v for k, v in m.items() if not isinstance(v, (dict, list))}
        if isinstance(m.get("official"), dict):
            flat.update({f"ultralytics val: {k}": v for k, v in m["official"].items()})
        if isinstance(m.get("operating_point"), dict):
            op = m["operating_point"]
            flat.update({f"at conf {op.get('conf')}: {k}": v for k, v in op.items()
                         if isinstance(v, (int, float)) and k not in ("conf",)})
        fill_kv(self.summary, flat)
        names = m.get("class_names") or []
        rows = []
        for i, n in enumerate(names):
            r = {"name": n}
            for key in ("per_class_AP50", "per_class_AP50_95", "mask_per_class_AP50_95"):
                if isinstance(m.get(key), list) and i < len(m[key]):
                    r[key] = m[key][i]
            op = m.get("operating_point") or {}
            for key in ("per_class_precision", "per_class_recall", "per_class_f1"):
                if isinstance(op.get(key), list) and i < len(op[key]):
                    r[key.replace("per_class_", "")] = op[key][i]
            if isinstance(m.get("per_class_iou_1pt"), dict):
                r["iou_1pt"] = m["per_class_iou_1pt"].get(n)
            rows.append(r)
        cols = [("Class", "name")] + [(k, k) for k in sorted({k for r in rows for k in r if k != "name"})]
        self.per_class.columns = cols
        self.per_class.setColumnCount(len(cols))
        self.per_class.setHorizontalHeaderLabels([c[0] for c in cols])
        self.per_class.set_rows(rows)
        self._plot_curves(m)
        self._plot_confusion(m)
        try:
            self._details = load_details(ev)
        except Exception:
            self._details = None
        self._fill_images()

    def _plot_curves(self, m):
        if m.get("kind") == "sam2_prompt":
            ys = m.get("iou_vs_clicks") or []
            self.curves.lines({"mean IoU": (list(range(1, len(ys) + 1)), ys)}, "IoU vs number of clicks",
                              xlabel="clicks")
            return
        # Pose models also get a keypoint (OKS) precision-recall panel
        pr_panels = [("pr_curves", "Precision-recall (IoU 0.5)")]
        if m.get("kp_pr_curves"):
            pr_panels.append(("kp_pr_curves", "Keypoint precision-recall (OKS 0.5)"))
        axs = self.curves.axes(len(pr_panels) + 1)
        names = m.get("class_names") or []
        for ax1, (key, title) in zip(axs, pr_panels):
            for c, curve in (m.get(key) or {}).items():
                ci = int(c)
                ax1.plot(curve["recall"], curve["precision"], label=names[ci] if ci < len(names) else c,
                         color=class_color(ci).name())
            ax1.set_title(title, fontsize=9)
            ax1.set_xlabel("recall", fontsize=8)
            ax1.set_ylabel("precision", fontsize=8)
            if m.get(key):
                ax1.legend(fontsize=7)
        ax2 = axs[-1]
        f1 = m.get("f1_curve") or {}
        if f1.get("conf"):
            ax2.plot(f1["conf"], f1["f1"], color="#2a82da")
            if f1.get("best_conf") is not None:
                ax2.axvline(f1["best_conf"], color="#d97d1e", linestyle="--", linewidth=1)
        ax2.set_title("F1 vs confidence threshold", fontsize=9)
        ax2.set_xlabel("confidence", fontsize=8)
        self.curves.canvas.draw_idle()

    def _save_report(self):
        ev = self.table.current_row()
        if not ev:
            error(self, "Select an evaluation first.")
            return
        from src.studio.reports import write_evaluation_report
        ws, ev_id = self.win.ws, ev["id"]
        self.report_btn.setEnabled(False)

        def done(folder):
            self.report_btn.setEnabled(True)
            if folder:
                show_folder(self, "Report saved", f"The evaluation's curves, tables and metrics are in:\n{folder}",
                            folder)
            else:
                error(self, "This evaluation's model no longer exists, so there is no run to save it with.")

        def failed(message):
            self.report_btn.setEnabled(True)
            error(self, f"Could not write the report:\n{message}")

        run_async(lambda: write_evaluation_report(ws, ev_id), done, failed)

    def _plot_confusion(self, m):
        cm = (m.get("operating_point") or {}).get("confusion_matrix")
        if not cm:
            self.confusion.message("No confusion matrix for this evaluation")
            return
        cm = np.array(cm, dtype=float)
        names = list(m.get("class_names") or []) + ["background"]
        (ax,) = self.confusion.axes(1)
        norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(names)), names, rotation=45, ha="right", fontsize=7)
        ax.set_yticks(range(len(names)), names, fontsize=7)
        ax.set_xlabel("predicted", fontsize=8)
        ax.set_ylabel("ground truth", fontsize=8)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                if cm[i, j]:
                    ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=7,
                            color="white" if norm[i, j] > 0.5 else "black")
        self.confusion.canvas.draw_idle()

    def _fill_images(self):
        d = self._details or {}
        imgs = d.get("images", [])
        if self.only_errors.isChecked():
            if d.get("kind") == "class_aware":
                imgs = [i for i in imgs if (i.get("errors") or {}).get("n_errors")]
            else:
                imgs = [i for i in imgs if any(x["iou_1pt"] < 0.9 for x in i.get("instances", []))]
        self.images.set_rows(imgs)
        self.legend.setText("<span style='color:#3cb44b'>green = ground truth</span>, "
                            "<span style='color:#e6194b'>red = false positive</span>, "
                            "<span style='color:#f58231'>orange dashed = missed (false negative)</span>, "
                            "<span style='color:#4363d8'>blue = correct prediction</span>"
                            if d.get("kind") == "class_aware" else
                            "green = ground truth, blue = SAM 2 mask from one centre click (IoU in the list)")

    def _show_image(self):
        import cv2
        r = self.images.current_row()
        if not r or not self._ev:
            return
        img = _imread(r["path"])
        if img is None:
            self.view.setText("Image not found")
            return
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        from src.studio.dataset import DatasetStore
        m = DatasetStore(self.win.ws).load_manifest(self._ev["dataset_version_id"])
        rec = next((im for im in m.images if im.image_id == r["image_id"]), None)
        names = m.class_names
        items = []
        if self._details.get("kind") == "class_aware":
            errs = r.get("errors") or {}
            fn = set(errs.get("false_negatives", []))
            fp = set(errs.get("false_positives", []))
            wrong = {d for d, _ in errs.get("wrong_class", [])}
            gts = [i for i in (rec.instances if rec else [])]
            conf = self._details.get("conf", 0.25)
            preds = [p for p in r.get("predictions", []) if p["confidence"] >= conf]
            for gi, g in enumerate(gts):
                x, y, w, h = g.bbox
                items.append({"kind": "box", "xyxy": (x, y, x + w, y + h), "color": "#f58231" if gi in fn else
                              "#3cb44b", "dashed": gi in fn, "label": names[g.class_index] if g.class_index <
                              len(names) else ""})
            for di, p in enumerate(preds):
                x, y, w, h = p["bbox"]
                bad = di in fp or di in wrong
                lab = f"{names[p['class_index']] if p['class_index'] < len(names) else '?'} {p['confidence']:.2f}"
                if p.get("points"):
                    items.append({"kind": "polygon", "points": p["points"], "color": "#e6194b" if bad else "#4363d8",
                                  "label": lab})
                else:
                    items.append({"kind": "box", "xyxy": (x, y, x + w, y + h), "color": "#e6194b" if bad else
                                  "#4363d8", "label": lab})
        else:
            for inst in r.get("instances", []):
                g = next((i for i in (rec.instances if rec else []) if i.instance_id == inst["instance_id"]), None)
                if g is not None and g.polygon:
                    items.append({"kind": "polygon", "points": g.polygon, "color": "#3cb44b", "fill": False})
                if inst.get("points"):
                    items.append({"kind": "polygon", "points": inst["points"], "color": "#4363d8",
                                  "label": f"IoU {inst['iou_1pt']:.2f}"})
        self.view.set_pixmap(draw_overlays(numpy_to_pixmap(rgb), items))

    def _open_in_annotation(self):
        r = self.images.current_row()
        if not r:
            return
        if r.get("project_index") is None or not self.win.host.go_to_image:
            error(self, "Open the matching annotation project from the annotation tool to jump to images.")
            return
        project = self.win.host.get_project()
        idx = int(r["project_index"])
        if project is None or idx >= len(project.images) or \
                project.images[idx].filename != r.get("file_name", ""):
            error(self, "The open project does not match this dataset version (different image order or project).")
            return
        self.win.host.go_to_image(idx)
