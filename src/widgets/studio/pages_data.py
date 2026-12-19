"""Dashboard, Datasets and Settings pages."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from PySide6.QtCore import Qt
from PySide6.QtGui import QTextCursor
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox,
    QHBoxLayout, QInputDialog, QLabel, QLineEdit, QMessageBox, QPlainTextEdit, QProgressDialog, QPushButton,
    QSpinBox, QSplitter, QTabWidget, QVBoxLayout, QWidget,
)

from .common import (Chart, JobProgressDialog, Table, confirm, error, fill_kv, fmt_num, fmt_time, kv_table,
                     run_async)


# =============================================================== Dashboard

class DashboardPage(QWidget):
    def __init__(self, win):
        super().__init__()
        self.win = win
        lay = QVBoxLayout(self)
        title = QLabel("<h2>Training Studio</h2>")
        lay.addWidget(title)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        lay.addWidget(self.summary)

        row = QHBoxLayout()
        for text, key in (("New training run", "train"), ("Datasets", "datasets"), ("Models", "models"),
                          ("Inference", "inference")):
            b = QPushButton(text)
            b.clicked.connect(lambda _=False, k=key: self.win.goto(k))
            row.addWidget(b)
        row.addStretch(1)
        lay.addLayout(row)

        lay.addWidget(QLabel("<b>Jobs</b>"))
        self.jobs = Table([("Job", "id"), ("Kind", "kind"), ("Status", "status"), ("Device", "device"),
                           ("Progress", lambda r: f"{100 * (r.get('progress') or 0):.0f}%"),
                           ("Epoch", lambda r: f"{r.get('epoch') or 0}/{r.get('total_epochs') or '?'}"),
                           ("Message", "message"), ("Created", lambda r: fmt_time(r["created_at"]))])
        lay.addWidget(self.jobs, 2)
        jrow = QHBoxLayout()
        stop = QPushButton("Stop selected (save checkpoint)")
        stop.clicked.connect(self._stop)
        kill = QPushButton("Force stop")
        kill.clicked.connect(lambda: self._stop(force=True))
        log = QPushButton("Show log")
        log.clicked.connect(self._log)
        jrow.addWidget(stop)
        jrow.addWidget(kill)
        jrow.addWidget(log)
        jrow.addStretch(1)
        lay.addLayout(jrow)

        lay.addWidget(QLabel("<b>Recent experiments</b>"))
        self.exps = Table([("Name", "name"), ("Model", "model_variant"), ("Task", "task"), ("Status", "status"),
                           ("Best", lambda r: _best_metric(r)), ("Created", lambda r: fmt_time(r["created_at"]))])
        self.exps.doubleClicked.connect(self._open_exp)
        lay.addWidget(self.exps, 2)

    def refresh(self):
        from src.studio.hardware import detect_devices, disk_free_gb
        devs = detect_devices()
        n_ds = len(self.win.ws.db.query("SELECT id FROM datasets"))
        n_models = len(self.win.ws.db.query("SELECT id FROM models WHERE status != 'archived'"))
        self.summary.setText(
            "<b>Devices:</b> " + ", ".join(d.label for d in devs) +
            f"<br><b>Workspace:</b> {self.win.ws.root} ({disk_free_gb(self.win.ws.root):.0f} GB free) — "
            f"{n_ds} dataset(s), {n_models} model(s)")
        self.live_refresh()
        self.exps.set_rows(self.win.ws.db.query("SELECT * FROM experiments ORDER BY created_at DESC LIMIT 20"))

    def live_refresh(self):
        self.jobs.set_rows(self.win.jobs.list(limit=30))

    def _stop(self, force: bool = False):
        row = self.jobs.current_row()
        if not row:
            return
        if force and not confirm(self, "Force-stop kills the worker immediately. Progress since the last saved "
                                       "checkpoint is lost. Continue?"):
            return
        self.win.jobs.cancel(row["id"], force=force)
        self.live_refresh()

    def _log(self):
        row = self.jobs.current_row()
        if row:
            show_text(self, f"Log of {row['id']}", self.win.jobs.read_log(row["id"]) or "(empty)")

    def _open_exp(self):
        row = self.exps.current_row()
        if row:
            self.win.goto("experiments").select(row["id"])


def _best_metric(exp: Dict[str, Any]) -> str:
    from src.studio.adapters import get_adapter
    m = exp.get("best_metrics") or {}
    try:
        key = get_adapter(exp["adapter"]).capabilities().primary_metric.get(exp["task"], "")
    except Exception:
        key = ""
    return f"{key} {fmt_num(m.get(key))}" if key in m else ""


def show_text(parent, title: str, text: str):
    d = QDialog(parent)
    d.setWindowTitle(title)
    d.resize(900, 600)
    lay = QVBoxLayout(d)
    t = QPlainTextEdit(text)
    t.setReadOnly(True)
    t.setLineWrapMode(QPlainTextEdit.NoWrap)
    lay.addWidget(t)
    t.moveCursor(QTextCursor.MoveOperation.End)
    d.exec()


# =============================================================== Datasets

class NewVersionDialog(QDialog):
    def __init__(self, parent, has_previous: bool, default_name: str):
        super().__init__(parent)
        self.setWindowTitle("Create dataset version")
        form = QFormLayout(self)
        self.name = QLineEdit(default_name)
        self.note = QLineEdit()
        form.addRow("Name:", self.name)
        form.addRow("Note:", self.note)
        ratios = QHBoxLayout()
        self.ratios = []
        for v, lab in ((0.7, "train"), (0.2, "val"), (0.1, "test")):
            s = QDoubleSpinBox()
            s.setRange(0, 1)
            s.setSingleStep(0.05)
            s.setValue(v)
            ratios.addWidget(QLabel(lab))
            ratios.addWidget(s)
            self.ratios.append(s)
        form.addRow("Split ratios:", ratios)
        self.seed = QSpinBox()
        self.seed.setRange(0, 2 ** 31 - 1)
        self.seed.setValue(42)
        form.addRow("Seed:", self.seed)
        self.method = QComboBox()
        for m, lab in (("stratified", "Stratified by class"), ("random", "Random"), ("group", "Grouped")):
            self.method.addItem(lab, m)
        form.addRow("Method:", self.method)
        self.group_by = QComboBox()
        for g, lab in (("none", "None"), ("folder", "Source folder"), ("regex", "File-name pattern"),
                       ("track", "Track / object id")):
            self.group_by.addItem(lab, g)
        self.group_by.setToolTip("Images in the same group always land in the same split (prevents leakage "
                                 "between e.g. frames of one video or tiles of one slide).")
        form.addRow("Keep together by:", self.group_by)
        self.regex = QLineEdit()
        self.regex.setPlaceholderText(r"e.g. ^(\w+)_frame  (first capture group = group key)")
        form.addRow("Group pattern:", self.regex)
        self.near = QCheckBox("Keep near-duplicate images in the same split")
        self.near.setChecked(True)
        form.addRow(self.near)
        self.keep_test = QCheckBox("Keep the previous version's test images in test (frozen test set)")
        self.keep_test.setChecked(has_previous)
        self.keep_test.setEnabled(has_previous)
        form.addRow(self.keep_test)
        self.check_decode = QCheckBox("Decode every image to find corrupted files (slower)")
        self.check_decode.setChecked(True)
        form.addRow(self.check_decode)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        form.addRow(bb)

    def config(self):
        from src.studio.dataset import SplitConfig
        method = self.method.currentData()
        group_by = self.group_by.currentData()
        if group_by != "none" and method != "group":
            method = "group"
        return SplitConfig(ratios=tuple(s.value() for s in self.ratios), seed=self.seed.value(), method=method,
                           group_by=group_by, group_regex=self.regex.text())


class DatasetsPage(QWidget):
    def __init__(self, win):
        super().__init__()
        self.win = win
        from src.studio.dataset import DatasetStore
        self.store = DatasetStore(win.ws)
        lay = QVBoxLayout(self)
        bar = QHBoxLayout()
        b = QPushButton("New version from current project...")
        b.setToolTip("Snapshot the open annotation project (accepted labels only; proposals are excluded), "
                     "validate it, split it and freeze it as an immutable version.")
        b.clicked.connect(self._new_version)
        bar.addWidget(b)
        b = QPushButton("Import dataset...")
        b.setToolTip("YOLO (det/seg), COCO, Pascal VOC, binary/indexed masks or SAM 2 (SA-1B) — folder, zip or "
                     "tar — into a new annotation project.")
        b.clicked.connect(self._import)
        bar.addWidget(b)
        b = QPushButton("Rename dataset...")
        b.clicked.connect(self._rename)
        bar.addWidget(b)
        b = QPushButton("Delete dataset...")
        b.setToolTip("Delete the selected dataset with all its versions. Your annotation project files are not "
                     "touched.")
        b.clicked.connect(self._delete_dataset)
        bar.addWidget(b)
        bar.addStretch(1)
        lay.addLayout(bar)

        split = QSplitter(Qt.Vertical)
        top = QSplitter(Qt.Horizontal)
        self.datasets = Table([("Dataset", "name"), ("Versions", "n_versions"), ("Project", "project_path"),
                               ("Created", lambda r: fmt_time(r["created_at"]))])
        self.datasets.itemSelectionChanged.connect(self._load_versions)
        top.addWidget(self.datasets)
        self.versions = Table([("Version", "version"), ("Name", "name"), ("Images", "num_images"),
                               ("Instances", "num_instances"), ("Classes", lambda r: len(r.get("classes") or [])),
                               ("Train/Val/Test", _split_text), ("Created", lambda r: fmt_time(r["created_at"])),
                               ("Note", "note")])
        self.versions.itemSelectionChanged.connect(self._show_version)
        top.addWidget(self.versions)
        split.addWidget(top)

        self.tabs = QTabWidget()
        self.chart = Chart(height=3.0)
        self.tabs.addTab(self.chart, "Class distribution")
        self.stats = kv_table({})
        self.tabs.addTab(self.stats, "Statistics")
        vt = QWidget()
        vl = QVBoxLayout(vt)
        vb = QHBoxLayout()
        run_val = QPushButton("Validate version")
        run_val.clicked.connect(self._validate)
        vb.addWidget(run_val)
        self.val_summary = QLabel()
        vb.addWidget(self.val_summary, 1)
        vl.addLayout(vb)
        self.issues = Table([("Severity", "severity"), ("Problem", "code"), ("Message", "message"),
                             ("Image", "file_name")])
        self.issues.doubleClicked.connect(self._open_issue)
        vl.addWidget(self.issues)
        self.tabs.addTab(vt, "Validation")
        dt = QWidget()
        dl = QVBoxLayout(dt)
        self.diff = QLabel("Select a version to compare it with the previous one.")
        self.diff.setWordWrap(True)
        dl.addWidget(self.diff)
        dl.addStretch(1)
        self.tabs.addTab(dt, "Changes")
        ct = QWidget()
        cl = QVBoxLayout(ct)
        cl.addWidget(QLabel("Classes of the open annotation project (changes apply to the project; create a new "
                            "version afterwards)."))
        self.classes = Table([("Id", "id"), ("Class", "name"), ("Accepted", "accepted"), ("Proposed", "proposed")],
                             multi=True)
        cl.addWidget(self.classes)
        cb = QHBoxLayout()
        for text, fn in (("Rename...", self._rename_class), ("Merge selected into...", self._merge_classes),
                         ("Delete...", self._delete_class), ("Refresh", self._load_classes)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            cb.addWidget(b)
        cb.addStretch(1)
        cl.addLayout(cb)
        self.tabs.addTab(ct, "Project classes")
        split.addWidget(self.tabs)
        split.setSizes([300, 500])
        lay.addWidget(split)

    # -- lists ---------------------------------------------------------------
    def refresh(self):
        rows = self.store.list_datasets()
        for r in rows:
            r["n_versions"] = len(self.store.list_versions(r["id"]))
        self.datasets.set_rows(rows)
        if rows and not self.datasets.selected_rows():
            self.datasets.selectRow(0)
        self._load_classes()

    def _load_versions(self):
        ds = self.datasets.current_row()
        rows = self.store.list_versions(ds["id"]) if ds else []
        self.versions.set_rows(rows)
        if rows and not self.versions.selected_rows():
            self.versions.selectRow(0)  # newest version, so the tabs below are never blank
        if not rows:
            self._clear_version_view("No versions yet: open your project in the annotation tool and click "
                                     "'New version from current project...'." if ds else
                                     "No datasets yet: create a version from your project or import a dataset.")

    def _clear_version_view(self, message: str):
        self.chart.message(message)
        fill_kv(self.stats, {"": message})
        self.issues.set_rows([])
        self.val_summary.setText("")
        self.diff.setText(message)

    def _show_version(self):
        v = self.versions.current_row()
        if not v:
            return
        stats = v.get("stats") or {}
        names = stats.get("class_names", [])
        ax = self.chart.axes(1)[0]
        splits = stats.get("splits", {})
        import numpy as np
        x = np.arange(len(names))
        bottom = np.zeros(len(names))
        colors = {"train": "#2a82da", "val": "#3a9a4a", "test": "#d97d1e"}
        for s in ("train", "val", "test"):
            vals = np.array((splits.get(s) or {}).get("per_class") or [0] * len(names), dtype=float)
            if len(vals) == len(names):
                ax.bar(x, vals, bottom=bottom, label=s, color=colors[s])
                bottom += vals
        ax.set_xticks(x, names, rotation=45 if len(names) > 6 else 0, ha="right" if len(names) > 6 else "center")
        ax.set_ylabel("instances", fontsize=8)
        ax.legend(fontsize=7)
        self.chart.canvas.draw_idle()
        keep = {k: v for k, v in stats.items() if not isinstance(v, (list, dict))}
        for k in ("box_width", "box_height", "box_relative_area", "aspect_ratio", "image_width", "image_height",
                  "instances_per_image", "mask_coverage"):
            if isinstance(stats.get(k), dict):
                keep[k] = {kk: round(vv, 1) for kk, vv in stats[k].items()}
        keep["kinds"] = stats.get("kinds")
        keep["size_buckets"] = stats.get("size_buckets")
        keep["content_hash"] = v.get("content_hash", "")[:16]
        fill_kv(self.stats, keep)
        prev = [x for x in self.store.list_versions(v["dataset_id"]) if x["version"] == v["version"] - 1]
        if prev:
            d = self.store.diff_versions(prev[0]["id"], v["id"])
            self.diff.setText(f"Compared with v{prev[0]['version']}: " + ", ".join(f"{k}: {n}" for k, n in d.items()))
        else:
            self.diff.setText("First version of this dataset.")
        self.issues.set_rows([])
        self.val_summary.setText(f"Click 'Validate version' to check v{v['version']} for corrupted images, "
                                 "duplicates and invalid labels.")

    # -- actions --------------------------------------------------------------
    def _project(self):
        p = self.win.host.get_project()
        if p is None:
            error(self, "Open an annotation project first (the Training Studio versions the open project).")
        return p

    def _new_version(self):
        project = self._project()
        if project is None:
            return
        if not project.images:
            error(self, "The project has no images.")
            return
        path = self.win.host.project_path() or ""
        ds = self.store.find_by_project(path) if path else None
        if ds is None:
            sel = self.datasets.current_row()
            if sel and not sel.get("project_path") and confirm(self, f"Add the version to the selected dataset "
                                                                     f"'{sel['name']}'?"):
                ds = sel
                if path:
                    self.store.set_project_path(ds["id"], path)
        prev = self.store.latest_version(ds["id"]) if ds else None
        dlg = NewVersionDialog(self, prev is not None, f"v{(prev['version'] + 1) if prev else 1}")
        if dlg.exec() != QDialog.Accepted:
            return
        cfg = dlg.config()
        errs = cfg.validate()
        if errs:
            error(self, "\n".join(errs))
            return
        if ds is None:
            name = project.name if getattr(project, "name", "") else Path(path).stem or "dataset"
            ds = self.store.create_dataset(name, project_path=path)
        keep_test = dlg.keep_test.isChecked()
        near = dlg.near.isChecked()
        decode = dlg.check_decode.isChecked()
        name, note = dlg.name.text(), dlg.note.text()
        progress = QProgressDialog("Snapshotting and validating the project...", None, 0, 0, self)
        progress.setWindowModality(Qt.WindowModal)
        progress.show()

        def work():
            from src.studio.dataset import manifest_from_project, validate_manifest
            m = manifest_from_project(project, name=ds["name"])
            report = validate_manifest(m, self.win.ws.root, check_decode=decode)
            return m, report

        def validated(result):
            m, report = result
            progress.close()
            errors = report.errors
            msg = (f"{len(m.images)} images, {sum(len(i.instances) for i in m.images)} instances, "
                   f"{sum(i.excluded_proposals for i in m.images)} unreviewed proposal(s) excluded.\n\n"
                   f"Validation: {len(errors)} error(s), {len(report.warnings)} warning(s)")
            if report.summary():
                msg += "\n" + "\n".join(f"  {k}: {n}" for k, n in report.summary().items())
            if report.corrupted:
                msg += f"\n\nCorrupted images ({len(report.corrupted)}) are left out of the version."
            if not confirm(self, msg + "\n\nCreate the version?", "Create version"):
                return
            corrupted = set(report.corrupted)
            if corrupted:
                m.images = [i for i in m.images if i.image_id not in corrupted and i.file_name not in corrupted]
            if near:
                cfg.near_duplicate_groups = report.near_duplicate_groups + report.duplicate_groups
            if keep_test:
                cfg.keep_test = self.store.frozen_test_ids(ds["id"])
            run_async(lambda: self._freeze(ds["id"], m, cfg, name, note), self._created)

        run_async(work, validated, lambda e: (progress.close(), error(self, "Snapshot failed", e)))

    def _freeze(self, dataset_id, m, cfg, name, note):
        from src.studio.dataset import assign_splits, leakage_check
        assign_splits(m, cfg)
        leaks = leakage_check(m)
        v = self.store.create_version(dataset_id, m, name=name, note=note)
        return v, leaks

    def _created(self, result):
        v, leaks = result
        msg = f"Created {v['name'] or 'version'} (v{v['version']}) with {v['num_images']} images."
        if leaks:
            msg += "\n\nLeakage warnings:\n" + "\n".join(leaks[:20])
        QMessageBox.information(self, "Dataset version", msg)
        self.refresh()

    def _import(self):
        path = QFileDialog.getExistingDirectory(self, "Dataset folder (Cancel to pick an archive instead)")
        if not path:
            path, _ = QFileDialog.getOpenFileName(self, "Dataset archive", "", "Archives (*.zip *.tar *.tar.gz *.tgz)")
        if not path:
            return
        formats = {"Auto-detect": "auto", "YOLO (txt labels, incl. pose)": "yolo", "COCO (json, incl. keypoints)": "coco",
                   "DeepLabCut project (config.yaml + labeled-data)": "dlc",
                   "Pascal VOC (xml)": "voc", "Binary masks (images/ + masks/)": "masks_binary",
                   "Indexed instance masks (VOC SegmentationObject)": "masks_indexed",
                   "SAM 2 / SA-1B (json per image)": "sam2", "Images only (no labels)": "images"}
        label, ok = QInputDialog.getItem(self, "Format", "Annotation format:", list(formats), 0, False)
        if not ok:
            return
        fmt = formats[label]
        out, _ = QFileDialog.getSaveFileName(self, "Save the imported project as", str(Path(path).with_suffix(""))
                                             + "_project.json", "Project (*.json)")
        if not out:
            return
        extract = self.win.ws.root / "cache" / "imports"

        def work():
            from src.studio.dataset.ingest import import_to_project
            return import_to_project(Path(path), Path(out), fmt=fmt, extract_root=extract)

        def done(res):
            _, manifest, r = res
            text = (f"{r.images} images, {r.instances} instances; skipped {r.skipped_images} image(s) and "
                    f"{r.skipped_instances} instance(s); {r.lossy_masks} mask(s) not exactly representable as "
                    f"polygons (lowest IoU {r.min_mask_iou:.3f}).")
            if r.warnings:
                text += "\n\n" + "\n".join(r.warnings[:15])
            msg = f"Imported into {out}.\n\n{text}"
            if self.win.host.open_project and confirm(self, msg + "\n\nOpen it in the annotation tool?", "Import"):
                self.win.host.open_project(out)
            elif not self.win.host.open_project:
                QMessageBox.information(self, "Import", msg)

        run_async(work, done)

    def _delete_dataset(self):
        ds = self.datasets.current_row()
        if not ds:
            error(self, "Select a dataset first.")
            return
        info = self.store.deletion_summary(ds["id"])
        if info["active_jobs"]:
            error(self, "A queued or running job uses this dataset. Stop it on the Experiments or Dashboard page "
                        "first.")
            return
        exps = [e for e in info["experiments"] if not e["hpo_study_id"]]
        trials = len(info["experiments"]) - len(exps)
        lines = [f"Delete dataset '{ds['name']}' and its {len(info['versions'])} version(s)?", "",
                 "Removed: the frozen manifests, cached training copies and frozen images that no other dataset "
                 "uses" + (f", and {len(info['evaluations'])} evaluation(s) run on it" if info["evaluations"] else "")
                 + ".",
                 "Not touched: your annotation project files and the original images."]
        if info["models"]:
            lines.append(f"Kept: {len(info['models'])} registered model(s) trained on it (they keep their own "
                         "checkpoint).")
        lines += ["", "This cannot be undone."]
        d = QDialog(self)
        d.setWindowTitle("Delete dataset")
        v = QVBoxLayout(d)
        lab = QLabel("\n".join(lines))
        lab.setWordWrap(True)
        v.addWidget(lab)
        also = QCheckBox(f"Also delete the {len(exps)} experiment(s) trained on it"
                         + (f" (plus {trials} HPO trial run(s))" if trials else "")
                         + ": " + ", ".join(e["name"] for e in exps[:5]) + (" …" if len(exps) > 5 else ""))
        also.setVisible(bool(info["experiments"]))
        v.addWidget(also)
        if info["experiments"]:
            note = QLabel("Unticked, the experiments stay as records (metrics, charts, config) but can no longer "
                          "be resumed or relaunched.")
            note.setStyleSheet("color: #8a8a8a")
            note.setWordWrap(True)
            v.addWidget(note)
        bb = QDialogButtonBox(QDialogButtonBox.Cancel)
        ok = bb.addButton("Delete", QDialogButtonBox.DestructiveRole)
        ok.clicked.connect(d.accept)
        bb.rejected.connect(d.reject)
        v.addWidget(bb)
        if d.exec() != QDialog.Accepted:
            return
        try:
            out = self.store.delete_dataset(ds["id"], delete_experiments=also.isChecked(), confirm=True)
        except Exception as e:
            error(self, str(e))
            return
        self.versions.set_rows([])
        self.refresh()
        self.win.statusBar().showMessage(
            f"Deleted '{ds['name']}': {out['versions']} version(s), {out['images_removed']} frozen image(s) freed",
            6000)

    def _rename(self):
        ds = self.datasets.current_row()
        if not ds:
            return
        name, ok = QInputDialog.getText(self, "Rename dataset", "Name:", text=ds["name"])
        if ok and name.strip():
            self.store.rename_dataset(ds["id"], name.strip())
            self.refresh()

    def _validate(self):
        v = self.versions.current_row()
        if not v:
            return
        self.val_summary.setText("Validating...")

        def work():
            from src.studio.dataset import validate_manifest
            return validate_manifest(self.store.load_manifest(v["id"]), self.win.ws.root)

        def done(report):
            from dataclasses import asdict
            self.issues.set_rows([asdict(i) for i in report.issues])
            self.val_summary.setText(f"{len(report.errors)} error(s), {len(report.warnings)} warning(s), "
                                     f"{len(report.duplicate_groups)} duplicate group(s), "
                                     f"{len(report.near_duplicate_groups)} near-duplicate group(s)")

        run_async(work, done)

    def _open_issue(self):
        row = self.issues.current_row()
        if row and row.get("project_index") is not None and self.win.host.go_to_image:
            self.win.host.go_to_image(int(row["project_index"]))

    # -- class operations ----------------------------------------------------------
    def _load_classes(self):
        p = self.win.host.get_project()
        if p is None:
            self.classes.set_rows([])
            return
        from src.studio.dataset.class_ops import class_usage
        self.classes.set_rows(class_usage(p))

    def _after_class_change(self, msg: str):
        if hasattr(self.win.host, "project_changed") and self.win.host.project_changed:
            self.win.host.project_changed()
        self._load_classes()
        QMessageBox.information(self, "Classes", msg)

    def _rename_class(self):
        p, row = self.win.host.get_project(), self.classes.current_row()
        if p is None or not row:
            return
        name, ok = QInputDialog.getText(self, "Rename class", "New name:", text=row["name"])
        if ok and name.strip():
            from src.studio.dataset.class_ops import rename_class
            n = rename_class(p, row["id"], name.strip())
            self._after_class_change(f"Renamed; {n} annotation(s) updated.")

    def _merge_classes(self):
        p, rows = self.win.host.get_project(), self.classes.selected_rows()
        if p is None or len(rows) < 1:
            return
        names = [c.name for c in p.classes]
        target, ok = QInputDialog.getItem(self, "Merge classes", "Merge the selected classes into:", names, 0, False)
        if not ok:
            return
        tid = next(c.id for c in p.classes if c.name == target)
        src = [r["id"] for r in rows if r["id"] != tid]
        if not src or not confirm(self, f"Move all annotations of {len(src)} class(es) into '{target}' and remove "
                                        "those classes?"):
            return
        from src.studio.dataset.class_ops import merge_classes
        n = merge_classes(p, src, tid)
        self._after_class_change(f"Merged; {n} annotation(s) moved.")

    def _delete_class(self):
        p, row = self.win.host.get_project(), self.classes.current_row()
        if p is None or not row:
            return
        if not confirm(self, f"Delete class '{row['name']}' and its {row.get('accepted', 0) + row.get('proposed', 0)} annotation(s)?"):
            return
        from src.studio.dataset.class_ops import delete_class
        n = delete_class(p, row["id"], delete_annotations=True)
        self._after_class_change(f"Deleted; {n} annotation(s) removed.")


def _split_text(v: Dict[str, Any]) -> str:
    s = (v.get("split") or {}).get("summary") or {}
    return "/".join(str((s.get(k) or {}).get("images", 0)) for k in ("train", "val", "test"))


# =============================================================== Settings

LICENSES = [
    ("Ultralytics YOLO (code + weights)", "AGPL-3.0",
     "Network/commercial closed-source use needs an Ultralytics Enterprise licence."),
    ("SAM 2 / SAM 2.1 (code + weights)", "Apache-2.0", ""),
    ("Albumentations 2.0.8", "MIT", "Pinned: later releases (AlbumentationsX) are AGPL-3.0 / commercial."),
    ("Optuna", "MIT", ""),
    ("ONNX / ONNX Runtime", "Apache-2.0 / MIT", ""),
    ("PyTorch", "BSD-3-Clause", ""),
    ("DeepLabCut 3 (own environment)", "LGPL-3.0", "Runs as a separate process in its own environment."),
    ("MMPose / MMCV / MMEngine, RTMPose weights (own environment)", "Apache-2.0", ""),
]


class SettingsPage(QWidget):
    def __init__(self, win):
        super().__init__()
        self.win = win
        lay = QVBoxLayout(self)
        box = QGroupBox("Job execution")
        form = QFormLayout(box)
        self.max_jobs = QSpinBox()
        self.max_jobs.setRange(1, 16)
        self.max_cpu = QSpinBox()
        self.max_cpu.setRange(0, 16)
        self.gpu_share = QCheckBox("Allow several jobs on one GPU")
        self.python = QLineEdit()
        self.python.setPlaceholderText("(this Python)")
        self.hb = QSpinBox()
        self.hb.setRange(20, 3600)
        self.hb.setSuffix(" s")
        form.addRow("Max concurrent jobs:", self.max_jobs)
        form.addRow("Max CPU jobs:", self.max_cpu)
        form.addRow(self.gpu_share)
        form.addRow("Worker Python:", self.python)
        form.addRow("Heartbeat timeout:", self.hb)
        save = QPushButton("Save")
        save.clicked.connect(self._save)
        form.addRow(save)
        lay.addWidget(box)
        ws_box = QGroupBox("Workspace")
        wl = QFormLayout(ws_box)
        self.ws_label = QLabel(str(win.ws.root))
        self.ws_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        wl.addRow("Folder:", self.ws_label)
        change = QPushButton("Use another workspace folder (applies when the Studio is reopened)...")
        change.clicked.connect(self._change_ws)
        wl.addRow(change)
        lay.addWidget(ws_box)
        lay.addWidget(self._frameworks_box())
        self.env = kv_table({})
        lay.addWidget(QLabel("<b>Environment</b>"))
        lay.addWidget(self.env, 1)
        lic = Table([("Component", "c"), ("Licence", "l"), ("Note", "n")])
        lic.set_rows([{"c": c, "l": l, "n": n} for c, l, n in LICENSES])
        lay.addWidget(QLabel("<b>Licences of the training components</b>"))
        lay.addWidget(lic, 1)

    def refresh(self):
        s = self.win.jobs.settings()
        self.max_jobs.setValue(int(s["max_concurrent_jobs"]))
        self.max_cpu.setValue(int(s["max_cpu_jobs"]))
        self.gpu_share.setChecked(bool(s["allow_gpu_sharing"]))
        self.python.setText(s.get("python") or "")
        self.hb.setValue(int(s["heartbeat_timeout_s"]))
        for fw, w in self.fw_widgets.items():
            w["path"].setText(s.get(f"env_{fw}") or "")
            if not w["checked"]:
                self._check_env(fw)
        from src.studio.hardware import environment_info, detect_devices
        env = environment_info()
        env["devices"] = [d.label for d in detect_devices()]
        fill_kv(self.env, env)

    def _save(self):
        py = self.python.text().strip()
        if py and not Path(py).is_file():
            error(self, "The worker Python path does not exist.")
            return
        envs = {}
        for fw, w in self.fw_widgets.items():
            path = w["path"].text().strip()
            if path and not Path(path).is_file():
                error(self, f"The {fw} Python path does not exist.")
                return
            envs[f"env_{fw}"] = path
        self.win.jobs.save_settings({"max_concurrent_jobs": self.max_jobs.value(),
                                     "max_cpu_jobs": self.max_cpu.value(),
                                     "allow_gpu_sharing": self.gpu_share.isChecked(), "python": py,
                                     "heartbeat_timeout_s": self.hb.value(), **envs})
        for fw in self.fw_widgets:
            self._check_env(fw)
        QMessageBox.information(self, "Settings", "Saved.")

    # -- pose framework environments -------------------------------------
    def _frameworks_box(self) -> QGroupBox:
        from src.studio.envs import SPECS, default_python
        box = QGroupBox("Pose frameworks (separate environments)")
        form = QFormLayout(box)
        note = QLabel("DeepLabCut and MMPose train in their own Python environments, so this app's environment "
                      "is never changed. 'Set up' creates the default conda environment (large download); or "
                      "point at the python.exe of an environment you already have.")
        note.setWordWrap(True)
        form.addRow(note)
        self.fw_widgets: Dict[str, Dict[str, Any]] = {}
        for fw, spec in SPECS.items():
            row = QVBoxLayout()
            line = QHBoxLayout()
            path = QLineEdit()
            path.setPlaceholderText(f"(default: conda env {spec.env_name}"
                                    + (f" at {default_python(fw)})" if default_python(fw) else ")"))
            browse = QPushButton("Browse...")
            browse.clicked.connect(lambda _=False, f=fw: self._browse_env(f))
            check = QPushButton("Check")
            check.clicked.connect(lambda _=False, f=fw: self._check_env(f, saved=False))
            setup = QPushButton("Set up environment...")
            setup.clicked.connect(lambda _=False, f=fw: self._setup_env(f))
            for wdg in (path, browse, check, setup):
                line.addWidget(wdg, 1 if wdg is path else 0)
            status = QLabel("Not checked")
            status.setWordWrap(True)
            status.setTextInteractionFlags(Qt.TextSelectableByMouse)
            row.addLayout(line)
            row.addWidget(status)
            form.addRow(f"{spec.label}:", row)
            self.fw_widgets[fw] = {"path": path, "status": status, "checked": False}
        return box

    def _browse_env(self, fw: str):
        f, _ = QFileDialog.getOpenFileName(self, "Python of the environment", "",
                                           "Python (python.exe python python3);;All files (*)")
        if f:
            self.fw_widgets[fw]["path"].setText(f)
            self._check_env(fw, saved=False)

    def _check_env(self, fw: str, saved: bool = True):
        from src.studio.envs import check_environment
        w = self.fw_widgets[fw]
        w["checked"] = True
        settings = self.win.jobs.settings() if saved else {f"env_{fw}": w["path"].text().strip()}
        w["status"].setText("Checking...")
        w["status"].setStyleSheet("")

        def done(st):
            ok = "#2e9e44" if st.ok else "#c0392b"
            text = f"Ready: {st.versions}" if st.ok else st.message
            if st.ok and st.python:
                text += f"\n{st.python}"
            w["status"].setText(text)
            w["status"].setStyleSheet(f"color: {ok}")

        run_async(check_environment, done, lambda m: w["status"].setText(m.split("\n\n")[0]), fw, settings)

    def _setup_env(self, fw: str):
        from src.studio.envs import SPECS, setup_commands
        spec = SPECS[fw]
        try:
            cmds = setup_commands(fw)
        except RuntimeError as e:
            error(self, str(e))
            return
        if not confirm(self, f"Create / complete the conda environment '{spec.env_name}' for {spec.label}?\n\n"
                             f"This downloads {spec.size_note} and can take a long time. It runs as a background "
                             "job; this app's own environment is not changed.\n\nCommands:\n"
                             + "\n".join(" ".join(c[:3] + ["..."] if len(c) > 12 else c) for c in cmds)):
            return
        job = self.win.jobs.submit("env_setup", None, device="cpu", payload={"framework": fw})
        self.win.jobs.tick()
        JobProgressDialog(self, self.win.jobs, job["id"], f"Setting up {spec.label}",
                          on_done=lambda _j: self._check_env(fw), results_label="Check environment").show()

    def _change_ws(self):
        d = QFileDialog.getExistingDirectory(self, "Workspace folder", str(self.win.ws.root))
        if d:
            from PySide6.QtCore import QSettings
            QSettings().setValue("studio/workspace", d)
            QMessageBox.information(self, "Workspace", "The Studio will use this folder next time it opens.")
