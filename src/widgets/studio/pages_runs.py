"""Experiments page: list/search, live monitoring, control, reproducibility record, comparison, HPO."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from PySide6.QtCore import Qt
from PySide6.QtGui import QTextCursor
from PySide6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit, QPlainTextEdit, QProgressBar, QPushButton, QSpinBox, QSplitter, QTabWidget,
    QVBoxLayout, QWidget,
)

from .common import (Chart, Table, confirm, error, fill_kv, fmt_duration, fmt_num, fmt_time, kv_table,
                     run_async, show_folder)


def _metric_series(rows: List[Dict[str, Any]], keys: List[str]) -> Dict[str, tuple]:
    out = {}
    for k in keys:
        xs = [r["epoch"] for r in rows if k in r["metrics"]]
        ys = [r["metrics"][k] for r in rows if k in r["metrics"]]
        if xs:
            out[k] = (xs, ys)
    return out


class ExperimentsPage(QWidget):
    def __init__(self, win):
        super().__init__()
        self.win = win
        self._exp_id: Optional[str] = None
        self._last_sig = None
        lay = QVBoxLayout(self)
        bar = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search name, tag, model, notes...")
        self.search.textChanged.connect(self.refresh)
        bar.addWidget(self.search, 1)
        self.status_filter = QComboBox()
        self.status_filter.addItems(["all", "running", "queued", "completed", "stopped", "failed", "interrupted",
                                     "created", "cancelled"])
        self.status_filter.currentTextChanged.connect(self.refresh)
        bar.addWidget(self.status_filter)
        self.hide_trials = QComboBox()
        self.hide_trials.addItems(["Hide HPO trials", "Show HPO trials"])
        self.hide_trials.currentIndexChanged.connect(self.refresh)
        bar.addWidget(self.hide_trials)
        lay.addLayout(bar)

        split = QSplitter(Qt.Vertical)
        self.table = Table([("Name", "name"), ("Model", "model_variant"), ("Task", "task"), ("Status", "status"),
                            ("Primary metric", lambda r: _primary(r)), ("Dataset", lambda r: _version_label(self, r)),
                            ("Tags", lambda r: ", ".join(r.get("tags") or [])),
                            ("Created", lambda r: fmt_time(r["created_at"])),
                            ("Duration", lambda r: fmt_duration((r.get("finished_at") or time.time()) -
                                                                r["started_at"]) if r.get("started_at") else "")],
                           multi=True)
        self.table.itemSelectionChanged.connect(self._selected)
        from PySide6.QtGui import QKeySequence, QShortcut
        QShortcut(QKeySequence.Delete, self.table, activated=self._delete)
        split.addWidget(self.table)

        detail = QWidget()
        self.detail = detail
        dl = QVBoxLayout(detail)
        dl.setContentsMargins(0, 0, 0, 0)
        actions = QHBoxLayout()
        self.title = QLabel()
        actions.addWidget(self.title, 1)
        self.buttons = {}
        for key, text, fn in (("stop", "Stop", self._stop), ("kill", "Force stop", lambda: self._stop(True)),
                              ("resume", "Resume", self._resume), ("dup", "Duplicate / edit", self._duplicate),
                              ("rerun", "Relaunch", self._relaunch), ("hpo", "Optimise...", self._hpo),
                              ("eval", "Evaluate model", self._evaluate), ("tags", "Tags && notes...", self._tags),
                              ("export", "Export config...", self._export_config),
                              ("report", "Save report", self._save_report),
                              ("compare", "Compare selected", self._compare),
                              ("delete", "Delete...", self._delete)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            actions.addWidget(b)
            self.buttons[key] = b
        dl.addLayout(actions)
        prow = QHBoxLayout()
        self.progress = QProgressBar()
        prow.addWidget(self.progress, 1)
        self.eta = QLabel()
        prow.addWidget(self.eta)
        dl.addLayout(prow)
        self.tabs = QTabWidget()
        charts = QWidget()
        cg = QVBoxLayout(charts)
        row1 = QHBoxLayout()
        self.loss_chart = Chart()
        self.metric_chart = Chart()
        row1.addWidget(self.loss_chart)
        row1.addWidget(self.metric_chart)
        cg.addLayout(row1)
        row2 = QHBoxLayout()
        self.lr_chart = Chart()
        self.res_chart = Chart()
        row2.addWidget(self.lr_chart)
        row2.addWidget(self.res_chart)
        cg.addLayout(row2)
        self.tabs.addTab(charts, "Monitor")
        self.epochs = Table([("Epoch", "epoch")])
        self.tabs.addTab(self.epochs, "Epochs")
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.tabs.addTab(self.log, "Log")
        self.record = kv_table({})
        self.tabs.addTab(self.record, "Reproducibility record")
        self.ckpts = Table([("File", "name"), ("Size (MB)", "mb"), ("Modified", lambda r: fmt_time(r["mtime"]))])
        self.tabs.addTab(self.ckpts, "Checkpoints")
        self.trials = Table([("Trial", "number"), ("State", "state"), ("Value", "value"),
                             ("Params", lambda r: json.dumps(r.get("params"))),
                             ("Experiment", lambda r: (r.get("metrics") or {}).get("experiment_id"))])
        self.tabs.addTab(self.trials, "HPO studies")
        dl.addWidget(self.tabs, 1)
        split.addWidget(detail)
        split.setSizes([260, 600])
        lay.addWidget(split)

    # -- data -------------------------------------------------------------------------
    def refresh(self):
        q = "SELECT * FROM experiments"
        args: list = []
        where = []
        st = self.status_filter.currentText()
        if st != "all":
            where.append("status = ?")
            args.append(st)
        if self.hide_trials.currentIndex() == 0:
            where.append("hpo_study_id IS NULL")
        if where:
            q += " WHERE " + " AND ".join(where)
        rows = self.win.ws.db.query(q + " ORDER BY created_at DESC", tuple(args))
        text = self.search.text().strip().lower()
        if text:
            rows = [r for r in rows if text in " ".join(str(r.get(k) or "") for k in
                                                         ("name", "model_variant", "task", "notes", "description",
                                                          "id")).lower() or
                    any(text in t.lower() for t in (r.get("tags") or []))]
        self.table.set_rows(rows)
        if self._exp_id:
            self._load_detail(force=True)

    def select(self, exp_id: str):
        self._exp_id = exp_id
        self.status_filter.setCurrentText("all")
        self.refresh()
        for r in range(self.table.rowCount()):
            row = self.table._rows[self.table.item(r, 0).data(Qt.UserRole)]
            if row["id"] == exp_id:
                self.table.selectRow(r)
                break

    def _selected(self):
        row = self.table.current_row()
        if row:
            self._exp_id = row["id"]
            self._last_sig = None
            self.detail.setVisible(True)
            self._load_detail(force=True)

    def live_refresh(self):
        if self._exp_id:
            exp = self.win.ws.db.get("experiments", self._exp_id)
            if exp and exp["status"] in ("queued", "running", "starting"):
                self._load_detail()
                self.table.set_rows(self.table._rows and [self.win.ws.db.get("experiments", r["id"]) or r
                                                          for r in self.table._rows])

    def _job(self, exp_id) -> Optional[Dict[str, Any]]:
        jobs = [j for j in self.win.jobs.jobs_for_experiment(exp_id) if j["kind"] == "train"]
        return jobs[0] if jobs else None

    def _load_detail(self, force: bool = False):
        db = self.win.ws.db
        exp = db.get("experiments", self._exp_id)
        if not exp:
            return
        job = self._job(exp["id"])
        rows = db.query("SELECT epoch, metrics_json FROM epoch_metrics WHERE experiment_id = ? ORDER BY epoch",
                        (exp["id"],))
        sig = (len(rows), job and (job["status"], job.get("progress"), job.get("heartbeat_at")))
        if not force and sig == self._last_sig:
            return
        self._last_sig = sig
        self.title.setText(f"<b>{exp['name']}</b> · {exp['adapter']}/{exp['task']} · {exp['model_variant']} · "
                           f"<span style='color:#8a8a8a'>{exp['id']}</span>")
        active = job is not None and job["status"] in ("queued", "starting", "running")
        self.buttons["stop"].setEnabled(active)
        self.buttons["kill"].setEnabled(active and job["status"] != "queued")
        self.buttons["resume"].setEnabled(not active and bool(exp.get("last_checkpoint")) and
                                          exp["status"] in ("stopped", "interrupted", "failed"))
        self.buttons["eval"].setEnabled(bool(self._model_of(exp["id"])))
        if job:
            self.progress.setValue(int(100 * (job.get("progress") or 0)))
            self.progress.setFormat(f"{job['status']} · {job.get('message') or ''} · %p%")
            eta = ""
            if job["status"] == "running" and job.get("started_at") and (job.get("progress") or 0) > 0.02:
                elapsed = time.time() - job["started_at"]
                eta = f"elapsed {fmt_duration(elapsed)} · ETA {fmt_duration(elapsed / job['progress'] - elapsed)}"
            if job.get("error"):
                eta = f"<span style='color:#d0463b'>{job['error'][:300]}</span>"
            self.eta.setText(eta)
        else:
            self.progress.setValue(0)
            self.progress.setFormat(exp["status"])
            self.eta.setText("")
        metrics = [dict(epoch=r["epoch"], metrics=r["metrics"]) for r in rows]
        keys = sorted({k for r in metrics for k in r["metrics"]})
        losses = [k for k in keys if "loss" in k]
        quality = [k for k in keys if any(s in k for s in ("mAP", "precision", "recall", "f1", "iou", "dice"))
                   and "loss" not in k and "instances" not in k]
        lrs = [k for k in keys if k.startswith("lr")]
        if metrics:
            self.loss_chart.lines(_metric_series(metrics, losses), "Losses")
            primary = _primary_key(exp)
            show = [k for k in quality if k in (primary, "mAP50", "mAP50_95", "mask_mAP50_95", "precision", "recall",
                                                "val/miou", "val/iou_box", "val/iou_point")]
            self.metric_chart.lines(_metric_series(metrics, show or quality[:6]), "Validation metrics")
            self.lr_chart.lines(_metric_series(metrics, lrs), "Learning rate", logy=False)
        else:
            for c in (self.loss_chart, self.metric_chart, self.lr_chart):
                c.message("No epochs recorded yet")
        if job:
            samples = db.query("SELECT t, sample_json FROM resource_samples WHERE job_id = ? ORDER BY t", (job["id"],))
            if samples:
                t0 = samples[0]["t"]
                xs = [(s["t"] - t0) / 60 for s in samples]
                series = {"CPU %": (xs, [s["sample"].get("cpu_percent", 0) for s in samples]),
                          "RAM GB": (xs, [s["sample"].get("ram_used_gb", 0) for s in samples])}
                g = [s["sample"].get("gpus") or [] for s in samples]
                if any(g):
                    series["GPU %"] = (xs, [x[0]["util"] if x else 0 for x in g])
                    series["VRAM GB"] = (xs, [x[0]["mem_used_mb"] / 1024 if x else 0 for x in g])
                self.res_chart.lines(series, "Resources", xlabel="minutes")
            else:
                self.res_chart.message("No resource samples")
        cols = [("Epoch", "epoch")] + [(k, (lambda r, k=k: r["metrics"].get(k))) for k in keys]
        self.epochs.columns = cols
        self.epochs.setColumnCount(len(cols))
        self.epochs.setHorizontalHeaderLabels([c[0] for c in cols])
        self.epochs.set_rows(metrics)
        if job:
            log = self.win.jobs.read_log(job["id"], max_bytes=60_000)
            if log != self.log.toPlainText():
                self.log.setPlainText(log)
                self.log.moveCursor(QTextCursor.MoveOperation.End)
        rec = {"id": exp["id"], "status": exp["status"], "adapter": exp["adapter"], "task": exp["task"],
               "model": exp["model_variant"], "start weights": exp.get("pretrained"),
               "dataset version": exp["dataset_version_id"], "seed": exp.get("seed"),
               "parent": exp.get("parent_id"), "hpo study": exp.get("hpo_study_id"), "run dir": exp.get("run_dir"),
               "best checkpoint": exp.get("best_checkpoint"), "last checkpoint": exp.get("last_checkpoint")}
        for k, v in (exp.get("config") or {}).items():
            rec[f"param.{k}"] = v
        rec["augmentation"] = exp.get("augment")
        for k, v in (exp.get("env") or {}).items():
            rec[f"env.{k}"] = v
        for k, v in (exp.get("hardware") or {}).items():
            rec[f"hw.{k}"] = v
        for k, v in (exp.get("best_metrics") or {}).items():
            rec[f"result.{k}"] = v
        fill_kv(self.record, rec)
        files = []
        run_dir = Path(exp.get("run_dir") or "")
        if run_dir.exists():
            for f in sorted(run_dir.rglob("*.pt")):
                st = f.stat()
                files.append({"name": str(f.relative_to(run_dir)), "mb": round(st.st_size / 2 ** 20, 1),
                              "mtime": st.st_mtime})
        self.ckpts.set_rows(files)
        studies = db.query("SELECT * FROM hpo_studies WHERE experiment_id = ? ORDER BY created_at DESC", (exp["id"],))
        trials = []
        for s in studies:
            trials += db.query("SELECT * FROM hpo_trials WHERE study_id = ? ORDER BY number", (s["id"],))
        self.trials.set_rows(trials)

    def _model_of(self, exp_id: str) -> Optional[Dict[str, Any]]:
        rows = self.win.ws.db.query("SELECT id FROM models WHERE experiment_id = ? ORDER BY created_at DESC",
                                    (exp_id,))
        return rows[0] if rows else None

    # -- actions ------------------------------------------------------------------------
    def _stop(self, force: bool = False):
        job = self._job(self._exp_id) if self._exp_id else None
        if not job:
            return
        if force and not confirm(self, "Force stop kills the process now; progress since the last checkpoint is "
                                       "lost. Continue?"):
            return
        self.win.jobs.cancel(job["id"], force=force)
        self._load_detail(force=True)

    def _resume(self):
        try:
            self.win.jobs.resume(self._exp_id)
            self.win.jobs.tick()
        except Exception as e:
            error(self, str(e))
        self._load_detail(force=True)

    def _duplicate(self):
        exp = self.win.ws.db.get("experiments", self._exp_id) if self._exp_id else None
        if exp:
            self.win.goto("train").load_experiment(exp)

    def _relaunch(self):
        exp = self.win.ws.db.get("experiments", self._exp_id) if self._exp_id else None
        if not exp:
            return
        devices = [j["device"] for j in self.win.jobs.jobs_for_experiment(exp["id"])] or ["cpu"]
        new = self.win.jobs.create_experiment(exp["name"] + " (rerun)", exp["adapter"], exp["task"],
                                              exp["model_variant"], exp.get("pretrained") or "",
                                              exp["dataset_version_id"], exp.get("config") or {},
                                              exp.get("augment") or {}, seed=exp.get("seed"),
                                              tags=exp.get("tags") or [], parent_id=exp["id"],
                                              description=f"Relaunch of {exp['id']}")
        self.win.jobs.submit("train", new["id"], device=devices[0])
        self.win.jobs.tick()
        self.select(new["id"])

    def _tags(self):
        exp = self.win.ws.db.get("experiments", self._exp_id) if self._exp_id else None
        if not exp:
            return
        d = QDialog(self)
        d.setWindowTitle("Tags and notes")
        f = QFormLayout(d)
        tags = QLineEdit(", ".join(exp.get("tags") or []))
        notes = QPlainTextEdit(exp.get("notes") or "")
        f.addRow("Tags:", tags)
        f.addRow("Notes:", notes)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(d.accept)
        bb.rejected.connect(d.reject)
        f.addRow(bb)
        if d.exec() == QDialog.Accepted:
            self.win.ws.db.update("experiments", exp["id"], {
                "tags_json": [t.strip() for t in tags.text().split(",") if t.strip()],
                "notes": notes.toPlainText()})
            self.refresh()

    def _save_report(self):
        """(Re)write this run's report folder beside the annotation project: config, curves, every evaluation."""
        if not self._exp_id:
            return
        from src.studio.reports import write_all_reports
        ws, exp_id = self.win.ws, self._exp_id
        self.buttons["report"].setEnabled(False)

        def done(folder):
            self.buttons["report"].setEnabled(True)
            if folder:
                show_folder(self, "Report saved", f"The run's curves, metrics and settings are in:\n{folder}", folder)

        def failed(message):
            self.buttons["report"].setEnabled(True)
            error(self, f"Could not write the report:\n{message}")

        run_async(lambda: write_all_reports(ws, exp_id), done, failed)

    def _export_config(self):
        from src.studio.params import full_config_document, dump_config
        exp = self.win.ws.db.get("experiments", self._exp_id) if self._exp_id else None
        if not exp:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export config", f"{exp['name']}.yaml",
                                              "YAML (*.yaml);;JSON (*.json)")
        if path:
            doc = full_config_document(exp["adapter"], exp["task"], exp["model_variant"], exp.get("config") or {},
                                       exp.get("augment") or {})
            doc["reproducibility"] = {"experiment_id": exp["id"], "dataset_version_id": exp["dataset_version_id"],
                                      "seed": exp.get("seed"), "pretrained": exp.get("pretrained"),
                                      "env": exp.get("env"), "hardware": exp.get("hardware")}
            Path(path).write_text(dump_config(doc, "json" if path.endswith(".json") else "yaml"), encoding="utf-8")

    def _evaluate(self):
        m = self._model_of(self._exp_id) if self._exp_id else None
        if m:
            self.win.goto("models").select(m["id"])

    def _delete(self):
        rows = self.table.selected_rows() or ([self.win.ws.db.get("experiments", self._exp_id)]
                                              if self._exp_id else [])
        rows = [r for r in rows if r]
        if not rows:
            return
        jobs = self.win.jobs
        infos = {r["id"]: jobs.deletion_summary(r["id"]) for r in rows}
        busy = [r["name"] for r in rows if infos[r["id"]]["active_jobs"]]
        if busy:
            error(self, "Stop these experiments first (they have a queued or running job):\n\n" + "\n".join(busy))
            return
        n_trials = sum(len(i["experiments"]) - 1 for i in infos.values())
        models = [m for i in infos.values() for m in i["models"]]
        names = "\n".join(f"  • {r['name']}  ({r['status']})" for r in rows[:12])
        if len(rows) > 12:
            names += f"\n  … and {len(rows) - 12} more"
        text = (f"Delete {len(rows)} experiment(s)?\n\n{names}\n\n"
                "This removes their run folders (checkpoints, plots), job logs, epoch metrics and resource "
                "history. It cannot be undone.")
        if n_trials:
            text += f"\n\nIncludes {n_trials} HPO trial experiment(s) and their Optuna studies."
        d = QDialog(self)
        d.setWindowTitle("Delete experiments")
        v = QVBoxLayout(d)
        lab = QLabel(text)
        lab.setWordWrap(True)
        v.addWidget(lab)
        from PySide6.QtWidgets import QCheckBox
        also = QCheckBox(f"Also delete the {len(models)} registered model(s) trained by them: "
                         + ", ".join(f"{m['name']} v{m['version']}" for m in models[:5])
                         + (" …" if len(models) > 5 else ""))
        also.setVisible(bool(models))
        v.addWidget(also)
        if models:
            keep = QLabel("Unticked, the models stay in the registry (they keep their own checkpoint copy).")
            keep.setStyleSheet("color: #8a8a8a")
            keep.setWordWrap(True)
            v.addWidget(keep)
        bb = QDialogButtonBox(QDialogButtonBox.Cancel)
        ok = bb.addButton("Delete", QDialogButtonBox.DestructiveRole)
        ok.clicked.connect(d.accept)
        bb.rejected.connect(d.reject)
        v.addWidget(bb)
        if d.exec() != QDialog.Accepted:
            return
        failed = []
        for r in rows:
            try:
                if self.win.ws.db.get("experiments", r["id"]):  # may already be gone as another one's HPO trial
                    jobs.delete_experiment(r["id"], delete_models=also.isChecked(), confirm=True)
            except Exception as e:
                failed.append(f"{r['name']}: {e}")
        self._exp_id = None
        self._last_sig = None
        self.detail.setVisible(False)  # until another experiment is selected
        self.refresh()
        if failed:
            error(self, "Some experiments could not be deleted:\n\n" + "\n".join(failed))
        else:
            self.win.statusBar().showMessage(f"Deleted {len(rows)} experiment(s)", 5000)

    def _compare(self):
        rows = self.table.selected_rows()
        if len(rows) < 2:
            error(self, "Select two or more experiments (Ctrl+click) to compare.")
            return
        CompareDialog(self, rows).exec()

    def _hpo(self):
        exp = self.win.ws.db.get("experiments", self._exp_id) if self._exp_id else None
        if not exp:
            return
        d = HpoDialog(self, exp)
        if d.exec() == QDialog.Accepted:
            self.refresh()


def _primary_key(exp) -> str:
    from src.studio.adapters import get_adapter
    try:
        return get_adapter(exp["adapter"]).capabilities().primary_metric.get(exp["task"], "")
    except Exception:
        return ""


def _primary(exp) -> str:
    k = _primary_key(exp)
    v = (exp.get("best_metrics") or {}).get(k)
    return f"{k} {fmt_num(v)}" if v is not None else ""


def _version_label(page, exp) -> str:
    v = page.win.ws.db.get("dataset_versions", exp["dataset_version_id"]) if exp.get("dataset_version_id") else None
    if not v:
        return "(deleted dataset)" if exp.get("dataset_version_id") else ""
    ds = page.win.ws.db.get("datasets", v["dataset_id"])
    return f"{ds['name'] if ds else '?'} v{v['version']}"


class CompareDialog(QDialog):
    def __init__(self, page, exps: List[Dict[str, Any]]):
        super().__init__(page)
        self.setWindowTitle("Compare experiments")
        self.resize(1200, 800)
        db = page.win.ws.db
        lay = QVBoxLayout(self)
        data = {e["id"]: db.query("SELECT epoch, metrics_json FROM epoch_metrics WHERE experiment_id = ? ORDER BY "
                                  "epoch", (e["id"],)) for e in exps}
        keys = sorted({k for rows in data.values() for r in rows for k in r["metrics"]})
        row = QHBoxLayout()
        self.metric = QComboBox()
        self.metric.addItems(keys)
        pk = _primary_key(exps[0])
        if pk in keys:
            self.metric.setCurrentText(pk)
        row.addWidget(QLabel("Metric:"))
        row.addWidget(self.metric)
        row.addStretch(1)
        lay.addLayout(row)
        self.chart = Chart(height=3.5)
        lay.addWidget(self.chart, 2)
        self.exps, self.data = exps, data
        self.metric.currentTextChanged.connect(self._plot)
        self._plot()
        # parameter / result table: only rows that differ are highlighted first
        params = sorted({k for e in exps for k in (e.get("config") or {})})
        results = sorted({k for e in exps for k in (e.get("best_metrics") or {})})
        cols = [("Field", "field")] + [(e["name"][:30], e["id"]) for e in exps]
        rows = []
        for k in ["model_variant", "dataset_version_id", "seed", "pretrained"]:
            rows.append({"field": k, **{e["id"]: e.get(k) for e in exps}})
        for k in params:
            vals = {e["id"]: (e.get("config") or {}).get(k) for e in exps}
            if len({json.dumps(v, default=str) for v in vals.values()}) > 1:
                rows.append({"field": f"param.{k}", **vals})
        rows.append({"field": "augmentation", **{e["id"]: ", ".join(o["op"] for o in (e.get("augment") or {}).get(
            "ops", []) if o.get("enabled", True)) for e in exps}})
        for k in results:
            rows.append({"field": f"result.{k}", **{e["id"]: (e.get("best_metrics") or {}).get(k) for e in exps}})
        t = Table(cols)
        t.set_rows(rows)
        lay.addWidget(QLabel("Settings that differ, and final results:"))
        lay.addWidget(t, 2)

    def _plot(self):
        k = self.metric.currentText()
        series = {}
        for e in self.exps:
            rows = self.data[e["id"]]
            xs = [r["epoch"] for r in rows if k in r["metrics"]]
            series[e["name"][:40]] = (xs, [r["metrics"][k] for r in rows if k in r["metrics"]])
        self.chart.lines(series, k)


class HpoDialog(QDialog):
    """Create and launch an Optuna study from an experiment (objective = validation metric only)."""

    def __init__(self, page, exp: Dict[str, Any]):
        super().__init__(page)
        from src.studio.adapters import get_adapter
        from src.studio.hpo import suggest_space
        from src.studio.params import dump_config
        self.page, self.exp = page, exp
        self.setWindowTitle(f"Hyperparameter optimisation — {exp['name']}")
        self.resize(760, 680)
        ad = get_adapter(exp["adapter"])
        f = QFormLayout(self)
        f.addRow(QLabel("Each trial is a full training run on the train split, scored on the <b>validation</b> "
                        "split. The test split is never used for tuning."))
        self.sampler = QComboBox()
        for k, lab in (("bayesian", "Bayesian (TPE)"), ("random", "Random"), ("grid", "Grid")):
            self.sampler.addItem(lab, k)
        f.addRow("Search:", self.sampler)
        self.pruner = QComboBox()
        for k, lab in (("median", "Median (stop trials below the median)"), ("halving", "Successive halving"),
                       ("none", "No pruning")):
            self.pruner.addItem(lab, k)
        f.addRow("Early stopping of trials:", self.pruner)
        self.trials = QSpinBox()
        self.trials.setRange(1, 1000)
        self.trials.setValue(12)
        f.addRow("Number of trials:", self.trials)
        self.epochs = QSpinBox()
        self.epochs.setRange(0, 10000)
        self.epochs.setValue(min(30, int((exp.get("config") or {}).get("epochs", 30))))
        self.epochs.setSpecialValueText("same as the experiment")
        f.addRow("Epochs per trial:", self.epochs)
        self.timeout = QDoubleSpinBox()
        self.timeout.setRange(0, 1000)
        self.timeout.setSuffix(" h")
        self.timeout.setSpecialValueText("no limit")
        f.addRow("Time budget:", self.timeout)
        self.grid_points = QSpinBox()
        self.grid_points.setRange(2, 10)
        self.grid_points.setValue(3)
        f.addRow("Grid points per range:", self.grid_points)
        self.objective = QComboBox()
        for k in ad.capabilities().metrics.get(exp["task"], []):
            if not k.startswith("test") and "loss" not in k:
                self.objective.addItem(k)
        pk = ad.capabilities().primary_metric.get(exp["task"], "")
        if self.objective.findText(pk) < 0:
            self.objective.insertItem(0, pk)
        self.objective.setCurrentText(pk)
        f.addRow("Objective (maximised):", self.objective)
        self.space = QPlainTextEdit(dump_config(suggest_space(ad, exp["task"]), "yaml"))
        self.space.setToolTip("name: {type: float|int|categorical, low, high, log, step, choices}. "
                              "Use native.<name> for model-native augmentation settings.")
        f.addRow("Search space (YAML):", self.space)
        self.device = QComboBox()
        from src.studio.hardware import detect_devices
        for d in detect_devices():
            self.device.addItem(d.label, d.id)
        f.addRow("Device:", self.device)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setText("Start study")
        bb.accepted.connect(self._start)
        bb.rejected.connect(self.reject)
        f.addRow(bb)

    def _start(self):
        from src.studio.hpo import create_study
        from src.studio.params import parse_config
        try:
            space = parse_config(self.space.toPlainText())
            st = create_study(self.page.win.ws, self.exp["id"], space, sampler=self.sampler.currentData(),
                              pruner=self.pruner.currentData(), n_trials=self.trials.value(),
                              timeout_s=self.timeout.value() * 3600 or None,
                              epochs_per_trial=self.epochs.value() or None, objective=self.objective.currentText(),
                              grid_points=self.grid_points.value())
        except Exception as e:
            error(self, f"Invalid study: {e}")
            return
        self.page.win.jobs.submit("hpo", self.exp["id"], device=self.device.currentData(),
                                  payload={"study_id": st["id"]})
        self.page.win.jobs.tick()
        self.accept()
