"""Training setup page: dataset -> task -> model -> preset -> hyperparameters -> augmentation -> checks -> start."""
from __future__ import annotations

import json
import random
from pathlib import Path
from src.io.image_io import imread as _imread  # unicode-safe, EXIF orientation applied
from typing import Any, Dict, List, Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel,
    QLineEdit, QListWidget, QListWidgetItem, QPushButton, QSpinBox, QSplitter, QTableWidget,
    QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget, QAbstractItemView,
)

from .common import (ImageView, ParamForm, class_color, confirm, draw_overlays, error, numpy_to_pixmap, run_async)


# =============================================================== augmentation editor

class AugmentationEditor(QWidget):
    """Albumentations pipeline editor: add/enable/reorder/probabilities/params, presets, validation, preview."""

    def __init__(self, page):
        super().__init__()
        self.page = page
        self.adapter_id = "yolo"
        self.label_types: List[str] = []
        lay = QVBoxLayout(self)
        top = QHBoxLayout()
        self.add_combo = QComboBox()
        self.add_combo.setMinimumWidth(260)
        top.addWidget(QLabel("Add:"))
        top.addWidget(self.add_combo, 1)
        add = QPushButton("Add")
        add.clicked.connect(self._add)
        top.addWidget(add)
        self.preset = QComboBox()
        top.addWidget(QLabel("Preset:"))
        top.addWidget(self.preset)
        ap = QPushButton("Apply preset")
        ap.clicked.connect(self._apply_preset)
        top.addWidget(ap)
        lay.addLayout(top)

        split = QSplitter(Qt.Horizontal)
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["On", "Transform", "p", "Parameters (JSON)"])
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.verticalHeader().setVisible(False)
        self.table.itemChanged.connect(lambda *_: self._validate())
        ll.addWidget(self.table)
        btns = QHBoxLayout()
        for text, fn in (("Up", lambda: self._move(-1)), ("Down", lambda: self._move(1)), ("Remove", self._remove),
                         ("Clear", self._clear)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            btns.addWidget(b)
        btns.addStretch(1)
        ll.addLayout(btns)
        self.status = QLabel()
        self.status.setWordWrap(True)
        ll.addWidget(self.status)
        self.native_note = QLabel()
        self.native_note.setWordWrap(True)
        ll.addWidget(self.native_note)
        split.addWidget(left)

        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        prow = QHBoxLayout()
        self.seed = QSpinBox()
        self.seed.setRange(0, 10 ** 6)
        prow.addWidget(QLabel("Seed:"))
        prow.addWidget(self.seed)
        self.with_native = QCheckBox("Include native augmentation")
        self.with_native.setChecked(True)
        self.with_native.setToolTip("Approximation of the model's own flips/HSV/affine so the preview shows the "
                                    "combined effect (mosaic/mixup are not previewed).")
        prow.addWidget(self.with_native)
        b = QPushButton("Preview")
        b.clicked.connect(self.preview)
        prow.addWidget(b)
        b = QPushButton("Another image")
        b.clicked.connect(lambda: self.preview(new_image=True))
        prow.addWidget(b)
        prow.addStretch(1)
        rl.addLayout(prow)
        views = QHBoxLayout()
        self.before = ImageView()
        self.after = ImageView()
        views.addWidget(self.before)
        views.addWidget(self.after)
        rl.addLayout(views, 1)
        self.preview_info = QLabel("Augmentation is applied to the training split only.")
        self.preview_info.setWordWrap(True)
        rl.addWidget(self.preview_info)
        split.addWidget(right)
        split.setSizes([520, 520])
        lay.addWidget(split, 1)
        self._image_index: Optional[int] = None

    # -- configuration ------------------------------------------------------------
    def configure(self, adapter_id: str, label_types: List[str]):
        from src.studio.augment import available_ops, AUG_PRESETS
        self.adapter_id, self.label_types = adapter_id, list(label_types)
        self.add_combo.clear()
        model = self.add_combo.model()
        cat = None
        for op, reason in sorted(available_ops(adapter_id, label_types), key=lambda t: (t[0].category, t[0].label)):
            if op.category != cat:
                cat = op.category
                self.add_combo.addItem(f"— {cat} —", None)
                model.item(self.add_combo.count() - 1).setEnabled(False)
            self.add_combo.addItem(op.label + (f"  (unavailable: {reason})" if reason else ""), op.id)
            idx = self.add_combo.count() - 1
            self.add_combo.setItemData(idx, op.help + (f"\n\nNot available: {reason}" if reason else ""),
                                       Qt.ToolTipRole)
            if reason:
                model.item(idx).setEnabled(False)
        self.preset.clear()
        for name in AUG_PRESETS:
            self.preset.addItem(name)
        self._validate()

    def set_config(self, cfg: Dict[str, Any]):
        from src.studio.augment import CATALOG_BY_ID
        self.table.blockSignals(True)
        self.table.setRowCount(0)
        for e in cfg.get("ops") or []:
            op = CATALOG_BY_ID.get(e.get("op"))
            if op is None:
                continue
            self._append(op, e.get("enabled", True), e.get("p", op.default_p), e.get("params") or {})
        self.table.blockSignals(False)
        self._validate()

    def config(self) -> Dict[str, Any]:
        ops = []
        for r in range(self.table.rowCount()):
            op_id = self.table.item(r, 1).data(Qt.UserRole)
            enabled = self.table.item(r, 0).checkState() == Qt.Checked
            p = self.table.cellWidget(r, 2).value()
            try:
                params = json.loads(self.table.item(r, 3).text() or "{}")
            except ValueError:
                params = {"__invalid__": self.table.item(r, 3).text()}
            ops.append({"op": op_id, "enabled": enabled, "p": p, "params": params})
        return {"ops": ops}

    def _append(self, op, enabled=True, p=None, params=None):
        r = self.table.rowCount()
        self.table.insertRow(r)
        on = QTableWidgetItem()
        on.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled | Qt.ItemIsSelectable)
        on.setCheckState(Qt.Checked if enabled else Qt.Unchecked)
        self.table.setItem(r, 0, on)
        name = QTableWidgetItem(op.label)
        name.setData(Qt.UserRole, op.id)
        name.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
        name.setToolTip(op.help + "\n\nParameters:\n" + "\n".join(
            f"  {ap.name}: {ap.label} (default {ap.default}{', ' + ap.help if ap.help else ''})" for ap in op.params))
        self.table.setItem(r, 1, name)
        spin = QDoubleSpinBox()
        spin.setRange(0, 1)
        spin.setSingleStep(0.05)
        spin.setValue(op.default_p if p is None else float(p))
        spin.valueChanged.connect(lambda *_: self._validate())
        self.table.setCellWidget(r, 2, spin)
        given = {k: v for k, v in (params or {}).items()}
        self.table.setItem(r, 3, QTableWidgetItem(json.dumps(given)))

    def _add(self):
        from src.studio.augment import CATALOG_BY_ID
        op_id = self.add_combo.currentData()
        if op_id:
            self.table.blockSignals(True)
            self._append(CATALOG_BY_ID[op_id])
            self.table.blockSignals(False)
            self._validate()

    def _move(self, d):
        r = self.table.currentRow()
        t = r + d
        if r < 0 or not 0 <= t < self.table.rowCount():
            return
        cfg = self.config()["ops"]
        cfg[r], cfg[t] = cfg[t], cfg[r]
        self.set_config({"ops": cfg})
        self.table.selectRow(t)

    def _remove(self):
        r = self.table.currentRow()
        if r >= 0:
            self.table.removeRow(r)
            self._validate()

    def _clear(self):
        self.table.setRowCount(0)
        self._validate()

    def _apply_preset(self):
        from src.studio.augment import preset_config
        cfg = preset_config(self.preset.currentText(), self.adapter_id, self.label_types)
        self.set_config(cfg)
        if cfg.get("native") and self.page.native_form.schema is not None:
            self.page.native_form.set_values(cfg["native"])

    def _validate(self):
        from src.studio.augment import validate_pipeline
        _, errors, warnings = validate_pipeline(self.config(), self.adapter_id, self.label_types)
        msg = []
        if errors:
            msg.append("<span style='color:#d0463b'>" + "<br>".join(errors) + "</span>")
        if warnings:
            msg.append("<span style='color:#d97d1e'>" + "<br>".join(warnings) + "</span>")
        n = sum(1 for e in self.config()["ops"] if e["enabled"])
        msg.append(f"{n} transform(s) enabled. Only label-safe transforms are offered; geometric ones move "
                   "boxes, masks and points with the image.")
        self.status.setText("<br>".join(msg))
        return errors

    # -- preview -------------------------------------------------------------------
    def preview(self, new_image: bool = False):
        m = self.page.current_manifest()
        if m is None:
            error(self, "Select a dataset version first.")
            return
        train = [i for i, im in enumerate(m.images) if im.split == "train" and im.instances] or \
                [i for i, im in enumerate(m.images) if im.instances]
        if not train:
            error(self, "The dataset version has no annotated images.")
            return
        if new_image or self._image_index not in train:
            self._image_index = random.choice(train)
        im = m.images[self._image_index]
        cfg = self.config()
        cfg["native"] = self.page.native_form.values() if self.page.native_form.schema is not None else {}
        seed = self.seed.value()
        with_native = self.with_native.isChecked() and self.adapter_id in ("yolo", "rtdetr")
        ws_root = self.page.win.ws.root
        imgsz = self.page.param_form.values().get("imgsz")

        def work():
            import cv2
            from src.studio.augment import preview
            img = cv2.cvtColor(_imread(im.resolve_path(ws_root)), cv2.COLOR_BGR2RGB)
            base = preview(img, im.instances, {"ops": []}, seed=seed, include_native=False)
            res = preview(img, im.instances, cfg, seed=seed, include_native=with_native, imgsz=imgsz)
            return base, res

        def done(result):
            base, res = result
            self.before.set_pixmap(_overlay(base))
            self.after.set_pixmap(_overlay(res))
            self.preview_info.setText(f"{im.file_name}: applied {', '.join(res.applied) or 'nothing'}; "
                                      f"{res.dropped} object(s) left the image. Training split only.")

        run_async(work, done)


def _overlay(res):
    items = [{"kind": "mask", "mask": m, "color": class_color(c).name()} for c, m in res.masks]
    items += [{"kind": "box", "xyxy": b, "color": class_color(c).name()} for c, b in res.boxes]
    items += [{"kind": "point", "xy": xy, "color": "#ffffff"} for xy in res.keypoints]
    return draw_overlays(numpy_to_pixmap(res.image), items)


# =============================================================== page

class TrainPage(QWidget):
    def __init__(self, win):
        super().__init__()
        self.win = win
        self._manifest_cache: Dict[str, Any] = {}
        lay = QHBoxLayout(self)
        split = QSplitter(Qt.Horizontal)
        lay.addWidget(split)

        # ---- left: setup
        left = QWidget()
        ll = QVBoxLayout(left)
        box = QGroupBox("1. Data and model")
        form = QFormLayout(box)
        self.version = QComboBox()
        self.version.currentIndexChanged.connect(self._version_changed)
        form.addRow("Dataset version:", self.version)
        self.adapter = QComboBox()
        self.adapter.currentIndexChanged.connect(self._adapter_changed)
        form.addRow("Model family:", self.adapter)
        self.task = QComboBox()
        self.task.currentIndexChanged.connect(self._task_changed)
        form.addRow("Task:", self.task)
        self.variant = QComboBox()
        form.addRow("Model size:", self.variant)
        self.start_from = QComboBox()
        self.start_from.currentIndexChanged.connect(self._start_changed)
        form.addRow("Start from:", self.start_from)
        crow = QHBoxLayout()
        self.custom = QLineEdit()
        self.custom.setPlaceholderText("checkpoint to fine-tune")
        crow.addWidget(self.custom)
        b = QPushButton("...")
        b.clicked.connect(self._browse_ckpt)
        crow.addWidget(b)
        self.custom_row = QWidget()
        self.custom_row.setLayout(crow)
        form.addRow("Checkpoint:", self.custom_row)
        self.device = QComboBox()
        form.addRow("Device:", self.device)
        self.compat = QLabel()
        self.compat.setWordWrap(True)
        form.addRow(self.compat)
        ll.addWidget(box)

        box = QGroupBox("2. Preset")
        pl = QVBoxLayout(box)
        prow = QHBoxLayout()
        self.preset = QComboBox()
        prow.addWidget(self.preset, 1)
        b = QPushButton("Apply")
        b.clicked.connect(self._apply_preset)
        prow.addWidget(b)
        pl.addLayout(prow)
        self.preset_info = QLabel()
        self.preset_info.setWordWrap(True)
        pl.addWidget(self.preset_info)
        self.preset.currentIndexChanged.connect(self._preset_info)
        ll.addWidget(box)

        box = QGroupBox("3. Experiment")
        ef = QFormLayout(box)
        self.name = QLineEdit()
        self.tags = QLineEdit()
        self.tags.setPlaceholderText("comma separated")
        self.desc = QLineEdit()
        ef.addRow("Name:", self.name)
        ef.addRow("Tags:", self.tags)
        ef.addRow("Notes:", self.desc)
        from src.studio.tracking import mlflow_available, tensorboard_available
        self.track_tb = QCheckBox("TensorBoard")
        self.track_tb.setEnabled(tensorboard_available())
        self.track_tb.setToolTip("Log epochs to <workspace>/tensorboard (view with: tensorboard --logdir ...)"
                                 if tensorboard_available() else "Install the tensorboard package to use this")
        self.track_mlflow = QLineEdit()
        self.track_mlflow.setEnabled(mlflow_available())
        self.track_mlflow.setPlaceholderText("MLflow tracking URI, e.g. http://localhost:5000 or file:./mlruns"
                                             if mlflow_available() else "Install the mlflow package to log to MLflow")
        trow = QHBoxLayout()
        trow.addWidget(self.track_tb)
        trow.addWidget(self.track_mlflow, 1)
        ef.addRow("Also log to:", trow)
        ll.addWidget(box)

        box = QGroupBox("4. Checks")
        cl = QVBoxLayout(box)
        self.checks = QListWidget()
        cl.addWidget(self.checks)
        crow = QHBoxLayout()
        b = QPushButton("Run checks")
        b.clicked.connect(self.run_checks)
        crow.addWidget(b)
        self.start_btn = QPushButton("Start training")
        self.start_btn.setStyleSheet("font-weight: bold")
        self.start_btn.clicked.connect(self.start)
        crow.addWidget(self.start_btn)
        cl.addLayout(crow)
        ll.addWidget(box, 1)
        split.addWidget(left)

        # ---- right: parameters
        self.tabs = QTabWidget()
        self.param_form = ParamForm()
        self.tabs.addTab(self.param_form, "Hyperparameters")
        self.aug = AugmentationEditor(self)
        self.tabs.addTab(self.aug, "Augmentation")
        self.native_form = ParamForm()
        self.native_tab_index = self.tabs.addTab(self.native_form, "Model-native augmentation")
        cfg_tab = QWidget()
        cl = QVBoxLayout(cfg_tab)
        cl.addWidget(QLabel("Save or load the complete configuration (model, hyperparameters, augmentation) as "
                            "YAML/JSON. Loaded files are validated strictly; unknown parameters are rejected."))
        row = QHBoxLayout()
        for text, fn in (("Save config...", self._save_config), ("Load config...", self._load_config)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        row.addStretch(1)
        cl.addLayout(row)
        cl.addStretch(1)
        self.tabs.addTab(cfg_tab, "Config file")
        split.addWidget(self.tabs)
        split.setSizes([420, 980])
        self._populate_static()

    # -- population -----------------------------------------------------------------
    def _populate_static(self):
        from src.studio.adapters import list_adapters
        from src.studio.hardware import detect_devices, best_device
        self.adapter.blockSignals(True)
        self.adapter.clear()
        for a in list_adapters():
            self.adapter.addItem(a.display_name, a.id)
            self.adapter.setItemData(self.adapter.count() - 1,
                                     a.capabilities().description + f"\nLicence: {a.license}", Qt.ToolTipRole)
        self.adapter.blockSignals(False)
        self.device.clear()
        best = best_device()
        for d in detect_devices():
            self.device.addItem(d.label, d.id)
            if d.id == best.id:
                self.device.setCurrentIndex(self.device.count() - 1)
        self.start_from.addItem("Official pretrained weights", "official")
        self.start_from.addItem("Random initialisation (from scratch)", "scratch")
        self.start_from.addItem("Custom checkpoint", "custom")
        self.start_from.addItem("Registered model", "registry")
        self._adapter_changed()

    def refresh(self):
        from src.studio.dataset import DatasetStore
        from src.studio.tracking import load_settings
        tracking = load_settings(self.win.ws)
        self.track_tb.setChecked(bool(tracking["tensorboard"]) and self.track_tb.isEnabled())
        self.track_mlflow.setText(tracking["mlflow_uri"])
        cur = self.version.currentData()
        self.version.blockSignals(True)
        self.version.clear()
        store = DatasetStore(self.win.ws)
        for ds in store.list_datasets():
            for v in store.list_versions(ds["id"]):
                self.version.addItem(f"{ds['name']} · v{v['version']} ({v['num_images']} images)", v["id"])
        if cur:
            i = self.version.findData(cur)
            if i >= 0:
                self.version.setCurrentIndex(i)
        self.version.blockSignals(False)
        self._version_changed()

    def current_adapter(self):
        from src.studio.adapters import get_adapter
        return get_adapter(self.adapter.currentData())

    def current_manifest(self):
        vid = self.version.currentData()
        if not vid:
            return None
        if vid not in self._manifest_cache:
            from src.studio.dataset import DatasetStore
            self._manifest_cache[vid] = DatasetStore(self.win.ws).load_manifest(vid)
        return self._manifest_cache[vid]

    def _adapter_changed(self):
        ad = self.current_adapter()
        caps = ad.capabilities()
        self.task.blockSignals(True)
        self.task.clear()
        for t in caps.tasks:
            self.task.addItem(caps.task_labels.get(t, t), t)
        self.task.blockSignals(False)
        idx = self.start_from.findData("scratch")
        self.start_from.model().item(idx).setEnabled(caps.supports_scratch)
        self._task_changed()

    def _task_changed(self):
        ad, task = self.current_adapter(), self.task.currentData()
        if task is None:
            return
        self.variant.clear()
        for v in ad.variants(task):
            label = v.label + (f"  · {v.params_m:.1f}M params" if v.params_m else "") + ("  (recommended)"
                                                                                       if v.recommended else "")
            self.variant.addItem(label, v.id)
        dv = ad.default_variant(task)
        self.variant.setCurrentIndex(max(0, self.variant.findData(dv.id)))
        self.param_form.set_schema(ad.param_schema(task))
        native = ad.native_aug_schema(task)
        self.native_form.set_schema(native)
        self.tabs.setTabVisible(self.native_tab_index, bool(native.params))
        self.aug.configure(ad.id, ad.capabilities().aug_label_types.get(task, []))
        self.aug.set_config({"ops": []})
        self._presets()
        self._start_changed()
        self._compat()

    def _start_changed(self):
        mode = self.start_from.currentData()
        self.custom_row.setVisible(mode in ("custom", "registry"))
        if mode == "registry":
            from src.studio.registry import ModelRegistry
            models = ModelRegistry(self.win.ws).list(include_archived=False, task=self.task.currentData())
            models = [m for m in models if m["adapter"] == self.adapter.currentData() and m["trusted"]]
            if models:
                self.custom.setText(models[0]["checkpoint_path"])
                self.custom.setToolTip("\n".join(f"{m['name']} v{m['version']}: {m['checkpoint_path']}"
                                                 for m in models))

    def _browse_ckpt(self):
        if self.start_from.currentData() == "registry":
            from src.studio.registry import ModelRegistry
            from PySide6.QtWidgets import QInputDialog
            models = [m for m in ModelRegistry(self.win.ws).list(include_archived=False, task=self.task.currentData())
                      if m["adapter"] == self.adapter.currentData() and m["trusted"]]
            if not models:
                error(self, "No registered model for this family and task.")
                return
            labels = [f"{m['name']} v{m['version']} ({m['origin']})" for m in models]
            choice, ok = QInputDialog.getItem(self, "Registered model", "Start from:", labels, 0, False)
            if ok:
                self.custom.setText(models[labels.index(choice)]["checkpoint_path"])
            return
        path, _ = QFileDialog.getOpenFileName(self, "Checkpoint", "", "Checkpoints (*.pt *.pth)")
        if path:
            self.custom.setText(path)

    def _version_changed(self):
        self._presets()
        self._compat()

    def _compat(self):
        vid = self.version.currentData()
        if not vid or self.task.currentData() is None:
            self.compat.setText("Create a dataset version on the Datasets page first." if not vid else "")
            return
        v = self.win.ws.db.get("dataset_versions", vid)
        issues = self.current_adapter().dataset_compatibility(self.task.currentData(), v.get("stats") or {})
        colors = {"error": "#d0463b", "warning": "#d97d1e", "info": ""}
        self.compat.setText("<br>".join(f"<span style='color:{colors.get(s, '')}'>{m}</span>" for s, m in issues))

    def _vram(self) -> int:
        from src.studio.hardware import detect_devices
        dev = self.device.currentData()
        for d in detect_devices():
            if d.id == dev:
                return d.memory_total_mb if d.kind == "cuda" else 0
        return 0

    def _n_train(self) -> int:
        vid = self.version.currentData()
        if not vid:
            return 0
        v = self.win.ws.db.get("dataset_versions", vid)
        return int(((v.get("stats") or {}).get("splits", {}).get("train") or {}).get("images", 0))

    def _presets(self):
        from src.studio.presets import presets_for
        self.preset.blockSignals(True)
        self.preset.clear()
        self._preset_objs = presets_for(self.adapter.currentData(), self.task.currentData() or "", self._vram(),
                                        self._n_train())
        for p in self._preset_objs:
            self.preset.addItem(p.label, p.id)
        self.preset.addItem("Custom (keep the current values)", "custom")
        self.preset.blockSignals(False)
        self._preset_info()

    def _preset_info(self):
        i = self.preset.currentIndex()
        if 0 <= i < len(getattr(self, "_preset_objs", [])):
            p = self._preset_objs[i]
            self.preset_info.setText(f"{p.description}<br><i>Model:</i> {p.variant}; <i>augmentation:</i> "
                                     f"{p.augment_preset}" + ("<br>" + "<br>".join(p.notes) if p.notes else ""))
        else:
            self.preset_info.setText("Your own settings.")

    def _apply_preset(self):
        from src.studio.presets import apply_preset
        from src.studio.augment import preset_config
        i = self.preset.currentIndex()
        if not 0 <= i < len(self._preset_objs):
            return
        p = self._preset_objs[i]
        ad, task = self.current_adapter(), self.task.currentData()
        self.param_form.set_values(apply_preset(ad, task, p))
        j = self.variant.findData(p.variant)
        if j >= 0:
            self.variant.setCurrentIndex(j)
        cfg = preset_config(p.augment_preset, ad.id, ad.capabilities().aug_label_types.get(task, []))
        self.aug.set_config(cfg)
        if cfg.get("native") and self.native_form.schema is not None and self.native_form.schema.params:
            self.native_form.set_values(cfg["native"])

    # -- config files ------------------------------------------------------------------
    def _augment(self) -> Dict[str, Any]:
        cfg = self.aug.config()
        cfg["native"] = self.native_form.schema.diff_from_defaults(self.native_form.values()) \
            if self.native_form.schema is not None and self.native_form.schema.params else {}
        return cfg

    def _save_config(self):
        from src.studio.params import full_config_document, dump_config
        path, _ = QFileDialog.getSaveFileName(self, "Save config", "train_config.yaml", "YAML (*.yaml *.yml);;JSON (*.json)")
        if not path:
            return
        doc = full_config_document(self.adapter.currentData(), self.task.currentData(), self.variant.currentData(),
                                   self.param_form.values(), self._augment())
        Path(path).write_text(dump_config(doc, "json" if path.endswith(".json") else "yaml"), encoding="utf-8")

    def _load_config(self):
        from src.studio.params import split_config_document
        from src.studio.safety import load_yaml, load_json
        path, _ = QFileDialog.getOpenFileName(self, "Load config", "", "Config (*.yaml *.yml *.json)")
        if not path:
            return
        try:
            doc = load_json(Path(path)) if path.endswith(".json") else load_yaml(Path(path))
            header, params, augment = split_config_document(doc)
        except Exception as e:
            error(self, f"Could not read the config: {e}")
            return
        self.apply_config(header.get("adapter"), header.get("task"), header.get("model"), params, augment)

    def apply_config(self, adapter: Optional[str], task: Optional[str], variant: Optional[str],
                     params: Dict[str, Any], augment: Dict[str, Any]):
        problems = []
        if adapter:
            i = self.adapter.findData(adapter)
            if i < 0:
                error(self, f"Unknown model family '{adapter}'")
                return
            self.adapter.setCurrentIndex(i)
        if task:
            i = self.task.findData(task)
            if i < 0:
                error(self, f"Task '{task}' is not supported by this model family")
                return
            self.task.setCurrentIndex(i)
        if variant:
            i = self.variant.findData(variant)
            if i >= 0:
                self.variant.setCurrentIndex(i)
            else:
                problems.append(f"unknown model variant {variant}")
        clean, errors = self.param_form.schema.validate(params or {}, fill_defaults=True)
        problems += errors
        self.param_form.set_values({k: v for k, v in clean.items()})
        self.aug.set_config(augment or {})
        native = (augment or {}).get("native") or {}
        if native and self.native_form.schema is not None:
            nclean, nerr = self.native_form.schema.validate(native)
            problems += nerr
            self.native_form.set_values(nclean)
        if problems:
            error(self, "Some values were rejected:\n" + "\n".join(problems))

    def load_experiment(self, exp: Dict[str, Any]):
        """Prefill from an existing experiment (duplicate / relaunch)."""
        self.refresh()
        i = self.version.findData(exp["dataset_version_id"])
        if i >= 0:
            self.version.setCurrentIndex(i)
        self.apply_config(exp["adapter"], exp["task"], exp["model_variant"], exp.get("config") or {},
                          exp.get("augment") or {})
        pre = exp.get("pretrained") or "official"
        if pre in ("official", "scratch"):
            self.start_from.setCurrentIndex(self.start_from.findData(pre))
        else:
            self.start_from.setCurrentIndex(self.start_from.findData("custom"))
            self.custom.setText(pre)
        self.name.setText(exp["name"] + " (copy)")
        self.tags.setText(", ".join(exp.get("tags") or []))
        self.desc.setText(f"Duplicated from {exp['id']}")

    # -- checks / start ------------------------------------------------------------------
    def _pretrained(self) -> str:
        mode = self.start_from.currentData()
        if mode in ("custom", "registry"):
            return self.custom.text().strip()
        return mode

    def run_checks(self) -> list:
        from src.studio.preflight import run_preflight
        self.checks.clear()
        vid = self.version.currentData()
        if not vid:
            self.checks.addItem("error: no dataset version selected. Open your project in the annotation tool, "
                                "then Datasets > New version from current project...")
            return [("error", "dataset", "no dataset version")]
        self.aug._validate()  # Refreshes the augmentation status line; preflight repeats the check
        checks = run_preflight(self.win.ws, self.adapter.currentData(), self.task.currentData(),
                               self.variant.currentData(), self._pretrained(), vid, self.param_form.values(),
                               self._augment(), self.device.currentData())
        if self.start_from.currentData() in ("custom", "registry") and not self._pretrained():
            checks.insert(0, ("error", "weights", "Choose the checkpoint to start from"))
        colors = {"error": "#d0463b", "warning": "#d97d1e", "info": "#8a8a8a"}
        for sev, _code, msg in checks:
            it = QListWidgetItem(f"{sev}: {msg}")
            from PySide6.QtGui import QColor
            it.setForeground(QColor(colors.get(sev, "#8a8a8a")))
            self.checks.addItem(it)
        if not checks:
            self.checks.addItem("All checks passed.")
        return checks

    def start(self):
        checks = self.run_checks()
        if not self.version.currentData():
            if confirm(self, "Training needs a dataset version, and this workspace has none selected.\n\n"
                             "Open your annotated project in the annotation tool, then on the Datasets page click "
                             "'New version from current project...'.\n\nGo to the Datasets page now?", "Start training"):
                self.win.goto("datasets")
            return
        if any(c[0] == "error" for c in checks):
            error(self, "Fix the errors listed under Checks first.")
            return
        warns = [c[2] for c in checks if c[0] == "warning"]
        if warns and not confirm(self, "Warnings:\n\n" + "\n".join(warns) + "\n\nStart anyway?"):
            return
        ad, task = self.current_adapter(), self.task.currentData()
        params, errors = ad.validate_config(task, self.param_form.values())
        if errors:
            error(self, "\n".join(errors))
            return
        from src.studio.augment import validate_pipeline
        augment, aerr, _ = validate_pipeline(self._augment(), ad.id, ad.capabilities().aug_label_types.get(task, []))
        if aerr:
            error(self, "\n".join(aerr))
            return
        tags = [t.strip() for t in self.tags.text().split(",") if t.strip()]
        from src.studio.tracking import load_settings, save_settings
        tracking = load_settings(self.win.ws)
        tracking.update(tensorboard=self.track_tb.isChecked(), mlflow_uri=self.track_mlflow.text().strip())
        save_settings(self.win.ws, tracking)
        exp = self.win.jobs.create_experiment(
            self.name.text().strip() or f"{self.variant.currentData()} {task}", ad.id, task,
            self.variant.currentData(), self._pretrained(), self.version.currentData(), params, augment,
            description=self.desc.text(), tags=tags)
        job = self.win.jobs.submit("train", exp["id"], device=self.device.currentData())
        self.win.jobs.tick()
        page = self.win.goto("experiments")
        page.select(exp["id"])
        self.win.statusBar().showMessage(f"Queued {exp['name']} ({job['id']})", 5000)
