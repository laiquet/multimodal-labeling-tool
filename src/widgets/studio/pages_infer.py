"""Inference playground and active-learning pages."""
from __future__ import annotations

import json
import time
from pathlib import Path
from src.io.image_io import imread as _imread  # unicode-safe, EXIF orientation applied
from typing import Any, Dict, List, Optional

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
    QMessageBox, QPushButton, QSpinBox, QSplitter, QVBoxLayout, QWidget,
)

from .common import (ImageView, Table, class_color, confirm, draw_overlays, error, numpy_to_pixmap,
                     run_async)

VIDEO_FILTER = "Videos (*.mp4 *.avi *.mov *.mkv *.webm *.m4v)"


def project_skeletons(project) -> Dict[str, list]:
    """class name (lower case) -> skeleton edges, from the annotation project's keypoint schemas."""
    out = {}
    for c in getattr(project, "classes", None) or []:
        if getattr(c, "keypoints", None) and c.keypoints.skeleton:
            out[c.name.lower()] = [tuple(e) for e in c.keypoints.skeleton]
    return out


def _skeletons_of(win) -> Dict[str, list]:
    try:
        host = getattr(win, "host", None)
        return project_skeletons(host.get_project()) if host and host.get_project else {}
    except Exception:
        return {}


def _overlay_preds(rgb: np.ndarray, preds: List[Dict[str, Any]], prompts=(),
                   skeletons: Optional[Dict[str, list]] = None) -> Any:
    items = []
    for p in preds:
        color = class_color(int(p.get("class_id") or 0)).name()
        label = f"{p.get('class_name', '')} {p.get('confidence', 0):.2f}"
        if p.get("shape") == "keypoints" and p.get("keypoints"):
            x, y, w, h = p["bbox"]
            items.append({"kind": "box", "xyxy": (x, y, x + w, y + h), "color": color, "label": label,
                          "dashed": True, "width": 1})
            items.append({"kind": "keypoints", "points": p["keypoints"], "color": color,
                          "edges": (skeletons or {}).get(str(p.get("class_name", "")).lower(), [])})
        elif p.get("shape") == "polygon" and p.get("points"):
            items.append({"kind": "polygon", "points": p["points"], "color": color, "label": label})
        else:
            x, y, w, h = p["bbox"]
            items.append({"kind": "box", "xyxy": (x, y, x + w, y + h), "color": color, "label": label})
    for x, y, lab in prompts:
        items.append({"kind": "point", "xy": (x, y), "color": "#3cb44b" if lab == 1 else "#e6194b"})
    return draw_overlays(numpy_to_pixmap(rgb), items)


def _model_label(m: Dict[str, Any]) -> str:
    return f"{m['name']} v{m['version']} · {m['adapter']}/{m['task']}"


def _proposal_name(m: Dict[str, Any]) -> str:
    # the annotation tool records the source as YOLO for names starting with "YOLO", otherwise SAM
    return ("YOLO " if m["adapter"] in ("yolo", "rtdetr") else "SAM2 ") + f"{m['name']} v{m['version']}"


def project_index_by_path(project) -> Dict[str, int]:
    out = {}
    if project is None:
        return out
    for i, im in enumerate(project.images):
        try:
            out[str(Path(im.path).resolve()).lower()] = i
        except OSError:
            out[str(im.path).lower()] = i
    return out


def save_review_project(paths: List[str], results: Dict[str, List[Dict[str, Any]]], model: Dict[str, Any],
                        out_file: str) -> int:
    """New annotation project with these images and the predictions as proposals (to review, not ground truth)."""
    from src.io.project_io import ProjectIO
    from src.models import Project, ImageEntry
    from src.studio.inference import predictions_to_proposals
    proj = Project(name=Path(out_file).stem, classes=[])
    for p in paths:
        img = _imread(p)
        h, w = (img.shape[:2] if img is not None else (0, 0))
        proj.images.append(ImageEntry(path=str(Path(p).resolve()), width=w, height=h))
    n = 0
    for i, p in enumerate(paths):
        n += predictions_to_proposals(proj, i, results.get(p, []), _proposal_name(model))
    if not ProjectIO.save_to_file(proj, out_file):
        raise IOError(f"Could not write {out_file}")
    return n


# =============================================================== playground

class InferencePage(QWidget):
    def __init__(self, win):
        super().__init__()
        self.win = win
        self._rgb: Optional[np.ndarray] = None
        self._path: Optional[str] = None
        self._project_index: Optional[int] = None
        self._prompts: List[tuple] = []
        self._box_start = None
        self._box = None
        self._preds: Dict[str, List[Dict[str, Any]]] = {"A": [], "B": []}
        self._batch_job: Optional[str] = None
        self._batch: Dict[str, Any] = {}
        self._mask_logits = None

        lay = QHBoxLayout(self)
        side = QWidget()
        side.setMaximumWidth(380)
        sl = QVBoxLayout(side)
        box = QGroupBox("Models")
        f = QFormLayout(box)
        self.model_a = QComboBox()
        self.model_b = QComboBox()
        self.model_a.currentIndexChanged.connect(self._model_changed)
        f.addRow("Model:", self.model_a)
        f.addRow("Compare with:", self.model_b)
        self.device = QComboBox()
        f.addRow("Device:", self.device)
        self.conf = QDoubleSpinBox()
        self.conf.setRange(0.0, 1.0)
        self.conf.setSingleStep(0.05)
        self.conf.setValue(0.25)
        self.iou = QDoubleSpinBox()
        self.iou.setRange(0.05, 1.0)
        self.iou.setSingleStep(0.05)
        self.iou.setValue(0.7)
        self.max_det = QSpinBox()
        self.max_det.setRange(1, 3000)
        self.max_det.setValue(300)
        self.imgsz = QSpinBox()
        self.imgsz.setRange(0, 4096)
        self.imgsz.setSingleStep(32)
        self.imgsz.setSpecialValueText("as trained")
        f.addRow("Confidence:", self.conf)
        f.addRow("NMS IoU:", self.iou)
        f.addRow("Max detections:", self.max_det)
        f.addRow("Image size:", self.imgsz)
        sl.addWidget(box)
        self.pose_box = QGroupBox("Pose")
        pf = QFormLayout(self.pose_box)
        self.kp_conf = QDoubleSpinBox()
        self.kp_conf.setRange(0.0, 1.0)
        self.kp_conf.setSingleStep(0.05)
        self.kp_conf.setSpecialValueText("model default")
        self.kp_conf.setToolTip("Keypoints scored below this are treated as not visible.")
        pf.addRow("Keypoint confidence:", self.kp_conf)
        det_row = QHBoxLayout()
        self.detector = QLineEdit()
        self.detector.setPlaceholderText("(none: whole image, one animal)")
        self.detector.setToolTip("Top-down models (MMPose) look at one object at a time: YOLO detection weights "
                                 "give them the boxes. Without one the whole image is used (one animal per image).")
        det_browse = QPushButton("...")
        det_browse.setFixedWidth(28)
        det_browse.clicked.connect(self._pick_detector)
        det_row.addWidget(self.detector, 1)
        det_row.addWidget(det_browse)
        self.detector_label = QLabel("Detector:")
        pf.addRow(self.detector_label, det_row)
        self._detector_widgets = (self.detector_label, self.detector, det_browse)
        sl.addWidget(self.pose_box)
        self.sam_box = QGroupBox("SAM 2 prompts")
        sf = QVBoxLayout(self.sam_box)
        sf.addWidget(QLabel("Left click: object point · right click: background point."))
        self.box_mode = QCheckBox("Draw a box prompt (two clicks: corners)")
        sf.addWidget(self.box_mode)
        self.multimask = QCheckBox("Return the best of 3 candidate masks")
        self.multimask.setChecked(True)
        sf.addWidget(self.multimask)
        b = QPushButton("Clear prompts")
        b.clicked.connect(self._clear_prompts)
        sf.addWidget(b)
        self.sam_class = QComboBox()
        sf.addWidget(QLabel("Class for proposals:"))
        sf.addWidget(self.sam_class)
        sl.addWidget(self.sam_box)
        box = QGroupBox("Input")
        il = QVBoxLayout(box)
        for text, fn in (("Open image...", self._open_image), ("Current annotation image", self._current_image),
                         ("Batch: folder...", self._batch_folder), ("Batch: video...", self._batch_video)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            il.addWidget(b)
        self.stride = QSpinBox()
        self.stride.setRange(1, 1000)
        self.stride.setValue(10)
        self.stride.setPrefix("video: every ")
        self.stride.setSuffix(" frame(s)")
        il.addWidget(self.stride)
        run = QPushButton("Run")
        run.setStyleSheet("font-weight: bold")
        run.clicked.connect(self.run)
        il.addWidget(run)
        sl.addWidget(box)
        self.add_btn = QPushButton("Add predictions to the project as proposals")
        self.add_btn.setToolTip("Predictions become proposals with model name and confidence; they count as "
                                "ground truth only after you accept them in the annotation tool.")
        self.add_btn.clicked.connect(self._add_to_project)
        sl.addWidget(self.add_btn)
        self.info = QLabel()
        self.info.setWordWrap(True)
        sl.addWidget(self.info)
        sl.addStretch(1)
        lay.addWidget(side)

        right = QSplitter(Qt.Vertical)
        views = QWidget()
        vl = QHBoxLayout(views)
        self.view_a = ImageView()
        self.view_b = ImageView()
        self.view_a.clicked.connect(self._clicked)
        vl.addWidget(self.view_a)
        vl.addWidget(self.view_b)
        right.addWidget(views)
        self.batch_table = Table([("Image", lambda r: Path(r["path"]).name),
                                  ("Predictions", lambda r: len(r["predictions"])),
                                  ("Max conf", lambda r: max([p["confidence"] for p in r["predictions"]], default=0.0)),
                                  ("Latency ms", "latency_ms")])
        self.batch_table.itemSelectionChanged.connect(self._show_batch_row)
        right.addWidget(self.batch_table)
        right.setSizes([650, 200])
        lay.addWidget(right, 1)

    # -- models -----------------------------------------------------------------------
    def refresh(self):
        from src.studio.registry import ModelRegistry
        from src.studio.hardware import detect_devices, best_device
        models = ModelRegistry(self.win.ws).list(include_archived=False)
        cur_a, cur_b = self.model_a.currentData(), self.model_b.currentData()
        for combo, cur, none in ((self.model_a, cur_a, False), (self.model_b, cur_b, True)):
            combo.blockSignals(True)
            combo.clear()
            if none:
                combo.addItem("(none)", None)
            for m in models:
                combo.addItem(_model_label(m) + ("" if m["trusted"] else "  [untrusted]"), m["id"])
            i = combo.findData(cur)
            if i >= 0:
                combo.setCurrentIndex(i)
            combo.blockSignals(False)
        if self.device.count() == 0:
            best = best_device()
            for d in detect_devices():
                self.device.addItem(d.label, d.id)
                if d.id == best.id:
                    self.device.setCurrentIndex(self.device.count() - 1)
        p = self.win.host.get_project()
        self.sam_class.clear()
        for c in (p.classes if p else []):
            self.sam_class.addItem(c.name, c.id)
        self._model_changed()

    def select_model(self, model_id: str):
        self.refresh()
        i = self.model_a.findData(model_id)
        if i >= 0:
            self.model_a.setCurrentIndex(i)

    def _model(self, which="A") -> Optional[Dict[str, Any]]:
        mid = (self.model_a if which == "A" else self.model_b).currentData()
        return self.win.ws.db.get("models", mid) if mid else None

    def _model_changed(self):
        m = self._model("A")
        sam = bool(m and m["adapter"] == "sam2")
        self.sam_box.setVisible(sam)
        for w in (self.conf, self.iou, self.max_det, self.imgsz):
            w.setEnabled(not sam)
        self.pose_box.setVisible(bool(m and m.get("task") == "pose"))
        for w in self._detector_widgets:
            w.setVisible(bool(m and m["adapter"] == "mmpose"))  # top-down: needs object boxes
        self._clear_prompts(redraw=False)

    def _pick_detector(self):
        f, _ = QFileDialog.getOpenFileName(self, "YOLO detection weights", "", "YOLO weights (*.pt);;All files (*)")
        if f:
            self.detector.setText(f)

    def _options(self) -> Dict[str, Any]:
        o = {"conf": self.conf.value(), "iou": self.iou.value(), "max_det": self.max_det.value(),
             "device": self.device.currentData()}
        if self.imgsz.value():
            o["imgsz"] = self.imgsz.value()
        m = self._model("A")
        if m and m.get("task") == "pose":
            if self.kp_conf.value() > 0:
                o["keypoint_conf"] = self.kp_conf.value()
            if m["adapter"] == "mmpose" and self.detector.text().strip():
                o["detector"] = self.detector.text().strip()
        return o

    # -- inputs -----------------------------------------------------------------------
    def _load(self, path: str, project_index: Optional[int] = None):
        import cv2
        img = _imread(path)
        if img is None:
            error(self, f"Cannot read {path}")
            return False
        self._rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self._path = path
        self._project_index = project_index
        if project_index is None:
            self._project_index = project_index_by_path(self.win.host.get_project()).get(
                str(Path(path).resolve()).lower())
        self._preds = {"A": [], "B": []}
        self._clear_prompts(redraw=False)
        self.view_a.set_pixmap(numpy_to_pixmap(self._rgb))
        self.view_b.set_pixmap(None)
        self.view_b.setText("")
        return True

    def _open_image(self):
        path, _ = QFileDialog.getOpenFileName(self, "Image", "", "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp)")
        if path and self._load(path):
            self.run()

    def _current_image(self):
        p = self.win.host.get_project()
        if p is None or p.current_image is None:
            error(self, "No image is open in the annotation tool.")
            return
        if self._load(p.current_image.path, p.current_image_index):
            self.run()

    def _batch_folder(self):
        d = QFileDialog.getExistingDirectory(self, "Image folder")
        if d:
            self._submit_batch({"sources": [d]})

    def _batch_video(self):
        path, _ = QFileDialog.getOpenFileName(self, "Video", "", VIDEO_FILTER)
        if not path:
            return
        out = self.win.ws.root / "cache" / "video_frames" / f"{Path(path).stem}_{int(time.time())}"
        stride = self.stride.value()
        self.info.setText("Extracting video frames...")

        def work():
            from src.studio.inference import extract_video_frames
            return extract_video_frames(path, out, stride=stride)

        run_async(work, lambda frames: self._submit_batch({"paths": frames}) if frames else
                  error(self, "No frames could be read from the video."))

    def _submit_batch(self, payload: Dict[str, Any]):
        m = self._model("A")
        if not m:
            error(self, "Choose a model.")
            return
        if m["adapter"] == "sam2":
            error(self, "SAM 2 needs prompts per object, so batch inference uses class-aware models (YOLO). Use "
                        "the SAM tool in the annotation window for prompt-based labelling.")
            return
        payload.update({"model_id": m["id"], "options": self._options()})
        job = self.win.jobs.submit("predict", None, device=self.device.currentData(), payload=payload)
        self.win.jobs.tick()
        self._batch_job = job["id"]
        self.info.setText(f"Batch job {job['id']} queued...")

    def live_refresh(self):
        if not self._batch_job:
            return
        job = self.win.jobs.get(self._batch_job)
        if job["status"] in ("queued", "starting", "running"):
            self.info.setText(f"Batch: {job.get('message') or job['status']} ({100 * (job.get('progress') or 0):.0f}%)")
            return
        self._batch_job = None
        if job["status"] != "completed":
            error(self, f"Batch inference {job['status']}: {job.get('error') or job.get('message')}")
            return
        out = json.loads(Path(job["result"]["out_path"]).read_text(encoding="utf-8"))
        self._batch = out
        self.batch_table.set_rows(out["results"])
        lat = [r["latency_ms"] for r in out["results"]]
        self.info.setText(f"{len(lat)} images · mean latency {np.mean(lat):.1f} ms (including pre/post-processing)")

    def _show_batch_row(self):
        r = self.batch_table.current_row()
        if r and self._load(r["path"]):
            self._preds["A"] = r["predictions"]
            self.view_a.set_pixmap(_overlay_preds(self._rgb, r["predictions"],
                                                  skeletons=_skeletons_of(self.win)))

    # -- running ----------------------------------------------------------------------
    def run(self):
        if self._rgb is None:
            error(self, "Open an image first.")
            return
        for which, view in (("A", self.view_a), ("B", self.view_b)):
            m = self._model(which)
            if not m:
                continue
            if not m["trusted"]:
                error(self, f"{m['name']} is an untrusted checkpoint; mark it trusted on the Models page first.")
                return
            if m["adapter"] == "sam2" and not (self._prompts or self._box):
                view.set_pixmap(numpy_to_pixmap(self._rgb))
                self.info.setText("Click on an object to prompt SAM 2.")
                continue
            self._predict(which, m, view)

    def _predict(self, which, m, view):
        from src.studio.inference import load_predictor
        ws, rgb, opts = self.win.ws, self._rgb.copy(), self._options()
        prompts, box, multimask = list(self._prompts), self._box, self.multimask.isChecked()
        logits = self._mask_logits if which == "A" else None

        def work():
            pred = load_predictor(ws, m, opts)
            t0 = time.perf_counter()
            if m["adapter"] == "sam2":
                pts = [(x, y) for x, y, _ in prompts] or None
                lbl = [l for _, _, l in prompts] or None
                out = pred.predict(rgb, points=pts, labels=lbl, box=box, mask_input=logits,
                                   multimask=multimask and len(prompts) <= 1)
            else:
                out = pred.predict(rgb, conf=opts["conf"], iou=opts["iou"], max_det=opts["max_det"],
                                   imgsz=opts.get("imgsz"))
            return out, (time.perf_counter() - t0) * 1000

        def done(result):
            preds, ms = result
            if m["adapter"] == "sam2" and preds:
                self._mask_logits = preds[0].pop("low_res_logits", None)
            self._preds[which] = preds
            view.set_pixmap(_overlay_preds(self._rgb, preds, self._prompts if m["adapter"] == "sam2" else (),
                                           skeletons=_skeletons_of(self.win)))
            txt = f"{which}: {len(preds)} prediction(s) in {ms:.0f} ms"
            if m["adapter"] == "sam2" and preds:
                txt += f", predicted IoU {preds[0]['confidence']:.2f}"
            self.info.setText(txt + ("" if self._project_index is None else
                                     f" · project image #{self._project_index + 1}"))

        run_async(work, done)

    def _clicked(self, x, y, button):
        m = self._model("A")
        if not m or m["adapter"] != "sam2" or self._rgb is None:
            return
        if self.box_mode.isChecked():
            if self._box_start is None:
                self._box_start = (x, y)
                self.info.setText("Click the opposite corner of the box.")
                return
            x0, y0 = self._box_start
            self._box = [min(x0, x), min(y0, y), max(x0, x), max(y0, y)]
            self._box_start = None
        else:
            self._prompts.append((x, y, 0 if button == 2 else 1))
        self.run()

    def _clear_prompts(self, redraw: bool = True):
        self._prompts, self._box, self._box_start, self._mask_logits = [], None, None, None
        if redraw and self._rgb is not None:
            self.view_a.set_pixmap(numpy_to_pixmap(self._rgb))

    # -- to the annotation tool ---------------------------------------------------------------
    def _add_to_project(self):
        m = self._model("A")
        host = self.win.host
        if not m:
            return
        if self._batch and not self._preds["A"] and self._batch.get("results"):
            self._add_batch(m)
            return
        if not self._preds["A"]:
            error(self, "Run the model first.")
            return
        # Look the image up again: another project may have been opened since it was loaded here
        self._project_index = project_index_by_path(host.get_project()).get(
            str(Path(self._path).resolve()).lower()) if self._path else None
        if self._project_index is None or host.add_proposals is None:
            error(self, "This image is not part of the open annotation project.")
            return
        preds = self._preds["A"]
        kwargs = {}
        if m["adapter"] == "sam2":
            p = host.get_project()
            cid = self.sam_class.currentData()
            cls = next((c for c in p.classes if c.id == cid), None) if p else None
            if cls is None:
                error(self, "Choose the class for the SAM 2 proposal.")
                return
            kwargs["class_override"] = (cls.id, cls.name, cls.color)
        n = host.add_proposals(self._project_index, preds, _proposal_name(m), **kwargs)
        self.info.setText(f"Added {n} proposal(s) to image #{self._project_index + 1}. Review them in the "
                          "annotation tool (Review → Accept / Reject).")

    def _add_batch(self, m):
        host = self.win.host
        results = {r["path"]: r["predictions"] for r in self._batch["results"]}
        index = project_index_by_path(host.get_project())
        inside = {p: index[str(Path(p).resolve()).lower()] for p in results
                  if str(Path(p).resolve()).lower() in index}
        outside = [p for p in results if p not in inside]
        added = 0
        if inside and host.add_proposals:
            for p, i in inside.items():
                added += host.add_proposals(i, results[p], _proposal_name(m))
        msg = f"Added {added} proposal(s) to {len(inside)} project image(s)."
        if outside:
            if confirm(self, msg + f"\n\n{len(outside)} image(s) are not in the open project. Save them with their "
                                   "proposals as a new annotation project for review?"):
                out, _ = QFileDialog.getSaveFileName(self, "Review project", "review_project.json", "Project (*.json)")
                if out:
                    n = save_review_project(outside, results, m, out)
                    msg = f"Saved {out} with {n} proposal(s) on {len(outside)} image(s)."
                    if host.open_project and confirm(self, msg + "\n\nOpen it now (the current project closes)?"):
                        host.open_project(out)
                        return
        QMessageBox.information(self, "Proposals", msg)


# =============================================================== active learning

class ActiveLearningPage(QWidget):
    def __init__(self, win):
        super().__init__()
        self.win = win
        self._jobs: Dict[str, str] = {}
        self._results: Dict[str, Any] = {}
        self._ranked: List[Dict[str, Any]] = []
        lay = QHBoxLayout(self)
        side = QWidget()
        side.setMaximumWidth(400)
        sl = QVBoxLayout(side)
        sl.addWidget(QLabel("Rank images that are not yet labelled so the most useful ones are annotated first. "
                            "Model predictions are added as <b>proposals</b> to review — never as ground truth."))
        box = QGroupBox("Pool and models")
        f = QFormLayout(box)
        self.pool = QComboBox()
        self.pool.addItem("Unreviewed images of the open project", "project")
        self.pool.addItem("Images in a folder...", "folder")
        f.addRow("Images:", self.pool)
        self.model = QComboBox()
        self.model2 = QComboBox()
        f.addRow("Model:", self.model)
        f.addRow("Second model (disagreement):", self.model2)
        self.device = QComboBox()
        f.addRow("Device:", self.device)
        sl.addWidget(box)
        box = QGroupBox("Strategy")
        g = QFormLayout(box)
        self.weights = {}
        for key, label, default, tip in (
                ("least_confidence", "Least confidence", 1.0, "Weakest best prediction (or nothing found)"),
                ("uncertainty", "Uncertainty", 0.5, "Many predictions near the decision threshold"),
                ("disagreement", "Model disagreement", 0.0, "Needs the second model"),
                ("rare_class", "Rare classes", 0.5, "Predictions of classes rare in the training data"),
                ("hard_examples", "Hard examples", 0.0, "Images like those the model got wrong in its latest "
                                                        "evaluation (only for images that were evaluated)")):
            s = QDoubleSpinBox()
            s.setRange(0, 10)
            s.setSingleStep(0.25)
            s.setValue(default)
            s.setToolTip(tip)
            g.addRow(label + ":", s)
            self.weights[key] = s
        self.diversity = QCheckBox("Diversity (avoid near-identical picks, uses image embeddings)")
        self.diversity.setChecked(True)
        g.addRow(self.diversity)
        self.budget = QSpinBox()
        self.budget.setRange(1, 10000)
        self.budget.setValue(50)
        g.addRow("Images to select:", self.budget)
        sl.addWidget(box)
        run = QPushButton("Score images")
        run.setStyleSheet("font-weight: bold")
        run.clicked.connect(self.run)
        sl.addWidget(run)
        self.info = QLabel()
        self.info.setWordWrap(True)
        sl.addWidget(self.info)
        send = QPushButton("Send selected to annotation (with proposals)")
        send.clicked.connect(self._send)
        sl.addWidget(send)
        sl.addStretch(1)
        lay.addWidget(side)
        right = QSplitter(Qt.Vertical)
        self.table = Table([("Image", lambda r: Path(r["path"]).name), ("Score", "score"),
                            ("Why", lambda r: ", ".join(f"{k} {v:.2f}" for k, v in r["components"].items())),
                            ("Predictions", "n_predictions")], multi=True)
        self.table.itemSelectionChanged.connect(self._preview)
        right.addWidget(self.table)
        self.view = ImageView()
        right.addWidget(self.view)
        right.setSizes([300, 500])
        lay.addWidget(right, 1)

    def refresh(self):
        from src.studio.registry import ModelRegistry
        from src.studio.hardware import detect_devices, best_device
        models = [m for m in ModelRegistry(self.win.ws).list(include_archived=False)
                  if m["adapter"] != "sam2" and m["trusted"]]
        for combo, none in ((self.model, False), (self.model2, True)):
            cur = combo.currentData()
            combo.clear()
            if none:
                combo.addItem("(none)", None)
            for m in models:
                combo.addItem(_model_label(m), m["id"])
            i = combo.findData(cur)
            if i >= 0:
                combo.setCurrentIndex(i)
        if self.device.count() == 0:
            best = best_device()
            for d in detect_devices():
                self.device.addItem(d.label, d.id)
                if d.id == best.id:
                    self.device.setCurrentIndex(self.device.count() - 1)

    def _pool_paths(self) -> Optional[List[str]]:
        if self.pool.currentData() == "project":
            p = self.win.host.get_project()
            if p is None:
                error(self, "Open an annotation project first.")
                return None
            return [im.path for im in p.images if not im.reviewed]
        d = QFileDialog.getExistingDirectory(self, "Image folder")
        if not d:
            return None
        from src.studio.inference import expand_sources
        return expand_sources([d])

    def run(self):
        mid = self.model.currentData()
        if not mid:
            error(self, "Choose a model (train or register one first).")
            return
        paths = self._pool_paths()
        if not paths:
            if paths is not None:
                error(self, "No images in the pool.")
            return
        self._jobs, self._results, self._paths = {}, {}, paths
        ids = [("A", mid)] + ([("B", self.model2.currentData())] if self.model2.currentData() else [])
        for key, model_id in ids:
            job = self.win.jobs.submit("predict", None, device=self.device.currentData(),
                                       payload={"model_id": model_id, "paths": paths, "options": {"conf": 0.05},
                                                "embed": key == "A" and self.diversity.isChecked()})
            self._jobs[key] = job["id"]
        self.win.jobs.tick()
        self.info.setText(f"Predicting {len(paths)} image(s)...")

    def live_refresh(self):
        if not self._jobs:
            return
        states = {k: self.win.jobs.get(j) for k, j in self._jobs.items()}
        if any(s["status"] in ("queued", "starting", "running") for s in states.values()):
            prog = np.mean([s.get("progress") or 0 for s in states.values()])
            self.info.setText(f"Predicting... {100 * prog:.0f}%")
            return
        failed = [s for s in states.values() if s["status"] != "completed"]
        self._jobs = {}
        if failed:
            error(self, f"Prediction job {failed[0]['status']}: {failed[0].get('error')}")
            return
        for k, s in states.items():
            self._results[k] = json.loads(Path(s["result"]["out_path"]).read_text(encoding="utf-8"))
        self._rank()

    def _rank(self):
        from src.studio import active_learning as al
        from src.studio.evaluation.service import load_details
        a = self._results["A"]
        model = self.win.ws.db.get("models", a["model_id"])
        weights = {k: s.value() for k, s in self.weights.items()}
        if self.diversity.isChecked():
            weights["diversity"] = 1.0
        counts = al.class_counts_from_version(self.win.ws, model.get("dataset_version_id") or "")
        hard = None
        if weights.get("hard_examples"):
            evs = self.win.ws.db.query("SELECT * FROM evaluations WHERE model_id = ? ORDER BY created_at DESC LIMIT 1",
                                       (model["id"],))
            hard = al.hard_example_scores(load_details(evs[0])) if evs else {}
        self._ranked = al.rank(a["results"], weights, budget=self.budget.value(),
                               second=(self._results.get("B") or {}).get("results"), class_counts=counts,
                               hard_scores=hard, embeddings=a.get("embeddings"))
        self._preds = {r["path"]: r["predictions"] for r in a["results"]}
        self.table.set_rows(self._ranked, keep_selection=False)
        self.info.setText(f"Selected {len(self._ranked)} of {len(a['results'])} image(s).")

    def _preview(self):
        import cv2
        r = self.table.current_row()
        if not r:
            return
        img = _imread(r["path"])
        if img is not None:
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            self.view.set_pixmap(_overlay_preds(rgb, [p for p in self._preds.get(r["path"], [])
                                                      if p["confidence"] >= 0.25],
                                                skeletons=_skeletons_of(self.win)))

    def _send(self):
        rows = self.table.selected_rows() or self._ranked
        if not rows:
            return
        host = self.win.host
        model = self.win.ws.db.get("models", self._results["A"]["model_id"])
        index = project_index_by_path(host.get_project())
        inside = [(r, index[str(Path(r["path"]).resolve()).lower()]) for r in rows
                  if str(Path(r["path"]).resolve()).lower() in index]
        outside = [r for r in rows if str(Path(r["path"]).resolve()).lower() not in index]
        added = 0
        if inside and host.add_proposals:
            for r, i in inside:
                preds = [p for p in self._preds.get(r["path"], []) if p["confidence"] >= 0.25]
                added += host.add_proposals(i, preds, _proposal_name(model))
            if host.go_to_image:
                host.go_to_image(inside[0][1])
        msg = f"{len(inside)} image(s) queued in the open project with {added} proposal(s); the first one is open."
        if outside:
            out, _ = QFileDialog.getSaveFileName(self, f"Save {len(outside)} image(s) outside the project as a new "
                                                       "review project", "active_learning_batch.json",
                                                 "Project (*.json)")
            if out:
                results = {r["path"]: [p for p in self._preds.get(r["path"], []) if p["confidence"] >= 0.25]
                           for r in outside}
                n = save_review_project([r["path"] for r in outside], results, model, out)
                msg += f"\n\nSaved {out} ({len(outside)} images, {n} proposals)."
                if host.open_project and not inside and confirm(self, msg + "\n\nOpen it now?"):
                    host.open_project(out)
                    return
        QMessageBox.information(self, "Active learning", msg)
