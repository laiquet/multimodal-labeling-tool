"""
Base for pose frameworks that run in their own Python environment
(DeepLabCut, MMPose; see studio/envs.py).

The adapter itself runs in the app's environment. It converts the frozen
dataset version to the framework's format, then runs the framework's runner
script (studio/external/<framework>_runner.py) with the framework's Python
and translates the runner's protocol lines (studio/external/runner_common.py)
into Studio progress, epoch metrics and checkpoints. Stopping writes a stop
file that the runner checks.

A trained model is a bundle (.zip: the framework's config + weights +
meta.json), so the registry can copy it like any checkpoint. Prediction,
evaluation and the playground use ExternalPredictor: a long-lived runner in
"serve" mode answering one image at a time.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from .base import ModelAdapter, TrainResult

EXTERNAL_DIR = Path(__file__).resolve().parent.parent / "external"
PREFIX = "@@STUDIO "


class EnvironmentMissing(RuntimeError):
    pass


def studio_settings(ws=None) -> Dict[str, Any]:
    """The workspace's settings.json (the Studio's chosen workspace when ws is None)."""
    try:
        if ws is not None:
            root = Path(getattr(ws, "root", ws))  # a Workspace or its folder
        else:
            from ..workspace import default_workspace_dir
            root = default_workspace_dir()
            try:
                from PySide6.QtCore import QSettings
                chosen = QSettings().value("studio/workspace", "", type=str)
                if chosen:
                    root = Path(chosen)
            except Exception:
                pass
        f = root / "settings.json"
        return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    except Exception:
        return {}


def framework_python(framework: str, ws=None) -> str:
    from .. import envs
    py = envs.configured_python(framework, studio_settings(ws))
    if py is None:
        spec = envs.SPECS[framework]
        raise EnvironmentMissing(
            f"{spec.label} isn't set up. In Training Studio → Settings → Pose frameworks, click 'Set up "
            f"environment' (creates the conda environment '{spec.env_name}', {spec.size_note}), or point it at an "
            "existing Python that has it installed.")
    return py


def bundle_meta(path: str) -> Dict[str, Any]:
    with zipfile.ZipFile(path) as z:
        return json.loads(z.read("meta.json").decode("utf-8"))


def keypoint_class(manifest):
    """The one class with keypoints (DeepLabCut / MMPose train one skeleton)."""
    kp = [c for c in manifest.classes if c.keypoint_names]
    if not kp:
        raise ValueError("The dataset has no class with keypoints")
    names = {tuple(c.keypoint_names) for c in kp}
    if len(names) > 1:
        raise ValueError("Pose frameworks train one skeleton: the dataset's keypoint classes have different "
                         "keypoints (" + "; ".join(c.name for c in kp) + ")")
    return kp[0], {c.index for c in kp}


def _clean_env() -> Dict[str, str]:
    from ..envs import _clean_env as ce
    return ce()


def _no_window() -> Dict[str, Any]:
    return {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {}


class ExternalPoseAdapter(ModelAdapter):
    framework = ""            # key in envs.SPECS
    runner = ""               # script name in studio/external/

    # -- helpers -----------------------------------------------------------
    def script(self) -> str:
        return str(EXTERNAL_DIR / self.runner)

    def dataset_compatibility(self, task: str, stats: Dict[str, Any]) -> List[tuple]:
        issues = super().dataset_compatibility(task, stats)
        from .. import envs
        if envs.configured_python(self.framework, studio_settings()) is None:
            issues.append(("error", f"{envs.SPECS[self.framework].label} isn't set up: Settings → Pose frameworks "
                                    "→ Set up environment"))
        return issues

    def run_runner(self, ctx, mode: str, job: Dict[str, Any]) -> Dict[str, Any]:
        """Run the runner script to completion; returns its 'done' event."""
        python = framework_python(self.framework, ctx.ws)
        run_dir = Path(ctx.run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        job_file = run_dir / f"runner_{mode}.json"
        stop_file = run_dir / "STOP"
        if stop_file.exists():
            stop_file.unlink()
        job_file.write_text(json.dumps(job, indent=2, default=str), encoding="utf-8")
        cmd = [python, "-u", self.script(), mode, "--job", str(job_file), "--stop-file", str(stop_file)]
        ctx.log("Runner: " + " ".join(cmd))
        proc = subprocess.Popen(cmd, cwd=str(run_dir), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace",
                                env=_clean_env(), **_no_window())
        done: Dict[str, Any] = {}
        stopper_quit = threading.Event()

        def stopper():
            while not stopper_quit.wait(2.0):
                if ctx.should_stop():
                    stop_file.write_text("stop", encoding="utf-8")
                    return

        t = threading.Thread(target=stopper, daemon=True)
        t.start()
        try:
            for line in proc.stdout:
                line = line.rstrip("\n")
                if not line.startswith(PREFIX):
                    print(line, flush=True)  # the framework's own output: straight into the job log
                    continue
                try:
                    ev = json.loads(line[len(PREFIX):])
                except ValueError:
                    print(line, flush=True)
                    continue
                kind = ev.get("event")
                if kind == "log":
                    ctx.log(ev.get("message", ""))
                elif kind == "progress":
                    ctx.progress(float(ev.get("fraction") or 0.0), ev.get("epoch"), ev.get("total"),
                                 ev.get("message", ""))
                elif kind == "epoch":
                    ctx.report_epoch(int(ev["epoch"]), ev.get("metrics") or {})
                elif kind == "checkpoint":
                    ctx.set_checkpoints(ev.get("best") or "", ev.get("last") or "")
                elif kind == "done":
                    done = ev
        finally:
            stopper_quit.set()
            code = proc.wait()
        if not done:
            raise RuntimeError(f"The {self.framework} runner ended without a result (exit code {code}); "
                               "see the job log above")
        if done.get("status") == "failed":
            raise RuntimeError(done.get("message") or f"{self.framework} training failed")
        return done

    # -- lifecycle -----------------------------------------------------------
    def train(self, ctx) -> TrainResult:
        job = self.prepare(ctx)
        done = self.run_runner(ctx, "resume" if ctx.resume else "train", job)
        best, last = done.get("best") or "", done.get("last") or ""
        return TrainResult(status=done.get("status", "completed"), best_checkpoint=best, last_checkpoint=last,
                           final_metrics=done.get("metrics") or {}, message=done.get("message", ""))

    def prepare(self, ctx) -> Dict[str, Any]:
        """Convert the dataset version; return the job description for the runner."""
        raise NotImplementedError

    def evaluate(self, ws, model, version_id, split, options, out_dir, progress=None):
        from ..evaluation.service import evaluate_class_aware
        opts = dict(options)
        opts["official"] = False
        opts["workspace"] = str(ws.root)  # the environment settings of this workspace
        return evaluate_class_aware(self, ws, model, version_id, split, opts, out_dir, progress)

    def official_val(self, *a, **k) -> Dict[str, Any]:
        return {}

    def load_predictor(self, model, options):
        return ExternalPredictor(self, model["checkpoint_path"], options)

    def classes_of_checkpoint(self, path: str) -> List[str]:
        try:
            return [bundle_meta(path).get("class_name", "animal")]
        except Exception:
            return []


class ExternalPredictor:
    """
    A runner in serve mode. predict() sends one image and waits for its
    keypoints; the process stays up for the next image. Boxes for top-down
    models come from an optional YOLO detector run here in the app (options
    "detector": weights path), otherwise the whole image is the box.
    """

    def __init__(self, adapter: ExternalPoseAdapter, bundle: str, options: Dict[str, Any]):
        self.adapter = adapter
        self.options = dict(options)
        self.meta = bundle_meta(bundle)
        self.names = {0: self.meta.get("class_name", "animal")}
        self.keypoint_names = list(self.meta.get("keypoint_names") or [])
        self._detector, self._detector_path = None, ""
        python = framework_python(adapter.framework, options.get("workspace"))
        cache = Path.home() / ".cache" / "image-annotator" / "bundles"
        cache.mkdir(parents=True, exist_ok=True)
        job = {"bundle": str(bundle), "cache_dir": str(cache), "device": _device(options.get("device", "cpu"))}
        self._job_file = cache / f"serve_{os.getpid()}_{id(self)}.json"
        self._job_file.write_text(json.dumps(job), encoding="utf-8")
        self._proc = subprocess.Popen([python, "-u", adapter.script(), "serve", "--job", str(self._job_file)],
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                      text=True, encoding="utf-8", errors="replace", env=_clean_env(),
                                      **_no_window())
        self._lock = threading.Lock()
        self._n = 0
        self.log: List[str] = []
        ev = self._read_until(("ready",), timeout=float(options.get("startup_timeout", 600)))
        if ev is None:
            self.close()
            raise RuntimeError(f"The {adapter.framework} prediction server didn't start:\n" + "\n".join(self.log[-15:]))

    def _read_until(self, kinds, want_id=None, timeout=600.0) -> Optional[Dict[str, Any]]:
        deadline = time.time() + timeout
        while time.time() < deadline:
            line = self._proc.stdout.readline()
            if not line:
                return None  # process ended
            line = line.rstrip("\n")
            if not line.startswith(PREFIX):
                self.log.append(line)
                continue
            try:
                ev = json.loads(line[len(PREFIX):])
            except ValueError:
                continue
            if ev.get("event") == "error" and (want_id is None or ev.get("id") == want_id):
                raise RuntimeError(ev.get("message", "prediction failed"))
            if ev.get("event") in kinds and (want_id is None or ev.get("id") == want_id):
                return ev
        return None

    def _boxes(self, image) -> Optional[List[List[float]]]:
        """Object boxes from the YOLO detector option (read on every call: the playground changes options on
        a cached predictor), or None: the whole image."""
        path = str(self.options.get("detector") or "")
        if not path:
            return None
        if path != self._detector_path:
            from ultralytics import YOLO
            self._detector, self._detector_path = YOLO(path), path
        res = self._detector.predict(image, conf=float(self.options.get("detector_conf", 0.25)), verbose=False,
                                     device=_yolo_device(self.options.get("device", "cpu")))[0]
        if res.boxes is None:
            return []
        return [[float(x0), float(y0), float(x1 - x0), float(y1 - y0)]
                for x0, y0, x1, y1 in res.boxes.xyxy.cpu().numpy()]

    def predict(self, image, conf: Optional[float] = None, **_kw) -> List[Dict[str, Any]]:
        if not isinstance(image, (str, Path)):
            import tempfile
            import cv2
            tmp = Path(tempfile.gettempdir()) / f"studio_pose_{os.getpid()}.png"
            cv2.imwrite(str(tmp), image[:, :, ::-1] if image.ndim == 3 else image)  # RGB arrays from the UI
            image = str(tmp)
        conf = float(self.options.get("conf", 0.25) if conf is None else conf)
        with self._lock:
            self._n += 1
            rid = self._n
            req = {"id": rid, "image": str(image), "boxes": self._boxes(str(image))}
            self._proc.stdin.write(json.dumps(req) + "\n")
            self._proc.stdin.flush()
            ev = self._read_until(("result",), want_id=rid, timeout=float(self.options.get("timeout", 300)))
        if ev is None:
            raise RuntimeError(f"The {self.adapter.framework} prediction server stopped:\n" + "\n".join(self.log[-15:]))
        default_thr = self.meta.get("pcutoff", 0.5)
        thr = float(self.options.get("keypoint_conf") or default_thr)
        out = []
        for p in ev.get("predictions") or []:
            if float(p.get("confidence", 0.0)) < conf:
                continue
            raw = p.get("keypoints_xy") or []
            p["keypoints"] = [[x, y, 2] if c >= thr else [0.0, 0.0, 0] for x, y, c in raw]
            if not p.get("bbox"):
                w, h = p.get("image_size") or (None, None)
                # around every keypoint the model placed with some confidence (it predicts them all; the
                # visibility threshold would leave tiny boxes when few pass it)
                p["bbox"] = _box_around([(x, y) for x, y, c in raw if c >= min(thr, 0.05)], w, h) or \
                    _box_around([(x, y) for x, y, c in raw if c > 0], w, h)
                if p["bbox"] is None:
                    continue
            p.setdefault("class_id", 0)
            p.setdefault("class_name", self.names[0])
            p["shape"] = "keypoints"
            p["keypoint_names"] = self.keypoint_names
            out.append(p)
        return out

    def close(self):
        proc = getattr(self, "_proc", None)
        if proc is not None and proc.poll() is None:
            try:
                proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                proc.stdin.flush()
                proc.wait(timeout=10)
            except Exception:
                proc.kill()
        try:
            self._job_file.unlink()
        except Exception:
            pass

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def _box_around(points, w=None, h=None):
    from ...io.deeplabcut import box_from_points
    return list(box_from_points(points, w or 0, h or 0)) if points else None


def _device(device: str) -> str:
    d = str(device or "cpu").strip().lower()
    if d in ("cpu", "mps"):
        return d
    first = d.split(",")[0].replace("cuda:", "")
    return f"cuda:{first}" if first.isdigit() else d


def _yolo_device(device: str):
    d = _device(device)
    return int(d.split(":")[1]) if d.startswith("cuda:") else d
