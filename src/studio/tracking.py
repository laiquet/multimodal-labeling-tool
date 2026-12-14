"""
Experiment tracking: mirror Studio training runs to TensorBoard and/or MLflow.

Settings live per workspace in <workspace>/tracking.json:

    {"tensorboard": true, "mlflow_uri": "", "mlflow_experiment": "annotation-studio"}

The job worker opens a RunTracker for each training job (JobContext), logs
the run's parameters once, every epoch's metrics as they're reported, and
the final status and best checkpoint at the end. Both back ends are
optional: a missing package, or a tracking server that can't be reached,
logs one warning and the run carries on without it.

    tensorboard --logdir <workspace>/tensorboard
    mlflow ui --backend-store-uri <mlflow_uri>
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

log = logging.getLogger("studio.tracking")

DEFAULTS = {"tensorboard": False, "mlflow_uri": "", "mlflow_experiment": "annotation-studio"}


def settings_path(ws) -> Path:
    return Path(ws.root) / "tracking.json"


def load_settings(ws) -> Dict[str, Any]:
    out = dict(DEFAULTS)
    try:
        data = json.loads(settings_path(ws).read_text(encoding="utf-8"))
        if isinstance(data, dict):
            out.update({k: data[k] for k in DEFAULTS if k in data})
    except (OSError, ValueError):
        pass
    return out


def save_settings(ws, settings: Dict[str, Any]):
    data = {k: settings.get(k, v) for k, v in DEFAULTS.items()}
    settings_path(ws).write_text(json.dumps(data, indent=2), encoding="utf-8")


def tensorboard_available() -> bool:
    try:
        from torch.utils.tensorboard import SummaryWriter  # noqa: F401
        return True
    except Exception:
        return False


def mlflow_available() -> bool:
    try:
        import mlflow  # noqa: F401
        return True
    except Exception:
        return False


def _flat(params: Dict[str, Any], prefix: str = "") -> Dict[str, str]:
    """Nested config as flat string params (MLflow and TensorBoard hparams want scalars)."""
    out = {}
    for k, v in (params or {}).items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flat(v, key + "."))
        elif isinstance(v, (list, tuple)):
            out[key] = json.dumps(v)[:250]
        else:
            out[key] = str(v)[:250]
    return out


def _metric_key(name: str) -> str:
    # MLflow allows alphanumerics, _ - . space and /; TensorBoard groups on "/"
    return re.sub(r"[^\w\-./ ]", "_", name)


class _TensorBoard:
    name = "TensorBoard"

    def __init__(self, logdir: Path):
        from torch.utils.tensorboard import SummaryWriter
        logdir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(log_dir=str(logdir))
        self.logdir = logdir

    def params(self, params: Dict[str, str]):
        text = "\n".join(f"| {k} | {v} |" for k, v in params.items())
        self.writer.add_text("config", "| param | value |\n|---|---|\n" + text, 0)

    def epoch(self, epoch: int, metrics: Dict[str, float]):
        for k, v in metrics.items():
            self.writer.add_scalar(_metric_key(k), v, epoch)
        self.writer.flush()

    def finish(self, status: str, best: str, final: Dict[str, float]):
        self.writer.add_text("result", f"status: {status}\n\nbest checkpoint: {best}", 0)
        self.writer.close()


class _MLflow:
    name = "MLflow"

    def __init__(self, uri: str, experiment: str, run_name: str, tags: Dict[str, str]):
        import mlflow
        self.mlflow = mlflow
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment(experiment or DEFAULTS["mlflow_experiment"])
        self.run = mlflow.start_run(run_name=run_name, tags=tags)

    def params(self, params: Dict[str, str]):
        items = list(params.items())
        for i in range(0, len(items), 90):  # MLflow caps a batch at 100 params
            self.mlflow.log_params(dict(items[i:i + 90]))

    def epoch(self, epoch: int, metrics: Dict[str, float]):
        self.mlflow.log_metrics({_metric_key(k): v for k, v in metrics.items()}, step=epoch)

    def finish(self, status: str, best: str, final: Dict[str, float]):
        if final:
            self.mlflow.log_metrics({f"final.{_metric_key(k)}": float(v) for k, v in final.items()
                                     if isinstance(v, (int, float))})
        if best and Path(best).exists() and Path(best).stat().st_size < 500 * 1024 * 1024:
            try:
                self.mlflow.log_artifact(best, artifact_path="checkpoints")
            except Exception as e:  # Artifact store not writable: keep the run
                log.warning("MLflow: could not upload the checkpoint: %s", e)
        self.mlflow.end_run(status={"completed": "FINISHED", "stopped": "KILLED"}.get(status, "FAILED"))


class RunTracker:
    """Fans one training run out to the enabled back ends; never raises."""

    def __init__(self, backends: Optional[List[Any]] = None):
        self.backends = backends or []

    @property
    def active(self) -> bool:
        return bool(self.backends)

    def _each(self, method: str, *args):
        for b in list(self.backends):
            try:
                getattr(b, method)(*args)
            except Exception as e:
                log.warning("%s logging failed (%s); turning it off for this run", b.name, e)
                self.backends.remove(b)

    def params(self, params: Dict[str, Any]):
        self._each("params", _flat(params))

    def epoch(self, epoch: int, metrics: Dict[str, float]):
        if metrics:
            self._each("epoch", int(epoch), metrics)

    def finish(self, status: str, best: str = "", final: Optional[Dict[str, float]] = None):
        self._each("finish", status, best or "", final or {})
        self.backends = []


def open_tracker(ws, experiment: Optional[Dict[str, Any]], settings: Optional[Dict[str, Any]] = None) -> RunTracker:
    """RunTracker for a training experiment (inactive when nothing is enabled)."""
    if not experiment:
        return RunTracker()
    settings = settings or load_settings(ws)
    backends = []
    run_name = f"{experiment.get('name') or experiment['id']} ({experiment['id']})"
    if settings.get("tensorboard"):
        try:
            backends.append(_TensorBoard(Path(ws.root) / "tensorboard" / re.sub(r"[^\w\-]", "_", run_name)))
        except Exception as e:
            log.warning("TensorBoard logging unavailable: %s", e)
    if settings.get("mlflow_uri"):
        try:
            tags = {"adapter": str(experiment.get("adapter", "")), "task": str(experiment.get("task", "")),
                    "variant": str(experiment.get("model_variant", "")),
                    "dataset_version": str(experiment.get("dataset_version_id", "")),
                    "studio_experiment_id": str(experiment["id"])}
            backends.append(_MLflow(settings["mlflow_uri"], settings.get("mlflow_experiment", ""), run_name, tags))
        except Exception as e:
            log.warning("MLflow logging unavailable: %s", e)
    tracker = RunTracker(backends)
    if tracker.active:
        tracker.params({"adapter": experiment.get("adapter"), "task": experiment.get("task"),
                        "variant": experiment.get("model_variant"), "pretrained": experiment.get("pretrained"),
                        "dataset_version": experiment.get("dataset_version_id"),
                        "config": experiment.get("config") or {}, "augment": experiment.get("augment") or {}})
    return tracker
