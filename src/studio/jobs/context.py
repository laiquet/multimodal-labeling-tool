"""
JobContext: what a running job (inside a worker process) uses to report back.

Everything goes through the workspace database, so the UI (or a restarted
app) sees progress, metrics, logs and resource usage no matter which process
started the job.
"""
from __future__ import annotations

import json
import logging
import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional

log = logging.getLogger("studio.job")

# job id -> callable(epoch, metrics) -> bool. Used in-process by HPO: returning
# True asks the run to stop early (pruned trial). Never persisted.
EPOCH_HOOKS: Dict[str, Callable[[int, Dict[str, float]], bool]] = {}


class StopRequested(Exception):
    """Raised inside training loops when the user asked the job to stop."""


class JobContext:
    def __init__(self, ws, job: Dict[str, Any], experiment: Optional[Dict[str, Any]] = None):
        self.ws = ws
        self.db = ws.db
        self.job = job
        self.experiment = experiment
        self.payload: Dict[str, Any] = job.get("payload") or {}
        self.resume = bool(job.get("resume"))
        self.device = job.get("device") or "cpu"
        self.run_dir = Path(experiment["run_dir"]) if experiment and experiment.get("run_dir") else \
            ws.root / "runs" / job["id"]
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._stop_checked = 0.0
        self._stop = False
        self._last_progress_write = 0.0
        self.started = time.time()
        self.pruned = False
        self.tracker = None  # RunTracker (TensorBoard / MLflow), opened by the worker for training jobs

    # -- identity ---------------------------------------------------------
    @property
    def job_id(self) -> str:
        return self.job["id"]

    @property
    def params(self) -> Dict[str, Any]:
        return (self.experiment or {}).get("config") or {}

    @property
    def augment(self) -> Dict[str, Any]:
        return (self.experiment or {}).get("augment") or {}

    @property
    def task(self) -> str:
        return (self.experiment or {}).get("task", "")

    # -- reporting --------------------------------------------------------
    def log(self, message: str):
        log.info(message)

    def progress(self, fraction: float, epoch: Optional[int] = None, total_epochs: Optional[int] = None,
                 message: str = "", force: bool = False):
        now = time.time()
        if not force and now - self._last_progress_write < 1.0:
            return
        self._last_progress_write = now
        values: Dict[str, Any] = {"progress": max(0.0, min(1.0, float(fraction))), "heartbeat_at": now}
        if epoch is not None:
            values["epoch"] = int(epoch)
        if total_epochs is not None:
            values["total_epochs"] = int(total_epochs)
        if message:
            values["message"] = message[:500]
        self.db.update("jobs", self.job_id, values)

    def report_epoch(self, epoch: int, metrics: Dict[str, Any]):
        """Persist one epoch's measured metrics (non-finite values dropped)."""
        clean = {}
        for k, v in metrics.items():
            try:
                f = float(v)
            except (TypeError, ValueError):
                continue
            if math.isfinite(f):
                clean[k] = f
        if self.experiment:
            self.db.upsert("epoch_metrics", {"experiment_id": self.experiment["id"], "epoch": int(epoch),
                                             "metrics_json": json.dumps(clean), "created_at": time.time()})
        if self.tracker is not None:
            self.tracker.epoch(int(epoch), clean)
        hook = EPOCH_HOOKS.get(self.job_id)
        if hook is not None and hook(int(epoch), clean):
            self.pruned = True
            self._stop = True

    def set_checkpoints(self, best: str = "", last: str = ""):
        if not self.experiment:
            return
        values = {}
        if best:
            values["best_checkpoint"] = str(best)
        if last:
            values["last_checkpoint"] = str(last)
        if values:
            self.db.update("experiments", self.experiment["id"], values)

    def set_result(self, result: Dict[str, Any]):
        self.db.update("jobs", self.job_id, {"result_json": result})

    # -- control ----------------------------------------------------------
    def should_stop(self) -> bool:
        now = time.time()
        if not self._stop and now - self._stop_checked > 1.0:
            self._stop_checked = now
            row = self.db.query("SELECT cancel_requested FROM jobs WHERE id = ?", (self.job_id,))
            self._stop = bool(row and row[0]["cancel_requested"])
        return self._stop

    def check_stop(self):
        if self.should_stop():
            raise StopRequested()
