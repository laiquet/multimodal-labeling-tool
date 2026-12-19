"""
Job worker process.

    python -m src.studio.jobs.worker --workspace <dir> --job <job id>

Runs one job (train / evaluate / export / hpo / predict / env_setup), keeps a heartbeat
and resource samples in the database, and records the final status. Output
(including the frameworks' own logs) goes to the job's log file.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Dict, Optional

log = logging.getLogger("studio.worker")

OOM_HELP = ("The GPU ran out of memory. Lower the batch size or image size, enable mixed precision, choose a "
            "smaller model variant or freeze more layers. The last checkpoint is kept, so the run can be resumed "
            "with new settings by duplicating the experiment.")


class _Heartbeat(threading.Thread):
    def __init__(self, ws, job: Dict[str, Any]):
        super().__init__(daemon=True)
        self.ws = ws
        self.job = job
        self.stop_event = threading.Event()

    def run(self):
        from ..hardware import ResourceSampler
        from ..db import StudioDB
        db = StudioDB(self.ws.db.path)  # own connection for this thread
        dev = str(self.job.get("device") or "cpu")
        gpus = [int(d) for d in dev.split(",") if d.strip().isdigit()] or None
        sampler = ResourceSampler(gpus)
        last_sample = 0.0
        while not self.stop_event.wait(2.0):
            now = time.time()
            try:
                db.update("jobs", self.job["id"], {"heartbeat_at": now})
                if now - last_sample >= 5.0:
                    last_sample = now
                    db.insert("resource_samples", {"job_id": self.job["id"], "t": now,
                                                   "sample_json": sampler.sample()})
            except Exception:
                pass
        db.close()


def _is_oom(e: BaseException) -> bool:
    try:
        import torch
        if isinstance(e, torch.OutOfMemoryError):
            return True
    except Exception:
        pass
    return "out of memory" in str(e).lower()


def run_job(ws, job_id: str) -> int:
    from .context import JobContext, StopRequested
    db = ws.db
    job = db.get("jobs", job_id)
    if job is None:
        print(f"Unknown job {job_id}", file=sys.stderr)
        return 2
    if job["status"] in ("completed", "cancelled"):
        return 0
    exp = db.get("experiments", job["experiment_id"]) if job.get("experiment_id") else None
    db.update("jobs", job_id, {"status": "running", "pid": os.getpid(), "started_at": time.time(),
                               "heartbeat_at": time.time(), "message": "Running", "error": ""})
    if exp and job["kind"] == "train":
        db.update("experiments", exp["id"], {"status": "running", "started_at": exp.get("started_at") or time.time()})
    hb = _Heartbeat(ws, job)
    hb.start()
    ctx = JobContext(ws, job, exp)
    status, message, error, result = "failed", "", "", {}
    try:
        kind = job["kind"]
        if kind == "train":
            from ..tracking import open_tracker
            ctx.tracker = open_tracker(ws, exp)
            result = _run_train(ctx)
            status, message = result["status"], result.get("message", "")
        elif kind == "evaluate":
            from ..evaluation.service import run_evaluation_job
            result = run_evaluation_job(ctx)
            status = "completed"
        elif kind == "export":
            from ..export import run_export_job
            result = run_export_job(ctx)
            status = "completed" if result.get("ok") else "failed"
            message = result.get("message", "")
        elif kind == "hpo":
            from ..hpo import run_hpo_job
            result = run_hpo_job(ctx)
            status = result.get("status", "completed")
        elif kind == "predict":
            from ..inference import run_predict_job
            result = run_predict_job(ctx)
            status = "completed"
        elif kind == "env_setup":
            from ..envs import run_env_setup_job
            result = run_env_setup_job(ctx)
            status = "completed"
        else:
            raise ValueError(f"Unknown job kind {kind}")
    except StopRequested:
        status, message = "stopped", "Stopped by user"
    except BaseException as e:  # record everything, including KeyboardInterrupt
        tb = traceback.format_exc()
        print(tb, flush=True)
        error = OOM_HELP if _is_oom(e) else f"{type(e).__name__}: {e}"
        message = "Out of GPU memory" if _is_oom(e) else "Failed"
        status = "failed"
    finally:
        hb.stop_event.set()
        hb.join(timeout=5)
        if ctx.tracker is not None:
            ctx.tracker.finish(status, (result or {}).get("best_checkpoint", ""),
                               (result or {}).get("final_metrics") or {})
    values = {"status": status, "finished_at": time.time(), "message": message or status.capitalize(),
              "error": error, "result_json": result or {}}
    if status == "completed":
        values["progress"] = 1.0
    db.update("jobs", job_id, values)
    if exp and job["kind"] == "train":
        db.update("experiments", exp["id"], {"status": status, "finished_at": time.time()})
    _write_report(ws, job, exp, status, result)
    print(f"JOB {job_id} {status.upper()} {message} {error}", flush=True)
    return 0 if status in ("completed", "stopped") else 1


def _write_report(ws, job, exp, status: str, result: Optional[Dict[str, Any]]):
    """Curves, metrics and config beside the annotation project (see studio/reports.py), for every finished
    training run (whatever its outcome) and every completed evaluation. Never fails the job."""
    try:
        from ..reports import write_evaluation_report, write_training_report
        folder = None
        if job["kind"] == "train" and exp:
            folder = write_training_report(ws, exp["id"])
        elif job["kind"] == "evaluate" and status == "completed" and (result or {}).get("evaluation_id"):
            folder = write_evaluation_report(ws, result["evaluation_id"])
        if folder is not None:
            print(f"Report written to {folder}", flush=True)
            ws.db.update("jobs", job["id"], {"result_json": {**(result or {}), "report_dir": str(folder)}})
    except Exception:
        print("Could not write the report:\n" + traceback.format_exc(), flush=True)


def _run_train(ctx) -> Dict[str, Any]:
    from ..adapters import get_adapter
    from ..registry import ModelRegistry
    exp = ctx.experiment
    if exp is None:
        raise ValueError("Training job without an experiment")
    adapter = get_adapter(exp["adapter"])
    ctx.log(f"Training {exp['adapter']}/{exp['task']} {exp['model_variant']} on {ctx.device} "
            f"(resume={ctx.resume})")
    result = adapter.train(ctx)
    ctx.set_checkpoints(result.best_checkpoint, result.last_checkpoint)
    out = {"status": result.status, "message": result.message, "best_checkpoint": result.best_checkpoint,
           "last_checkpoint": result.last_checkpoint, "final_metrics": result.final_metrics}
    if result.final_metrics:
        ctx.db.update("experiments", exp["id"], {"best_metrics_json": result.final_metrics})
    if getattr(ctx, "pruned", False):
        out["pruned"] = True
    register = ctx.payload.get("register", True)
    if register and result.best_checkpoint and Path(result.best_checkpoint).exists() and \
            result.status in ("completed", "stopped"):
        model = ModelRegistry(ctx.ws).register_from_experiment(ctx.db.get("experiments", exp["id"]),
                                                               result.best_checkpoint, result.final_metrics)
        out["model_id"] = model["id"]
        ctx.log(f"Registered model {model['name']} v{model['version']} ({model['id']})")
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Training Studio job worker")
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--job", required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        stream=sys.stdout)
    os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from ..workspace import Workspace
    ws = Workspace(args.workspace)
    return run_job(ws, args.job)


if __name__ == "__main__":
    sys.exit(main())
