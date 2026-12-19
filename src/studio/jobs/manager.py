"""
Job queue and scheduler.

Jobs (train / evaluate / export / hpo / predict) are rows in the workspace
database. The scheduler starts queued jobs as *detached* worker processes
(python -m src.studio.jobs.worker) when resources allow:

- at most `max_concurrent_jobs` running at once;
- a GPU runs one job at a time unless `allow_gpu_sharing` is on;
- CPU jobs are limited by `max_cpu_jobs`.

Workers keep running if the app closes. On start-up, reconcile() marks jobs
whose process died (crash, reboot, kill) as *interrupted*: their experiment
can be resumed from its last checkpoint. Cancellation is cooperative
(graceful stop at the next safe point, checkpoint kept); force-stop kills the
process tree.

Pause is deliberately not offered: GPU training cannot be suspended reliably
across frameworks, so the equivalent is stop (keeps last checkpoint) + resume.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..db import new_id
from ..workspace import APP_ROOT

ACTIVE = ("starting", "running")
FINAL = ("completed", "failed", "cancelled", "interrupted", "stopped")

DEFAULT_SETTINGS = {
    "max_concurrent_jobs": 1,
    "max_cpu_jobs": 1,
    "allow_gpu_sharing": False,
    "python": "",                 # interpreter for workers; "" = this one
    "env_deeplabcut": "",         # python of a DeepLabCut environment; "" = conda env annotator-dlc
    "env_mmpose": "",             # python of an MMPose environment; "" = conda env annotator-mmpose
    "heartbeat_timeout_s": 120,
}


class JobManager:
    def __init__(self, workspace):
        self.ws = workspace
        self.db = workspace.db

    # -- settings ---------------------------------------------------------
    @property
    def settings_file(self) -> Path:
        return self.ws.root / "settings.json"

    def settings(self) -> Dict[str, Any]:
        s = dict(DEFAULT_SETTINGS)
        if self.settings_file.exists():
            try:
                s.update(json.loads(self.settings_file.read_text(encoding="utf-8")))
            except (ValueError, OSError):
                pass
        return s

    def save_settings(self, values: Dict[str, Any]):
        from ..safety import atomic_write_json
        s = self.settings()
        s.update({k: v for k, v in values.items() if k in DEFAULT_SETTINGS})
        atomic_write_json(self.settings_file, s)

    # -- experiments ------------------------------------------------------
    def create_experiment(self, name: str, adapter: str, task: str, variant: str, pretrained: str,
                          dataset_version_id: str, params: Dict[str, Any], augment: Dict[str, Any],
                          seed: Optional[int] = None, description: str = "", tags: Optional[List[str]] = None,
                          parent_id: Optional[str] = None, hpo_study_id: Optional[str] = None) -> Dict[str, Any]:
        from ..hardware import environment_info, hardware_info
        exp_id = new_id("exp_")
        run_dir = self.ws.root / "runs" / exp_id
        run_dir.mkdir(parents=True, exist_ok=True)
        row = dict(
            id=exp_id, name=name or exp_id, description=description, tags_json=tags or [], adapter=adapter,
            task=task, model_variant=variant, pretrained=pretrained, dataset_version_id=dataset_version_id,
            config_json=params, augment_json=augment, seed=seed if seed is not None else params.get("seed"),
            status="created", created_at=time.time(), run_dir=str(run_dir), env_json=environment_info(),
            hardware_json=hardware_info(), parent_id=parent_id, hpo_study_id=hpo_study_id,
        )
        self.db.insert("experiments", row)
        # The complete, re-runnable configuration lives next to the run as well
        from ..params import full_config_document, dump_config
        doc = full_config_document(adapter, task, variant, params, augment)
        doc["pretrained"] = pretrained
        doc["dataset_version"] = dataset_version_id
        (run_dir / "experiment.yaml").write_text(dump_config(doc), encoding="utf-8")
        return self.db.get("experiments", exp_id)

    def get_experiment(self, exp_id: str) -> Optional[Dict[str, Any]]:
        return self.db.get("experiments", exp_id)

    # -- jobs -------------------------------------------------------------
    def submit(self, kind: str, experiment_id: Optional[str] = None, device: str = "cpu",
               payload: Optional[Dict[str, Any]] = None, resume: bool = False, priority: int = 0,
               inline: bool = False) -> Dict[str, Any]:
        """Queue a job. inline=True reserves it for the calling process (it is never picked up by the
        scheduler); the caller then runs it with run_inline()."""
        if experiment_id and kind == "train":
            busy = self.db.query("SELECT id FROM jobs WHERE experiment_id = ? AND kind = 'train' AND status IN "
                                 "('queued', 'starting', 'running')", (experiment_id,))
            if busy:
                raise RuntimeError("This experiment already has a training job queued or running")
        job_id = new_id("job_")
        log_dir = self.ws.root / "logs"
        row = dict(id=job_id, experiment_id=experiment_id, kind=kind, status="queued", priority=priority,
                   device=str(device), created_at=time.time(), payload_json=payload or {}, resume=int(resume),
                   log_path=str(log_dir / f"{job_id}.log"))
        if inline:
            now = time.time()
            row.update(status="starting", pid=os.getpid(), started_at=now, heartbeat_at=now,
                       message="Starting in-process...")
        self.db.insert("jobs", row)
        if experiment_id and kind == "train":
            self.db.update("experiments", experiment_id, {"status": "queued"})
        return self.db.get("jobs", job_id)

    def get(self, job_id: str) -> Optional[Dict[str, Any]]:
        return self.db.get("jobs", job_id)

    def list(self, statuses: Optional[List[str]] = None, limit: int = 200) -> List[Dict[str, Any]]:
        if statuses:
            marks = ",".join("?" for _ in statuses)
            return self.db.query(f"SELECT * FROM jobs WHERE status IN ({marks}) ORDER BY created_at DESC LIMIT ?",
                                 (*statuses, limit))
        return self.db.query("SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,))

    def jobs_for_experiment(self, exp_id: str) -> List[Dict[str, Any]]:
        return self.db.query("SELECT * FROM jobs WHERE experiment_id = ? ORDER BY created_at DESC", (exp_id,))

    def cancel(self, job_id: str, force: bool = False) -> str:
        job = self.get(job_id)
        if job is None:
            raise KeyError(job_id)
        if job["status"] == "queued":
            self.db.update("jobs", job_id, {"status": "cancelled", "finished_at": time.time(),
                                            "message": "Cancelled before it started"})
            if job.get("experiment_id") and job["kind"] == "train":
                self._set_exp_status_if_idle(job["experiment_id"], "cancelled")
            return "cancelled"
        if job["status"] in ACTIVE:
            self.db.update("jobs", job_id, {"cancel_requested": 1, "message": "Stop requested..."})
            if force and job.get("pid"):
                _kill_tree(int(job["pid"]))
                self.db.update("jobs", job_id, {"status": "stopped", "finished_at": time.time(),
                                                "message": "Force-stopped (last saved checkpoint kept)"})
                if job.get("experiment_id") and job["kind"] == "train":
                    self.db.update("experiments", job["experiment_id"], {"status": "stopped",
                                                                         "finished_at": time.time()})
                return "killed"
            return "stop requested"
        return job["status"]

    def _set_exp_status_if_idle(self, exp_id: str, status: str):
        active = self.db.query("SELECT id FROM jobs WHERE experiment_id = ? AND kind = 'train' AND status IN "
                               "('queued','starting','running')", (exp_id,))
        if not active:
            self.db.update("experiments", exp_id, {"status": status})

    # -- deletion -------------------------------------------------------------
    def experiment_family(self, exp_id: str) -> Dict[str, List[str]]:
        """The experiment plus what it owns: its HPO studies and their trial experiments.
        Relaunches / duplicates also carry parent_id, but they are independent runs and are not included."""
        studies = [r["id"] for r in self.db.query("SELECT id FROM hpo_studies WHERE experiment_id = ?", (exp_id,))]
        trials = []
        for sid in studies:
            trials += [r["id"] for r in self.db.query("SELECT id FROM experiments WHERE hpo_study_id = ?", (sid,))]
        return {"experiments": [exp_id] + [t for t in trials if t != exp_id], "studies": studies}

    def deletion_summary(self, exp_id: str) -> Dict[str, Any]:
        fam = self.experiment_family(exp_id)
        marks = ",".join("?" * len(fam["experiments"]))
        jobs = self.db.query(f"SELECT id, status FROM jobs WHERE experiment_id IN ({marks})", fam["experiments"])
        models = self.db.query(f"SELECT id, name, version FROM models WHERE experiment_id IN ({marks})",
                               fam["experiments"])
        return {"experiments": fam["experiments"], "studies": fam["studies"], "jobs": [j["id"] for j in jobs],
                "active_jobs": [j["id"] for j in jobs if j["status"] in ("queued",) + ACTIVE],
                "models": models}

    def delete_experiment(self, exp_id: str, delete_models: bool = False, confirm: bool = False) -> Dict[str, Any]:
        """Delete an experiment, its run folder, jobs, logs, metrics and owned HPO studies / trials.

        Registered models keep their own checkpoint copy and are kept unless delete_models is set
        (then they are removed through the registry). Refused while any of its jobs is queued or running."""
        if not confirm:
            raise PermissionError("Deleting an experiment needs confirmation")
        if self.db.get("experiments", exp_id) is None:
            raise KeyError(exp_id)
        info = self.deletion_summary(exp_id)
        if info["active_jobs"]:
            raise RuntimeError("Stop its running or queued job(s) first: " + ", ".join(info["active_jobs"]))
        from ..safety import ensure_within
        import shutil

        def remove_dir(path):
            if not path:
                return
            try:
                p = ensure_within(self.ws.root / "runs", path)  # never delete outside the workspace runs/
            except Exception:
                return
            if p.exists() and p != (self.ws.root / "runs").resolve():
                shutil.rmtree(p, ignore_errors=True)

        if delete_models:
            from ..registry import ModelRegistry
            reg = ModelRegistry(self.ws)
            for m in info["models"]:
                reg.delete(m["id"], confirm=True)
        else:
            for m in info["models"]:  # keep the model, drop the dangling link
                self.db.update("models", m["id"], {"experiment_id": None})
        for job_id in info["jobs"]:
            job = self.get(job_id)
            if job and job.get("log_path"):
                try:
                    ensure_within(self.ws.root, job["log_path"]).unlink(missing_ok=True)
                except Exception:
                    pass
            self.db.execute("DELETE FROM resource_samples WHERE job_id = ?", (job_id,))
            self.db.execute("DELETE FROM jobs WHERE id = ?", (job_id,))
        for sid in info["studies"]:
            self.db.execute("DELETE FROM hpo_trials WHERE study_id = ?", (sid,))
            self.db.execute("DELETE FROM hpo_studies WHERE id = ?", (sid,))
            remove_dir(self.ws.root / "runs" / sid)
        for eid in info["experiments"]:
            exp = self.db.get("experiments", eid)
            self.db.execute("DELETE FROM epoch_metrics WHERE experiment_id = ?", (eid,))
            self.db.execute("DELETE FROM experiments WHERE id = ?", (eid,))
            if exp:
                remove_dir(exp.get("run_dir"))
        return {"experiments": len(info["experiments"]), "jobs": len(info["jobs"]),
                "models_deleted": len(info["models"]) if delete_models else 0,
                "models_kept": 0 if delete_models else len(info["models"])}

    def resume(self, exp_id: str, device: Optional[str] = None) -> Dict[str, Any]:
        exp = self.get_experiment(exp_id)
        if exp is None:
            raise KeyError(exp_id)
        if not exp.get("last_checkpoint") or not Path(exp["last_checkpoint"]).exists():
            raise RuntimeError("No checkpoint to resume from (the run stopped before its first save)")
        prev = self.jobs_for_experiment(exp_id)
        dev = device or (prev[0]["device"] if prev else "cpu")
        return self.submit("train", exp_id, dev, payload={}, resume=True)

    # -- scheduling -------------------------------------------------------
    def reconcile(self) -> List[str]:
        """Mark jobs whose worker is gone as interrupted. Returns their ids."""
        timeout = float(self.settings()["heartbeat_timeout_s"])
        lost = []
        for job in self.list(list(ACTIVE)):
            alive = job.get("pid") and _pid_alive(int(job["pid"]))
            stale = (time.time() - float(job.get("heartbeat_at") or job.get("started_at") or job["created_at"])) \
                > timeout
            if not alive or (stale and job["status"] == "starting"):
                self.db.update("jobs", job["id"], {"status": "interrupted", "finished_at": time.time(),
                                                   "message": "Worker process ended unexpectedly; resume from "
                                                              "the last checkpoint"})
                if job.get("experiment_id") and job["kind"] == "train":
                    self.db.update("experiments", job["experiment_id"], {"status": "interrupted"})
                lost.append(job["id"])
        return lost

    def _device_busy(self, device: str, running: List[Dict[str, Any]]) -> bool:
        if device == "cpu":
            return sum(1 for j in running if j["device"] == "cpu") >= int(self.settings()["max_cpu_jobs"])
        if self.settings()["allow_gpu_sharing"]:
            return False
        wanted = set(device.split(","))
        for j in running:
            if j["device"] != "cpu" and wanted & set(str(j["device"]).split(",")):
                return True
        return False

    def tick(self) -> List[str]:
        """Reconcile, then start whatever queued jobs fit. Returns started job ids."""
        self.reconcile()
        running = self.list(list(ACTIVE))
        limit = int(self.settings()["max_concurrent_jobs"])
        started = []
        queued = self.db.query("SELECT * FROM jobs WHERE status = 'queued' ORDER BY priority DESC, created_at")
        for job in queued:
            if len(running) >= limit:
                break
            if self._device_busy(job["device"], running):
                continue
            self.start(job)
            running.append(self.get(job["id"]))
            started.append(job["id"])
        return started

    def start(self, job: Dict[str, Any]):
        """Launch the worker as a detached process (survives the app closing)."""
        python = self.settings()["python"] or sys.executable
        if python.lower().endswith("pythonw.exe"):
            python = python[:-5] + ".exe"
        log_path = Path(job["log_path"])
        log_path.parent.mkdir(parents=True, exist_ok=True)
        args = [python, "-u", "-m", "src.studio.jobs.worker", "--workspace", str(self.ws.root), "--job", job["id"]]
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUNBUFFERED"] = "1"
        env.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
        # run inside the workspace so stray relative outputs of a framework never land in the app folder
        env["PYTHONPATH"] = str(APP_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        kwargs: Dict[str, Any] = {}
        if sys.platform == "win32":
            kwargs["creationflags"] = (subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW)
        else:
            kwargs["start_new_session"] = True
        self.db.update("jobs", job["id"], {"status": "starting", "started_at": time.time(),
                                           "heartbeat_at": time.time(), "message": "Starting worker..."})
        with open(log_path, "ab") as logf:
            proc = subprocess.Popen(args, cwd=str(self.ws.root), stdout=logf, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL, env=env, **kwargs)
        self.db.update("jobs", job["id"], {"pid": proc.pid})
        return proc

    def run_inline(self, job_id: str) -> int:
        """Run a job in this process (tests, CLI --foreground)."""
        from .worker import run_job
        return run_job(self.ws, job_id)

    def wait(self, job_id: str, timeout: float = 3600, poll: float = 1.0) -> Dict[str, Any]:
        end = time.time() + timeout
        while time.time() < end:
            job = self.get(job_id)
            if job["status"] in FINAL:
                return job
            self.reconcile()
            time.sleep(poll)
        raise TimeoutError(job_id)

    def read_log(self, job_id: str, max_bytes: int = 200_000) -> str:
        job = self.get(job_id)
        if not job or not job.get("log_path") or not Path(job["log_path"]).exists():
            return ""
        p = Path(job["log_path"])
        size = p.stat().st_size
        with open(p, "rb") as f:
            if size > max_bytes:
                f.seek(size - max_bytes)
            return f.read().decode("utf-8", errors="replace")


def _pid_alive(pid: int) -> bool:
    try:
        import psutil
        p = psutil.Process(pid)
        return p.is_running() and p.status() != psutil.STATUS_ZOMBIE
    except Exception:
        return False


def _kill_tree(pid: int):
    try:
        import psutil
        parent = psutil.Process(pid)
        children = parent.children(recursive=True)
        for c in children:
            try:
                c.kill()
            except Exception:
                pass
        parent.kill()
        psutil.wait_procs([parent, *children], timeout=10)
    except Exception:
        pass
