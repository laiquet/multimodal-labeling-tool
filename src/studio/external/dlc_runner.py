"""
DeepLabCut runner: runs inside the DeepLabCut environment (not the app's).

    python dlc_runner.py train  --job job.json --stop-file STOP
    python dlc_runner.py resume --job job.json --stop-file STOP
    python dlc_runner.py serve  --job serve.json        (prediction server)

train: CSV labels -> H5, create_training_dataset with the Studio split as
explicit train / test indices, adjust pytorch_config.yaml (epochs, batch,
learning rate, augmentation), train_network; per-epoch metrics come from
DeepLabCut's learning_stats.csv. The result is a model bundle (pytorch
config + best snapshot + meta.json) for the app's registry.
"""
import argparse
import csv
import glob
import os
import re
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import runner_common as rc  # noqa: E402


class StopTraining(Exception):
    pass


def _train_dir(config_path, shuffle=1):
    import deeplabcut
    from deeplabcut.utils import auxiliaryfunctions as af
    cfg = af.read_config(config_path)
    rel = af.get_model_folder(cfg["TrainingFraction"][0], shuffle, cfg, engine=deeplabcut.Engine.PYTORCH)
    return os.path.join(cfg["project_path"], str(rel), "train")


def _stats_rows(path):
    if not os.path.isfile(path):
        return []
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


METRIC_NAMES = {
    "metrics/test.rmse": "test_rmse", "metrics/test.rmse_pcutoff": "test_rmse_pcutoff",
    "metrics/test.mAP": "test_mAP", "metrics/test.mAR": "test_mAR",
    "losses/train.total_loss": "train_loss", "losses/eval.total_loss": "val_loss",
}


def _row_metrics(row):
    out = {}
    for k, v in row.items():
        if k in (None, "step", "epoch"):
            continue
        try:
            val = float(v)
        except (TypeError, ValueError):
            continue
        name = METRIC_NAMES.get(k, k.replace("metrics/", "").replace("losses/", "").replace(".", "_"))
        if name in ("test_mAP", "test_mAR"):
            val /= 100.0  # DeepLabCut reports percent; the Studio uses 0-1 like the other frameworks
        out[name] = val
    return out


def final_metrics(rows):
    """The last epoch's metrics, with the latest validation values added when the last epoch had none
    (validation runs every eval_interval epochs)."""
    final = {}
    for row in rows:
        for k, v in _row_metrics(row).items():
            final[k] = v  # later rows overwrite: each value is its most recent one
    return final


class StatsFollower:
    """
    Sends DeepLabCut's learning_stats.csv rows as epoch events. DeepLabCut
    writes an epoch's row with the training losses first and adds the
    validation metrics (every eval_interval epochs) to the same row a little
    later, so a row is sent again whenever it has gained values.
    """

    def __init__(self, stats_path, train_dir, base: int, to_run: int):
        self.stats_path, self.train_dir = stats_path, train_dir
        self.base, self.to_run, self.total = base, to_run, base + to_run
        self.last = base
        self.sent = {}  # epoch -> number of metrics sent
        self.lock = threading.Lock()

    def poll(self):
        with self.lock:  # the follower thread and the final read must not interleave
            for row in _stats_rows(self.stats_path):
                try:
                    ep = int(float(row.get("step") or row.get("epoch") or 0))
                except ValueError:
                    continue
                if ep <= self.base:
                    continue
                metrics = _row_metrics(row)
                if len(metrics) <= self.sent.get(ep, -1):
                    continue
                self.sent[ep] = len(metrics)
                rc.emit("epoch", epoch=ep, metrics=metrics)
                if ep > self.last:
                    self.last = ep
                    rc.emit("progress", fraction=min(1.0, (ep - self.base) / max(1, self.to_run)), epoch=ep,
                            total=self.total, message=f"epoch {ep}/{self.total}")
                    best, last = _snapshots(self.train_dir)
                    rc.emit("checkpoint", best=best, last=last)


def _snapshots(train_dir):
    snaps = glob.glob(os.path.join(train_dir, "snapshot-*.pt"))
    best = [s for s in snaps if os.path.basename(s).startswith("snapshot-best")]
    last = [s for s in snaps if not os.path.basename(s).startswith("snapshot-best")]
    key = os.path.getmtime
    return (max(best, key=key) if best else ""), (max(last, key=key) if last else "")


def _update_pytorch_config(path, job):
    """Studio parameters into DeepLabCut's pytorch_config.yaml (validated strictly by DeepLabCut)."""
    from deeplabcut.pose_estimation_pytorch.config import read_config_as_dict, write_config
    cfg = read_config_as_dict(path)
    p = job["params"]
    epochs = int(p.get("epochs", 200))
    lr = float(p.get("lr", 5e-4))
    train = cfg.setdefault("train_settings", {})
    train["epochs"] = epochs
    train["batch_size"] = int(p.get("batch", 8))
    train["dataloader_workers"] = int(p.get("workers", 0))
    train["seed"] = int(p.get("seed", 0))
    runner = cfg.setdefault("runner", {})
    runner.setdefault("snapshots", {})["save_epochs"] = int(p.get("save_epochs", 25))
    runner["eval_interval"] = int(p.get("eval_interval", 5))
    opt = runner.setdefault("optimizer", {"type": "AdamW", "params": {}})
    opt.setdefault("params", {})["lr"] = lr
    sched = runner.get("scheduler") or {}
    if sched.get("type") == "LRListScheduler":
        # DeepLabCut's defaults (drops at 90 / 120) assume 200 epochs: drop at the same fractions of this run
        m1 = max(1, round(epochs * 0.45))
        sched["params"] = {"milestones": [m1, max(m1 + 1, round(epochs * 0.6))], "lr_list": [[lr * 0.2], [lr * 0.02]]}
    aug = cfg.setdefault("data", {}).setdefault("train", {})
    aug["hflip"] = bool(p.get("flip")) and bool(job.get("flip_idx"))
    aug["affine"] = {"p": 0.5, "rotation": float(p.get("rotate", 30.0)),
                     "scaling": [float(p.get("scale_min", 0.75)), float(p.get("scale_max", 1.25))], "translation": 0}
    if job.get("pretrained") == "scratch":
        cfg.setdefault("model", {}).setdefault("backbone", {})["pretrained"] = False
    write_config(path, cfg)
    return cfg


def _snapshot_epoch(path):
    m = re.search(r"snapshot-(?:best-)?0*(\d+)\.pt$", os.path.basename(path))
    if m:
        return int(m.group(1))
    import torch
    snap = torch.load(path, map_location="cpu", weights_only=False)
    return int((snap.get("metadata") or {}).get("epoch", 0))


def _starting_snapshot(job, train_dir, resume):
    """(snapshot to load or None, its epoch)."""
    if resume:
        _, last = _snapshots(train_dir)
        if last:
            rc.log(f"Resuming from {os.path.basename(last)}")
            return last, _snapshot_epoch(last)
        rc.log("No snapshot saved yet: starting from the beginning")
        return None, 0
    src = job.get("pretrained") or ""
    if src in ("", "official", "scratch"):
        return None, 0
    if src.lower().endswith(".zip"):  # a model trained earlier in the Studio
        folder, meta = rc.open_bundle(src, os.path.join(os.path.dirname(train_dir), "start_from"))
        if meta.get("framework") != "deeplabcut":
            raise ValueError("The starting model is not a DeepLabCut model")
        if list(meta.get("keypoint_names") or []) != list(job["keypoint_names"]):
            raise ValueError("The starting model has different keypoints; fine-tuning needs the same keypoints")
        src = os.path.join(folder, "snapshot.pt")
    rc.log(f"Starting from {src}")
    return src, _snapshot_epoch(src)


def train(job, stop_file, resume=False):
    import deeplabcut
    config = job["config"]
    p = job["params"]
    epochs = int(p.get("epochs", 200))
    train_dir = _train_dir(config)
    if resume and not os.path.isfile(os.path.join(train_dir, "pytorch_config.yaml")):
        resume = False  # nothing was set up before the interruption
    if not resume:
        rc.log("Converting labels (CSV -> H5)")
        deeplabcut.convertcsv2h5(config, userfeedback=False, scorer="studio")
        rc.log(f"Creating the training dataset ({len(job['train_indices'])} train / "
               f"{len(job['test_indices'])} test images, {job['net_type']})")
        deeplabcut.create_training_dataset(config, num_shuffles=1, Shuffles=[1], userfeedback=False,
                                           trainIndices=[job["train_indices"]], testIndices=[job["test_indices"]],
                                           net_type=job["net_type"], engine=deeplabcut.Engine.PYTORCH)
    model_cfg_path = os.path.join(train_dir, "pytorch_config.yaml")
    _update_pytorch_config(model_cfg_path, job)
    stats_path = os.path.join(train_dir, "learning_stats.csv")
    snapshot, start = _starting_snapshot(job, train_dir, resume)
    # DeepLabCut trains `epochs` more on top of a loaded snapshot: a resume runs what is left
    to_run = max(0, epochs - start) if resume else epochs
    base = start  # epoch numbers continue from the snapshot's

    # Per-epoch metrics: follow learning_stats.csv while DeepLabCut trains
    follower = StatsFollower(stats_path, train_dir, base, to_run)
    state = {"done": False}

    def follow():
        while not state["done"]:
            follower.poll()
            time.sleep(3)

    threading.Thread(target=follow, daemon=True).start()
    _install_stop_check(stop_file)
    status, message = "completed", ""
    if to_run > 0:
        try:
            deeplabcut.train_network(config, shuffle=1, trainingsetindex=0, device=job["device"],
                                     epochs=to_run, batch_size=int(p.get("batch", 8)),
                                     save_epochs=int(p.get("save_epochs", 25)), snapshot_path=snapshot)
        except StopTraining:
            status, message = "stopped", "Stopped by user (snapshot of the last finished epoch kept)"
    time.sleep(3.5)  # let the follower report the last rows
    state["done"] = True
    follower.poll()  # read the file one last time, so the final epoch's validation metrics are never lost
    best, last = _snapshots(train_dir)
    chosen = best or last
    if not chosen:
        raise RuntimeError("DeepLabCut produced no snapshot (stopped before the first epoch finished?)")
    rows = _stats_rows(stats_path)
    final = final_metrics(rows)
    final["epochs_run"] = float(follower.last)
    meta = {"framework": "deeplabcut", "class_name": job["class_name"], "keypoint_names": job["keypoint_names"],
            "skeleton": job["skeleton"], "net_type": job["net_type"], "pcutoff": float(p.get("pcutoff", 0.6)),
            "snapshot": os.path.basename(chosen)}
    bundle = rc.write_bundle(job["bundle"], {"pytorch_config.yaml": model_cfg_path, "snapshot.pt": chosen}, meta)
    rc.emit("done", status=status, best=bundle, last=last, metrics=final, message=message)


def _install_stop_check(stop_file):
    """
    Check the stop file before every training epoch (DeepLabCut has no stop
    hook); on a stop, save the last finished epoch as a snapshot, then end.
    """
    from deeplabcut.pose_estimation_pytorch.runners import train as train_mod
    runner_cls = train_mod.TrainingRunner
    original = runner_cls._epoch

    def _epoch(self, loader, mode="train", *a, **k):
        if mode == "train" and rc.stop_requested(stop_file):
            done = self.current_epoch - 1
            if done > self.starting_epoch:
                self._metadata["epoch"] = done
                self.snapshot_manager.update(done, self.state_dict(), last=True)
            raise StopTraining()
        return original(self, loader, mode, *a, **k)

    runner_cls._epoch = _epoch


def serve(job):
    import numpy as np
    from deeplabcut.pose_estimation_pytorch.apis.utils import get_inference_runners
    from deeplabcut.pose_estimation_pytorch.config import read_config_as_dict
    folder, meta = rc.open_bundle(job["bundle"], job["cache_dir"])
    cfg = read_config_as_dict(os.path.join(folder, "pytorch_config.yaml"))
    k = len(meta["keypoint_names"])
    pose_runner, _ = get_inference_runners(model_config=cfg, snapshot_path=os.path.join(folder, "snapshot.pt"),
                                           max_individuals=1, num_bodyparts=k, num_unique_bodyparts=0,
                                           device=job.get("device", "cpu"))
    def handle(req):
        from PIL import Image
        img = np.asarray(Image.open(req["image"]).convert("RGB"))
        h, w = img.shape[:2]
        out = pose_runner.inference(images=[img])[0]
        preds = []
        for animal in np.asarray(out["bodyparts"]):
            raw = [[float(x), float(y), float(c)] if np.isfinite(x) and np.isfinite(y) else [0.0, 0.0, 0.0]
                   for x, y, c in animal[:, :3]]
            conf = float(np.mean([c for _, _, c in raw])) if raw else 0.0
            # thresholding and the box around the visible keypoints happen in the app
            preds.append({"class_id": 0, "class_name": meta["class_name"], "confidence": conf,
                          "keypoints_xy": raw, "image_size": [w, h]})
        return preds

    rc.serve(handle)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "resume", "serve"])
    ap.add_argument("--job", required=True)
    ap.add_argument("--stop-file", default="")
    a = ap.parse_args()
    job = rc.read_job(a.job)
    if a.mode == "serve":
        serve(job)
        return
    try:
        train(job, a.stop_file, resume=a.mode == "resume")
    except Exception as e:
        import traceback
        traceback.print_exc()
        rc.emit("done", status="failed", message=f"{type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
