"""
MMPose runner: runs inside the MMPose environment (not the app's).

    python mmpose_runner.py train  --job job.json --stop-file STOP
    python mmpose_runner.py resume --job job.json --stop-file STOP
    python mmpose_runner.py serve  --job serve.json        (prediction server)

The RTMPose config is built here from the job (no config files needed): a
CSPNeXt backbone + RTMCC (SimCC) head, top-down CocoDataset with the
dataset's own keypoints / skeleton / left-right pairs, AdamW with warm-up and
cosine decay. A hook reports progress and per-epoch metrics to the app and
stops gracefully when the stop file appears. The result is a model bundle
(config.py + best checkpoint + meta.json).
"""
import argparse
import os
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import runner_common as rc  # noqa: E402

# Official RTMPose checkpoints (OpenMMLab model zoo), used as starting weights
WEIGHTS = {
    ("coco", "t"): "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/"
                   "rtmpose-tiny_simcc-aic-coco_pt-aic-coco_420e-256x192-cfc8f33d_20230126.pth",
    ("coco", "s"): "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/"
                   "rtmpose-s_simcc-aic-coco_pt-aic-coco_420e-256x192-fcb2599b_20230126.pth",
    ("coco", "m"): "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/"
                   "rtmpose-m_simcc-aic-coco_pt-aic-coco_420e-256x192-63eb25f7_20230126.pth",
    ("coco", "l"): "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/"
                   "rtmpose-l_simcc-aic-coco_pt-aic-coco_420e-256x192-f016ffe0_20230126.pth",
    ("ap10k", "m"): "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/"
                    "rtmpose-m_simcc-ap10k_pt-aic-coco_210e-256x256-7a041aa1_20230206.pth",
}
SIGMA = {(192, 256): (4.9, 5.66), (256, 256): (5.66, 5.66), (288, 384): (6.0, 6.93)}


class StopTraining(Exception):
    pass


def _allow_full_checkpoints():
    """
    PyTorch >= 2.6 loads only plain tensors by default; MMEngine checkpoints
    (official model-zoo files and our own runs) also hold training metadata.
    Only these trusted files are loaded in this process.
    """
    import torch
    original = torch.load

    def load(*a, **k):
        k.setdefault("weights_only", False)
        return original(*a, **k)

    torch.load = load


def _starting_weights(job):
    if job["pretrained"] == "scratch":
        return None
    if job["pretrained"] not in ("", "official"):
        path = job["pretrained"]  # a custom checkpoint, or a model bundle from an earlier run
        if path.lower().endswith(".zip"):
            folder, meta = rc.open_bundle(path, os.path.join(job["work_dir"], "start_from"))
            if meta.get("framework") != "mmpose":
                raise ValueError("The starting model is not an MMPose model")
            return os.path.join(folder, "model.pth")
        return path
    url = WEIGHTS.get((job["weights"], job["arch"]))
    if url is None:
        rc.log("No official checkpoint for this variant: training from scratch")
        return None
    folder = job.get("weights_dir") or os.path.join(os.path.expanduser("~"), ".cache", "image-annotator")
    os.makedirs(folder, exist_ok=True)
    local = os.path.join(folder, os.path.basename(url))
    if not os.path.isfile(local):
        rc.log(f"Downloading {os.path.basename(url)}")
        tmp = local + ".part"
        urllib.request.urlretrieve(url, tmp)
        os.replace(tmp, local)
    return local


def metainfo(job):
    names = job["keypoint_names"]
    flip = job.get("flip_idx") or []
    kinfo = {}
    for i, n in enumerate(names):
        swap = names[flip[i]] if flip and 0 <= flip[i] < len(names) and flip[i] != i else ""
        kinfo[i] = dict(name=n, id=i, color=[255, 128, 0], type="", swap=swap)
    sinfo = {j: dict(link=(names[a], names[b]), id=j, color=[0, 255, 0]) for j, (a, b) in enumerate(job["skeleton"])}
    return dict(dataset_name="studio_" + job["class_name"], classes=job["class_name"], keypoint_info=kinfo,
                skeleton_info=sinfo, joint_weights=[1.0] * len(names), sigmas=[0.05] * len(names))


def build_config(job, resume=False):
    from mmengine.config import Config
    resume = resume and bool(_last(job["work_dir"]))  # nothing saved yet: start normally
    p = job["params"]
    w, h = job["input_size"]
    k = len(job["keypoint_names"])
    deepen, widen, channels = job["arch_params"]
    epochs = int(p.get("epochs", 120))
    lr = float(p.get("lr", 4e-3))
    flip = bool(p.get("flip", True)) and bool(job.get("flip_idx"))
    vi = max(1, min(int(p.get("val_interval", 5)), epochs))
    padding = float(p.get("box_padding", 1.25))
    codec = dict(type="SimCCLabel", input_size=(w, h), sigma=SIGMA.get((w, h), (w / 192 * 4.9, h / 256 * 5.66)),
                 simcc_split_ratio=2.0, normalize=False, use_dark=False)
    meta = metainfo(job)
    train_pipeline = [dict(type="LoadImage"), dict(type="GetBBoxCenterScale", padding=padding)]
    if flip:
        train_pipeline.append(dict(type="RandomFlip", direction="horizontal"))
    train_pipeline += [
        dict(type="RandomBBoxTransform", scale_factor=[float(p.get("scale_min", 0.75)), float(p.get("scale_max", 1.25))],
             rotate_factor=float(p.get("rotate", 60.0))),
        dict(type="TopdownAffine", input_size=codec["input_size"]),
        dict(type="GenerateTarget", encoder=codec),
        dict(type="PackPoseInputs"),
    ]
    val_pipeline = [dict(type="LoadImage"), dict(type="GetBBoxCenterScale", padding=padding),
                    dict(type="TopdownAffine", input_size=codec["input_size"]), dict(type="PackPoseInputs")]
    workers = int(p.get("workers", 2))

    def dataset(ann, pipeline, test=False):
        return dict(type="CocoDataset", data_root=job["data_dir"], data_mode="topdown", ann_file=os.path.basename(ann),
                    data_prefix=dict(img="images/"), metainfo=meta, pipeline=pipeline, test_mode=test)

    use_amp = bool(p.get("amp", True)) and job["device"].startswith("cuda")
    cfg = dict(
        default_scope="mmpose",
        work_dir=job["work_dir"],
        model=dict(
            type="TopdownPoseEstimator",
            data_preprocessor=dict(type="PoseDataPreprocessor", mean=[123.675, 116.28, 103.53],
                                   std=[58.395, 57.12, 57.375], bgr_to_rgb=True),
            backbone=dict(type="CSPNeXt", arch="P5", expand_ratio=0.5, deepen_factor=deepen, widen_factor=widen,
                          out_indices=(4,), channel_attention=True, norm_cfg=dict(type="BN"),
                          act_cfg=dict(type="SiLU")),
            head=dict(type="RTMCCHead", in_channels=channels, out_channels=k, input_size=codec["input_size"],
                      in_featuremap_size=(w // 32, h // 32), simcc_split_ratio=codec["simcc_split_ratio"],
                      final_layer_kernel_size=7,
                      gau_cfg=dict(hidden_dims=256, s=128, expansion_factor=2, dropout_rate=0.0, drop_path=0.0,
                                   act_fn="SiLU", use_rel_bias=False, pos_enc=False),
                      loss=dict(type="KLDiscretLoss", use_target_weight=True, beta=10.0, label_softmax=True),
                      decoder=codec),
            test_cfg=dict(flip_test=flip),
        ),
        train_dataloader=dict(batch_size=int(p.get("batch", 32)), num_workers=workers,
                              persistent_workers=workers > 0, sampler=dict(type="DefaultSampler", shuffle=True),
                              dataset=dataset(job["train_json"], train_pipeline)),
        val_dataloader=dict(batch_size=max(1, int(p.get("batch", 32))), num_workers=workers,
                            persistent_workers=workers > 0, drop_last=False,
                            sampler=dict(type="DefaultSampler", shuffle=False),
                            dataset=dataset(job["val_json"], val_pipeline, test=True)),
        val_evaluator=dict(type="CocoMetric", ann_file=job["val_json"]),
        train_cfg=dict(by_epoch=True, max_epochs=epochs, val_interval=vi),
        val_cfg=dict(),
        optim_wrapper=dict(type="AmpOptimWrapper" if use_amp else "OptimWrapper",
                           optimizer=dict(type="AdamW", lr=lr, weight_decay=float(p.get("weight_decay", 0.05))),
                           paramwise_cfg=dict(norm_decay_mult=0, bias_decay_mult=0, bypass_duplicate=True)),
        param_scheduler=[
            dict(type="LinearLR", start_factor=1.0e-5, by_epoch=False, begin=0,
                 end=max(1, int(p.get("warmup_iters", 500)))),
            dict(type="CosineAnnealingLR", eta_min=lr * 0.05, begin=epochs // 2, end=epochs,
                 T_max=max(1, epochs - epochs // 2), by_epoch=True, convert_to_iter_based=True),
        ],
        default_hooks=dict(
            timer=dict(type="IterTimerHook"), logger=dict(type="LoggerHook", interval=20),
            param_scheduler=dict(type="ParamSchedulerHook"),
            checkpoint=dict(type="CheckpointHook", interval=vi, save_best="coco/AP", rule="greater",
                            max_keep_ckpts=2),
            sampler_seed=dict(type="DistSamplerSeedHook")),
        env_cfg=dict(cudnn_benchmark=False, mp_cfg=dict(mp_start_method="spawn"), dist_cfg=dict(backend="gloo")),
        log_processor=dict(type="LogProcessor", window_size=20, by_epoch=True),
        log_level="INFO",
        visualizer=dict(type="PoseLocalVisualizer", vis_backends=[dict(type="LocalVisBackend")], name="visualizer"),
        randomness=dict(seed=int(p.get("seed", 0))),
        # resume: the newest checkpoint of the run (an epoch end, or the one saved when it was stopped)
        load_from=_last(job["work_dir"]) if resume else _starting_weights(job),
        resume=resume,
    )
    # inference_topdown builds its pipeline from the test dataloader (kept in the bundled config)
    cfg["test_dataloader"] = cfg["val_dataloader"]
    cfg["test_evaluator"] = cfg["val_evaluator"]
    cfg["test_cfg"] = dict()
    return Config(cfg)


def make_hook(stop_file, epochs):
    from mmengine.hooks import Hook

    class StudioHook(Hook):
        priority = "VERY_LOW"

        def __init__(self):
            self.pending = {}

        def after_train_iter(self, runner, batch_idx, data_batch=None, outputs=None):
            if rc.stop_requested(stop_file):
                runner.save_checkpoint(runner.work_dir, "epoch_stopped.pth")
                raise StopTraining()
            if runner.iter % 10 == 0:
                rc.emit("progress", fraction=runner.iter / max(1, runner.max_iters), epoch=runner.epoch + 1,
                        total=epochs, message=f"epoch {runner.epoch + 1}/{epochs}, iter {runner.iter}")

        def after_train_epoch(self, runner):
            hub = runner.message_hub
            m = {}
            for key, name in (("train/loss", "train_loss"), ("train/acc_pose", "acc_pose"), ("train/lr", "lr")):
                try:
                    m[name] = float(hub.get_scalar(key).mean())
                except Exception:
                    pass
            ep = runner.epoch + 1  # epoch counter is incremented after this hook
            vi = runner.train_loop.val_interval
            if ep % vi == 0 or ep == runner.max_epochs:
                self.pending = {"epoch": ep, "metrics": m}  # emitted with the validation metrics
            else:
                rc.emit("epoch", epoch=ep, metrics=m)
            rc.emit("checkpoint", best=_best(runner.work_dir), last=_last(runner.work_dir))

        def after_val_epoch(self, runner, metrics=None):
            ep = self.pending.get("epoch", runner.epoch)
            m = dict(self.pending.get("metrics") or {})
            for k, v in (metrics or {}).items():
                try:
                    m[k.replace("coco/", "coco_").replace("/", "_").replace(" ", "")] = float(v)
                except (TypeError, ValueError):
                    pass
            rc.emit("epoch", epoch=ep, metrics=m)
            self.pending = {}

        def after_val(self, runner):
            rc.emit("checkpoint", best=_best(runner.work_dir), last=_last(runner.work_dir))

    return StudioHook()


def _ckpts(work_dir, prefix):
    import glob
    files = glob.glob(os.path.join(work_dir, prefix + "*.pth"))
    return max(files, key=os.path.getmtime) if files else ""


def _best(work_dir):
    return _ckpts(work_dir, "best_")


def _last(work_dir):
    return _ckpts(work_dir, "epoch_")


def _box_around(points, w, h, margin=0.1, min_pad=4.0):
    """x, y, w, h around the points with the app's DeepLabCut-import margin, clipped to the image."""
    import numpy as np
    pts = np.asarray(points, dtype=float)
    pts = pts[np.isfinite(pts).all(axis=1)]
    if len(pts) == 0:
        return None
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    px, py = max(min_pad, (x1 - x0) * margin), max(min_pad, (y1 - y0) * margin)
    x0, y0 = max(0.0, x0 - px), max(0.0, y0 - py)
    x1, y1 = min(float(w), x1 + px), min(float(h), y1 + py)
    return [float(x0), float(y0), float(x1 - x0), float(y1 - y0)]


def _set_device(job):
    dev = job.get("device", "cpu")
    if dev.startswith("cuda:"):
        os.environ["CUDA_VISIBLE_DEVICES"] = dev.split(":")[1]
    elif dev == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""


def train(job, stop_file, resume=False):
    _set_device(job)
    _allow_full_checkpoints()
    from mmengine.runner import Runner
    import mmcv_lite_compat
    mmcv_lite_compat.install()
    from mmpose.utils import register_all_modules
    register_all_modules()
    cfg = build_config(job, resume)
    os.makedirs(job["work_dir"], exist_ok=True)
    cfg_path = os.path.join(job["work_dir"], "studio_config.py")
    cfg.dump(cfg_path)
    runner = Runner.from_cfg(cfg)
    runner.register_hook(make_hook(stop_file, int(job["params"].get("epochs", 120))))
    status, message = "completed", ""
    try:
        runner.train()
    except StopTraining:
        status, message = "stopped", "Stopped by user (checkpoint saved)"
    best = _best(job["work_dir"])
    last = _ckpts(job["work_dir"], "epoch_")
    chosen = best or last
    if not chosen:
        raise RuntimeError("MMPose produced no checkpoint")
    final = {}
    try:
        for k, v in runner.message_hub.runtime_info.items():
            if isinstance(v, (int, float)) and k.startswith("best_score"):
                final["coco_AP"] = float(v)
    except Exception:
        pass
    final["epochs_run"] = float(runner.epoch)
    meta = {"framework": "mmpose", "class_name": job["class_name"], "keypoint_names": job["keypoint_names"],
            "skeleton": job["skeleton"], "arch": job["arch"], "input_size": job["input_size"],
            "checkpoint": os.path.basename(chosen), "pcutoff": 0.3}  # MMPose's usual keypoint threshold
    bundle = rc.write_bundle(job["bundle"], {"config.py": cfg_path, "model.pth": chosen}, meta)
    rc.emit("done", status=status, best=bundle, last=last, metrics=final, message=message)


def serve(job):
    _set_device(job)
    _allow_full_checkpoints()
    import numpy as np
    import mmcv_lite_compat
    mmcv_lite_compat.install()
    from mmpose.apis import inference_topdown, init_model
    from mmpose.utils import register_all_modules
    register_all_modules()
    folder, meta = rc.open_bundle(job["bundle"], job["cache_dir"])
    device = "cuda:0" if job.get("device", "cpu").startswith("cuda") else "cpu"
    model = init_model(os.path.join(folder, "config.py"), os.path.join(folder, "model.pth"), device=device)

    refine = int(job.get("refine", 2))

    def run(image, boxes):
        xyxy = np.array([[x, y, x + bw, y + bh] for x, y, bw, bh in boxes], dtype=np.float32)
        out = []
        for res in inference_topdown(model, image, xyxy, bbox_format="xyxy"):
            inst = res.pred_instances
            out.append((np.asarray(inst.keypoints)[0], np.asarray(inst.keypoint_scores)[0]))
        return out

    def handle(req):
        from PIL import Image
        with Image.open(req["image"]) as im:
            w, h = im.size
        boxes = req.get("boxes")
        given = boxes is not None
        if given and not boxes:
            return []
        if given:
            results = run(req["image"], boxes)
        else:
            # No detector (one animal per image): start from the whole image, then crop again around the
            # predicted keypoints (the same margin rule as the training boxes) so the animal has the scale
            # the model was trained on
            box = [0.0, 0.0, float(w), float(h)]
            results = run(req["image"], [box])
            for _ in range(refine):
                kps = results[0][0]
                nb = _box_around(kps, w, h)
                if nb is None or nb[2] < 4 or nb[3] < 4:
                    break
                results = run(req["image"], [nb])
            boxes = [None]
        preds = []
        for box, (kps, scores) in zip(boxes, results):
            raw = [[float(x), float(y), float(s)] for (x, y), s in zip(kps, scores)]
            p = {"class_id": 0, "class_name": meta["class_name"], "confidence": float(np.mean(scores)),
                 "keypoints_xy": raw, "image_size": [w, h]}
            if box is not None:
                p["bbox"] = list(box)  # from the detector; otherwise the app boxes the visible keypoints
            preds.append(p)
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
    time.sleep(0)
    main()
