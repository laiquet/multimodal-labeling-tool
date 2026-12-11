"""
SAM 2 / SAM 2.1 fine-tuning on image instance masks.

Official pieces used as-is:
- model: training.model.sam2.SAM2Train, built from the official sam2 /
  sam2.1 hydra configs (same overrides mechanism as sam2.build_sam) and
  initialised from an official (or previously fine-tuned) checkpoint;
- prompts: SAM2Train's own sampling — for single images it always prompts
  with points or (perturbed) boxes, then adds `correction_points` clicks
  sampled from the error region of the previous prediction, each pass feeding
  the previous mask logits back in (iterative refinement);
- loss: training.loss_fns.MultiStepMultiMasksAndIous (focal + dice + IoU
  head + object score), summed over all refinement steps;
- data: training.utils.data_utils.VideoDatapoint / Frame / Object and
  collate_fn -> BatchedVideoDatapoint, images as single-frame videos (as the
  official code does for SA-1B).

What differs from the official launcher (training/train.py + Trainer):
single process, no submitit / NCCL / DDP (those don't run on Windows), our
own data source (frozen dataset versions), Albumentations augmentation, and
our progress/metric reporting. Optimiser, parameter-group rules (component
LRs, layer-wise decay on the Hiera trunk, no weight decay on biases and
LayerNorm), gradient clipping and the cosine schedule mirror the official
SAM 2.1 fine-tuning config.

Checkpoints are written in the official format ({"model": state_dict}) and
load with sam2.build_sam.build_sam2 and in the annotation tool's SAM 2
Smart tool.
"""
from __future__ import annotations

import functools
import json
import math
import random
import time
from src.io.image_io import imread as _imread  # unicode-safe, EXIF orientation applied
from typing import Any, Dict, List, Optional

import numpy as np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
RESOLUTION = 1024


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def mask_records(manifest, split: str, workspace_root) -> List[Dict[str, Any]]:
    """Images of a split with their polygon instances (box-only instances can't supervise masks)."""
    from ..dataset.manifest import KIND_POLYGON, KIND_OBB
    out = []
    for im in manifest.images:
        if im.split != split:
            continue
        polys = [(inst.instance_id, inst.class_index, inst.polygon) for inst in im.instances
                 if inst.kind in (KIND_POLYGON, KIND_OBB) and inst.polygon and len(inst.polygon) >= 3]
        if polys:
            out.append({"path": im.resolve_path(workspace_root), "h": im.height, "w": im.width,
                        "instances": polys, "image_id": im.image_id})
    return out


class Sam2ImageDataset:
    """Yields official VideoDatapoints (one frame) with up to max_objects instance masks."""

    def __init__(self, records, train: bool, augment_cfg: Optional[Dict], max_objects: int, seed: int,
                 resolution: int = RESOLUTION):
        self.records = records
        self.train = train
        self.augment_cfg = augment_cfg or {}
        self.max_objects = max_objects
        self.seed = seed
        self.resolution = resolution
        self.epoch = 0
        self._compose = None

    def __len__(self):
        return len(self.records)

    def _aug(self):
        if self._compose is None and self.train:
            import albumentations as A
            from ..augment import build_transforms
            t = build_transforms(self.augment_cfg, imgsz=self.resolution)
            self._compose = A.Compose(t) if t else False
        return self._compose

    def __getitem__(self, idx):
        import cv2
        import torch
        from training.utils.data_utils import Frame, Object, VideoDatapoint
        from ..dataset.masks import polygon_to_mask
        rec = self.records[idx]
        img = _imread(rec["path"], cv2.IMREAD_COLOR)
        if img is None:
            return None
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        masks = [polygon_to_mask(p, h, w) for _, _, p in rec["instances"]]
        compose = self._aug()
        if compose:
            compose.set_random_seed(hash((self.seed, self.epoch, idx)) % (2 ** 31))
            out = compose(image=img, masks=masks)
            img, masks = out["image"], [np.asarray(m) for m in out["masks"]]
        r = self.resolution
        img = cv2.resize(img, (r, r), interpolation=cv2.INTER_LINEAR)   # square resize, as SAM 2 does
        masks = [cv2.resize(m.astype(np.uint8), (r, r), interpolation=cv2.INTER_NEAREST) for m in masks]
        keep = [k for k, m in enumerate(masks) if m.sum() >= 4]
        if not keep:
            return None
        # int-only tuple: hash() of strings is randomised per process and would break reproducibility
        rng = random.Random(hash((self.seed, self.epoch, idx, 7919)))
        if len(keep) > self.max_objects:
            keep = sorted(rng.sample(keep, self.max_objects)) if self.train else keep[: self.max_objects]
        x = (img.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        data = torch.from_numpy(x.transpose(2, 0, 1).copy())
        objects = [Object(object_id=k, frame_index=0, segment=torch.from_numpy(masks[k].astype(bool)))
                   for k in keep]
        return VideoDatapoint(frames=[Frame(data=data, objects=objects)], video_id=idx, size=(h, w))


def collate(batch):
    from training.utils.data_utils import collate_fn
    batch = [b for b in batch if b is not None]
    if not batch:
        return None
    return collate_fn(batch, dict_key="all")


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def build_train_model(config_name: str, params: Dict[str, Any]):
    import sam2  # noqa: F401  (registers the hydra config module)
    from hydra import compose
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    b = lambda v: "true" if v else "false"
    overrides = [
        "++model._target_=training.model.sam2.SAM2Train",
        "++model.prob_to_use_pt_input_for_train=1.0",
        f"++model.prob_to_use_box_input_for_train={float(params['prob_box_prompt'])}",
        f"++model.num_correction_pt_per_frame={int(params['correction_points'])}",
        f"++model.prob_to_sample_from_gt_for_train={float(params['prob_sample_from_gt'])}",
        f"++model.use_act_ckpt_iterative_pt_sampling={b(params['act_ckpt_iterative'])}",
        "++model.num_frames_to_correct_for_train=1",
        "++model.num_init_cond_frames_for_train=1",
        "++model.rand_init_cond_frames_for_train=false",
        "++model.rand_frames_to_correct_for_train=false",
        f"++model.multimask_output_in_sam={b(params['multimask_output'])}",
    ]
    cfg = compose(config_name=config_name, overrides=overrides)
    OmegaConf.resolve(cfg)
    return instantiate(cfg.model, _recursive_=True)


def apply_strategy(model, strategy: str, unfreeze_blocks: int) -> Dict[str, int]:
    """Freeze everything, then unfreeze the components the strategy trains."""
    for p in model.parameters():
        p.requires_grad = False
    groups = {"decoder": [model.sam_mask_decoder]}
    if strategy in ("decoder_prompt", "encoder_tail", "full"):
        groups["prompt_encoder"] = [model.sam_prompt_encoder]
    if strategy == "encoder_tail":
        blocks = list(model.image_encoder.trunk.blocks)
        n = max(0, min(unfreeze_blocks, len(blocks)))
        groups["image_encoder"] = blocks[len(blocks) - n:] + [model.image_encoder.neck]
    if strategy == "full":
        groups["image_encoder"] = [model.image_encoder]
    for mods in groups.values():
        for m in mods:
            for p in m.parameters():
                p.requires_grad = True
    if strategy == "full":
        for name in ("no_mem_embed", "no_mem_pos_enc", "no_obj_ptr"):
            t = getattr(model, name, None)
            if t is not None and hasattr(t, "requires_grad"):
                t.requires_grad = True
    counts = {"trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
              "total": sum(p.numel() for p in model.parameters())}
    return counts


def enable_block_checkpointing(model):
    """Activation checkpointing for trainable Hiera blocks (state-dict keys unchanged)."""
    from torch.utils.checkpoint import checkpoint
    for blk in model.image_encoder.trunk.blocks:
        if any(p.requires_grad for p in blk.parameters()):
            orig = blk.forward

            def fwd(x, _orig=orig):
                return checkpoint(_orig, x, use_reentrant=False)
            blk.forward = fwd


def param_groups(model, params: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Component learning rates, layer-wise decay on the trunk, no weight decay on biases / norms."""
    n_blocks = len(model.image_encoder.trunk.blocks)
    groups: Dict[tuple, Dict[str, Any]] = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("image_encoder"):
            lr = params["lr_image_encoder"]
            if name.startswith("image_encoder.trunk.blocks."):
                layer = int(name.split(".")[3]) + 1
                lr *= params["layer_decay"] ** (n_blocks + 1 - layer)
            elif name.startswith("image_encoder.trunk.") and "pos_embed" not in name:
                lr *= params["layer_decay"] ** (n_blocks + 1)
            comp = "image_encoder"
        elif name.startswith("sam_prompt_encoder"):
            lr, comp = params["lr_prompt_encoder"], "prompt_encoder"
        else:
            lr, comp = params["lr_decoder"], "decoder"
        no_wd = p.ndim <= 1 or name.endswith(".bias")
        key = (comp, round(lr, 14), no_wd)
        g = groups.setdefault(key, {"params": [], "lr": lr, "initial_lr": lr, "component": comp,
                                    "weight_decay": 0.0 if no_wd else params["weight_decay"]})
        g["params"].append(p)
    return list(groups.values())


def make_optimizer(groups, params):
    import torch
    if params["optimizer"] == "SGD":
        return torch.optim.SGD(groups, momentum=params.get("momentum", 0.9))
    if params["optimizer"] == "Adam":
        return torch.optim.Adam(groups)
    return torch.optim.AdamW(groups)


def lr_factor(step: int, total: int, warmup: int, schedule: str) -> float:
    if warmup > 0 and step < warmup:
        return (step + 1) / warmup
    if schedule == "constant":
        return 1.0
    t = (step - warmup) / max(1, total - warmup)
    return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, t)))   # cosine from LR to LR/10 (official)


# ---------------------------------------------------------------------------
# Validation (prompt protocols on the val split)
# ---------------------------------------------------------------------------

def validate(model, records, device: str, max_instances: int, amp_dtype) -> Dict[str, float]:
    import torch
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    from ..dataset.masks import polygon_to_mask, mask_iou, mask_dice
    from ..evaluation.sam2_eval import center_point, box_of
    model.eval()
    pred = SAM2ImagePredictor(model)
    ious_pt, ious_box, d_pt, d_box = [], [], [], []
    seen = 0
    import cv2
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=amp_dtype,
                                                enabled=device.startswith("cuda") and amp_dtype is not None):
        for rec in records:
            if seen >= max_instances:
                break
            img = cv2.cvtColor(_imread(rec["path"]), cv2.COLOR_BGR2RGB)
            pred.set_image(img)
            for _, _, poly in rec["instances"]:
                if seen >= max_instances:
                    break
                gt = polygon_to_mask(poly, img.shape[0], img.shape[1]).astype(bool)
                if gt.sum() < 4:
                    continue
                seen += 1
                pt = center_point(gt)
                m, s, _ = pred.predict(point_coords=np.array([pt], np.float32), point_labels=np.array([1]),
                                       multimask_output=True)
                best = m[int(np.argmax(s))].astype(bool)
                ious_pt.append(mask_iou(best, gt))
                d_pt.append(mask_dice(best, gt))
                m, s, _ = pred.predict(box=np.array(box_of(gt), np.float32), multimask_output=False)
                ious_box.append(mask_iou(m[0].astype(bool), gt))
                d_box.append(mask_dice(m[0].astype(bool), gt))
    model.train()
    if not ious_pt:
        return {}
    out = {"val/iou_point": float(np.mean(ious_pt)), "val/iou_box": float(np.mean(ious_box)),
           "val/dice_point": float(np.mean(d_pt)), "val/dice_box": float(np.mean(d_box)),
           "val/instances": float(seen)}
    out["val/miou"] = (out["val/iou_point"] + out["val/iou_box"]) / 2
    return out


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def _torch_device(device: str) -> str:
    import torch
    d = str(device or "cpu")
    if d.isdigit():
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device requested but CUDA is not available")
        return f"cuda:{d}"
    if "," in d:
        raise ValueError("SAM 2 fine-tuning runs on one GPU; choose a single device")
    return d


def train_sam2(ctx, adapter):
    import torch
    import training.model.sam2 as sam2train_module
    from sam2.modeling.sam2_utils import sample_box_points
    from training.loss_fns import MultiStepMultiMasksAndIous
    from training.trainer import CORE_LOSS_KEY
    from ..adapters.base import TrainResult
    from ..adapters.sam2 import CONFIG_OF, ensure_sam2_weights
    from ..dataset import DatasetStore
    from ..safety import load_weights_only

    exp = ctx.experiment
    params = dict(adapter.param_schema(exp["task"]).validate(ctx.params)[0])
    variant = exp["model_variant"]
    if variant not in CONFIG_OF:
        raise ValueError(f"Unknown SAM 2 variant {variant}")
    device = _torch_device(ctx.device)
    use_cuda = device.startswith("cuda")
    prec = params["precision"] if use_cuda else "fp32"
    if prec == "bf16" and use_cuda and not torch.cuda.is_bf16_supported():
        ctx.log("bf16 not supported on this GPU; using fp16")
        prec = "fp16"
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None}[prec]

    seed = int(params["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    ckpt_dir = ctx.run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    last_path = ckpt_dir / f"{variant}_last.pt"
    best_path = ckpt_dir / f"{variant}_finetuned.pt"

    # Box prompt perturbation (official sampler, configurable noise)
    sam2train_module.sample_box_points = functools.partial(sample_box_points, noise=float(params["box_noise"]),
                                                           noise_bound=int(params["box_noise_bound"]))

    model = build_train_model(CONFIG_OF[variant], params)
    state = None
    if ctx.resume:
        if not last_path.exists():
            raise FileNotFoundError("No checkpoint to resume from")
        state = load_weights_only(last_path)
        model.load_state_dict(state["model"], strict=True)
        ctx.log(f"Resuming from {last_path} (epoch {state['epoch'] + 1})")
    else:
        pre = exp.get("pretrained") or ""
        src = pre if pre and pre not in ("official",) else ensure_sam2_weights(f"{variant}.pt", ctx.ws.weights_dir)
        sd = load_weights_only(src)
        sd = sd.get("model", sd)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if missing or unexpected:
            raise RuntimeError(f"Checkpoint does not match {variant}: missing {len(missing)}, "
                               f"unexpected {len(unexpected)} keys")
        ctx.log(f"Initialised from {src}")
    model.rng = np.random.default_rng(seed)
    counts = apply_strategy(model, params["strategy"], params["unfreeze_blocks"])
    ctx.log(f"Strategy {params['strategy']}: {counts['trainable'] / 1e6:.2f}M of {counts['total'] / 1e6:.2f}M "
            "parameters trainable")
    if params["grad_checkpointing"]:
        enable_block_checkpointing(model)
    model.to(device)
    model.train()

    manifest = DatasetStore(ctx.ws).load_manifest(exp["dataset_version_id"])
    train_recs = mask_records(manifest, "train", ctx.ws.root)
    val_recs = mask_records(manifest, "val", ctx.ws.root)
    if not train_recs:
        raise ValueError("No training images with mask (polygon) annotations")
    if not val_recs:
        ctx.log("Validation split has no masks: validating on training images (optimistic)")
        val_recs = train_recs
    ctx.log(f"Train images {len(train_recs)}, val images {len(val_recs)}")
    ds = Sam2ImageDataset(train_recs, True, ctx.augment, params["max_objects"], seed)
    workers = int(params["workers"])
    loader_gen = torch.Generator().manual_seed(seed)
    loader = torch.utils.data.DataLoader(ds, batch_size=params["batch_size"], shuffle=True, num_workers=workers,
                                         collate_fn=collate, drop_last=False, pin_memory=use_cuda,
                                         persistent_workers=False, generator=loader_gen)

    groups = param_groups(model, params)
    if not groups:
        raise ValueError("Nothing to train: the strategy froze every parameter")
    opt = make_optimizer(groups, params)
    scaler = torch.amp.GradScaler("cuda", enabled=(prec == "fp16" and use_cuda))
    loss_fn = MultiStepMultiMasksAndIous(
        weight_dict={"loss_mask": params["loss_mask"], "loss_dice": params["loss_dice"],
                     "loss_iou": params["loss_iou"], "loss_class": params["loss_class"]},
        focal_alpha=params["focal_alpha"], focal_gamma=params["focal_gamma"],
        supervise_all_iou=params["supervise_all_iou"], iou_use_l1_loss=params["iou_use_l1_loss"],
        pred_obj_scores=True, focal_gamma_obj_score=0.0, focal_alpha_obj_score=-1.0)

    epochs = int(params["epochs"])
    accum = int(params["grad_accum"])
    steps_per_epoch = max(1, math.ceil(len(loader) / accum))
    total_steps = epochs * steps_per_epoch
    warmup_steps = int(params["warmup_epochs"] * steps_per_epoch)
    start_epoch, opt_step, best_metric, best_epoch, bad = 0, 0, -1.0, 0, 0
    best_metrics: Dict[str, float] = {}
    if state is not None:
        opt.load_state_dict(state["optimizer"])
        if state.get("scaler"):
            scaler.load_state_dict(state["scaler"])
        start_epoch = int(state["epoch"]) + 1
        opt_step = int(state.get("opt_step", 0))
        best_metric = float(state.get("best_metric", -1.0))
        best_epoch = int(state.get("best_epoch", 0))
        bad = int(state.get("bad", 0))
        best_metrics = dict(state.get("best_metrics", {}))
        torch.set_rng_state(state["torch_rng"])
        model.rng = np.random.default_rng(seed + start_epoch)

    t_start = time.time()
    stopped = False
    ctx.progress(start_epoch / epochs, start_epoch, epochs, "starting", force=True)

    def save_last(epoch):
        tmp = last_path.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                    "scaler": scaler.state_dict() if scaler.is_enabled() else {}, "epoch": epoch,
                    "opt_step": opt_step, "best_metric": best_metric, "best_epoch": best_epoch, "bad": bad,
                    "best_metrics": best_metrics, "torch_rng": torch.get_rng_state(),
                    "variant": variant, "params_json": json.dumps(params)}, tmp)
        tmp.replace(last_path)

    def save_best():
        tmp = best_path.with_suffix(".tmp")
        torch.save({"model": model.state_dict()}, tmp)   # official SAM 2 checkpoint format
        tmp.replace(best_path)

    for epoch in range(start_epoch, epochs):
        ds.epoch = epoch
        model.train()
        t_ep = time.time()
        sums: Dict[str, float] = {}
        n_batches = 0
        n_imgs = 0
        opt.zero_grad(set_to_none=True)
        for it, batch in enumerate(loader):
            if batch is None:
                continue
            batch = batch.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda" if use_cuda else "cpu", dtype=amp_dtype or torch.float32,
                                enabled=amp_dtype is not None):
                outputs = model(batch)
                losses = loss_fn(outputs, batch.masks)
            loss = losses[CORE_LOSS_KEY]
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch + 1}; lower the learning rate")
            scaler.scale(loss / accum).backward()
            if (it + 1) % accum == 0 or (it + 1) == len(loader):
                f = lr_factor(opt_step, total_steps, warmup_steps, params["scheduler"])
                for g in opt.param_groups:
                    g["lr"] = g["initial_lr"] * f
                if params["grad_clip"] > 0:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]],
                                                   params["grad_clip"])
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                opt_step += 1
            for k, v in losses.items():
                key = "train/loss" if k == CORE_LOSS_KEY else f"train/{k}"
                sums[key] = sums.get(key, 0.0) + float(v.detach())
            n_batches += 1
            n_imgs += int(batch.num_videos)
            frac = (epoch + (it + 1) / max(1, len(loader))) / epochs
            ctx.progress(frac, epoch + 1, epochs, f"epoch {epoch + 1}/{epochs}, batch {it + 1}/{len(loader)}, "
                                                  f"loss {float(loss.detach()):.4f}")
            if ctx.should_stop():
                stopped = True
                break
            if params.get("time") and time.time() - t_start > params["time"] * 3600:
                stopped = True
                ctx.log("Time limit reached")
                break
        metrics = {k: v / max(1, n_batches) for k, v in sums.items()}
        for g in opt.param_groups:
            metrics[f"lr/{g['component']}"] = g["lr"]
        dt = time.time() - t_ep
        metrics["epoch_time_s"] = dt
        metrics["throughput_img_s"] = n_imgs / dt if dt > 0 else 0.0
        if use_cuda:
            metrics["gpu_mem_gb"] = torch.cuda.max_memory_reserved(device) / 2 ** 30
        final_epoch = epoch + 1 == epochs
        if (epoch + 1) % params["val_every"] == 0 or final_epoch or stopped:
            vm = validate(model, val_recs, device, params["max_val_instances"], amp_dtype)
            metrics.update(vm)
            score = vm.get("val/miou", -1.0)
            if score > best_metric:
                best_metric, best_epoch, bad = score, epoch + 1, 0
                best_metrics = {k: v for k, v in vm.items()}
                save_best()
            else:
                bad += 1
        ctx.report_epoch(epoch + 1, metrics)
        save_last(epoch)
        if params["save_every"] and (epoch + 1) % params["save_every"] == 0:
            torch.save({"model": model.state_dict()}, ckpt_dir / f"{variant}_epoch{epoch + 1}.pt")
        ctx.set_checkpoints(str(best_path) if best_path.exists() else "", str(last_path))
        ctx.progress((epoch + 1) / epochs, epoch + 1, epochs, f"epoch {epoch + 1}/{epochs} done "
                                                              f"(val mIoU {metrics.get('val/miou', float('nan')):.4f})",
                     force=True)
        if stopped:
            break
        if params["patience"] and bad >= params["patience"]:
            ctx.log(f"Early stopping: no improvement for {bad} validations")
            break

    if not best_path.exists():
        save_best()
    final = dict(best_metrics)
    final.update({"best_epoch": float(best_epoch), "epochs_run": float(epoch + 1),
                  "trainable_params_m": counts["trainable"] / 1e6})
    return TrainResult(status="stopped" if stopped and ctx.should_stop() else "completed",
                       best_checkpoint=str(best_path), last_checkpoint=str(last_path), final_metrics=final,
                       message="Stopped by user (checkpoints saved)" if stopped and ctx.should_stop() else "")
