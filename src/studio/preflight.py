"""
Pre-flight checks before a training job is queued: everything that can be
known to fail (or to be wasteful) before spending GPU hours.

Each check is (severity, code, message); "error" blocks submission,
"warning" needs acknowledgement, "info" is just shown.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

Check = Tuple[str, str, str]


def _vram_estimate_mb(adapter_id: str, task: str, variant, params: Dict[str, Any]) -> Optional[float]:
    """Very rough training-memory estimate (MB) — only used to warn, never to block."""
    if adapter_id in ("yolo", "rtdetr"):
        batch = params.get("batch", 16)
        if batch is None or batch < 1:
            return None  # auto-batch sizes itself to the GPU
        imgsz = params.get("imgsz", 640)
        # Unpublished counts (e.g. YOLO26 pose): a typical model of that size
        pm = getattr(variant, "params_m", 0.0) or {"n": 3.0, "s": 10.0, "m": 21.0, "l": 26.0, "x": 59.0}.get(
            getattr(variant, "size", ""), 3.0)
        per_img = (imgsz / 640) ** 2 * (60 + 22 * pm) * (1.4 if task == "segment" else 1.0)
        if params.get("amp") == "fp32":
            per_img *= 1.8
        return 600 + pm * 16 + batch * per_img
    if adapter_id == "sam2":
        base = {"t": 4000, "s": 4500, "b": 6500, "l": 11000}.get(getattr(variant, "size", "t"), 5000)  # measured: tiny, bs 2 ~9 GB reserved
        bs = params.get("batch_size", 1)
        strat = params.get("strategy", "decoder_prompt")
        enc = {"decoder": 0.25, "decoder_prompt": 0.3, "encoder_tail": 0.7, "full": 1.0}.get(strat, 0.5)
        if params.get("grad_checkpointing"):
            enc *= 0.5
        per = base * (0.6 + enc) * (1.0 if params.get("precision") != "fp32" else 1.7)
        return 1000 + bs * per + bs * params.get("max_objects", 8) * 40
    return None


def run_preflight(ws, adapter_id: str, task: str, variant_id: str, pretrained: str, dataset_version_id: str,
                  params: Dict[str, Any], augment: Dict[str, Any], device: str) -> List[Check]:
    from .adapters import get_adapter
    from .augment import validate_pipeline
    from .hardware import detect_devices, disk_free_gb

    checks: List[Check] = []
    try:
        adapter = get_adapter(adapter_id)
    except KeyError:
        return [("error", "adapter", f"Unknown model family '{adapter_id}'")]
    caps = adapter.capabilities()
    if task not in caps.tasks:
        return [("error", "task", f"{adapter.display_name} does not support '{task}'")]

    # --- configuration
    clean, errors = adapter.validate_config(task, params)
    for e in errors:
        checks.append(("error", "param", e))
    try:
        variant = adapter.variant(task, variant_id)
    except Exception as e:
        variant = None
        checks.append(("error", "variant", str(e)))

    # --- dataset
    ver = ws.db.get("dataset_versions", dataset_version_id)
    stats: Dict[str, Any] = {}
    if ver is None:
        checks.append(("error", "dataset", "Dataset version not found"))
    else:
        stats = ver.get("stats") or {}
        for sev, msg in adapter.dataset_compatibility(task, stats):
            checks.append((sev, "dataset", msg))
        splits = stats.get("splits", {})
        n_train = splits.get("train", {}).get("images", 0)
        n_val = splits.get("val", {}).get("images", 0)
        n_test = splits.get("test", {}).get("images", 0)
        if not n_test:
            checks.append(("info", "test_split", "No test split: final evaluation will only be possible on val"))
        if n_train and n_train < 20:
            checks.append(("warning", "small_dataset", f"Only {n_train} training images; expect unstable results"))
        if 0 < n_val < 5:
            checks.append(("warning", "small_val", f"Only {n_val} validation images; metrics will be noisy"))
        per_class_train = splits.get("train", {}).get("per_class", [])
        names = stats.get("class_names", [])
        empty = [names[i] for i, c in enumerate(per_class_train) if c == 0 and i < len(names)]
        if caps.class_aware and empty:
            checks.append(("warning", "class_missing", f"Classes with no training instances: {', '.join(empty)}"))
        batch = clean.get("batch", clean.get("batch_size"))
        if isinstance(batch, int) and batch > 0 and n_train and batch > n_train:
            checks.append(("warning", "batch", f"Batch size {batch} is larger than the training set ({n_train})"))
        if stats.get("excluded_proposals"):
            checks.append(("info", "proposals", f"{stats['excluded_proposals']} unreviewed proposal(s) are "
                                                "excluded from this version (not used as ground truth)"))
        if not (ws.root / ver["manifest_path"]).exists():
            checks.append(("error", "dataset", "The dataset version's manifest file is missing"))

    # --- augmentation
    label_types = caps.aug_label_types.get(task, [])
    _, aug_errors, aug_warnings = validate_pipeline(augment or {}, adapter_id, label_types)
    checks += [("error", "augment", e) for e in aug_errors]
    checks += [("warning", "augment", w) for w in aug_warnings]
    native = (augment or {}).get("native") or {}
    if native:
        _, nerr = adapter.native_aug_schema(task).validate(native)
        checks += [("error", "augment", e) for e in nerr]

    # --- weights (offline friendliness)
    if variant is not None and pretrained not in ("scratch",):
        if pretrained and pretrained != "official":
            if not Path(pretrained).exists():
                checks.append(("error", "weights", f"Starting checkpoint not found: {pretrained}"))
        elif getattr(adapter, "runner", ""):
            checks.append(("info", "weights", f"{adapter.display_name} downloads its official starting weights on "
                                              "first use (needs internet once)"))
        else:
            local = ws.weights_dir / Path(variant.weights).name
            if not local.exists():
                checks.append(("info", "weights", f"{variant.weights} is not in {ws.weights_dir}; it will be "
                                                  "downloaded from the official release (needs internet once)"))

    # --- device
    devices = {d.id: d for d in detect_devices()}
    wanted = [d.strip() for d in str(device).split(",") if d.strip()]
    for d in wanted:
        if d not in devices:
            checks.append(("error", "device", f"Device '{d}' is not available on this machine"))
    if len(wanted) > 1 and not caps.supports_multi_gpu:
        checks.append(("error", "device", f"{adapter.display_name} training here uses a single device"))
    if wanted == ["cpu"]:
        checks.append(("warning", "device", "Training on CPU is slow"))
        if clean.get("amp") in ("fp16", "bf16") or clean.get("precision") in ("fp16",):
            checks.append(("info", "precision", "Mixed precision is disabled automatically on CPU"))
    gpu = devices.get(wanted[0]) if wanted else None
    if gpu is not None and gpu.kind == "cuda" and variant is not None:
        est = _vram_estimate_mb(adapter_id, task, variant, clean)
        if est and gpu.memory_total_mb and est > gpu.memory_total_mb * 0.95:
            checks.append(("warning", "vram", f"Estimated ~{est / 1024:.1f} GB of GPU memory needed; "
                                              f"{gpu.name} has {gpu.memory_total_mb / 1024:.1f} GB. Lower the batch "
                                              "or image size if it runs out of memory."))
        elif est:
            checks.append(("info", "vram", f"Rough GPU memory estimate: {est / 1024:.1f} GB "
                                           f"of {gpu.memory_total_mb / 1024:.1f} GB"))
        if gpu.memory_free_mb and gpu.memory_free_mb < 1500:
            checks.append(("warning", "vram", f"Only {gpu.memory_free_mb} MB free on {gpu.name}: another process "
                                              "is using the GPU"))
        if clean.get("precision") == "bf16" or clean.get("amp") == "bf16":
            try:
                import torch
                if not torch.cuda.is_bf16_supported():
                    checks.append(("error", "precision", "This GPU does not support bf16; choose fp16"))
            except Exception:
                pass

    # --- packages / disk
    need = {"yolo": ["ultralytics"], "rtdetr": ["ultralytics"], "sam2": ["sam2", "hydra", "training"]}
    for pkg in need.get(adapter_id, []):
        if importlib.util.find_spec(pkg) is None:
            checks.append(("error", "package", f"Python package '{pkg}' is not installed"))
    if augment and augment.get("ops") and importlib.util.find_spec("albumentations") is None:
        checks.append(("error", "package", "albumentations is not installed"))
    free = disk_free_gb(ws.root)
    if free < 2:
        checks.append(("error", "disk", f"Only {free:.1f} GB free in the workspace"))
    elif free < 10:
        checks.append(("warning", "disk", f"{free:.1f} GB free in the workspace; checkpoints may not fit"))

    # --- jobs
    busy = ws.db.query("SELECT id, device FROM jobs WHERE status IN ('starting','running')")
    if any(set(str(j["device"]).split(",")) & set(wanted) and j["device"] != "cpu" for j in busy):
        checks.append(("info", "queue", "The selected GPU is busy: the job will wait in the queue"))
    return checks


def has_errors(checks: List[Check]) -> bool:
    return any(c[0] == "error" for c in checks)
