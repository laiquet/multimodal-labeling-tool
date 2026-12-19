"""
Training presets: a variant + parameter overrides + augmentation preset,
adapted to the selected device's memory and the dataset size. A preset only
fills the form; every value stays editable ("custom" is what you get as soon
as you change something).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

PRESET_IDS = ("quick", "balanced", "accurate", "low_vram", "small_data", "custom")


@dataclass
class Preset:
    id: str
    label: str
    description: str
    variant: str
    params: Dict[str, Any] = field(default_factory=dict)
    augment_preset: str = "standard"
    notes: List[str] = field(default_factory=list)


def _yolo(task: str, vram_mb: int, n_train: int, family: str = "yolo26") -> List[Preset]:
    sfx = {"segment": "-seg", "pose": "-pose"}.get(task, "")
    big = vram_mb >= 16000
    mid = vram_mb >= 8000
    cpu = vram_mb == 0
    small_data = n_train and n_train < 300
    out = [
        Preset("quick", "Quick prototype", "Smallest model, few epochs, smaller images: check the pipeline and "
               "get a first baseline in minutes.", f"{family}n{sfx}",
               {"epochs": 10 if not cpu else 5, "imgsz": 512, "batch": 16 if not cpu else 4, "patience": 0,
                "workers": 2}, "light"),
        Preset("balanced", "Balanced", "Small model, standard schedule and augmentation; a good default.",
               f"{family}{'s' if mid else 'n'}{sfx}",
               {"epochs": 100, "imgsz": 640, "batch": -1 if not cpu else 8, "batch_fraction": 0.7 if not cpu else None,
                "patience": 30}, "standard"),
        Preset("accurate", "High accuracy", "Larger model, longer cosine schedule, stronger augmentation. Needs a "
               "capable GPU and time.", f"{family}{'l' if big else 'm' if mid else 's'}{sfx}",
               {"epochs": 300, "imgsz": 640 if not big else 800, "batch": -1, "batch_fraction": 0.8, "patience": 60,
                "scheduler": "cosine", "close_mosaic": 15}, "strong"),
        Preset("low_vram", "Low VRAM", "Fits 4 GB GPUs: nano model, small batch, mixed precision, frozen "
               "backbone start.", f"{family}n{sfx}",
               {"epochs": 100, "imgsz": 512, "batch": 4, "amp": "fp16", "nbs": 64, "freeze": 10, "cache": "off",
                "workers": 1}, "light",
               ["Gradient accumulation keeps the effective batch at 64 (nbs) with batch 4."]),
        Preset("small_data", "Small-dataset fine-tune", "Pretrained weights, partly frozen backbone, lower LR, "
               "strong augmentation, early stopping — for a few hundred images or fewer.", f"{family}s{sfx}"
               if mid else f"{family}n{sfx}",
               {"epochs": 150, "imgsz": 640, "batch": 8, "freeze": 10, "optimizer": "AdamW", "lr0": 0.001,
                "patience": 40, "close_mosaic": 20}, "strong"),
    ]
    if small_data:
        out[1].notes.append(f"Only {n_train} training images: consider the small-dataset preset.")
    if cpu:
        for p in out:
            p.params["amp"] = "fp32"
            p.notes.append("CPU training is slow; use for smoke tests only.")
    return out


def _sam2(vram_mb: int, n_train: int) -> List[Preset]:
    big = vram_mb >= 20000
    mid = vram_mb >= 10000
    cpu = vram_mb == 0
    prec = "fp32" if cpu else "bf16"
    out = [
        Preset("quick", "Quick prototype", "Tiny model, decoder-only, 2 epochs.", "sam2.1_hiera_tiny",
               {"epochs": 2, "strategy": "decoder", "batch_size": 2, "max_objects": 4, "precision": prec,
                "max_val_instances": 100}, "sam2_official"),
        Preset("balanced", "Balanced", "Small model; mask decoder + prompt encoder trained (the official "
               "recipe's frozen-encoder setting).", "sam2.1_hiera_small" if mid else "sam2.1_hiera_tiny",
               {"epochs": 20, "strategy": "decoder_prompt", "batch_size": 2 if mid else 1, "max_objects": 8,
                "precision": prec}, "sam2_official"),
        Preset("accurate", "High accuracy", "Base+ (or Large on 20 GB+) with the last image-encoder blocks "
               "unfrozen, layer-wise LR decay, activation checkpointing.",
               "sam2.1_hiera_large" if big else "sam2.1_hiera_base_plus",
               {"epochs": 40, "strategy": "encoder_tail", "unfreeze_blocks": 4, "batch_size": 1, "grad_accum": 4,
                "max_objects": 8, "grad_checkpointing": True, "precision": prec}, "sam2_official"),
        Preset("low_vram", "Low VRAM", "Tiny model, decoder-only, batch 1, few objects per image.",
               "sam2.1_hiera_tiny", {"epochs": 20, "strategy": "decoder", "batch_size": 1, "grad_accum": 4,
                                     "max_objects": 4, "precision": prec}, "sam2_official"),
        Preset("small_data", "Small-dataset fine-tune", "Decoder + prompt encoder only, low LR, early stopping.",
               "sam2.1_hiera_small" if mid else "sam2.1_hiera_tiny",
               {"epochs": 30, "strategy": "decoder_prompt", "lr_decoder": 5e-6, "lr_prompt_encoder": 5e-6,
                "patience": 6, "batch_size": 1, "grad_accum": 2, "precision": prec}, "sam2_official"),
    ]
    if cpu:
        for p in out:
            p.notes.append("SAM 2 training on CPU is very slow; use for smoke tests only.")
    return out


def presets_for(adapter_name: str, task: str, vram_mb: int = 0, n_train: int = 0) -> List[Preset]:
    """Presets for an adapter/task. vram_mb = 0 means CPU."""
    if adapter_name == "yolo":
        return _yolo(task, vram_mb, n_train)
    if adapter_name == "sam2":
        return _sam2(vram_mb, n_train)
    if adapter_name == "rtdetr":
        return [Preset("balanced", "Balanced", "RT-DETR Large, AdamW, 72 epochs.", "rtdetr-l",
                       {"epochs": 72, "batch": 4 if vram_mb < 16000 else 8, "imgsz": 640}, "light")]
    return []


def apply_preset(adapter, task: str, preset: Preset) -> Dict[str, Any]:
    """Defaults + preset overrides, validated (unknown keys dropped so the result always validates)."""
    schema = adapter.param_schema(task)
    params = schema.defaults()
    for k, v in preset.params.items():
        if schema.get(k) is not None:
            params[k] = v
    clean, _ = schema.validate(params)
    return clean


def get_preset(adapter_name: str, task: str, preset_id: str, vram_mb: int = 0, n_train: int = 0) -> Optional[Preset]:
    for p in presets_for(adapter_name, task, vram_mb, n_train):
        if p.id == preset_id:
            return p
    return None
