"""
Model adapter abstraction.

An adapter is everything the Studio knows about one model family: which tasks
and variants exist, the hyperparameter schema per task, the annotation types
it can learn from, how to prepare a dataset version, how to train / resume /
evaluate / predict / export, and its licence. The UI never contains
model-specific logic: it renders what the adapter's capabilities and schemas
describe.

To add an architecture, subclass ModelAdapter and call register_adapter()
(see docs/training_studio/ADDING_ADAPTERS.md).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Sequence

from ..params import ParamSchema


@dataclass
class ModelVariant:
    id: str                    # e.g. "yolo26n" ; passed back to the adapter
    label: str
    weights: str = ""          # pretrained checkpoint file name / path ("" = none available)
    config: str = ""           # architecture definition for training from scratch
    size: str = ""             # n / s / m / l / x or t / s / b+ / l
    params_m: float = 0.0      # parameters (millions), informational
    family: str = ""           # generation, e.g. "YOLO26"
    recommended: bool = False
    notes: str = ""


@dataclass
class ExportFormat:
    id: str
    label: str
    suffix: str
    requires: Sequence[str] = ()          # python packages needed
    supports_half: bool = False
    supports_int8: bool = False
    supports_dynamic: bool = False
    supports_opset: bool = False
    platform_note: str = ""


@dataclass
class Capabilities:
    tasks: List[str]
    task_labels: Dict[str, str]
    label_kinds: Dict[str, List[str]]        # task -> manifest instance kinds it learns from
    aug_label_types: Dict[str, List[str]]    # task -> augmentation label types (bbox / mask / keypoints)
    class_aware: bool = True                 # predicts classes
    prompt_conditioned: bool = False         # needs prompts (points / boxes / masks) at inference
    supports_resume: bool = True
    supports_multi_gpu: bool = False
    supports_scratch: bool = True
    supports_hpo: bool = True
    metrics: Dict[str, List[str]] = field(default_factory=dict)   # task -> metric keys reported per epoch
    primary_metric: Dict[str, str] = field(default_factory=dict)  # task -> metric used for "best"
    description: str = ""


@dataclass
class TrainResult:
    status: str                       # completed | stopped | failed
    best_checkpoint: str = ""
    last_checkpoint: str = ""
    final_metrics: Dict[str, Any] = field(default_factory=dict)
    message: str = ""


class ModelAdapter(ABC):
    id: str = ""
    display_name: str = ""
    license: str = ""
    license_note: str = ""

    # -- description ------------------------------------------------------
    @abstractmethod
    def capabilities(self) -> Capabilities: ...

    @abstractmethod
    def variants(self, task: str) -> List[ModelVariant]: ...

    @abstractmethod
    def param_schema(self, task: str) -> ParamSchema: ...

    def native_aug_schema(self, task: str) -> ParamSchema:
        """Model-native augmentation settings (empty when the model has none)."""
        return ParamSchema([])

    def export_formats(self, task: str) -> List[ExportFormat]:
        return []

    def variant(self, task: str, variant_id: str) -> ModelVariant:
        for v in self.variants(task):
            if v.id == variant_id:
                return v
        raise KeyError(f"Unknown {self.display_name} variant '{variant_id}' for {task}")

    def default_variant(self, task: str) -> ModelVariant:
        vs = self.variants(task)
        return next((v for v in vs if v.recommended), vs[0])

    # -- validation -------------------------------------------------------
    def validate_config(self, task: str, params: Dict[str, Any]) -> tuple:
        """(clean params, errors) — strict: unsupported parameters are rejected."""
        if task not in self.capabilities().tasks:
            return params, [f"{self.display_name} does not support the task '{task}'"]
        return self.param_schema(task).validate(params)

    def dataset_compatibility(self, task: str, stats: Dict[str, Any]) -> List[tuple]:
        """[(severity, message)] for a dataset version's analytics vs this task."""
        issues = []
        kinds = stats.get("kinds", {})
        usable = sum(kinds.get(k, 0) for k in self.capabilities().label_kinds.get(task, []))
        if usable == 0:
            issues.append(("error", f"No annotations this task can learn from "
                                    f"(needs: {', '.join(self.capabilities().label_kinds.get(task, []))})"))
        splits = stats.get("splits", {})
        if splits and splits.get("train", {}).get("images", 0) == 0:
            issues.append(("error", "The training split is empty"))
        if splits and splits.get("val", {}).get("images", 0) == 0:
            issues.append(("warning", "The validation split is empty: validation will reuse training images"))
        return issues

    # -- lifecycle (run inside worker processes) --------------------------
    @abstractmethod
    def train(self, ctx) -> TrainResult: ...

    @abstractmethod
    def evaluate(self, ws, model: Dict[str, Any], version_id: str, split: str, options: Dict[str, Any],
                 out_dir: Path, progress=None) -> Dict[str, Any]: ...

    @abstractmethod
    def load_predictor(self, model: Dict[str, Any], options: Dict[str, Any]):
        """An object with predict(image_path_or_array, **prompts) -> list of prediction dicts."""

    def export(self, model: Dict[str, Any], fmt: str, options: Dict[str, Any], out_dir: Path) -> Dict[str, Any]:
        raise NotImplementedError(f"{self.display_name} has no export to {fmt}")

    def classes_of_checkpoint(self, path: str) -> List[str]:
        return []


_REGISTRY: Dict[str, ModelAdapter] = {}


def register_adapter(adapter: ModelAdapter):
    if not adapter.id:
        raise ValueError("adapter.id is required")
    _REGISTRY[adapter.id] = adapter


def get_adapter(adapter_id: str) -> ModelAdapter:
    _ensure_builtin()
    if adapter_id not in _REGISTRY:
        raise KeyError(f"Unknown model adapter '{adapter_id}'")
    return _REGISTRY[adapter_id]


def list_adapters() -> List[ModelAdapter]:
    _ensure_builtin()
    return list(_REGISTRY.values())


_loaded = False


def _ensure_builtin():
    global _loaded
    if _loaded:
        return
    _loaded = True
    from .yolo import YoloAdapter, RtDetrAdapter
    from .sam2 import Sam2Adapter
    register_adapter(YoloAdapter())
    register_adapter(Sam2Adapter())
    register_adapter(RtDetrAdapter())
    # Pose frameworks in their own environments (studio/envs.py): always listed; training checks the environment
    from .deeplabcut import DeepLabCutAdapter
    from .mmpose import MMPoseAdapter
    register_adapter(DeepLabCutAdapter())
    register_adapter(MMPoseAdapter())
    try:
        import torchvision  # noqa: F401
        from .maskrcnn import MaskRcnnAdapter
        register_adapter(MaskRcnnAdapter())
    except Exception:
        pass  # torchvision missing or unloadable: the adapter is simply not offered
