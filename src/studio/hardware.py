"""
Hardware detection and resource sampling.

- detect_devices(): CPU, every CUDA GPU (name, memory, compute capability),
  Apple MPS when present.
- ResourceSampler: GPU utilisation / memory via NVML (pynvml / nvidia-ml-py),
  CPU and RAM via psutil. Missing libraries degrade gracefully (fields absent).
- environment_info(): versions of everything that affects a training result.
"""
from __future__ import annotations

import platform
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class Device:
    id: str            # "cpu", "0", "1", "mps"
    kind: str          # cpu | cuda | mps
    name: str
    memory_total_mb: int = 0
    memory_free_mb: int = 0
    capability: str = ""

    @property
    def label(self) -> str:
        if self.kind == "cuda":
            return f"GPU {self.id}: {self.name} ({self.memory_total_mb / 1024:.1f} GB)"
        if self.kind == "mps":
            return "Apple MPS"
        return f"CPU ({self.name})"


def detect_devices() -> List[Device]:
    import os
    devices: List[Device] = []
    try:
        import torch
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                free, total = 0, props.total_memory
                try:
                    free, total = torch.cuda.mem_get_info(i)
                except Exception:
                    pass
                devices.append(Device(str(i), "cuda", props.name, int(total / 2 ** 20), int(free / 2 ** 20),
                                      f"{props.major}.{props.minor}"))
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            devices.append(Device("mps", "mps", "Apple GPU"))
    except Exception:
        pass
    cpu_name = platform.processor() or platform.machine()
    devices.append(Device("cpu", "cpu", f"{cpu_name}, {os.cpu_count()} threads"))
    return devices


def best_device(devices: Optional[List[Device]] = None) -> Device:
    devices = devices or detect_devices()
    gpus = [d for d in devices if d.kind == "cuda"]
    if gpus:
        return max(gpus, key=lambda d: d.memory_free_mb or d.memory_total_mb)
    for d in devices:
        if d.kind == "mps":
            return d
    return devices[-1]


def device_memory_mb(device_id: str) -> int:
    for d in detect_devices():
        if d.id == device_id:
            return d.memory_total_mb
    return 0


def disk_free_gb(path: Path) -> float:
    try:
        return shutil.disk_usage(str(path)).free / 2 ** 30
    except OSError:
        return 0.0


class ResourceSampler:
    """Samples system and GPU usage; safe to call from a worker thread."""

    def __init__(self, gpu_indices: Optional[List[int]] = None):
        self._nvml = None
        self._handles = []
        try:
            import pynvml
            pynvml.nvmlInit()
            n = pynvml.nvmlDeviceGetCount()
            idx = gpu_indices if gpu_indices is not None else list(range(n))
            self._handles = [(i, pynvml.nvmlDeviceGetHandleByIndex(i)) for i in idx if i < n]
            self._nvml = pynvml
        except Exception:
            self._nvml = None
        try:
            import psutil
            self._psutil = psutil
            self._proc = psutil.Process()
            psutil.cpu_percent(None)  # prime
        except Exception:
            self._psutil = None
            self._proc = None

    def sample(self) -> Dict:
        s: Dict = {"t": time.time()}
        if self._psutil is not None:
            vm = self._psutil.virtual_memory()
            s["cpu_percent"] = self._psutil.cpu_percent(None)
            s["ram_used_gb"] = round((vm.total - vm.available) / 2 ** 30, 2)
            s["ram_total_gb"] = round(vm.total / 2 ** 30, 2)
            try:
                rss = self._proc.memory_info().rss
                for c in self._proc.children(recursive=True):
                    try:
                        rss += c.memory_info().rss
                    except Exception:
                        pass
                s["process_ram_gb"] = round(rss / 2 ** 30, 2)
            except Exception:
                pass
        if self._nvml is not None:
            gpus = []
            for i, h in self._handles:
                try:
                    util = self._nvml.nvmlDeviceGetUtilizationRates(h)
                    mem = self._nvml.nvmlDeviceGetMemoryInfo(h)
                    g = {"index": i, "util": util.gpu, "mem_used_mb": int(mem.used / 2 ** 20),
                         "mem_total_mb": int(mem.total / 2 ** 20)}
                    try:
                        g["temp_c"] = self._nvml.nvmlDeviceGetTemperature(h, 0)
                        g["power_w"] = round(self._nvml.nvmlDeviceGetPowerUsage(h) / 1000, 1)
                    except Exception:
                        pass
                    gpus.append(g)
                except Exception:
                    pass
            s["gpus"] = gpus
        return s


def _version(module: str) -> Optional[str]:
    try:
        from importlib.metadata import version
        return version(module)
    except Exception:
        return None


def git_commit(root: Path) -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(root), capture_output=True, text=True,
                             timeout=5)
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=str(root), capture_output=True, text=True,
                               timeout=5)
        commit = out.stdout.strip()
        return commit + ("+dirty" if dirty.stdout.strip() else "") if commit else ""
    except Exception:
        return ""


def environment_info() -> Dict:
    from .workspace import APP_ROOT
    info: Dict = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "app_commit": git_commit(APP_ROOT),
        "packages": {p: _version(p) for p in (
            "torch", "torchvision", "ultralytics", "SAM-2", "albumentations", "optuna", "numpy", "opencv-python",
            "onnx", "onnxruntime", "PySide6")},
    }
    try:
        import torch
        info["cuda"] = torch.version.cuda
        info["cudnn"] = torch.backends.cudnn.version() if torch.cuda.is_available() else None
    except Exception:
        pass
    return info


def hardware_info() -> Dict:
    import os
    devs = detect_devices()
    info = {"devices": [asdict(d) for d in devs], "cpu_count": os.cpu_count()}
    try:
        import psutil
        info["ram_gb"] = round(psutil.virtual_memory().total / 2 ** 30, 1)
    except Exception:
        pass
    return info
