"""
Separate Python environments for training frameworks that can't share the
app's environment (DeepLabCut and MMPose pin their own PyTorch / NumPy /
OpenMMLab versions).

Each framework gets a conda environment (default names annotator-dlc and
annotator-mmpose) that the app drives as a subprocess: training, evaluation
and prediction run a standalone runner script (studio/external/) with that
environment's Python. The app's own environment is never modified.

An environment is found from, in order: the Studio setting
"env_<framework>" (a python executable you point at, e.g. an existing
DeepLabCut install), or the default conda environment. setup_environment()
creates the default one: conda create, then pip installs (PyTorch with
CUDA 13.0 wheels on NVIDIA GPUs, so recent cards such as the RTX 50 series
work; CPU wheels otherwise), then a verification import.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional

TORCH_CUDA_INDEX = "https://download.pytorch.org/whl/cu130"
TORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"


@dataclass
class EnvSpec:
    framework: str                 # deeplabcut | mmpose
    label: str
    env_name: str
    python: str                    # python version for conda create
    pip_steps: List[List[str]]     # pip install argument lists, run in order ({torch_index} is substituted)
    verify: str                    # python code that must run without error; prints versions
    notes: str = ""
    size_note: str = ""
    license: str = ""


SPECS: Dict[str, EnvSpec] = {
    "deeplabcut": EnvSpec(
        framework="deeplabcut", label="DeepLabCut 3 (PyTorch engine)", env_name="annotator-dlc", python="3.11",
        pip_steps=[
            # PyTorch first, from the PyTorch index only: PyPI's Windows torch is CPU-only and is often a newer
            # version than the CUDA index carries, so a combined resolve would silently pick it
            ["torch", "torchvision", "--index-url", "{torch_index}"],
            # then DeepLabCut, keeping the installed torch (the index stays available in case it needs another)
            ["deeplabcut>=3.0", "--extra-index-url", "{torch_index}"],
        ],
        verify="import deeplabcut, torch; print('deeplabcut', deeplabcut.__version__, 'torch', torch.__version__, "
               "'cuda', torch.cuda.is_available())",
        size_note="about 5 GB download",
        license="LGPL-3.0",
        notes="Single-animal and multi-animal pose estimation for behaviour research (Mathis lab).",
    ),
    "mmpose": EnvSpec(
        framework="mmpose", label="MMPose 1.x (OpenMMLab, RTMPose)", env_name="annotator-mmpose", python="3.11",
        pip_steps=[
            ["torch", "torchvision", "--index-url", "{torch_index}"],
            # mmcv-lite: the OpenMMLab core without compiled CUDA ops (full mmcv has no wheels for current
            # PyTorch / RTX 50 GPUs and must be compiled). Top-down RTMPose / SimCC training doesn't need them.
            ["numpy<2", "mmengine>=0.10.5", "mmcv-lite==2.1.0"],
            # mmpose itself without its dependency list (it pins chumpy, which no longer builds), then the
            # dependencies it really needs
            # (mmdet only for one helper import inside mmpose; pure Python)
            ["mmpose==1.3.2", "mmdet==3.3.0", "--no-deps"],
            # (numpy<2 again: xtcocotools' wheels are built against NumPy 1, and the newest scipy / OpenCV
            # would otherwise pull NumPy 2 in; setuptools<81 still has pkg_resources, which mmengine uses)
            ["numpy<2", "setuptools<81", "json_tricks", "munkres", "xtcocotools>=1.14", "scipy", "matplotlib", "opencv-python", "pillow",
             "rich", "terminaltables", "addict", "yapf", "pyyaml", "shapely", "six"],
        ],
        verify="import sys; sys.path.insert(0, {external!r}); import mmcv_lite_compat; mmcv_lite_compat.install(); "
               "import torch, mmengine, mmcv, mmpose; from mmpose.apis import init_model; "
               "from mmpose.evaluation.metrics import CocoMetric; "
               "print('mmpose', mmpose.__version__, 'mmcv', mmcv.__version__, 'mmengine', mmengine.__version__, "
               "'torch', torch.__version__, 'cuda', torch.cuda.is_available())",
        size_note="about 4 GB download",
        license="Apache-2.0",
        notes="RTMPose top-down models (CSPNeXt backbone + SimCC head) from OpenMMLab.",
    ),
}


def conda_executable() -> Optional[str]:
    """conda from CONDA_EXE, the base install this Python lives in, or PATH."""
    cands = [os.environ.get("CONDA_EXE", "")]
    prefix = Path(sys.prefix)
    for base in (prefix, prefix.parent.parent):   # base env, or <base>/envs/<name>
        cands += [str(base / "Scripts" / "conda.exe"), str(base / "condabin" / "conda.bat"),
                  str(base / "bin" / "conda")]
    cands.append(shutil.which("conda") or "")
    for c in cands:
        if c and Path(c).is_file():
            return c
    return None


def conda_envs_dir() -> Optional[Path]:
    conda = conda_executable()
    if not conda:
        return None
    p = Path(conda).resolve()
    base = p.parent.parent  # <base>/Scripts/conda.exe or <base>/bin/conda or <base>/condabin/conda.bat
    return base / "envs"


def env_python(prefix: Path) -> Path:
    return prefix / "python.exe" if sys.platform == "win32" else prefix / "bin" / "python"


def default_python(framework: str) -> Optional[Path]:
    envs = conda_envs_dir()
    if envs is None:
        return None
    return env_python(envs / SPECS[framework].env_name)


def configured_python(framework: str, settings: Optional[Dict] = None) -> Optional[str]:
    """The python executable for a framework, or None when no environment is available."""
    settings = settings or {}
    own = str(settings.get(f"env_{framework}") or "").strip()
    if own and Path(own).is_file():
        return own
    d = default_python(framework)
    return str(d) if d is not None and d.is_file() else None


@dataclass
class EnvStatus:
    framework: str
    python: Optional[str]
    ok: bool
    message: str
    versions: str = ""


def check_environment(framework: str, settings: Optional[Dict] = None, timeout: float = 180) -> EnvStatus:
    """Runs the spec's verification import in the environment."""
    spec = SPECS[framework]
    py = configured_python(framework, settings)
    if py is None:
        return EnvStatus(framework, None, False, f"No {spec.label} environment. Use 'Set up environment' "
                                                 f"(creates conda env '{spec.env_name}', {spec.size_note}) or point "
                                                 "Studio at an existing Python with it installed.")
    try:
        code = spec.verify.replace("{external!r}", repr(str(Path(__file__).resolve().parent / "external")))
        r = subprocess.run([py, "-c", code], capture_output=True, text=True, timeout=timeout,
                           env=_clean_env(), **_no_window())
    except (OSError, subprocess.TimeoutExpired) as e:
        return EnvStatus(framework, py, False, f"Could not run {py}: {e}")
    if r.returncode != 0:
        tail = (r.stderr or r.stdout).strip().splitlines()[-6:]
        return EnvStatus(framework, py, False, "The environment is incomplete:\n" + "\n".join(tail))
    return EnvStatus(framework, py, True, "Ready", r.stdout.strip())


def has_nvidia_gpu() -> bool:
    try:
        r = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=20, **_no_window())
        return r.returncode == 0 and "GPU" in r.stdout
    except (OSError, subprocess.TimeoutExpired):
        return False


def setup_commands(framework: str, gpu: Optional[bool] = None) -> List[List[str]]:
    """The commands setup_environment() runs (shown to the user before starting)."""
    spec = SPECS[framework]
    conda = conda_executable()
    if conda is None:
        raise RuntimeError("conda was not found. Install Miniconda / Anaconda, or create the environment yourself "
                           "and point Studio at its python.")
    gpu = has_nvidia_gpu() if gpu is None else gpu
    index = TORCH_CUDA_INDEX if gpu else TORCH_CPU_INDEX
    py = str(default_python(framework))
    cmds = [[conda, "create", "-y", "-n", spec.env_name, f"python={spec.python}", "pip"]]
    for step in spec.pip_steps:
        cmds.append([py, "-m", "pip", "install", "--upgrade"] + [a.replace("{torch_index}", index) for a in step])
    return cmds


def setup_environment(framework: str, log: Callable[[str], None], should_stop: Callable[[], bool] = lambda: False,
                      gpu: Optional[bool] = None) -> EnvStatus:
    """Create (or complete) the default conda environment for a framework. Streams output to log()."""
    spec = SPECS[framework]
    py = default_python(framework)
    cmds = setup_commands(framework, gpu)
    if py is not None and py.is_file():
        cmds = cmds[1:]  # environment exists: only (re)run the installs
        log(f"Environment '{spec.env_name}' exists; installing / updating packages")
    for cmd in cmds:
        log("$ " + " ".join(cmd))
        # conda needs its own variables; the target environment's python must not inherit this one's
        is_conda = Path(cmd[0]).name.lower().startswith("conda")
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
                                env=dict(os.environ) if is_conda else _clean_env(), **_no_window())
        for line in proc.stdout:
            line = line.rstrip()
            if line:
                log(line)
            if should_stop():
                proc.terminate()
                raise InterruptedError("Environment setup stopped")
        if proc.wait() != 0:
            raise RuntimeError(f"Step failed (exit {proc.returncode}): {' '.join(cmd[:6])} ...")
    status = check_environment(framework, {})
    log(("Ready: " + status.versions) if status.ok else status.message)
    return status


def _clean_env() -> Dict[str, str]:
    """The current environment without this Python's own variables (they would leak into the other env)."""
    env = dict(os.environ)
    for k in ("PYTHONPATH", "PYTHONHOME", "CONDA_PREFIX", "CONDA_DEFAULT_ENV", "CONDA_PROMPT_MODIFIER",
              "VIRTUAL_ENV", "QT_QPA_PLATFORM_PLUGIN_PATH"):
        env.pop(k, None)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("PIP_DISABLE_PIP_VERSION_CHECK", "1")
    return env


def _no_window() -> Dict:
    return {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {}


def run_env_setup_job(ctx) -> Dict:
    """Studio job kind 'env_setup': payload {"framework": ...}."""
    framework = ctx.payload["framework"]
    status = setup_environment(framework, ctx.log, ctx.should_stop)
    if not status.ok:
        raise RuntimeError(status.message)
    return {"ok": True, "python": status.python, "versions": status.versions}


def describe(settings: Optional[Dict] = None) -> str:
    return json.dumps({f: configured_python(f, settings) for f in SPECS})
