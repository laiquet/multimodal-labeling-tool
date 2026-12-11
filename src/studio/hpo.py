"""
Hyperparameter optimisation with Optuna.

A study starts from a base experiment (dataset version, model, config,
augmentation) and searches a space over its parameters. Every trial is a real
training run recorded as a child experiment (parent_id = base, hpo_study_id =
study), so each trial is reproducible on its own.

* Samplers: random, grid, bayesian (TPE).
* Pruning: median or successive-halving on the per-epoch validation metric.
* Budgets: number of trials, wall-clock timeout, epochs per trial.
* The objective is always a *validation* metric reported by the training run.
  The test split is never read here (YOLO trains with split='val'; SAM 2
  validates on 'val'), so the held-out test set stays independent.
* Optuna state lives in <run_dir>/optuna.db, so an interrupted study resumes.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .db import new_id
from .params import BOOL, CHOICE, FLOAT, INT

SAMPLERS = ("random", "grid", "bayesian")
PRUNERS = ("none", "median", "halving")


def suggest_space(adapter, task: str, names: Optional[List[str]] = None) -> Dict[str, Dict[str, Any]]:
    """A sensible default search space from the parameter schema (numeric ranges, choices)."""
    schema = adapter.param_schema(task)
    defaults = {"yolo": ["lr0", "weight_decay", "momentum", "warmup_epochs", "box", "cls"],
                "rtdetr": ["lr0", "weight_decay"],
                "sam2": ["lr_decoder", "lr_prompt_encoder", "weight_decay", "loss_dice", "box_noise"]}
    names = names or defaults.get(adapter.id, [])
    space = {}
    for n in names:
        p = schema.get(n)
        if p is None:
            continue
        if p.type in (FLOAT, INT) and p.min is not None and p.max is not None:
            lo, hi = p.min, p.max
            d = p.default if isinstance(p.default, (int, float)) else None
            log = p.type == FLOAT and n.startswith("lr") or n == "weight_decay"
            if d:  # search within a factor of the default, clipped to the schema range
                lo, hi = (max(lo, d / 10), min(hi, d * 10)) if log else (max(lo, d * 0.25), min(hi, d * 2.0))
            if log and lo <= 0:
                lo = min(hi / 1000, 1e-7)
            space[n] = {"type": "int" if p.type == INT else "float", "low": lo, "high": hi, "log": bool(log)}
        elif p.type == CHOICE and p.choices:
            space[n] = {"type": "categorical", "choices": list(p.choices)}
        elif p.type == BOOL:
            space[n] = {"type": "categorical", "choices": [False, True]}
    return space


def validate_space(adapter, task: str, space: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
    """Every dimension must be a schema parameter (or native.<aug param>) and stay inside its allowed range."""
    schema = adapter.param_schema(task)
    native = adapter.native_aug_schema(task)
    errors, clean = [], {}
    if not isinstance(space, dict) or not space:
        return {}, ["search space must be a non-empty mapping"]
    for key, dim in space.items():
        p = native.get(key[7:]) if key.startswith("native.") else schema.get(key)
        if p is None:
            errors.append(f"{key}: not a parameter of this model/task")
            continue
        if not isinstance(dim, dict) or dim.get("type") not in ("float", "int", "categorical"):
            errors.append(f"{key}: type must be float, int or categorical")
            continue
        t = dim["type"]
        if t == "categorical":
            choices = list(dim.get("choices") or [])
            if not choices:
                errors.append(f"{key}: categorical dimension needs choices")
                continue
            bad = [c for c in choices if p.coerce(c)[1]]
            if bad:
                errors.append(f"{key}: invalid choice(s) {bad}")
                continue
            clean[key] = {"type": t, "choices": choices}
            continue
        if p.type not in (FLOAT, INT):
            errors.append(f"{key}: numeric range on a non-numeric parameter")
            continue
        try:
            lo, hi = float(dim["low"]), float(dim["high"])
        except (KeyError, TypeError, ValueError):
            errors.append(f"{key}: low and high are required numbers")
            continue
        if lo > hi:
            errors.append(f"{key}: low > high")
            continue
        if (p.min is not None and lo < p.min) or (p.max is not None and hi > p.max):
            errors.append(f"{key}: range [{lo}, {hi}] outside allowed {p.describe_range()}")
            continue
        log = bool(dim.get("log", False))
        if log and lo <= 0:
            errors.append(f"{key}: log scale needs low > 0")
            continue
        d = {"type": "int" if p.type == INT else t, "low": int(lo) if p.type == INT else lo,
             "high": int(hi) if p.type == INT else hi, "log": log}
        if dim.get("step"):
            d["step"] = float(dim["step"])
        clean[key] = d
    return clean, errors


def grid_values(space: Dict[str, Any], points: int = 3) -> Dict[str, List[Any]]:
    """Discrete values per dimension for the grid sampler."""
    import numpy as np
    grid = {}
    for k, d in space.items():
        if d["type"] == "categorical":
            grid[k] = list(d["choices"])
        elif d.get("step"):
            vals = np.arange(d["low"], d["high"] + 1e-12, d["step"])
            grid[k] = [int(v) if d["type"] == "int" else float(v) for v in vals]
        elif d.get("log"):
            grid[k] = [float(v) for v in np.geomspace(d["low"], d["high"], points)]
        else:
            vals = np.linspace(d["low"], d["high"], points)
            grid[k] = sorted({int(round(v)) for v in vals}) if d["type"] == "int" else [float(v) for v in vals]
    return grid


def _sample(trial, space: Dict[str, Any]) -> Dict[str, Any]:
    out = {}
    for k, d in space.items():
        if d["type"] == "categorical":
            out[k] = trial.suggest_categorical(k, d["choices"])
        elif d["type"] == "int":
            out[k] = trial.suggest_int(k, d["low"], d["high"], step=int(d.get("step") or 1), log=d.get("log", False))
        else:
            out[k] = trial.suggest_float(k, d["low"], d["high"], step=d.get("step"), log=d.get("log", False)) \
                if not (d.get("step") and d.get("log")) else trial.suggest_float(k, d["low"], d["high"], log=True)
    return out


def create_study(ws, base_experiment_id: str, space: Dict[str, Any], sampler: str = "bayesian",
                 pruner: str = "median", n_trials: int = 10, timeout_s: Optional[float] = None,
                 epochs_per_trial: Optional[int] = None, objective: Optional[str] = None,
                 direction: str = "maximize", seed: int = 0, name: str = "",
                 grid_points: int = 3) -> Dict[str, Any]:
    from .adapters import get_adapter
    base = ws.db.get("experiments", base_experiment_id)
    if base is None:
        raise KeyError(base_experiment_id)
    adapter = get_adapter(base["adapter"])
    if not adapter.capabilities().supports_hpo:
        raise ValueError(f"{adapter.display_name} does not support HPO")
    clean, errors = validate_space(adapter, base["task"], space)
    if errors:
        raise ValueError("; ".join(errors))
    if sampler not in SAMPLERS:
        raise ValueError(f"sampler must be one of {SAMPLERS}")
    if pruner not in PRUNERS:
        raise ValueError(f"pruner must be one of {PRUNERS}")
    objective = objective or adapter.capabilities().primary_metric.get(base["task"])
    if not objective or objective.startswith("test"):
        raise ValueError("objective must be a validation metric")
    if direction not in ("maximize", "minimize"):
        raise ValueError("direction must be maximize or minimize")
    sid = new_id("hpo_")
    settings = {"space": clean, "sampler": sampler, "pruner": pruner, "n_trials": int(n_trials),
                "timeout_s": timeout_s, "epochs_per_trial": epochs_per_trial, "seed": int(seed),
                "grid_points": int(grid_points)}
    run_dir = ws.root / "runs" / sid
    run_dir.mkdir(parents=True, exist_ok=True)
    ws.db.insert("hpo_studies", dict(id=sid, name=name or f"HPO {base['name']}", experiment_id=base_experiment_id,
                                     objective=objective, direction=direction, status="created",
                                     space_json=settings, created_at=time.time()))
    return ws.db.get("hpo_studies", sid)


def _epoch_value(metrics: Dict[str, float], objective: str) -> Optional[float]:
    if objective in metrics:
        return metrics[objective]
    alt = objective.replace("val/", "")
    return metrics.get(alt)


def run_hpo_job(ctx) -> Dict[str, Any]:
    import optuna
    from .jobs.context import EPOCH_HOOKS
    from .jobs.manager import JobManager
    from .jobs.worker import run_job

    ws, db = ctx.ws, ctx.db
    study_row = db.get("hpo_studies", ctx.payload["study_id"])
    settings = study_row["space"]
    space = settings["space"]
    base = db.get("experiments", study_row["experiment_id"])
    objective, direction = study_row["objective"], study_row["direction"]
    db.update("hpo_studies", study_row["id"], {"status": "running"})
    run_dir = ws.root / "runs" / study_row["id"]
    run_dir.mkdir(parents=True, exist_ok=True)

    seed = settings.get("seed", 0)
    if settings["sampler"] == "grid":
        sampler = optuna.samplers.GridSampler(grid_values(space, settings.get("grid_points", 3)), seed=seed)
    elif settings["sampler"] == "random":
        sampler = optuna.samplers.RandomSampler(seed=seed)
    else:
        sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=min(5, max(1, settings["n_trials"] // 3)))
    if settings["pruner"] == "median":
        pruner = optuna.pruners.MedianPruner(n_startup_trials=2, n_warmup_steps=1)
    elif settings["pruner"] == "halving":
        pruner = optuna.pruners.SuccessiveHalvingPruner()
    else:
        pruner = optuna.pruners.NopPruner()
    storage = f"sqlite:///{(run_dir / 'optuna.db').as_posix()}"
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(study_name=study_row["id"], storage=storage, sampler=sampler, pruner=pruner,
                                direction=direction, load_if_exists=True)
    mgr = JobManager(ws)
    deadline = time.time() + float(settings["timeout_s"]) if settings.get("timeout_s") else None
    finished = [t for t in study.trials if t.state.is_finished()]
    # trials left running by an interrupted worker are marked failed, then the budget continues
    for t in study.trials:
        if t.state == optuna.trial.TrialState.RUNNING:
            study.tell(t.number, state=optuna.trial.TrialState.FAIL)
    remaining = max(0, int(settings["n_trials"]) - len(finished))

    for i in range(remaining):
        if ctx.should_stop() or (deadline and time.time() > deadline):
            break
        trial = study.ask()
        sampled = _sample(trial, space)
        params = dict(base["config"])
        augment = {"ops": list((base.get("augment") or {}).get("ops") or []),
                   "native": dict((base.get("augment") or {}).get("native") or {})}
        for k, v in sampled.items():
            if k.startswith("native."):
                augment["native"][k[7:]] = v
            else:
                params[k] = v
        if settings.get("epochs_per_trial"):
            params["epochs"] = int(settings["epochs_per_trial"])
        exp = mgr.create_experiment(
            name=f"{study_row['name']} · trial {trial.number}", adapter=base["adapter"], task=base["task"],
            variant=base["model_variant"], pretrained=base.get("pretrained") or "",
            dataset_version_id=base["dataset_version_id"], params=params, augment=augment,
            seed=params.get("seed"), tags=["hpo", f"trial-{trial.number}"], parent_id=base["id"],
            hpo_study_id=study_row["id"], description=f"Optuna trial {trial.number}: {sampled}")
        job = mgr.submit("train", exp["id"], device=ctx.device, payload={"register": False, "hpo_trial": trial.number},
                         inline=True)
        epoch_values: List[float] = []

        def hook(epoch: int, metrics: Dict[str, float], _trial=trial, _values=epoch_values, _i=i,
                 _params=params):
            v = _epoch_value(metrics, objective)
            if v is None:
                return ctx.should_stop()
            _values.append(v)
            _trial.report(v, step=epoch)
            ctx.progress((_i + len(_values) / max(1, _params.get("epochs", 1))) / max(1, remaining),
                         message=f"trial {_trial.number}: epoch {epoch} {objective}={v:.4f}")
            return _trial.should_prune() or ctx.should_stop()

        EPOCH_HOOKS[job["id"]] = hook
        try:
            run_job(ws, job["id"])
        finally:
            EPOCH_HOOKS.pop(job["id"], None)
        jrow = db.get("jobs", job["id"])
        res = jrow.get("result") or {}
        final = res.get("final_metrics") or {}
        value = _epoch_value(final, objective)
        if value is None and epoch_values:
            value = max(epoch_values) if direction == "maximize" else min(epoch_values)
        if res.get("pruned"):
            study.tell(trial, state=optuna.trial.TrialState.PRUNED)
            state = "pruned"
        elif jrow["status"] in ("completed", "stopped") and value is not None and not ctx.should_stop():
            study.tell(trial, value)
            state = "complete"
        else:
            study.tell(trial, state=optuna.trial.TrialState.FAIL)
            state = "failed" if jrow["status"] == "failed" else "stopped"
        db.upsert("hpo_trials", dict(study_id=study_row["id"], number=trial.number, params_json=sampled, value=value,
                                     state=state, metrics_json={"experiment_id": exp["id"], "job_id": job["id"],
                                                                **{k: v for k, v in final.items()
                                                                   if isinstance(v, (int, float))}},
                                     created_at=time.time()))

    best = {}
    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if completed:
        bt = study.best_trial
        row = db.query("SELECT metrics_json FROM hpo_trials WHERE study_id = ? AND number = ?",
                       (study_row["id"], bt.number))
        best = {"trial": bt.number, "value": bt.value, "params": bt.params,
                "experiment_id": (row[0]["metrics"] if row else {}).get("experiment_id")}
        if best["experiment_id"] and ctx.payload.get("register_best", True):
            best["model_id"] = _register_trial(ws, best["experiment_id"])
        try:
            imp = optuna.importance.get_param_importances(study) if len(completed) >= 3 and len(space) > 1 else {}
            best["importance"] = {k: float(v) for k, v in imp.items()}
        except Exception:
            pass
    status = "stopped" if ctx.should_stop() else "completed"
    db.update("hpo_studies", study_row["id"], {"status": status, "best_json": best})
    return {"status": status, "best": best, "trials": len(study.trials)}


def _register_trial(ws, experiment_id: str) -> Optional[str]:
    from .registry import ModelRegistry
    exp = ws.db.get("experiments", experiment_id)
    if not exp or not exp.get("best_checkpoint") or not Path(exp["best_checkpoint"]).exists():
        return None
    m = ModelRegistry(ws).register_from_experiment(exp, exp["best_checkpoint"], exp.get("best_metrics") or {})
    return m["id"]


def study_trials(ws, study_id: str) -> List[Dict[str, Any]]:
    return ws.db.query("SELECT * FROM hpo_trials WHERE study_id = ? ORDER BY number", (study_id,))
