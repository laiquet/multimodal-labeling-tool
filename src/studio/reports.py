"""
Run reports kept beside the annotation project, so a model can be traced
back from the project folder: what was trained, on which data, how, and how
well it did, with the training and evaluation curves as images and as data.

    <project folder>/<project name>_runs/<run name>_<id>/
        README.md                   what the run was, its data, settings, final metrics, evaluations
        config.yaml                 every setting plus reproducibility info (as Runs > Export config)
        training_metrics.csv        one row per epoch, every recorded metric
        training_curves.png         losses, validation metrics, learning rate
        evaluations/<date>_<split>_<model>/
            metrics.json            everything the evaluation recorded (curve data included)
            summary.csv             the single-number metrics
            curves.png              precision-recall (box / mask / keypoint), F1 vs confidence
            pr_curves.csv, f1_curve.csv, per_class.csv
            per_keypoint.csv/.png   pose models: error and PCK per keypoint
            confusion_matrix.csv/.png

Written automatically when a training run ends (whatever its outcome) and
when an evaluation finishes; the Runs and Evaluation pages can write them
again. The project is found through the run's dataset version. When it is
unknown (a dataset not made from a saved project) or its folder can't be
written, the reports go to <workspace>/reports/ instead.

Only Agg/Figure is used (no pyplot), so this runs in job workers and threads.
"""
from __future__ import annotations

import csv
import json
import logging
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

log = logging.getLogger(__name__)

RUNS_SUFFIX = "_runs"


# ----------------------------------------------------------------- locations

def _safe(name: str, limit: int = 60) -> str:
    s = re.sub(r"[^\w.\-]+", "_", str(name or "")).strip("._")
    return (s or "run")[:limit]


def _when(ts, fmt: str = "%Y-%m-%d %H:%M") -> str:
    try:
        return time.strftime(fmt, time.localtime(float(ts)))
    except (TypeError, ValueError):
        return "not recorded"


def project_for_version(ws, version_id: Optional[str]) -> Optional[Path]:
    """The annotation project (a .json file, or a folder for older projects) a dataset version was made from."""
    if not version_id:
        return None
    dv = ws.db.get("dataset_versions", version_id)
    ds = ws.db.get("datasets", dv["dataset_id"]) if dv else None
    path = (ds or {}).get("project_path") or ""
    if not path:
        return None
    p = Path(path)
    return p if p.exists() else None


def reports_root(ws, version_id: Optional[str]) -> Path:
    """<project folder>/<project name>_runs, or <workspace>/reports."""
    project = project_for_version(ws, version_id)
    if project is not None:
        return (project / f"studio{RUNS_SUFFIX}") if project.is_dir() else \
            project.parent / f"{project.stem}{RUNS_SUFFIX}"
    return Path(ws.root) / "reports"


def _writable(folder: Path) -> bool:
    try:
        folder.mkdir(parents=True, exist_ok=True)
        probe = folder / ".write_test"
        probe.write_text("", encoding="utf-8")
        probe.unlink()
        return True
    except OSError:
        return False


def _run_folder_name(ws, exp: Optional[Dict[str, Any]], model: Optional[Dict[str, Any]]) -> str:
    if exp:
        return f"{_safe(exp['name'])}_{exp['id'][-6:]}"
    return f"{_safe(model['name'])}_v{model['version']}_{model['id'][-6:]}"


def report_dir(ws, exp: Optional[Dict[str, Any]] = None, model: Optional[Dict[str, Any]] = None,
               create: bool = True) -> Path:
    """The run's report folder (beside the project when possible). With create=False, an existing one or the
    preferred location."""
    version_id = (exp or {}).get("dataset_version_id") or (model or {}).get("dataset_version_id")
    name = _run_folder_name(ws, exp, model)
    preferred = reports_root(ws, version_id) / name
    fallback = Path(ws.root) / "reports" / name
    if not create:
        return preferred if preferred.exists() or not fallback.exists() else fallback
    if _writable(preferred):
        return preferred
    log.warning("Can't write reports beside the project (%s); using %s", preferred, fallback)
    fallback.mkdir(parents=True, exist_ok=True)
    return fallback


# ----------------------------------------------------------------- figures

def _figure(width: float, height: float):
    from matplotlib.figure import Figure
    return Figure(figsize=(width, height), dpi=110, tight_layout=True)


def _save(fig, path: Path):
    fig.savefig(str(path), dpi=130)


def _numeric(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and v == v  # not NaN


def epoch_rows(ws, exp_id: str) -> List[Dict[str, Any]]:
    rows = ws.db.query("SELECT epoch, metrics_json FROM epoch_metrics WHERE experiment_id = ? ORDER BY epoch",
                       (exp_id,))
    return [{"epoch": r["epoch"], "metrics": r.get("metrics") or {}} for r in rows]


def group_epoch_keys(keys: List[str]) -> Tuple[List[str], List[str], List[str], List[str]]:
    """(losses, quality metrics on a 0-1 scale, pixel errors, learning rates) among per-epoch metric names.
    Pixel errors (DeepLabCut's rmse) get their own panel: on the 0-1 axis they would flatten everything else."""
    # DeepLabCut also logs its loss parts as ..._heatmap / ..._locref
    losses = [k for k in keys if "loss" in k or k.endswith(("_heatmap", "_locref"))]
    errors = [k for k in keys if any(s in k.lower() for s in ("rmse", "error", "_px")) and k not in losses]
    quality = [k for k in keys if any(s in k for s in ("mAP", "mAR", "AP", "precision", "recall", "f1", "iou",
                                                       "dice", "pck"))
               and "instances" not in k and k not in losses and k not in errors]
    lrs = [k for k in keys if k.startswith("lr")]
    return losses, quality, errors, lrs


def _series(rows, key):
    pts = [(r["epoch"], r["metrics"][key]) for r in rows if _numeric(r["metrics"].get(key))]
    return [p[0] for p in pts], [p[1] for p in pts]


def plot_training(rows: List[Dict[str, Any]], title: str, path: Path) -> bool:
    keys = sorted({k for r in rows for k, v in r["metrics"].items() if _numeric(v)})
    losses, quality, errors, lrs = group_epoch_keys(keys)
    panels = [(t, ks) for t, ks in (("Losses", losses), ("Validation metrics", quality),
                                    ("Validation error (pixels)", errors), ("Learning rate", lrs)) if ks]
    if not panels:
        return False
    from matplotlib.ticker import MaxNLocator
    fig = _figure(5.2 * len(panels), 3.8)
    fig.suptitle(title, fontsize=10)
    for i, (name, ks) in enumerate(panels):
        ax = fig.add_subplot(1, len(panels), i + 1)
        for k in ks:
            xs, ys = _series(rows, k)
            if xs:
                ax.plot(xs, ys, label=k, marker="." if len(xs) < 40 else None, linewidth=1.4)
        values = [v for k in ks for v in _series(rows, k)[1] if v > 0]
        log_scale = bool(values) and max(values) / min(values) > 300  # e.g. DeepLabCut's locref vs heatmap losses
        if log_scale:
            ax.set_yscale("log")
        ax.set_title(name + (" (log scale)" if log_scale else ""), fontsize=9)
        ax.set_xlabel("epoch", fontsize=8)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.tick_params(labelsize=7)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=6, loc="best", framealpha=0.5)
    _save(fig, path)
    return True


def _class_names(m: Dict[str, Any]) -> List[str]:
    return list(m.get("class_names") or [])


PR_KINDS = (("pr_curves", "Box precision-recall (IoU 0.5)"), ("mask_pr_curves", "Mask precision-recall (IoU 0.5)"),
            ("kp_pr_curves", "Keypoint precision-recall (OKS 0.5)"))


def plot_evaluation_curves(m: Dict[str, Any], title: str, path: Path) -> bool:
    names = _class_names(m)
    panels = []
    if m.get("iou_vs_clicks"):
        panels.append("clicks")
    panels += [key for key, _ in PR_KINDS if m.get(key)]
    f1 = m.get("f1_curve") or {}
    if f1.get("conf"):
        panels.append("f1")
    if not panels:
        return False
    fig = _figure(4.6 * len(panels), 3.8)
    fig.suptitle(title, fontsize=10)
    for i, p in enumerate(panels):
        ax = fig.add_subplot(1, len(panels), i + 1)
        ax.grid(True, alpha=0.25)
        ax.tick_params(labelsize=7)
        if p == "clicks":
            ys = m["iou_vs_clicks"]
            ax.plot(range(1, len(ys) + 1), ys, marker=".")
            ax.set_title("IoU vs number of clicks", fontsize=9)
            ax.set_xlabel("clicks", fontsize=8)
            ax.set_ylabel("mean IoU", fontsize=8)
        elif p == "f1":
            ax.plot(f1["conf"], f1["f1"], color="#2a82da")
            if f1.get("best_conf") is not None:
                ax.axvline(f1["best_conf"], color="#d97d1e", linestyle="--", linewidth=1,
                           label=f"best conf {f1['best_conf']:.2f}")
                ax.legend(fontsize=7)
            ax.set_title("F1 vs confidence threshold", fontsize=9)
            ax.set_xlabel("confidence", fontsize=8)
            ax.set_ylabel("F1", fontsize=8)
        else:
            for c, curve in m[p].items():
                ci = int(c)
                ax.plot(curve["recall"], curve["precision"], label=names[ci] if ci < len(names) else str(c))
            ax.set_title(dict(PR_KINDS)[p], fontsize=9)
            ax.set_xlabel("recall", fontsize=8)
            ax.set_ylabel("precision", fontsize=8)
            ax.set_xlim(0, 1.01)
            ax.set_ylim(0, 1.01)
            ax.legend(fontsize=6, loc="lower left", framealpha=0.5)
    _save(fig, path)
    return True


def plot_confusion(m: Dict[str, Any], title: str, path: Path) -> bool:
    import numpy as np
    cm = (m.get("operating_point") or {}).get("confusion_matrix")
    if not cm:
        return False
    cm = np.array(cm, dtype=float)
    names = _class_names(m) + ["background"]
    n = cm.shape[0]
    fig = _figure(max(4.0, 0.55 * n + 2.5), max(3.6, 0.5 * n + 2.2))
    ax = fig.add_subplot(1, 1, 1)
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(n), names[:n], rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(n), names[:n], fontsize=7)
    ax.set_xlabel("predicted", fontsize=8)
    ax.set_ylabel("ground truth", fontsize=8)
    ax.set_title(title, fontsize=9)
    for i in range(n):
        for j in range(cm.shape[1]):
            if cm[i, j]:
                ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=7,
                        color="white" if norm[i, j] > 0.5 else "black")
    _save(fig, path)
    return True


def _keypoint_names(m: Dict[str, Any], count: int) -> List[str]:
    names = m.get("keypoint_names") or {}
    if isinstance(names, dict) and names:
        first = names.get("0") or names.get(0) or next(iter(names.values()))
        names = list(first)
    names = list(names) if isinstance(names, list) else []
    return [names[i] if i < len(names) else f"kp{i}" for i in range(count)]


def per_keypoint_rows(m: Dict[str, Any]) -> List[Dict[str, Any]]:
    err = m.get("kp_per_keypoint_error_px") or []
    pck = m.get("kp_per_keypoint_pck") or []
    count = max(len(err), len(pck))
    names = _keypoint_names(m, count)
    pck_key = next((k for k in m if k.startswith("kp_pck") and _numeric(m[k])), "kp_pck")
    return [{"keypoint": names[i], "mean_error_px": err[i] if i < len(err) else None,
             pck_key.replace("kp_", ""): pck[i] if i < len(pck) else None} for i in range(count)]


def plot_per_keypoint(rows: List[Dict[str, Any]], title: str, path: Path) -> bool:
    if not rows:
        return False
    names = [r["keypoint"] for r in rows]
    err = [r["mean_error_px"] if _numeric(r["mean_error_px"]) else 0 for r in rows]
    pck_col = [k for k in rows[0] if k.startswith("pck")]
    pck = [r[pck_col[0]] if pck_col and _numeric(r[pck_col[0]]) else 0 for r in rows]
    fig = _figure(max(6.0, 0.45 * len(rows) + 2), 6.4)
    fig.suptitle(title, fontsize=10)
    ax1 = fig.add_subplot(2, 1, 1)
    ax1.bar(range(len(rows)), err, color="#2a82da")
    ax1.set_ylabel("mean error (px)", fontsize=8)
    ax1.set_xticks(range(len(rows)), [""] * len(rows))
    ax1.grid(True, axis="y", alpha=0.25)
    ax2 = fig.add_subplot(2, 1, 2)
    ax2.bar(range(len(rows)), pck, color="#3cb44b")
    ax2.set_ylabel(pck_col[0].upper() if pck_col else "PCK", fontsize=8)
    ax2.set_ylim(0, 1.05)
    ax2.set_xticks(range(len(rows)), names, rotation=60, ha="right", fontsize=7)
    ax2.grid(True, axis="y", alpha=0.25)
    for i, r in enumerate(rows):  # keypoints never matched in this split have no value: say so
        if not _numeric(r["mean_error_px"]):
            for ax in (ax1, ax2):
                ax.text(i, 0, "no data", ha="center", va="bottom", fontsize=7, color="#888888", rotation=90)
    _save(fig, path)
    return True


# ----------------------------------------------------------------- tables

def _write_csv(path: Path, header: List[str], rows: List[List[Any]]):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def _json(path: Path, data: Any):
    from .db import json_safe
    path.write_text(json.dumps(json_safe(data), indent=2, default=str), encoding="utf-8")


def write_training_csv(rows: List[Dict[str, Any]], path: Path) -> bool:
    keys = sorted({k for r in rows for k, v in r["metrics"].items() if not isinstance(v, (list, dict))})
    if not rows:
        return False
    _write_csv(path, ["epoch"] + keys, [[r["epoch"]] + [r["metrics"].get(k, "") for k in keys] for r in rows])
    return True


def write_evaluation_tables(m: Dict[str, Any], folder: Path) -> List[str]:
    written = []
    scalars = {k: v for k, v in m.items() if _numeric(v)}
    op = m.get("operating_point") or {}
    scalars.update({f"operating_point/{k}": v for k, v in op.items() if _numeric(v)})
    _write_csv(folder / "summary.csv", ["metric", "value"], [[k, v] for k, v in sorted(scalars.items())])
    written.append("summary.csv")
    names = _class_names(m)
    pr = []
    curve_names = {"pr_curves": "box", "mask_pr_curves": "mask", "kp_pr_curves": "keypoints"}
    for key, _title in PR_KINDS:
        for c, curve in (m.get(key) or {}).items():
            ci = int(c)
            cname = names[ci] if ci < len(names) else str(c)
            pr += [[curve_names[key], cname, r, p]
                   for r, p in zip(curve.get("recall") or [], curve.get("precision") or [])]
    if pr:
        _write_csv(folder / "pr_curves.csv", ["curve", "class", "recall", "precision"], pr)
        written.append("pr_curves.csv")
    f1 = m.get("f1_curve") or {}
    if f1.get("conf"):
        _write_csv(folder / "f1_curve.csv", ["confidence", "f1"], list(zip(f1["conf"], f1["f1"])))
        written.append("f1_curve.csv")
    if m.get("iou_vs_clicks"):
        _write_csv(folder / "iou_vs_clicks.csv", ["clicks", "mean_iou"],
                   [[i + 1, v] for i, v in enumerate(m["iou_vs_clicks"])])
        written.append("iou_vs_clicks.csv")
    per_class = []
    for i, n in enumerate(names):
        r = {"class": n}
        for key in ("per_class_AP50", "per_class_AP50_95", "mask_per_class_AP50_95", "kp_per_class_AP50_95"):
            if isinstance(m.get(key), list) and i < len(m[key]):
                r[key.replace("per_class_", "")] = m[key][i]
        for key in ("per_class_precision", "per_class_recall", "per_class_f1"):
            if isinstance(op.get(key), list) and i < len(op[key]):
                r[key.replace("per_class_", "")] = op[key][i]
        per_class.append(r)
    cols = sorted({k for r in per_class for k in r if k != "class"})
    if per_class and cols:
        _write_csv(folder / "per_class.csv", ["class"] + cols, [[r["class"]] + [r.get(c, "") for c in cols]
                                                              for r in per_class])
        written.append("per_class.csv")
    kp_rows = per_keypoint_rows(m)
    if kp_rows:
        cols = list(kp_rows[0])
        _write_csv(folder / "per_keypoint.csv", cols, [[r[c] for c in cols] for r in kp_rows])
        written.append("per_keypoint.csv")
    cm = op.get("confusion_matrix")
    if cm:
        labels = names + ["background"]
        _write_csv(folder / "confusion_matrix.csv", ["ground truth \\ predicted"] + labels[:len(cm[0])],
                   [[labels[i] if i < len(labels) else i] + list(row) for i, row in enumerate(cm)])
        written.append("confusion_matrix.csv")
    return written


# ----------------------------------------------------------------- reports

def _models_of(ws, exp_id: str) -> List[Dict[str, Any]]:
    return ws.db.query("SELECT * FROM models WHERE experiment_id = ? ORDER BY version", (exp_id,))


def _config_document(exp: Dict[str, Any]) -> Dict[str, Any]:
    from .params import full_config_document
    doc = full_config_document(exp["adapter"], exp["task"], exp["model_variant"], exp.get("config") or {},
                               exp.get("augment") or {})
    doc["reproducibility"] = {"experiment_id": exp["id"], "dataset_version_id": exp.get("dataset_version_id"),
                              "seed": exp.get("seed"), "pretrained": exp.get("pretrained"),
                              "env": exp.get("env"), "hardware": exp.get("hardware")}
    return doc


def write_training_report(ws, exp_id: str) -> Optional[Path]:
    """Config, per-epoch CSV and curves of one run, plus its README. Returns the folder."""
    exp = ws.db.get("experiments", exp_id)
    if exp is None:
        return None
    folder = report_dir(ws, exp)
    from .params import dump_config
    (folder / "config.yaml").write_text(dump_config(_config_document(exp), "yaml"), encoding="utf-8")
    rows = epoch_rows(ws, exp_id)
    write_training_csv(rows, folder / "training_metrics.csv")
    try:
        plot_training(rows, f"{exp['name']} · {exp['adapter']}/{exp['task']} {exp['model_variant']}",
                      folder / "training_curves.png")
    except Exception as e:  # a figure problem must not lose the rest of the report
        log.warning("Training curves not drawn: %s", e)
    write_readme(ws, folder, exp)
    return folder


def write_evaluation_report(ws, evaluation_id: str) -> Optional[Path]:
    """An evaluation's metrics, curves and tables in the run's evaluations/ folder. Returns that folder."""
    ev = ws.db.get("evaluations", evaluation_id)
    if ev is None:
        return None
    model = ws.db.get("models", ev["model_id"]) if ev.get("model_id") else None
    exp = ws.db.get("experiments", model["experiment_id"]) if model and model.get("experiment_id") else None
    if model is None and exp is None:
        return None
    run = report_dir(ws, exp, model)
    label = f"{model['name']}_v{model['version']}" if model else "model"
    folder = run / "evaluations" / f"{_when(ev['created_at'], '%Y%m%d-%H%M%S')}_{_safe(ev.get('split') or 'split')}_" \
                                   f"{_safe(label, 40)}"
    folder.mkdir(parents=True, exist_ok=True)
    m = dict(ev.get("metrics") or {})
    _json(folder / "metrics.json", {"evaluation_id": ev["id"], "model_id": ev.get("model_id"),
                                    "dataset_version_id": ev.get("dataset_version_id"), "split": ev.get("split"),
                                    "created": _when(ev["created_at"]), "options": ev.get("params") or {},
                                    "metrics": m})
    write_evaluation_tables(m, folder)
    title = f"{label} · {ev.get('split')} split · {_when(ev['created_at'])}"
    for fn, name in ((plot_evaluation_curves, "curves.png"), (plot_confusion, "confusion_matrix.png")):
        try:
            fn(m, title, folder / name)
        except Exception as e:
            log.warning("%s not drawn: %s", name, e)
    try:
        plot_per_keypoint(per_keypoint_rows(m), title, folder / "per_keypoint.png")
    except Exception as e:
        log.warning("per_keypoint.png not drawn: %s", e)
    write_readme(ws, run, exp, model)
    return folder


def write_all_reports(ws, exp_id: str) -> Optional[Path]:
    """The training report and every evaluation of the run's models (to fill in or refresh a folder)."""
    folder = write_training_report(ws, exp_id)
    for model in _models_of(ws, exp_id):
        for ev in ws.db.query("SELECT id FROM evaluations WHERE model_id = ? ORDER BY created_at", (model["id"],)):
            write_evaluation_report(ws, ev["id"])
    return folder


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


def _split_text(split: Dict[str, Any]) -> Tuple[str, str]:
    """('train 5661, val 1617, test 809', 'stratified, ratios 0.7/0.2/0.1, seed 42, ...') from a version's split."""
    if not isinstance(split, dict):
        return "", "not recorded"
    summary = split.get("summary") if isinstance(split.get("summary"), dict) else \
        {k: v for k, v in split.items() if k in ("train", "val", "test", "unassigned")}
    def images(v):  # {"images": n, ...}, a list of image ids, or a count
        if isinstance(v, dict):
            return v.get("images", "?")
        return len(v) if isinstance(v, list) else v

    counts = ", ".join(f"{k} {images(v)}" for k, v in summary.items() if not (k == "unassigned" and not images(v)))
    cfg = split.get("config") if isinstance(split.get("config"), dict) else {}
    if not cfg:
        return counts, "not recorded"
    parts = [str(cfg.get("method") or "random")]
    if cfg.get("ratios"):
        parts.append("ratios " + "/".join(f"{r:g}" for r in cfg["ratios"]))
    if cfg.get("seed") is not None:
        parts.append(f"seed {cfg['seed']}")
    group = cfg.get("group_by") or "none"
    parts.append("not grouped" if group == "none" else
                 f"grouped by {group}" + (f" ({cfg['group_regex']})" if cfg.get("group_regex") else ""))
    if cfg.get("near_duplicate_groups"):
        parts.append(f"{len(cfg['near_duplicate_groups'])} near-duplicate groups kept together")
    return counts, ", ".join(parts)


def write_readme(ws, folder: Path, exp: Optional[Dict[str, Any]], model: Optional[Dict[str, Any]] = None):
    lines: List[str] = []
    if exp:
        lines += [f"# Training run: {exp['name']}", "",
                  f"- **Run id:** `{exp['id']}`",
                  f"- **Model:** {exp['adapter']} / {exp['task']} / {exp['model_variant']} "
                  f"(starting weights: {exp.get('pretrained') or 'not recorded'})",
                  f"- **Status:** {exp.get('status')}",
                  f"- **Started / finished:** {_when(exp.get('started_at'))} / {_when(exp.get('finished_at'))}",
                  f"- **Seed:** {exp.get('seed')}"]
        if exp.get("notes"):
            lines.append(f"- **Notes:** {exp['notes']}")
        if exp.get("tags"):
            lines.append(f"- **Tags:** {', '.join(map(str, exp['tags']))}")
    elif model:
        lines += [f"# Model: {model['name']} v{model['version']}", ""]
    version_id = (exp or {}).get("dataset_version_id") or (model or {}).get("dataset_version_id")
    dv = ws.db.get("dataset_versions", version_id) if version_id else None
    if dv:
        ds = ws.db.get("datasets", dv["dataset_id"]) or {}
        counts, how = _split_text(dv.get("split") or {})
        lines += ["", "## Data", "",
                  f"- **Dataset:** {ds.get('name', '')} v{dv['version']}"
                  + (f" ({dv['name']})" if dv.get("name") and dv["name"] != f"v{dv['version']}" else "")
                  + f" (`{dv['id']}`)",
                  f"- **Project:** {ds.get('project_path') or 'not recorded'}",
                  f"- **Images / instances:** {dv.get('num_images')} / {dv.get('num_instances')}"
                  + (f" · split: {counts}" if counts else ""),
                  f"- **Split method:** {how}",
                  f"- **Content hash:** `{dv.get('content_hash')}` (identical hash = identical images and labels)",
                  f"- **Created:** {_when(dv.get('created_at'))}"]
    models = _models_of(ws, exp["id"]) if exp else ([model] if model else [])
    if models:
        lines += ["", "## Registered models", ""]
        for mo in models:
            lines.append(f"- **{mo['name']} v{mo['version']}** (`{mo['id']}`): `{mo['checkpoint_path']}`"
                         + (f", sha256 `{mo['sha256'][:16]}…`" if mo.get("sha256") else ""))
    best = (exp or {}).get("best_metrics") or {}
    scalar_best = {k: v for k, v in best.items() if _numeric(v)}
    if scalar_best:
        lines += ["", "## Final training metrics", "", "| metric | value |", "|---|---|"]
        lines += [f"| {k} | {_fmt(v)} |" for k, v in sorted(scalar_best.items())]
    evals = sorted((folder / "evaluations").glob("*/metrics.json")) if (folder / "evaluations").is_dir() else []
    if evals:
        lines += ["", "## Evaluations", "", "| folder | split | key metrics |", "|---|---|---|"]
        keys = ("mAP50_95", "mAP50", "mask_mAP50_95", "kp_mAP50_95", "kp_mAP50", "kp_mean_error_px", "kp_pck0.1",
                "precision", "recall", "f1", "mean_iou", "iou_1pt")
        for p in evals:
            try:
                doc = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            mm = doc.get("metrics") or {}
            key_text = ", ".join(f"{k} {_fmt(mm[k])}" for k in keys if _numeric(mm.get(k)))
            lines.append(f"| [{p.parent.name}](evaluations/{p.parent.name}/) | {doc.get('split')} | {key_text} |")
    files = [("config.yaml", "every setting and reproducibility info"),
             ("training_metrics.csv", "one row per epoch"), ("training_curves.png", "losses, validation metrics, "
                                                                                     "learning rate")]
    present = [(f, d) for f, d in files if (folder / f).exists()]
    if present:
        lines += ["", "## Files", ""] + [f"- `{f}`: {d}" for f, d in present]
    lines += ["", f"_Written by Image Annotator Training Studio on {_when(time.time())}. Workspace: "
                  f"`{Path(ws.root)}`._", ""]
    (folder / "README.md").write_text("\n".join(lines), encoding="utf-8")
