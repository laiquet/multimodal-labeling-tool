"""
Model cards: a readable record of what a registered model is, what it was
trained on, how, and how well it does, written from the workspace database.

    card = build_card(ws, model_id)      # dict
    model_card_markdown(card)            # Markdown (for a repo or a model hub)
    model_card_html(card)                # Self-contained HTML
    write_model_card(ws, model_id, path) # .md or .html by extension

Only recorded facts go in; anything unknown is shown as "not recorded",
and the Limitations section lists warnings derived from the data (few
examples of a class, no held-out test evaluation, untrusted checkpoint...).
"""
from __future__ import annotations

import html
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

NOT_RECORDED = "not recorded"
FEW_INSTANCES = 50  # Classes with fewer training instances get a limitation note


def _when(ts) -> str:
    try:
        return time.strftime("%Y-%m-%d %H:%M", time.localtime(float(ts)))
    except (TypeError, ValueError):
        return NOT_RECORDED


def _num(v) -> str:
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


def build_card(ws, model_id: str) -> Dict[str, Any]:
    from .adapters import get_adapter
    from .dataset import DatasetStore
    from .registry import ModelRegistry
    reg = ModelRegistry(ws)
    model = reg.get(model_id)
    if model is None:
        raise KeyError(f"Unknown model {model_id}")
    exp = ws.db.get("experiments", model["experiment_id"]) if model.get("experiment_id") else None
    version = DatasetStore(ws).get_version(model["dataset_version_id"]) if model.get("dataset_version_id") else None
    dataset = ws.db.get("datasets", version["dataset_id"]) if version else None
    try:
        adapter = get_adapter(model["adapter"])
        licence_note = adapter.license_note
        adapter_name = getattr(adapter, "display_name", "") or model["adapter"]
    except Exception:
        licence_note, adapter_name = "", model["adapter"]

    classes: List[str] = list(model.get("classes") or [])
    split = (version or {}).get("split") or {}
    summary = split.get("summary") or {}
    per_class_train = (summary.get("train") or {}).get("per_class") or []
    version_classes = [c["name"] for c in (version or {}).get("classes") or []]
    class_rows = []
    for i, name in enumerate(classes or version_classes):
        counts = {}
        if name in version_classes:
            vi = version_classes.index(name)
            for s in ("train", "val", "test"):
                pc = (summary.get(s) or {}).get("per_class") or []
                counts[s] = pc[vi] if vi < len(pc) else None
        class_rows.append({"index": i, "name": name, **counts})

    evaluations = []
    for ev in reg.evaluations(model_id):
        evaluations.append({"split": ev.get("split") or "", "kind": ev.get("kind") or "",
                            "dataset_version_id": ev.get("dataset_version_id") or "",
                            "date": _when(ev.get("created_at")), "metrics": ev.get("metrics") or {}})

    training = None
    if exp:
        duration = None
        if exp.get("started_at") and exp.get("finished_at"):
            duration = float(exp["finished_at"]) - float(exp["started_at"])
        epochs = ws.db.query("SELECT COUNT(*) AS n FROM epoch_metrics WHERE experiment_id = ?", (exp["id"],))
        training = {"experiment_id": exp["id"], "name": exp.get("name", ""), "status": exp.get("status", ""),
                    "variant": exp.get("model_variant", ""), "pretrained": exp.get("pretrained") or "official",
                    "seed": exp.get("seed"), "config": exp.get("config") or {}, "augment": exp.get("augment") or {},
                    "hardware": exp.get("hardware") or {}, "env": exp.get("env") or {},
                    "epochs_recorded": epochs[0]["n"] if epochs else 0,
                    "duration_min": round(duration / 60, 1) if duration else None,
                    "best_metrics": exp.get("best_metrics") or {}, "description": exp.get("description", "")}

    card = {
        "model": {"id": model["id"], "name": model["name"], "version": model["version"],
                  "adapter": model["adapter"], "adapter_name": adapter_name, "task": model["task"],
                  "architecture": model.get("architecture") or "", "origin": model.get("origin", ""),
                  "status": model.get("status", ""), "created": _when(model.get("created_at")),
                  "licence": model.get("license") or "", "licence_note": licence_note,
                  "notes": model.get("notes") or "", "trusted": bool(model.get("trusted", 1)),
                  "checkpoint": model.get("checkpoint_path", ""), "sha256": model.get("sha256", ""),
                  "size_mb": round((model.get("size_bytes") or 0) / 2 ** 20, 1),
                  "metrics": model.get("metrics") or {}, "preprocessing": model.get("preprocessing") or {}},
        "classes": class_rows,
        "data": None if not version else {
            "dataset": (dataset or {}).get("name", ""), "version": version.get("version"),
            "version_id": version["id"], "created": _when(version.get("created_at")),
            "images": version.get("num_images"), "instances": version.get("num_instances"),
            "content_hash": version.get("content_hash", ""), "note": version.get("note", ""),
            "splits": {s: {"images": (summary.get(s) or {}).get("images", 0),
                           "instances": (summary.get(s) or {}).get("instances", 0)}
                       for s in ("train", "val", "test") if s in summary},
            "split_config": split.get("config") or {}},
        "training": training,
        "evaluations": evaluations,
        "generated": _when(time.time()),
    }
    card["limitations"] = _limitations(card, per_class_train, version_classes)
    return card


def _limitations(card, per_class_train, version_classes) -> List[str]:
    out = []
    m = card["model"]
    if not m["trusted"]:
        out.append("The checkpoint is marked untrusted (a pickle from outside this workspace): load it only "
                   "if you trust its source.")
    if card["data"] is None:
        out.append("No training dataset is recorded for this model (imported or pre-trained), so its "
                   "training data can't be described here.")
    few = [f"{name} ({n})" for name, n in zip(version_classes, per_class_train)
           if n is not None and n < FEW_INSTANCES]
    if few:
        out.append(f"Classes with fewer than {FEW_INSTANCES} training instances may be detected unreliably: "
                   + ", ".join(few) + ".")
    if card["data"] and not card["data"]["splits"].get("test", {}).get("images"):
        out.append("The dataset has no test split: reported metrics come from the validation split, which "
                   "also guided training (early stopping / best checkpoint), so they may be optimistic.")
    if not any(e["split"] == "test" for e in card["evaluations"]):
        out.append("No evaluation on a held-out test split is recorded.")
    out.append("Performance is only known for images like the training data (camera, lighting, species, "
               "scale). Check it on new conditions before relying on it.")
    return out


# -- rendering -------------------------------------------------------------------------

def _table(headers: List[str], rows: List[List[Any]]) -> List[str]:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for r in rows:
        lines.append("| " + " | ".join(_num(c).replace("|", "\\|").replace("\n", " ") for c in r) + " |")
    return lines


def _metric_rows(metrics: Dict[str, Any]) -> List[List[Any]]:
    return [[k, v] for k, v in metrics.items() if isinstance(v, (int, float)) and not isinstance(v, bool)]


def model_card_markdown(card: Dict[str, Any]) -> str:
    m = card["model"]
    L = [f"# Model card: {m['name']} v{m['version']}", "",
         f"*Generated {card['generated']} by the Training Studio from the workspace records.*", "",
         "## Overview", ""]
    L += _table(["Field", "Value"], [
        ["Model ID", m["id"]], ["Family", m["adapter_name"]], ["Task", m["task"]],
        ["Architecture", m["architecture"] or NOT_RECORDED], ["Origin", m["origin"]], ["Status", m["status"]],
        ["Registered", m["created"]], ["Licence", m["licence"] or NOT_RECORDED]])
    if m["licence_note"]:
        L += ["", f"> {m['licence_note']}"]
    if m["notes"]:
        L += ["", "### Notes", "", m["notes"]]

    L += ["", "## Classes", ""]
    if card["classes"]:
        L += _table(["#", "Class", "Train", "Val", "Test"],
                    [[c["index"], c["name"], c.get("train", "–"), c.get("val", "–"), c.get("test", "–")]
                     for c in card["classes"]])
    else:
        L.append(f"Classes: {NOT_RECORDED}.")

    L += ["", "## Training data", ""]
    d = card["data"]
    if d:
        L += _table(["Field", "Value"], [
            ["Dataset", f"{d['dataset']} v{d['version']} ({d['version_id']})"], ["Created", d["created"]],
            ["Images", d["images"]], ["Instances", d["instances"]], ["Content hash", d["content_hash"]]]
            + [[f"{s} split", f"{v['images']} images, {v['instances']} instances"] for s, v in d["splits"].items()])
        if d["note"]:
            L += ["", d["note"]]
    else:
        L.append(f"Training data: {NOT_RECORDED}.")

    L += ["", "## Training procedure", ""]
    t = card["training"]
    if t:
        L += _table(["Field", "Value"], [
            ["Experiment", f"{t['name']} ({t['experiment_id']})"], ["Status", t["status"]],
            ["Variant", t["variant"]], ["Started from", t["pretrained"]],
            ["Seed", t["seed"] if t["seed"] is not None else NOT_RECORDED],
            ["Epochs recorded", t["epochs_recorded"]],
            ["Duration (min)", t["duration_min"] if t["duration_min"] is not None else NOT_RECORDED]]
            + [[f"Hardware: {k}", v] for k, v in t["hardware"].items() if not isinstance(v, (dict, list))])
        if t["config"]:
            L += ["", "### Hyperparameters", ""] + _table(["Parameter", "Value"],
                                                           [[k, v] for k, v in sorted(t["config"].items())])
        if t["augment"]:
            ops = t["augment"].get("ops") if isinstance(t["augment"], dict) else None
            names = [o.get("op") or o.get("name") for o in ops or [] if isinstance(o, dict)]
            L += ["", f"Augmentation: {', '.join(n for n in names if n) or 'see experiment record'}."]
    else:
        L.append(f"Training procedure: {NOT_RECORDED}.")

    L += ["", "## Evaluation", ""]
    rows = _metric_rows(m["metrics"])
    if rows:
        L += ["Metrics at registration (best checkpoint, validation split):", ""] + _table(["Metric", "Value"], rows)
    for ev in card["evaluations"]:
        er = _metric_rows(ev["metrics"])
        if er:
            L += ["", f"### {ev['kind'] or 'Evaluation'} on {ev['split'] or '?'} split ({ev['date']}, "
                      f"dataset {ev['dataset_version_id'] or '?'})", ""] + _table(["Metric", "Value"], er)
    if not rows and not card["evaluations"]:
        L.append(f"Evaluation: {NOT_RECORDED}.")

    if m["preprocessing"]:
        L += ["", "## Input and output", ""] + _table(["", ""], [[k, v] for k, v in m["preprocessing"].items()])

    L += ["", "## Limitations", ""] + [f"- {x}" for x in card["limitations"]]
    L += ["", "## Files", ""] + _table(["Field", "Value"], [
        ["Checkpoint", m["checkpoint"]], ["SHA-256", m["sha256"] or NOT_RECORDED], ["Size (MB)", m["size_mb"]]])
    return "\n".join(L) + "\n"


def _md_to_html(md: str) -> str:
    """Just enough Markdown (headings, tables, lists, quotes, paragraphs) for the card."""
    out, table, items = [], [], []

    def flush():
        if table:
            head, body = table[0], table[2:]
            out.append("<table><tr>" + "".join(f"<th>{c}</th>" for c in head) + "</tr>"
                       + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in body)
                       + "</table>")
            table.clear()
        if items:
            out.append("<ul>" + "".join(f"<li>{i}</li>" for i in items) + "</ul>")
            items.clear()

    for raw in md.splitlines():
        line = html.escape(raw)
        if raw.startswith("|"):
            cells = [c.strip().replace("\\|", "|") for c in line.strip().strip("|").split(" | ")]
            table.append(cells)
            continue
        if raw.startswith("- "):
            items.append(line[2:])
            continue
        flush()
        if raw.startswith("#"):
            level = len(raw) - len(raw.lstrip("#"))
            out.append(f"<h{level}>{line[level:].strip()}</h{level}>")
        elif raw.startswith("> "):
            out.append(f"<blockquote>{line[5:]}</blockquote>")
        elif raw.startswith("*") and raw.endswith("*"):
            out.append(f"<p class='meta'>{line.strip('*')}</p>")
        elif raw.strip():
            out.append(f"<p>{line}</p>")
    flush()
    return "\n".join(out)


def model_card_html(card: Dict[str, Any]) -> str:
    m = card["model"]
    style = ("body{font-family:system-ui,Segoe UI,sans-serif;max-width:900px;margin:2em auto;padding:0 1em;"
             "color:#222;line-height:1.45}table{border-collapse:collapse;margin:.5em 0}"
             "td,th{border:1px solid #ccc;padding:3px 8px;text-align:left;vertical-align:top}"
             "th{background:#f3f3f3}blockquote{border-left:3px solid #c90;margin:.6em 0;padding:.2em .8em;"
             "background:#fff8e6}.meta{color:#666}h2{border-bottom:1px solid #ddd;padding-bottom:2px}")
    return (f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Model card: "
            f"{html.escape(m['name'])} v{m['version']}</title><style>{style}</style></head><body>"
            + _md_to_html(model_card_markdown(card)) + "</body></html>\n")


def write_model_card(ws, model_id: str, path: str, card: Optional[Dict[str, Any]] = None) -> str:
    card = card or build_card(ws, model_id)
    text = model_card_html(card) if Path(path).suffix.lower() in (".html", ".htm") else model_card_markdown(card)
    Path(path).write_text(text, encoding="utf-8")
    return path
