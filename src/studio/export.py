"""
Model export: converts registered models to deployment formats and writes a
self-describing bundle:

    <bundle>/
        model.<ext>            exported weights
        classes.txt            class names, one per line, in id order
        model_card.json        architecture, task, input size, preprocessing,
                               training config, dataset version, metrics
        README.md              preprocessing / postprocessing notes
        predict_example.py     minimal inference script for the exported format
        requirements.txt       runtime packages for that format

Formats whose toolchain is missing are reported as unsupported with the
reason — nothing is faked. ONNX exports are validated by running them in
onnxruntime against the PyTorch model on the same input.
"""
from __future__ import annotations

import importlib.util
import json
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from .db import new_id
from .safety import atomic_write_json, atomic_write_text


def format_status(adapter, task: str) -> List[Dict[str, Any]]:
    """Every export format the adapter knows, with availability on this machine."""
    out = []
    for f in adapter.export_formats(task):
        missing = [r for r in f.requires if importlib.util.find_spec(r) is None]
        note = f.platform_note
        ok = not missing
        if f.id == "engine":
            try:
                import torch
                if not torch.cuda.is_available():
                    ok, note = False, "TensorRT export needs a CUDA GPU."
            except Exception:
                ok = False
        out.append({"id": f.id, "label": f.label, "available": ok, "missing": missing, "note": note,
                    "half": f.supports_half, "int8": f.supports_int8, "dynamic": f.supports_dynamic,
                    "opset": f.supports_opset})
    return out


# --------------------------------------------------------------------- YOLO

def yolo_export(adapter, model: Dict[str, Any], fmt: str, options: Dict[str, Any], out_dir: Path) -> Dict[str, Any]:
    from ultralytics import YOLO, RTDETR
    from .adapters.yolo import resolve_device
    out_dir.mkdir(parents=True, exist_ok=True)
    src = Path(model["checkpoint_path"])
    if fmt == "pt":
        dst = out_dir / f"model{src.suffix}"
        shutil.copy2(src, dst)
        return {"ok": True, "path": str(dst)}
    # Export from a private copy so artefacts land next to it, not next to the registry checkpoint
    work = out_dir / "_work"
    work.mkdir(exist_ok=True)
    local = work / f"model{src.suffix}"
    shutil.copy2(src, local)
    m = (RTDETR if adapter.model_class == "RTDETR" else YOLO)(str(local))
    kwargs = dict(format=fmt, imgsz=int(options.get("imgsz", 640)), half=bool(options.get("half", False)),
                  int8=bool(options.get("int8", False)), dynamic=bool(options.get("dynamic", False)),
                  simplify=bool(options.get("simplify", True)), batch=int(options.get("batch", 1)),
                  device=resolve_device(options.get("device", "cpu")), verbose=False)
    if fmt == "onnx" and options.get("opset"):
        kwargs["opset"] = int(options["opset"])
    if kwargs["int8"] and options.get("calibration_data"):
        kwargs["data"] = options["calibration_data"]
    produced = Path(m.export(**kwargs))
    target = out_dir / ("model" + ("".join(produced.suffixes) if produced.is_file() else "_" + produced.name))
    if target.exists():
        shutil.rmtree(target) if target.is_dir() else target.unlink()
    shutil.move(str(produced), str(target))
    shutil.rmtree(work, ignore_errors=True)
    result = {"ok": True, "path": str(target)}
    if fmt == "onnx" and options.get("validate", True):
        result["validation"] = validate_onnx_yolo(model, target, int(options.get("imgsz", 640)))
    return result


def validate_onnx_yolo(model: Dict[str, Any], onnx_path: Path, imgsz: int) -> Dict[str, Any]:
    """Run the ONNX graph and the PyTorch model on the same tensor; report the largest output difference."""
    try:
        import numpy as np
        import onnxruntime as ort
        import torch
        from ultralytics import YOLO
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        inp = sess.get_inputs()[0]
        shape = [d if isinstance(d, int) else s for d, s in zip(inp.shape, (1, 3, imgsz, imgsz))]
        if "float16" in inp.type:
            return {"checked": False, "reason": "half-precision graph; compare on GPU runtime"}
        x = np.random.default_rng(0).random(shape, dtype=np.float32)
        t0 = time.perf_counter()
        onnx_out = sess.run(None, {inp.name: x})
        onnx_ms = (time.perf_counter() - t0) * 1000
        net = YOLO(model["checkpoint_path"]).model.float().eval()
        with torch.no_grad():
            tout = net(torch.from_numpy(x))
        while isinstance(tout, (list, tuple)):  # (preds, protos) / nested heads: compare the first output
            tout = tout[0]
        a, b = onnx_out[0], tout.numpy()
        if a.shape != b.shape:
            return {"checked": True, "match": False, "reason": f"output shapes differ {a.shape} vs {b.shape}"}
        diff = float(np.abs(a - b).max())
        scale = float(np.abs(b).max()) or 1.0
        return {"checked": True, "match": diff / scale < 1e-3, "max_abs_diff": diff, "rel_diff": diff / scale,
                "onnx_cpu_ms": onnx_ms, "output_shape": list(a.shape)}
    except Exception as e:  # validation must never break an export
        return {"checked": False, "reason": f"{type(e).__name__}: {e}"}


# --------------------------------------------------------------------- SAM 2

def sam2_export(adapter, model: Dict[str, Any], fmt: str, options: Dict[str, Any], out_dir: Path) -> Dict[str, Any]:
    if fmt != "pt":
        return {"ok": False, "message": f"SAM 2 export to '{fmt}' is not supported by this tool. The official SAM 2 "
                                         "repository has no ONNX/TensorRT export; the checkpoint is exported as "
                                         "PyTorch weights with its config name."}
    out_dir.mkdir(parents=True, exist_ok=True)
    src = Path(model["checkpoint_path"])
    dst = out_dir / src.name   # keep '<variant>_finetuned.pt' so the config can be resolved from the name
    shutil.copy2(src, dst)
    return {"ok": True, "path": str(dst)}


# --------------------------------------------------------------------- bundle

_REQS = {
    "pt": ["torch", "ultralytics"], "onnx": ["onnxruntime", "numpy", "opencv-python"],
    "torchscript": ["torch", "numpy", "opencv-python"], "openvino": ["openvino", "ultralytics"],
    "engine": ["tensorrt", "ultralytics"], "coreml": ["coremltools", "ultralytics"],
    "tflite": ["tensorflow", "ultralytics"],
}

_EXAMPLE_ULTRA = '''"""Run the exported model with Ultralytics (handles pre/post-processing for every format)."""
import sys
from ultralytics import YOLO

model = YOLO("{weights}", task="{task}")
for r in model.predict(sys.argv[1], imgsz={imgsz}, conf=0.25):
    for box, cls, conf in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
        print(r.names[int(cls)], round(conf, 3), [round(v, 1) for v in box])
'''

_EXAMPLE_ONNX = '''"""Minimal ONNX Runtime inference for the exported detector (no Ultralytics needed).

Pre-processing: letterbox to {imgsz}x{imgsz} with grey (114) padding, BGR->RGB, /255, NCHW float32.
Output layout depends on the architecture; this script handles the two Ultralytics layouts:
  * end-to-end (YOLO26 / RT-DETR style): (1, N, 6) = x0, y0, x1, y1, score, class
  * raw head (YOLOv8/11 style):          (1, 4 + C, N), needs NMS
"""
import sys
import cv2
import numpy as np
import onnxruntime as ort

CLASSES = [l.strip() for l in open("classes.txt", encoding="utf-8") if l.strip()]
IMGSZ, CONF = {imgsz}, 0.25

img = cv2.imread(sys.argv[1])
h, w = img.shape[:2]
r = min(IMGSZ / h, IMGSZ / w)
nh, nw = round(h * r), round(w * r)
top, left = (IMGSZ - nh) // 2, (IMGSZ - nw) // 2
canvas = np.full((IMGSZ, IMGSZ, 3), 114, np.uint8)
canvas[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
x = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0

sess = ort.InferenceSession("{weights}", providers=ort.get_available_providers())
out = sess.run(None, {{sess.get_inputs()[0].name: x}})[0]

def unletterbox(b):
    b = b.copy()
    b[[0, 2]] = (b[[0, 2]] - left) / r
    b[[1, 3]] = (b[[1, 3]] - top) / r
    return b.clip(0, [w, h, w, h])

if out.ndim == 3 and out.shape[2] >= 6 and out.shape[1] > out.shape[2]:      # end-to-end
    for det in out[0]:
        if det[4] >= CONF:
            print(CLASSES[int(det[5])], round(float(det[4]), 3), unletterbox(det[:4]).round(1).tolist())
else:                                                                       # raw head + NMS
    p = out[0].T
    nc = len(CLASSES)
    scores = p[:, 4:4 + nc]
    cls, conf = scores.argmax(1), scores.max(1)
    keep = conf >= CONF
    xywh = p[keep, :4]
    boxes = np.c_[xywh[:, 0] - xywh[:, 2] / 2, xywh[:, 1] - xywh[:, 3] / 2, xywh[:, 2], xywh[:, 3]]
    idx = cv2.dnn.NMSBoxes(boxes.tolist(), conf[keep].tolist(), CONF, 0.7)
    for i in np.array(idx).flatten():
        x0, y0, bw, bh = boxes[i]
        print(CLASSES[int(cls[keep][i])], round(float(conf[keep][i]), 3),
              unletterbox(np.array([x0, y0, x0 + bw, y0 + bh])).round(1).tolist())
'''

_EXAMPLE_SAM2 = '''"""Prompt the exported SAM 2 checkpoint with a box (x0 y0 x1 y1) on an image."""
import sys
import numpy as np
from PIL import Image
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

model = build_sam2("{config}", "{weights}", device="cuda")
pred = SAM2ImagePredictor(model)
pred.set_image(np.array(Image.open(sys.argv[1]).convert("RGB")))
box = np.array([float(v) for v in sys.argv[2:6]])
masks, scores, _ = pred.predict(box=box, multimask_output=False)
print("mask pixels:", int(masks[0].sum()), "predicted IoU:", float(scores[0]))
'''


def write_bundle(ws, model: Dict[str, Any], fmt: str, options: Dict[str, Any], export_result: Dict[str, Any],
                 out_dir: Path) -> Dict[str, Any]:
    from .registry import preprocessing_info
    weights = Path(export_result["path"]).name
    classes = model.get("classes") or []
    atomic_write_text(out_dir / "classes.txt", "\n".join(classes) + ("\n" if classes else ""))
    exp = ws.db.get("experiments", model["experiment_id"]) if model.get("experiment_id") else None
    evals = ws.db.query("SELECT split, kind, metrics_json, created_at FROM evaluations WHERE model_id = ? "
                        "ORDER BY created_at DESC LIMIT 5", (model["id"],))
    imgsz = int(options.get("imgsz", (exp or {}).get("config", {}).get("imgsz", 640) if exp else 640))
    card = {
        "model": {k: model.get(k) for k in ("id", "name", "version", "adapter", "task", "architecture", "origin",
                                             "sha256", "license", "created_at")},
        "export": {"format": fmt, "file": weights, "options": options,
                   "validation": export_result.get("validation"), "exported_at": time.time()},
        "classes": classes,
        "input_size": imgsz if model["adapter"] != "sam2" else 1024,
        "preprocessing": model.get("preprocessing") or preprocessing_info(model["adapter"], model["task"]),
        "training": {"experiment_id": model.get("experiment_id"), "dataset_version_id": model.get("dataset_version_id"),
                     "config": (exp or {}).get("config"), "augment": (exp or {}).get("augment"),
                     "seed": (exp or {}).get("seed")},
        "metrics": model.get("metrics") or {},
        "evaluations": evals,
    }
    atomic_write_json(out_dir / "model_card.json", card)
    if model["adapter"] == "sam2":
        from .adapters.sam2 import config_for_checkpoint
        example = _EXAMPLE_SAM2.format(config=config_for_checkpoint(weights, model.get("architecture", "")),
                                       weights=weights)
        reqs = ["torch", "sam2 (https://github.com/facebookresearch/sam2)", "numpy", "pillow"]
    elif fmt == "onnx":
        example, reqs = _EXAMPLE_ONNX.format(imgsz=imgsz, weights=weights), _REQS["onnx"]
    else:
        example, reqs = _EXAMPLE_ULTRA.format(weights=weights, task=model["task"], imgsz=imgsz), \
            _REQS.get(fmt, ["ultralytics"])
    atomic_write_text(out_dir / "predict_example.py", example)
    atomic_write_text(out_dir / "requirements.txt", "\n".join(reqs) + "\n")
    pre = card["preprocessing"]
    metrics = "\n".join(f"| {k} | {v:.4f} |" for k, v in sorted(card["metrics"].items())
                        if isinstance(v, (int, float))) or "| (none recorded) | |"
    readme = f"""# {model['name']} v{model['version']} — {fmt} export

* Architecture: `{model.get('architecture') or model['adapter']}` ({model['task']})
* Weights: `{weights}`  (source sha256 `{model.get('sha256', '')[:16]}…`)
* Classes ({len(classes)}): see `classes.txt`
* Input size: {card['input_size']}
* License of the architecture/weights: {model.get('license') or 'see upstream project'}

## Pre-processing
""" + "\n".join(f"* **{k}**: {v}" for k, v in pre.items()) + f"""

## Metrics recorded for this model
| metric | value |
|---|---|
{metrics}

## Running
```
pip install -r requirements.txt
python predict_example.py path/to/image.jpg{' x0 y0 x1 y1' if model['adapter'] == 'sam2' else ''}
```
"""
    if export_result.get("validation"):
        readme += f"\n## Export validation\n```\n{json.dumps(export_result['validation'], indent=2)}\n```\n"
    atomic_write_text(out_dir / "README.md", readme)
    return card


def export_model(ws, model_id: str, fmt: str, options: Optional[Dict[str, Any]] = None,
                 out_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Export + bundle. Returns {ok, path, bundle, message, validation}; records the attempt in `exports`."""
    from .adapters import get_adapter
    from .registry import ModelRegistry
    options = dict(options or {})
    reg = ModelRegistry(ws)
    model = reg.get(model_id)
    if model is None:
        raise KeyError(model_id)
    reg.require_trusted(model)
    adapter = get_adapter(model["adapter"])
    status = {f["id"]: f for f in format_status(adapter, model["task"])}
    export_id = new_id("exp_out_")
    bundle = Path(out_dir) if out_dir else ws.root / "exports" / f"{model['name']}_v{model['version']}_{fmt}_{export_id[-6:]}"
    row = dict(id=export_id, model_id=model_id, format=fmt, path=str(bundle), params_json=options,
               created_at=time.time())
    if fmt not in status:
        row.update(status="unsupported", message=f"{adapter.display_name} has no '{fmt}' export")
        ws.db.insert("exports", row)
        return {"ok": False, "message": row["message"]}
    if not status[fmt]["available"]:
        msg = (f"Missing package(s): {', '.join(status[fmt]['missing'])}. " if status[fmt]["missing"] else "") + \
              status[fmt]["note"]
        row.update(status="unsupported", message=msg.strip())
        ws.db.insert("exports", row)
        return {"ok": False, "message": row["message"]}
    try:
        res = adapter.export(model, fmt, options, bundle)
    except Exception as e:
        row.update(status="failed", message=f"{type(e).__name__}: {e}")
        ws.db.insert("exports", row)
        return {"ok": False, "message": row["message"]}
    if not res.get("ok"):
        row.update(status="failed", message=res.get("message", "export failed"))
        ws.db.insert("exports", row)
        return {"ok": False, "message": row["message"]}
    write_bundle(ws, model, fmt, options, res, bundle)
    val = res.get("validation") or {}
    msg = "Exported"
    if val.get("checked") and not val.get("match"):
        msg = "Exported, but validation found output differences — see model_card.json"
    row.update(status="completed", message=msg, path=str(bundle))
    ws.db.insert("exports", row)
    return {"ok": True, "path": res["path"], "bundle": str(bundle), "message": msg, "validation": val,
            "export_id": export_id}


def run_export_job(ctx) -> Dict[str, Any]:
    p = ctx.payload
    ctx.progress(0.05, message=f"exporting to {p['format']}")
    opts = dict(p.get("options") or {})
    opts.setdefault("device", ctx.device)
    res = export_model(ctx.ws, p["model_id"], p["format"], opts, Path(p["out_dir"]) if p.get("out_dir") else None)
    ctx.progress(1.0, message=res.get("message", ""))
    return res


def list_exports(ws, model_id: Optional[str] = None) -> List[Dict[str, Any]]:
    if model_id:
        return ws.db.query("SELECT * FROM exports WHERE model_id = ? ORDER BY created_at DESC", (model_id,))
    return ws.db.query("SELECT * FROM exports ORDER BY created_at DESC")
