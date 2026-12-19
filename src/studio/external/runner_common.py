"""
Shared by the runner scripts that run inside a framework's own environment
(DeepLabCut, MMPose). Standard library only: these scripts must not import
the app (its packages live in another environment).

Protocol (one JSON object per line on stdout, prefixed with "@@STUDIO "):
    {"event": "log", "message": ...}
    {"event": "progress", "fraction": 0..1, "epoch": n, "total": n, "message": ...}
    {"event": "epoch", "epoch": n, "metrics": {...}}
    {"event": "checkpoint", "best": path, "last": path}
    {"event": "done", "status": completed|stopped|failed, "best": path, "last": path,
     "metrics": {...}, "message": ...}
    {"event": "result", "id": ..., "predictions": [...]}     (serve mode)
    {"event": "ready"}                                       (serve mode)
Everything else on stdout/stderr is the framework's own output and goes to the
job log as it is.

Stopping: the app creates the file named by --stop-file; runners check it
between iterations and stop gracefully (checkpoints kept).
"""
import json
import math
import os
import sys
import zipfile

PREFIX = "@@STUDIO "


def emit(event, **data):
    data["event"] = event
    sys.stdout.write(PREFIX + json.dumps(_safe(data)) + "\n")
    sys.stdout.flush()


def log(message):
    emit("log", message=str(message))


def _safe(o):
    if isinstance(o, dict):
        return {str(k): _safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_safe(v) for v in o]
    if isinstance(o, float):
        return None if math.isnan(o) or math.isinf(o) else o
    if hasattr(o, "item"):           # numpy scalars
        try:
            return _safe(o.item())
        except Exception:
            return str(o)
    if hasattr(o, "tolist"):         # numpy arrays
        return _safe(o.tolist())
    if isinstance(o, (str, int, bool)) or o is None:
        return o
    return str(o)


def stop_requested(stop_file):
    return bool(stop_file) and os.path.exists(stop_file)


def read_job(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_bundle(path, files, meta):
    """A model bundle: a zip with the framework's files and meta.json (what the predictor needs)."""
    tmp = path + ".tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:
        for arcname, src in files.items():
            z.write(src, arcname)
        z.writestr("meta.json", json.dumps(_safe(meta), indent=2))
    os.replace(tmp, path)
    return path


def open_bundle(path, cache_dir):
    """Extract a bundle once (keyed by its size and mtime); returns (folder, meta)."""
    st = os.stat(path)
    folder = os.path.join(cache_dir, "%s_%d_%d" % (os.path.splitext(os.path.basename(path))[0], st.st_size,
                                                   int(st.st_mtime)))
    if not os.path.isfile(os.path.join(folder, "meta.json")):
        os.makedirs(folder, exist_ok=True)
        with zipfile.ZipFile(path) as z:
            for name in z.namelist():   # refuse paths that would escape the folder
                target = os.path.realpath(os.path.join(folder, name))
                if not target.startswith(os.path.realpath(folder) + os.sep):
                    raise ValueError("Unsafe path in model bundle: " + name)
            z.extractall(folder)
    with open(os.path.join(folder, "meta.json"), "r", encoding="utf-8") as f:
        return folder, json.load(f)


def serve(handler):
    """
    Prediction server: reads one JSON request per line on stdin
    ({"id": ..., "image": path, "boxes": [[x, y, w, h], ...] or null}) and answers
    {"event": "result", "id": ..., "predictions": [...]} (or "error").
    """
    emit("ready")
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except ValueError:
            continue
        if req.get("cmd") == "quit":
            break
        try:
            emit("result", id=req.get("id"), predictions=handler(req))
        except Exception as e:  # report and keep serving
            emit("error", id=req.get("id"), message="%s: %s" % (type(e).__name__, e))
