"""
Read DeepLabCut labelled data (no DeepLabCut installation needed).

A DeepLabCut project looks like:

    <project>/config.yaml                       bodyparts, skeleton, scorer, ...
    <project>/labeled-data/<video>/img001.png
    <project>/labeled-data/<video>/CollectedData_<scorer>.csv   (and .h5)

read_dlc() accepts the project folder, its config.yaml, a labeled-data
folder, a video's folder, or one CollectedData file, and returns every
labelled frame with its keypoints.

CSV layouts (both are read):
  - single animal: header rows scorer / bodyparts / coords
  - multi-animal:  header rows scorer / individuals / bodyparts / coords
  - the image is one column ("labeled-data/video/img001.png", DeepLabCut < 2.2)
    or three index columns ("labeled-data", "video", "img001.png")
Missing keypoints are empty cells or NaN. An .h5 file is read through its
sibling .csv (DeepLabCut writes both), or with pandas + PyTables otherwise.
"""
import csv
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

log = logging.getLogger(__name__)

Point = Optional[Tuple[float, float]]


@dataclass
class DlcFrame:
    rel_path: str                                   # as stored, e.g. "labeled-data/video1/img001.png"
    image_path: str                                 # resolved on disk ("" when the file is missing)
    # individual name -> one (x, y) or None per bodypart (single-animal projects use "animal")
    instances: Dict[str, List[Point]] = field(default_factory=dict)


@dataclass
class DlcData:
    project_root: str = ""
    task: str = ""
    scorer: str = ""
    bodyparts: List[str] = field(default_factory=list)
    skeleton: List[Tuple[int, int]] = field(default_factory=list)   # bodypart index pairs
    multianimal: bool = False
    frames: List[DlcFrame] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    files: List[str] = field(default_factory=list)                  # CollectedData files read

    @property
    def labelled_points(self) -> int:
        return sum(1 for f in self.frames for pts in f.instances.values() for p in pts if p is not None)


SINGLE = "animal"


def _load_config(path: Path) -> dict:
    import yaml
    with open(path, "r", encoding="utf-8-sig") as f:
        return yaml.safe_load(f) or {}


def _find_config(start: Path) -> Optional[Path]:
    """config.yaml in `start` or up to three folders above (a labeled-data/<video> folder is two below)."""
    folder = start if start.is_dir() else start.parent
    for _ in range(4):
        cand = folder / "config.yaml"
        if cand.is_file():
            return cand
        folder = folder.parent
    return None


def _collected_files(path: Path) -> List[Path]:
    """CollectedData files for the given path (CSV preferred over the H5 of the same name)."""
    if path.is_file() and path.name != "config.yaml":
        return [path]
    root = path.parent if path.is_file() else path
    if (root / "labeled-data").is_dir():
        # DeepLabCut reads only labeled-data/<video>/CollectedData_*: a file straight in labeled-data/
        # (a merged copy some tools leave there) or deeper would repeat frames, often on another scale
        found = sorted((root / "labeled-data").glob("*/CollectedData_*"))
    else:
        # Copies DeepLabCut makes of the labels (training sets, models, evaluations) are not labels
        skip = {"training-datasets", "dlc-models", "dlc-models-pytorch", "evaluation-results",
                "evaluation-results-pytorch"}
        found = []
        for f in sorted(root.rglob("CollectedData_*")):
            folders = [part.lower() for part in f.relative_to(root).parts[:-1]]
            if skip.intersection(folders):
                continue
            if "labeled-data" in folders and f.parent.parent.name.lower() != "labeled-data":
                continue  # under a labeled-data folder, only labeled-data/<video>/ holds labels
            found.append(f)
    files: Dict[Path, Path] = {}
    for f in found:
        if f.suffix.lower() not in (".csv", ".h5"):
            continue
        key = f.with_suffix("")
        if key not in files or f.suffix.lower() == ".csv":
            files[key] = f
    return sorted(files.values())


def _num(text) -> Optional[float]:
    if text is None:
        return None
    text = str(text).strip()
    if not text or text.lower() == "nan":
        return None
    try:
        v = float(text)
    except ValueError:
        return None
    return None if math.isnan(v) else v


def _rows_from_h5(path: Path) -> List[List[str]]:
    """The same rows a DeepLabCut CSV has, from an .h5 (needs pandas + PyTables)."""
    sibling = path.with_suffix(".csv")
    if sibling.is_file():
        return _read_csv_rows(sibling)
    try:
        import pandas as pd
        df = pd.read_hdf(path)
    except Exception as e:
        raise ValueError(f"{path.name}: can't read the .h5 file ({e}). Keep the CollectedData .csv next to it "
                         "(DeepLabCut writes both), or install pandas and tables.") from None
    cols = df.columns
    levels = list(cols.names)
    rows = []
    n_index = df.index.nlevels
    for li, name in enumerate(levels):
        rows.append([name] + [""] * (n_index - 1) + [str(c[li]) for c in cols])
    for idx, values in zip(df.index, df.to_numpy()):
        idx = list(idx) if isinstance(idx, tuple) else [idx]
        rows.append([str(i) for i in idx] + ["" if v != v else str(v) for v in values])
    return rows


def _read_csv_rows(path: Path) -> List[List[str]]:
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return [row for row in csv.reader(f)]


def _parse_rows(rows: List[List[str]], source: str, data: DlcData) -> List[Tuple[str, Dict[str, List[Point]],
                                                                                  List[str]]]:
    """[(relative image path, {individual: points}, bodyparts in column order)] for one file."""
    header: Dict[str, List[str]] = {}
    body_start = None
    for i, row in enumerate(rows[:6]):
        if not row:
            continue
        key = row[0].strip().lower()
        if key in ("scorer", "individuals", "bodyparts", "coords"):
            header[key] = row
            if key == "coords":
                body_start = i + 1
                break
    if "bodyparts" not in header or "coords" not in header or body_start is None:
        raise ValueError(f"{source}: not a DeepLabCut CollectedData file (no bodyparts / coords header rows)")
    coords = header["coords"]
    n_index = next((j for j, c in enumerate(coords) if j > 0 and c.strip().lower() in ("x", "y", "likelihood")),
                   None)
    if n_index is None:
        raise ValueError(f"{source}: no x / y columns")
    parts_row = header["bodyparts"]
    indiv_row = header.get("individuals")
    # column -> (individual, bodypart, coord)
    columns = []
    order: List[str] = []
    for j in range(n_index, len(coords)):
        coord = coords[j].strip().lower()
        part = parts_row[j].strip() if j < len(parts_row) else ""
        indiv = (indiv_row[j].strip() if indiv_row and j < len(indiv_row) else SINGLE) or SINGLE
        columns.append((indiv, part, coord))
        if part and part not in order:
            order.append(part)

    out = []
    for row in rows[body_start:]:
        if not row or not any(c.strip() for c in row):
            continue
        rel = "/".join(c.strip().replace("\\", "/") for c in row[:n_index] if c.strip())
        points: Dict[str, Dict[str, List[Optional[float]]]] = {}
        for j, (indiv, part, coord) in enumerate(columns):
            if coord not in ("x", "y"):
                continue
            v = _num(row[n_index + j] if n_index + j < len(row) else None)
            points.setdefault(indiv, {}).setdefault(part, [None, None])[0 if coord == "x" else 1] = v
        per_indiv: Dict[str, List[Point]] = {}
        for indiv, parts in points.items():
            per_indiv[indiv] = [(xy[0], xy[1]) if xy[0] is not None and xy[1] is not None else None
                                for xy in (parts.get(p, [None, None]) for p in order)]
        out.append((rel, per_indiv, order))
    return out


def read_dlc(path: str) -> DlcData:
    """Every labelled frame of a DeepLabCut project / labeled-data folder / CollectedData file."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(path)
    data = DlcData()
    config_path = p if p.name == "config.yaml" else _find_config(p)
    if config_path is None and p.is_dir():
        # A folder that holds the project (e.g. an unpacked download): use the project inside it
        inner = [c for c in p.glob("*/config.yaml") if (c.parent / "labeled-data").is_dir()]
        if len(inner) == 1:
            config_path = inner[0]
            p = config_path.parent
    cfg = _load_config(config_path) if config_path else {}
    if config_path:
        data.project_root = str(config_path.parent)
    data.task = str(cfg.get("Task") or "").strip()
    data.scorer = str(cfg.get("scorer") or "").strip()
    data.multianimal = bool(cfg.get("multianimalproject"))
    cfg_parts = cfg.get("bodyparts")
    if data.multianimal or cfg_parts == "MULTI!":
        data.multianimal = True
        cfg_parts = list(cfg.get("multianimalbodyparts") or [])
        if cfg.get("uniquebodyparts"):
            data.warnings.append("Unique (per-frame) bodyparts of the multi-animal project are left out: "
                                 + ", ".join(map(str, cfg["uniquebodyparts"])))
    cfg_parts = [str(b) for b in (cfg_parts or [])]

    files = _collected_files(p if p.name != "config.yaml" else p.parent)
    if not files:
        raise ValueError(f"No CollectedData_*.csv / .h5 files found under {path}")
    data.files = [str(f) for f in files]

    file_order: List[str] = []
    parsed = []
    for f in files:
        rows = _rows_from_h5(f) if f.suffix.lower() == ".h5" else _read_csv_rows(f)
        for rel, per_indiv, order in _parse_rows(rows, f.name, data):
            parsed.append((f, rel, per_indiv, order))
            for b in order:
                if b not in file_order:
                    file_order.append(b)
    data.bodyparts = cfg_parts or file_order
    missing_cols = [b for b in data.bodyparts if b not in file_order]
    if missing_cols:
        data.warnings.append("Bodyparts in config.yaml without columns in the labels: " + ", ".join(missing_cols))

    index = {b: i for i, b in enumerate(data.bodyparts)}
    for a, b in cfg.get("skeleton") or []:
        if str(a) in index and str(b) in index and str(a) != str(b):
            data.skeleton.append((index[str(a)], index[str(b)]))

    root = Path(data.project_root) if data.project_root else None
    for f, rel, per_indiv, order in parsed:
        image = _resolve_image(rel, f, root)
        frame = DlcFrame(rel_path=rel, image_path=str(image) if image else "")
        for indiv, pts in per_indiv.items():
            if data.multianimal and indiv == "single":
                continue  # unique bodyparts (see warning)
            by_name = dict(zip(order, pts))
            frame.instances[indiv] = [by_name.get(b) for b in data.bodyparts]
        if not frame.image_path:
            data.warnings.append(f"Image not found: {rel}")
        data.frames.append(frame)
    return data


def _resolve_image(rel: str, label_file: Path, root: Optional[Path]) -> Optional[Path]:
    rel_path = Path(rel)
    candidates = []
    if rel_path.is_absolute():
        candidates.append(rel_path)
    if root is not None:
        candidates.append(root / rel_path)
    candidates.append(label_file.parent / rel_path.name)             # next to the CollectedData file
    candidates.append(label_file.parent.parent.parent / rel_path)    # <project>/labeled-data/<video>/file
    for c in candidates:
        if c.is_file():
            return c.resolve()
    return None


def box_from_points(points: Sequence[Point], width: int = 0, height: int = 0,
                    margin: float = 0.1, min_pad: float = 4.0) -> Optional[Tuple[float, float, float, float]]:
    """x, y, w, h around the labelled points with a margin (DeepLabCut has no boxes; pose models need one)."""
    found = [q for q in points if q is not None]
    if not found:
        return None
    xs = [q[0] for q in found]
    ys = [q[1] for q in found]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    px = max(min_pad, (x1 - x0) * margin)
    py = max(min_pad, (y1 - y0) * margin)
    x0, y0, x1, y1 = x0 - px, y0 - py, x1 + px, y1 + py
    if width > 0 and height > 0:
        x0, y0 = max(0.0, x0), max(0.0, y0)
        x1, y1 = min(float(width), x1), min(float(height), y1)
    return x0, y0, x1 - x0, y1 - y0
