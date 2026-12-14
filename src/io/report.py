"""
Project measurements, per-object series across images (growth curves) and a
self-contained HTML report.

Each image uses its own scale when it has one (ImageEntry.mm_per_pixel),
else the project's (models.image_scale). Objects are followed across images
by their object ID (track_id), in image order.
"""
import base64
import html
import io
import logging
import math
import statistics
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from ..models import image_scale
from .measure import measure, is_plotted

log = logging.getLogger(__name__)


def project_measurements(project, appearance: bool = False, progress=None) -> List[dict]:
    """measure() for every image, with per-image scale, image index and tags."""
    from .keypoint_io import ensure_image_size
    rows = []
    for index, image in enumerate(project.images):
        if progress and not progress(index, len(project.images)):
            break
        labels = [a for a in image.annotations if is_plotted(a)]
        if not labels:
            continue
        ensure_image_size(image)
        pixels = None
        if appearance:
            from .image_io import imread
            pixels = imread(image.path)
        scale = image_scale(project, image)
        for row in measure(image.filename, labels, image.width, image.height, mm_per_pixel=scale,
                           image_bgr=pixels, image_tags=image.tags):
            row["image_index"] = index
            row["mm_per_pixel"] = scale or ""
            rows.append(row)
    return rows


def _size(row: dict, unit: str):
    """(area, length) in mm when the row has a scale, else pixels."""
    if unit == "mm" and row.get("area_mm2", "") != "":
        return float(row["area_mm2"]), float(row["length_mm"])
    return float(row["area_px"]), float(row["length_px"])


def report_unit(rows: List[dict]) -> str:
    """mm when every measured row has a scale, else px (mixing them would mislead)."""
    return "mm" if rows and all(r.get("area_mm2", "") != "" for r in rows) else "px"


def track_series(rows: List[dict], unit: Optional[str] = None) -> Dict[int, List[dict]]:
    """track_id -> [{image_index, image, class_name, area, length}] in image order."""
    unit = unit or report_unit(rows)
    series = defaultdict(list)
    for row in rows:
        if row.get("track_id", "") == "":
            continue
        area, length = _size(row, unit)
        series[int(row["track_id"])].append({"image_index": row["image_index"], "image": row["image"],
                                             "class_name": row["class_name"], "area": area, "length": length})
    for points in series.values():
        points.sort(key=lambda p: p["image_index"])
    return dict(sorted(series.items()))


def growth_summary(series: Dict[int, List[dict]]) -> List[dict]:
    """Per object: first/last size, relative change and mean change per image step."""
    out = []
    for track, points in series.items():
        first, last = points[0], points[-1]
        steps = max(1, last["image_index"] - first["image_index"])
        change = (last["area"] - first["area"]) / first["area"] if first["area"] else float("nan")
        out.append({
            "track_id": track, "class_name": first["class_name"], "images": len(points),
            "first_image": first["image"], "last_image": last["image"],
            "first_area": first["area"], "last_area": last["area"],
            "area_change": change, "area_change_per_step": (last["area"] - first["area"]) / steps,
            "first_length": first["length"], "last_length": last["length"],
        })
    return out


def class_summary(rows: List[dict], unit: Optional[str] = None) -> List[dict]:
    unit = unit or report_unit(rows)
    by_class = defaultdict(list)
    for row in rows:
        by_class[row["class_name"]].append(_size(row, unit))
    out = []
    for name, sizes in sorted(by_class.items()):
        areas = [a for a, _ in sizes]
        lengths = [n for _, n in sizes]
        out.append({
            "class_name": name, "count": len(sizes),
            "area_mean": statistics.fmean(areas), "area_median": statistics.median(areas),
            "area_sd": statistics.stdev(areas) if len(areas) > 1 else 0.0,
            "length_mean": statistics.fmean(lengths), "length_max": max(lengths),
        })
    return out


# HTML ---------------------------------------------------------------------------

def _png(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _charts(rows, series, unit) -> List[tuple]:
    try:
        import matplotlib
        matplotlib.use("Agg", force=False)
        from matplotlib.figure import Figure
    except ImportError:
        return []
    charts = []
    area_label = "area (mm²)" if unit == "mm" else "area (px²)"
    by_class = defaultdict(list)
    for row in rows:
        by_class[row["class_name"]].append(_size(row, unit)[0])
    by_class = {k: [v for v in vals if v > 0] for k, vals in by_class.items()}
    by_class = {k: v for k, v in by_class.items() if v}
    if by_class:
        fig = Figure(figsize=(7, 3.6))
        ax = fig.subplots()
        for name, values in by_class.items():
            ax.hist(values, bins=30, alpha=0.6, label=name)
        ax.set_xlabel(area_label)
        ax.set_ylabel("objects")
        ax.set_title("Object size by class")
        if len(by_class) > 1:
            ax.legend(fontsize=8)
        charts.append(("Object size by class", _png(fig)))
    multi = {k: v for k, v in series.items() if len(v) > 1}
    if multi:
        fig = Figure(figsize=(7, 3.8))
        ax = fig.subplots()
        for track, points in list(multi.items())[:30]:
            ax.plot([p["image_index"] + 1 for p in points], [p["area"] for p in points], marker="o",
                    markersize=3, linewidth=1.2, label=f"#{track}")
        ax.set_xlabel("image (in project order)")
        ax.set_ylabel(area_label)
        ax.set_title("Size of each object across images")
        if len(multi) <= 12:
            ax.legend(fontsize=7, ncol=2)
        charts.append(("Growth curves", _png(fig)))
    return charts


def _table(headers: List[str], rows: List[list]) -> str:
    head = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(_fmt(v))}</td>" for v in row) + "</tr>" for row in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def _fmt(v) -> str:
    if isinstance(v, float):
        if math.isnan(v):
            return "–"
        return f"{v:,.2f}" if abs(v) >= 0.01 or v == 0 else f"{v:.4g}"
    return str(v)


CSS = """
body{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;margin:32px auto;max-width:1000px;color:#1d1d1f;
line-height:1.45;padding:0 16px}h1{font-size:24px;margin-bottom:4px}h2{font-size:18px;margin-top:32px;
border-bottom:1px solid #ddd;padding-bottom:4px}.meta{color:#666;font-size:13px}table{border-collapse:collapse;
width:100%;font-size:13px;margin:8px 0}th,td{padding:4px 8px;border-bottom:1px solid #eee;text-align:right}
th:first-child,td:first-child{text-align:left}th{background:#f6f6f6;font-weight:600}img{max-width:100%}
.note{color:#666;font-size:12px}
"""


def write_html_report(project, path: str, rows: Optional[List[dict]] = None, max_rows: int = 2000) -> dict:
    """Write the report; returns counts. `rows` defaults to project_measurements(project)."""
    rows = project_measurements(project) if rows is None else rows
    unit = report_unit(rows)
    series = track_series(rows, unit)
    growth = growth_summary({k: v for k, v in series.items() if len(v) > 1})
    a_unit = "mm²" if unit == "mm" else "px²"
    l_unit = unit
    scaled = sum(1 for img in project.images if image_scale(project, img))
    parts = [f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{html.escape(project.name)} – "
             f"measurements</title><style>{CSS}</style></head><body>",
             f"<h1>{html.escape(project.name or 'Project')}: measurements</h1>",
             f"<p class='meta'>{len(project.images)} images · {len({r['image'] for r in rows})} with labels · "
             f"{len(rows)} objects · {scaled} image(s) with a scale · sizes in {a_unit} / {l_unit} · "
             f"generated {datetime.now():%Y-%m-%d %H:%M}</p>"]
    if unit == "px" and scaled:
        parts.append("<p class='note'>Some images have no scale, so all sizes are given in pixels.</p>")

    parts.append("<h2>Per class</h2>")
    parts.append(_table(["Class", "Objects", f"Mean area ({a_unit})", f"Median area ({a_unit})",
                         f"SD area ({a_unit})", f"Mean length ({l_unit})", f"Max length ({l_unit})"],
                        [[c["class_name"], c["count"], c["area_mean"], c["area_median"], c["area_sd"],
                          c["length_mean"], c["length_max"]] for c in class_summary(rows, unit)]))

    for title, png in _charts(rows, series, unit):
        parts.append(f"<h2>{html.escape(title)}</h2><img alt='{html.escape(title)}' src='data:image/png;base64,{png}'>")

    if growth:
        parts.append("<h2>Objects followed across images</h2>")
        parts.append(_table(["Object ID", "Class", "Images", "First image", "Last image",
                             f"First area ({a_unit})", f"Last area ({a_unit})", "Change", f"Per image ({a_unit})"],
                            [[f"#{g['track_id']}", g["class_name"], g["images"], g["first_image"], g["last_image"],
                              g["first_area"], g["last_area"],
                              "–" if math.isnan(g["area_change"]) else f"{g['area_change']:+.1%}",
                              g["area_change_per_step"]] for g in growth]))
    elif any(r.get("track_id", "") != "" for r in rows):
        parts.append("<p class='note'>No object ID appears on more than one image, so there are no growth curves.</p>")

    parts.append("<h2>All objects</h2>")
    shown = rows[:max_rows]
    parts.append(_table(["Image", "#", "Object ID", "Class", "Type", f"Area ({a_unit})", f"Length ({l_unit})",
                         f"Breadth ({l_unit})", "Circularity"],
                        [[r["image"], r["object"], r["track_id"], r["class_name"], r["type"],
                          _size(r, unit)[0], _size(r, unit)[1],
                          float(r["breadth_mm"] if unit == "mm" else r["breadth_px"]), r["circularity"]]
                         for r in shown]))
    if len(rows) > max_rows:
        parts.append(f"<p class='note'>First {max_rows} of {len(rows)} objects; export the CSV for all of them.</p>")
    parts.append("</body></html>")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(parts), encoding="utf-8")
    return {"objects": len(rows), "tracks": len(growth), "unit": unit}
