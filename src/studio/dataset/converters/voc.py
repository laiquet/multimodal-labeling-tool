"""
Pascal VOC XML import / export (bounding boxes).

VOC boxes use 1-based inclusive pixel indices (xmin..xmax); internally boxes
are continuous [x, x+w) with pixel i covering [i, i+1), so
x = xmin - 1, w = xmax - xmin + 1. VOC segmentation PNGs
(SegmentationObject / SegmentationClass) are read by masks.import_masks.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional
from xml.sax.saxutils import escape

from ..manifest import DatasetManifest, Instance, KIND_BBOX
from .common import ClassTable, ImportReport, find_images, new_record, stable_instance_id, finish


def _parse_xml(path: Path):
    # defusedxml is not a dependency; the stdlib parser does not resolve external
    # entities, and entity-expansion is bounded by the size limit below.
    import xml.etree.ElementTree as ET
    if path.stat().st_size > 5 * 1024 * 1024:
        raise ValueError("annotation XML too large")
    text = path.read_text(encoding="utf-8", errors="replace")
    if "<!ENTITY" in text:
        raise ValueError("XML entities are not allowed")
    return ET.fromstring(text)


def import_voc(images_dir: Path, annotations_dir: Optional[Path] = None) -> tuple:
    images_dir = Path(images_dir)
    annotations_dir = Path(annotations_dir) if annotations_dir else None
    classes = ClassTable()
    report = ImportReport()
    manifest = DatasetManifest(name=images_dir.name)
    for img_path in find_images(images_dir):
        try:
            rec = new_record(img_path)
        except Exception as e:
            report.skipped_images += 1
            report.warn(f"{img_path.name}: unreadable ({e})")
            continue
        candidates = [img_path.with_suffix(".xml")]
        if annotations_dir:
            candidates.insert(0, annotations_dir / (img_path.stem + ".xml"))
        candidates.append(img_path.parent.parent / "Annotations" / (img_path.stem + ".xml"))
        xml = next((c for c in candidates if c.exists()), None)
        if xml is not None:
            try:
                root = _parse_xml(xml)
            except Exception as e:
                report.warn(f"{xml.name}: {e}")
                root = None
            for n, obj in enumerate(root.findall("object") if root is not None else []):
                name = (obj.findtext("name") or "object").strip()
                bb = obj.find("bndbox")
                if bb is None:
                    report.skipped_instances += 1
                    continue
                try:
                    x0, y0 = float(bb.findtext("xmin")), float(bb.findtext("ymin"))
                    x1, y1 = float(bb.findtext("xmax")), float(bb.findtext("ymax"))
                except (TypeError, ValueError):
                    report.skipped_instances += 1
                    continue
                x, y, w, h = x0 - 1, y0 - 1, x1 - x0 + 1, y1 - y0 + 1
                if w <= 0 or h <= 0:
                    report.skipped_instances += 1
                    continue
                rec.instances.append(Instance(stable_instance_id(rec.image_id, xml.name, n), classes.index(name),
                                              KIND_BBOX, [x, y, w, h], area=w * h))
                report.instances += 1
        manifest.images.append(rec)
        report.images += 1
    return finish(manifest, classes), report


def export_voc(manifest: DatasetManifest, out_dir: Path, splits=None) -> int:
    """One XML per image (all instance kinds exported as their bounding boxes)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    names = {c.index: c.name for c in manifest.classes}
    wanted = set(splits) if splits else None
    written = 0
    for im in manifest.images:
        if wanted is not None and im.split not in wanted:
            continue
        objs = []
        for inst in im.instances:
            x, y, w, h = inst.bbox
            xmin = max(1, int(round(x)) + 1)
            ymin = max(1, int(round(y)) + 1)
            xmax = min(im.width, int(round(x + w)))
            ymax = min(im.height, int(round(y + h)))
            if xmax < xmin or ymax < ymin:
                continue
            objs.append(
                f"  <object>\n    <name>{escape(names.get(inst.class_index, str(inst.class_index)))}</name>\n"
                f"    <pose>Unspecified</pose>\n    <truncated>0</truncated>\n    <difficult>0</difficult>\n"
                f"    <bndbox><xmin>{xmin}</xmin><ymin>{ymin}</ymin><xmax>{xmax}</xmax><ymax>{ymax}</ymax></bndbox>\n"
                f"  </object>\n")
        xml = (f"<annotation>\n  <filename>{escape(im.file_name)}</filename>\n"
               f"  <size><width>{im.width}</width><height>{im.height}</height><depth>3</depth></size>\n"
               + "".join(objs) + "</annotation>\n")
        (out_dir / (Path(im.file_name).stem + ".xml")).write_text(xml, encoding="utf-8")
        written += 1
    return written
