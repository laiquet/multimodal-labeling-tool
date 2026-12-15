"""
Export functionality for YOLO and COCO formats.
"""
import json
import logging
import os
from pathlib import Path
from typing import List, Dict, Optional, Sequence
from datetime import datetime

from ..models import (
    Project, ImageEntry, PolygonAnnotation, BBoxAnnotation, OBBAnnotation, KeypointAnnotation,
    PolylineAnnotation, PointAnnotation,
)

log = logging.getLogger(__name__)


def _check_unique_stems(images: Sequence[ImageEntry]):
    """Raise ValueError if two images would get the same label file (e.g. a.jpg and a.png)."""
    seen: Dict[str, str] = {}
    clashes = []
    for img in images:
        key = Path(img.filename).stem.lower()
        if key in seen:
            clashes.append(f"{seen[key]} / {img.path}")
        else:
            seen[key] = img.path
    if clashes:
        raise ValueError("These images would share a label file name (use the split export, which "
                         "renames them):\n" + "\n".join(clashes[:10]))


def _coco_file_names(images: Sequence[ImageEntry]) -> List[str]:
    """
    COCO file_name per image: the bare file name, or, when two images share a
    name, the path relative to the folder all images have in common.
    """
    names = [img.filename for img in images]
    if len({n.lower() for n in names}) == len(names):
        return names
    try:
        root = os.path.commonpath([os.path.dirname(os.path.abspath(img.path)) for img in images])
        return [Path(os.path.relpath(img.path, root)).as_posix() for img in images]
    except ValueError:  # Different drives: fall back to full paths
        return [Path(img.path).as_posix() for img in images]


def parse_class_id(token: str) -> int:
    """
    A YOLO class id: "0", or a whole number written as a float ("0.0",
    "1.000") as some scripts save labels. Raises ValueError otherwise.
    """
    try:
        return int(token)
    except ValueError:
        value = float(token)
        if not value.is_integer() or value < 0:
            raise ValueError(f"invalid class id: {token!r}") from None
        return int(value)


class YOLOExporter:
    """
    Export annotations to YOLO format.
    
    Detection format: class cx cy w h (normalized)
    Segmentation format: class x1 y1 x2 y2 ... (normalized polygon)
    """
    
    TASKS = ("detect", "segment", "obb")
    
    @classmethod
    def export_detection(cls, project: Project, output_dir: str) -> bool:
        """Export to YOLO detection format."""
        return cls._export_flat(project, output_dir, "detect")
    
    @classmethod
    def export_segmentation(cls, project: Project, output_dir: str) -> bool:
        """Export to YOLO segmentation format."""
        return cls._export_flat(project, output_dir, "segment")
    
    @classmethod
    def export_obb(cls, project: Project, output_dir: str) -> bool:
        """Export to YOLO OBB format.
        
        OBB format: class_id x1 y1 x2 y2 x3 y3 x4 y4 (normalized)
        Each line has 4 corner points of the oriented bounding box.
        """
        return cls._export_flat(project, output_dir, "obb")
    
    @classmethod
    def _export_flat(cls, project: Project, output_dir: str, task: str) -> bool:
        """Write all label files into a single labels/ folder (no split)."""
        try:
            output_path = Path(output_dir)
            labels_dir = output_path / "labels"
            labels_dir.mkdir(parents=True, exist_ok=True)
            
            labeled = [img for img in project.images if img.labels]
            # Labels sit next to the original images here, so they must keep the image's name
            _check_unique_stems(labeled)

            # Write class names
            cls._write_classes(project, output_path)
            
            from .keypoint_io import ensure_image_size
            for image in labeled:
                ensure_image_size(image)  # Images never opened have no size yet
                label_file = labels_dir / (Path(image.filename).stem + ".txt")
                cls.write_label_file(label_file, cls.label_lines(image, task))
            
            return True
        
        except Exception:
            log.exception("YOLO export failed")
            return False
    
    @classmethod
    def write_label_file(cls, label_file: Path, lines: List[str]):
        with open(label_file, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines) + '\n' if lines else '')
    
    @classmethod
    def label_lines(cls, image: ImageEntry, task: str) -> List[str]:
        """Build the YOLO label lines for one image ('detect', 'segment' or 'obb')."""
        if image.width <= 0 or image.height <= 0:
            return []
        builder = {
            "detect": cls._detection_line,
            "segment": cls._segmentation_line,
            "obb": cls._obb_line,
        }[task]
        lines = []
        for ann in image.labels:
            if isinstance(ann, (PolylineAnnotation, PointAnnotation)):
                continue  # No YOLO equivalent
            line = builder(ann, image.width, image.height)
            if line:
                lines.append(line)
        return lines
    
    @staticmethod
    def _norm_points(points, width: int, height: int) -> str:
        coords = []
        for px, py in points:
            nx = max(0, min(1, px / width))
            ny = max(0, min(1, py / height))
            coords.extend([f"{nx:.6f}", f"{ny:.6f}"])
        return " ".join(coords)
    
    @classmethod
    def _detection_line(cls, ann, width: int, height: int) -> Optional[str]:
        if isinstance(ann, (PolygonAnnotation, OBBAnnotation)):
            # Convert polygon to bbox
            x, y, w, h = ann.get_bounding_box()
        else:
            x, y, w, h = ann.x, ann.y, ann.width, ann.height
        
        # Clip the corners to the image, then take center and size of what is
        # left (clipping center and size separately would grow the box)
        x0, x1 = max(0.0, x), min(float(width), x + w)
        y0, y1 = max(0.0, y), min(float(height), y + h)
        if x1 <= x0 or y1 <= y0:
            return None  # Entirely outside the image
        cx = (x0 + x1) / 2 / width
        cy = (y0 + y1) / 2 / height
        nw = (x1 - x0) / width
        nh = (y1 - y0) / height
        return f"{ann.class_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}"
    
    @classmethod
    def _segmentation_line(cls, ann, width: int, height: int) -> Optional[str]:
        if isinstance(ann, PolygonAnnotation) and ann.holes:
            from .shape_ops import single_ring
            points = single_ring(ann)  # Holes kept through keyhole bridges
        elif isinstance(ann, (PolygonAnnotation, OBBAnnotation)):
            points = ann.points
        else:
            # Convert bbox to polygon
            points = [
                (ann.x, ann.y),
                (ann.x + ann.width, ann.y),
                (ann.x + ann.width, ann.y + ann.height),
                (ann.x, ann.y + ann.height),
            ]
        return f"{ann.class_id} " + cls._norm_points(points, width, height)
    
    @classmethod
    def _obb_line(cls, ann, width: int, height: int) -> Optional[str]:
        if isinstance(ann, OBBAnnotation):
            # OBB: use the 4 corner points directly
            points = ann.points
        elif isinstance(ann, PolygonAnnotation):
            # Polygon: use the axis-aligned bounding box corners
            x, y, w, h = ann.get_bounding_box()
            points = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
        else:
            # BBox: use the 4 corners
            points = [
                (ann.x, ann.y),
                (ann.x + ann.width, ann.y),
                (ann.x + ann.width, ann.y + ann.height),
                (ann.x, ann.y + ann.height)
            ]
        if len(points) != 4:
            return None
        return f"{ann.class_id} " + cls._norm_points(points, width, height)
    
    @classmethod
    def _write_classes(cls, project: Project, output_path: Path,
                       splits: Optional[Dict[str, str]] = None):
        """
        Write classes.txt and data.yaml.
        
        splits maps 'train'/'val'/'test' to image folders relative to the
        dataset root. Without splits, everything points at images/.
        """
        # classes.txt
        classes_file = output_path / "classes.txt"
        with open(classes_file, 'w', encoding='utf-8') as f:
            for c in sorted(project.classes, key=lambda x: x.id):
                f.write(f"{c.name}\n")
        
        if splits is None:
            splits = {"train": "images", "val": "images"}
        
        # data.yaml for YOLO training
        data_yaml = output_path / "data.yaml"
        # Class ids may have gaps after deletions; YOLO needs ids 0..nc-1
        by_id = {c.id: c.name for c in project.classes}
        nc = max(by_id) + 1 if by_id else 0
        
        with open(data_yaml, 'w', encoding='utf-8') as f:
            f.write("# YOLO Dataset\n")
            f.write(f"# Generated: {datetime.now().isoformat()}\n\n")
            # No 'path:' key on purpose: Ultralytics then resolves the split
            # folders relative to this file, so the dataset can be moved
            # (e.g. uploaded to Colab / Google Drive) without editing it.
            for key in ("train", "val", "test"):
                if key in splits:
                    f.write(f"{key}: {splits[key]}\n")
            f.write(f"\nnc: {nc}\n")
            f.write("names:\n")
            for class_id in range(nc):
                name = by_id.get(class_id, f"class_{class_id}")
                f.write(f"  {class_id}: {json.dumps(name)}\n")
    
    @classmethod
    def import_labels(cls, label_file: str, image: ImageEntry, 
                      class_names: Optional[List[str]] = None):
        """
        Import YOLO labels from a .txt file.
        
        Supports both detection format (class cx cy w h) and 
        segmentation format (class x1 y1 x2 y2 ...).
        
        Args:
            label_file: Path to the .txt file
            image: ImageEntry to get dimensions from
            class_names: Optional list of class names by index
            
        Returns:
            Tuple of (annotations list, discovered_class_ids set)
        """
        from ..models import PolygonAnnotation, BBoxAnnotation
        
        annotations = []
        discovered_class_ids = set()
        
        if not os.path.exists(label_file):
            log.warning(f"Label file not found: {label_file}")
            return annotations, discovered_class_ids
        
        if image.width <= 0 or image.height <= 0:
            log.warning(f"Image dimensions not available: width={image.width}, height={image.height}")
            return annotations, discovered_class_ids
        
        log.debug(f"[YOLO Import] Importing from: {label_file}")
        log.debug(f"[YOLO Import] Image size: {image.width}x{image.height}")
        
        try:
            with open(label_file, 'r', encoding='utf-8-sig') as f:
                lines = f.readlines()
            
            log.debug(f"[YOLO Import] File has {len(lines)} lines")
            
            for line_num, line in enumerate(lines, 1):
                line = line.strip()
                if not line:
                    continue
                
                parts = line.split()
                if len(parts) < 5:
                    log.debug(f"[YOLO Import] Line {line_num}: skipped (only {len(parts)} parts)")
                    continue
                
                try:
                    class_id = parse_class_id(parts[0])
                    discovered_class_ids.add(class_id)
                    values = [float(v) for v in parts[1:]]
                except ValueError as ve:
                    log.debug(f"[YOLO Import] Line {line_num}: parse error: {ve}")
                    continue
                
                # Handle optional trailing confidence value
                # YOLO prediction output: class_id x1 y1 x2 y2 ... confidence
                # Confidence is the last float, making the total count odd
                confidence = None
                if len(values) % 2 == 1:
                    # Odd number of values — last value is confidence
                    confidence = values[-1]
                    values = values[:-1]
                    log.debug(f"[YOLO Import] Line {line_num}: stripped trailing confidence={confidence:.4f}")
                
                # Determine if detection (4 values) or segmentation (6+ values)
                if len(values) == 4:
                    # Detection format: cx cy w h (normalized)
                    cx, cy, w, h = values
                    
                    # Denormalize
                    cx *= image.width
                    cy *= image.height
                    w *= image.width
                    h *= image.height
                    
                    x = cx - w / 2
                    y = cy - h / 2
                    
                    class_name = class_names[class_id] if class_names and class_id < len(class_names) else f"class_{class_id}"
                    
                    ann = BBoxAnnotation(
                        class_id=class_id,
                        class_name=class_name,
                        confidence=confidence,
                        x=x,
                        y=y,
                        width=w,
                        height=h,
                    )
                    annotations.append(ann)
                    
                elif len(values) >= 6 and len(values) % 2 == 0:
                    # Segmentation format: x1 y1 x2 y2 ... (normalized polygon)
                    points = []
                    for i in range(0, len(values), 2):
                        px = values[i] * image.width
                        py = values[i + 1] * image.height
                        points.append((px, py))
                    
                    if len(points) >= 3:
                        class_name = class_names[class_id] if class_names and class_id < len(class_names) else f"class_{class_id}"
                        
                        ann = PolygonAnnotation(
                            class_id=class_id,
                            class_name=class_name,
                            confidence=confidence,
                            points=points,
                        )
                        annotations.append(ann)
                else:
                    log.debug(f"[YOLO Import] Line {line_num}: skipped ({len(values)} values, unrecognized format)")
            
            log.debug(f"[YOLO Import] Parsed {len(annotations)} annotations, class IDs: {discovered_class_ids}")
            return annotations, discovered_class_ids
            
        except Exception as e:
            log.warning(f"YOLO import error: {e}")
            import traceback
            traceback.print_exc()
            return [], set()
    
    @classmethod
    def import_obb_labels(cls, label_file: str, image: ImageEntry, 
                          class_names: Optional[List[str]] = None):
        """
        Import YOLO OBB labels from a .txt file.
        
        OBB format: class_id x1 y1 x2 y2 x3 y3 x4 y4 (normalized)
        
        Args:
            label_file: Path to the .txt file
            image: ImageEntry to get dimensions from
            class_names: Optional list of class names by index
            
        Returns:
            Tuple of (annotations list, discovered_class_ids set)
        """
        annotations = []
        discovered_class_ids = set()
        
        if not os.path.exists(label_file):
            log.warning(f"Label file not found: {label_file}")
            return annotations, discovered_class_ids
        
        if image.width <= 0 or image.height <= 0:
            log.warning("Image dimensions not available")
            return annotations, discovered_class_ids
        
        try:
            with open(label_file, 'r', encoding='utf-8') as f:
                lines = f.readlines()
            
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                
                parts = line.split()
                if len(parts) != 9:  # class_id + 4 pairs of x,y
                    continue
                
                try:
                    class_id = parse_class_id(parts[0])
                    values = [float(v) for v in parts[1:]]
                except ValueError as ve:
                    log.debug(f"[YOLO OBB Import] parse error: {ve}")
                    continue
                discovered_class_ids.add(class_id)

                # Denormalize 4 corner points
                points = []
                for i in range(0, 8, 2):
                    px = values[i] * image.width
                    py = values[i + 1] * image.height
                    points.append((px, py))
                
                class_name = class_names[class_id] if class_names and class_id < len(class_names) else f"class_{class_id}"
                
                ann = OBBAnnotation(
                    class_id=class_id,
                    class_name=class_name,
                    points=points,
                )
                annotations.append(ann)
            
            return annotations, discovered_class_ids
            
        except Exception as e:
            log.warning(f"YOLO OBB import error: {e}")
            return [], set()

    @classmethod
    def find_label_file(cls, image_path: str, labels_dir: Optional[str] = None) -> Optional[str]:
        """
        Find the corresponding YOLO label file for an image.
        
        Checks:
        1. Same directory as image with .txt extension
        2. ../labels/ directory relative to image
        3. Custom labels_dir if provided
        """
        image_path = Path(image_path)
        stem = image_path.stem
        
        # Check same directory
        same_dir_label = image_path.with_suffix('.txt')
        if same_dir_label.exists():
            return str(same_dir_label)
        
        # Check ../labels/ directory
        parent = image_path.parent
        labels_subdir = parent.parent / "labels" / (stem + ".txt")
        if labels_subdir.exists():
            return str(labels_subdir)
        
        # Check labels/ subdirectory in same folder
        labels_subdir2 = parent / "labels" / (stem + ".txt")
        if labels_subdir2.exists():
            return str(labels_subdir2)
        
        # Check custom labels_dir
        if labels_dir:
            custom_label = Path(labels_dir) / (stem + ".txt")
            if custom_label.exists():
                return str(custom_label)
        
        return None
    
    @classmethod
    def find_labelmap(cls, label_file_path: str) -> Optional[List[str]]:
        """
        Find and parse a labelmap.txt file near the given label file.
        
        The labelmap.txt contains one class name per line, where line
        number (0-indexed) corresponds to the class ID used in YOLO labels.
        
        Example labelmap.txt:
            spot
            crack
            stain
        
        Searches in these locations:
        1. Same directory as the label file
        2. Parent directory of the label file
        3. Grandparent directory (e.g. dataset root)
        4. Sibling 'labels' directory's parent
        
        Returns:
            List of class name strings (index = class ID), or None if not found.
        """
        label_path = Path(label_file_path)
        
        # Directories to search (in priority order)
        search_dirs = [
            label_path.parent,                    # Same dir as label file
            label_path.parent.parent,             # Parent dir (e.g. dataset root)
            label_path.parent.parent.parent,      # Grandparent (e.g. if labels/train/)
        ]
        
        # Also check for common names
        filenames = ["labelmap.txt", "classes.txt", "labels.txt"]
        
        for search_dir in search_dirs:
            for fname in filenames:
                candidate = search_dir / fname
                if candidate.exists():
                    try:
                        with open(candidate, 'r', encoding='utf-8-sig') as f:
                            names = [line.strip() for line in f if line.strip()]
                        if names:
                            log.debug(f"[YOLO Import] Found label map: {candidate} ({len(names)} classes)")
                            return names
                    except Exception as e:
                        log.debug(f"[YOLO Import] Error reading {candidate}: {e}")
        
        return None


def coco_rle(mask) -> dict:
    """COCO RLE ({"size", "counts"}) of a binary mask; compressed with pycocotools when installed."""
    import numpy as np
    mask = np.asarray(mask, dtype=np.uint8)
    try:
        from pycocotools import mask as mask_utils
        rle = mask_utils.encode(np.asfortranarray(mask))
        return {"size": [int(v) for v in rle["size"]], "counts": rle["counts"].decode("ascii")}
    except ImportError:
        flat = mask.flatten(order="F")
        change = np.flatnonzero(np.diff(flat)) + 1
        bounds = np.concatenate([[0], change, [flat.size]])
        counts = np.diff(bounds).tolist()
        if flat.size and flat[0] == 1:
            counts = [0] + counts
        return {"size": list(mask.shape), "counts": counts}


class COCOExporter:
    """
    Export/Import COCO format annotations.
    """
    
    @classmethod
    def export(cls, project: Project, output_file: str) -> bool:
        """Export to COCO JSON format."""
        try:
            coco = {
                "info": {
                    "description": project.name,
                    "version": "1.0",
                    "year": datetime.now().year,
                    "date_created": datetime.now().isoformat(),
                },
                "licenses": [],
                "images": [],
                "annotations": [],
                "categories": [],
            }
            
            from .keypoint_io import coco_category_fields, coco_keypoint_fields, ensure_image_size, export_attributes
            from .shape_ops import shape_mask
            skipped = 0

            # Categories (keypoint classes also list their keypoint names and skeleton)
            for c in project.classes:
                category = {
                    "id": c.id,
                    "name": c.name,
                    "supercategory": "",
                }
                if c.keypoints is not None:
                    category.update(coco_category_fields(c.keypoints))
                if c.attributes:
                    category["attributes"] = [a.to_dict() for a in c.attributes]
                coco["categories"].append(category)

            # Images and annotations
            file_names = _coco_file_names(project.images)
            ann_id = 1
            for img_idx, image in enumerate(project.images):
                img_id = img_idx + 1
                if image.labels:
                    ensure_image_size(image)  # Images never opened have no size yet

                coco_image = {
                    "id": img_id,
                    "file_name": file_names[img_idx],
                    "width": image.width,
                    "height": image.height,
                }
                if image.tags:
                    coco_image["tags"] = list(image.tags)
                coco["images"].append(coco_image)

                for ann in image.labels:
                    if isinstance(ann, (PolylineAnnotation, PointAnnotation)):
                        skipped += 1  # No COCO equivalent (CVAT XML / Datumaro keep them)
                        continue
                    coco_ann = {
                        "id": ann_id,
                        "image_id": img_id,
                        "category_id": ann.class_id,
                        "iscrowd": 0,
                    }
                    attributes = export_attributes(ann)
                    if attributes:
                        coco_ann["attributes"] = attributes

                    schema = project.keypoint_schema(ann.class_id)
                    if isinstance(ann, KeypointAnnotation) and schema is not None:
                        coco_ann["bbox"] = [ann.x, ann.y, ann.width, ann.height]
                        coco_ann["area"] = ann.area
                        coco_ann["segmentation"] = []
                        coco_ann.update(coco_keypoint_fields(ann, schema, image.width, image.height))
                    elif isinstance(ann, PolygonAnnotation) and ann.holes and image.width and image.height:
                        # Polygon lists can't express holes: use RLE of the mask
                        coco_ann["segmentation"] = coco_rle(shape_mask(ann, image.width, image.height))
                        coco_ann["bbox"] = list(ann.get_bounding_box())
                        coco_ann["area"] = ann.area
                    elif isinstance(ann, (PolygonAnnotation, OBBAnnotation)):
                        # Flatten polygon points
                        segmentation = []
                        for x, y in ann.points:
                            segmentation.extend([x, y])
                        coco_ann["segmentation"] = [segmentation]
                        
                        bbox = ann.get_bounding_box()
                        coco_ann["bbox"] = list(bbox)
                        coco_ann["area"] = ann.area
                    else:
                        coco_ann["bbox"] = [ann.x, ann.y, ann.width, ann.height]
                        coco_ann["area"] = ann.area
                        coco_ann["segmentation"] = []
                    
                    coco["annotations"].append(coco_ann)
                    ann_id += 1
            
            if project.tag_definitions:
                coco["info"]["image_tags"] = list(project.tag_definitions)
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(coco, f, indent=2, ensure_ascii=False)
            if skipped:
                log.info("COCO export: %d polyline/point labels left out (no COCO equivalent)", skipped)
            return True
            
        except Exception:
            log.exception("COCO export failed")
            return False
    
    @classmethod
    def import_annotations(cls, coco_file: str, project: Project) -> bool:
        """Import annotations from COCO JSON."""
        try:
            with open(coco_file, 'r', encoding='utf-8') as f:
                coco = json.load(f)
            
            # Build lookup maps
            cat_map = {c["id"]: c for c in coco.get("categories", [])}
            img_map = {img["id"]: img for img in coco.get("images", [])}
            
            # Update project classes
            for cat in coco.get("categories", []):
                if not project.get_class_by_id(cat["id"]):
                    project.add_class(cat["name"])
            
            # Group annotations by image
            anns_by_image: Dict[int, List] = {}
            for ann in coco.get("annotations", []):
                img_id = ann["image_id"]
                if img_id not in anns_by_image:
                    anns_by_image[img_id] = []
                anns_by_image[img_id].append(ann)
            
            # Match to project images and import
            for image in project.images:
                # Find matching COCO image
                for img_id, img_data in img_map.items():
                    if img_data["file_name"] == image.filename:
                        image.width = img_data.get("width", 0)
                        image.height = img_data.get("height", 0)
                        
                        for ann in anns_by_image.get(img_id, []):
                            cat = cat_map.get(ann["category_id"], {})
                            
                            if ann.get("segmentation") and ann["segmentation"]:
                                # Polygon annotation
                                seg = ann["segmentation"][0]
                                points = [(seg[i], seg[i+1]) 
                                         for i in range(0, len(seg), 2)]
                                
                                poly_ann = PolygonAnnotation(
                                    class_id=ann["category_id"],
                                    class_name=cat.get("name", ""),
                                    points=points,
                                )
                                image.add_annotation(poly_ann)
                            else:
                                # BBox annotation
                                bbox = ann["bbox"]
                                bbox_ann = BBoxAnnotation(
                                    class_id=ann["category_id"],
                                    class_name=cat.get("name", ""),
                                    x=bbox[0],
                                    y=bbox[1],
                                    width=bbox[2],
                                    height=bbox[3],
                                )
                                image.add_annotation(bbox_ann)
                        break
            
            return True
            
        except Exception as e:
            log.warning(f"COCO import error: {e}")
            return False


class SAM2Exporter:
    """
    Export annotations to SAM 2 format.
    
    SAM 2 uses per-image JSON files with RLE-encoded segmentation masks.
    Format:
    {
        "image": {"image_id": int, "file_name": str, "height": int, "width": int, ...},
        "annotations": [{"id": int, "bbox": [x,y,w,h], "area": float, "segmentation": {"counts": str, "size": [h,w]}}]
    }
    """
    
    @classmethod
    def export(cls, project: Project, output_dir: str) -> bool:
        """Export to SAM 2 format - one JSON file per image."""
        try:
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            _check_unique_stems([img for img in project.images if img.labels])

            from .keypoint_io import ensure_image_size
            for img_idx, image in enumerate(project.images):
                if not image.labels:
                    continue
                ensure_image_size(image)
                
                # Write JSON file for this image
                json_file = output_path / (Path(image.filename).stem + ".json")
                with open(json_file, 'w', encoding='utf-8') as f:
                    json.dump(cls.build_image_data(image, img_idx + 1), f, indent=2)
            
            return True
            
        except Exception:
            log.exception("SAM 2 export failed")
            return False
    
    @classmethod
    def build_image_data(cls, image: ImageEntry, image_id: int,
                         file_name: Optional[str] = None) -> dict:
        """Build the SAM 2 JSON content (image info + RLE masks) for one image."""
        sam2_data = {
            "image": {
                "image_id": image_id,
                "license": 1,
                "file_name": file_name or image.filename,
                "height": image.height,
                "width": image.width,
                "date_captured": datetime.now().isoformat(),
            },
            "annotations": []
        }
        
        ann_id = 1
        for ann in image.labels:
            if isinstance(ann, (PolylineAnnotation, PointAnnotation)):
                continue  # No mask
            if isinstance(ann, PolygonAnnotation) and ann.holes:
                from .shape_ops import shape_mask
                mask = shape_mask(ann, image.width, image.height)
                rle = cls._mask_to_rle(mask)
                bbox = ann.get_bounding_box()
                area = ann.area
            elif isinstance(ann, (PolygonAnnotation, OBBAnnotation)):
                # Convert polygon to mask then RLE
                mask = cls._polygon_to_mask(
                    ann.points, image.width, image.height
                )
                rle = cls._mask_to_rle(mask)
                bbox = ann.get_bounding_box()
                area = ann.area
            else:
                # BBox annotation - create rectangular mask
                mask = cls._bbox_to_mask(
                    ann.x, ann.y, ann.width, ann.height,
                    image.width, image.height
                )
                rle = cls._mask_to_rle(mask)
                bbox = (ann.x, ann.y, ann.width, ann.height)
                area = ann.area
            
            sam2_ann = {
                "id": ann_id,
                "category_id": ann.class_id,
                "bbox": list(bbox),
                "area": area,
                "segmentation": {
                    "counts": rle,
                    "size": [image.height, image.width]
                }
            }
            sam2_data["annotations"].append(sam2_ann)
            ann_id += 1
        
        return sam2_data
    
    @classmethod
    def _polygon_to_mask(cls, points: list, width: int, height: int):
        """Convert polygon points to binary mask."""
        import numpy as np
        try:
            import cv2
            pts = np.array(points, dtype=np.int32).reshape((-1, 1, 2))
            mask = np.zeros((height, width), dtype=np.uint8)
            cv2.fillPoly(mask, [pts], 1)
            return mask
        except ImportError:
            # Fallback without OpenCV
            mask = np.zeros((height, width), dtype=np.uint8)
            return mask
    
    @classmethod
    def _bbox_to_mask(cls, x: float, y: float, w: float, h: float, 
                      img_width: int, img_height: int):
        """Convert bounding box to binary mask."""
        import numpy as np
        mask = np.zeros((img_height, img_width), dtype=np.uint8)
        x1, y1 = int(max(0, x)), int(max(0, y))
        x2, y2 = int(min(img_width, x + w)), int(min(img_height, y + h))
        mask[y1:y2, x1:x2] = 1
        return mask
    
    @classmethod
    def _mask_to_rle(cls, mask) -> str:
        """
        Binary mask to uncompressed COCO-style RLE: run lengths in column-major
        order, alternating background/foreground and always starting with a
        (possibly empty) background run.
        """
        import numpy as np
        pixels = (np.asarray(mask).flatten(order='F') > 0).astype(np.int8)
        if pixels.size == 0:
            return ""
        # Positions where the value changes, plus both ends
        changes = np.flatnonzero(np.diff(pixels)) + 1
        bounds = np.concatenate(([0], changes, [pixels.size]))
        runs = np.diff(bounds).tolist()
        if pixels[0] == 1:
            runs = [0] + runs  # The first run must be background
        return " ".join(map(str, runs))
    
    @classmethod
    def import_labels(cls, json_file: str, image: ImageEntry, 
                      class_names: Optional[List[str]] = None) -> List:
        """
        Import SAM 2 labels from a JSON file.
        
        Args:
            json_file: Path to the SAM 2 JSON file
            image: ImageEntry to get dimensions from
            class_names: Optional list of class names by index
            
        Returns:
            List of PolygonAnnotation objects
        """
        annotations = []
        
        if not os.path.exists(json_file):
            log.warning(f"SAM 2 label file not found: {json_file}")
            return annotations
        
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            sam2_anns = data.get("annotations", [])
            
            for ann in sam2_anns:
                segmentation = ann.get("segmentation", {})
                rle_counts = segmentation.get("counts", "")
                size = segmentation.get("size", [0, 0])
                category_id = ann.get("category_id", 0)
                
                if not rle_counts or not size[0] or not size[1]:
                    continue
                
                # Decode RLE to mask
                mask = cls._rle_to_mask(rle_counts, size[0], size[1])
                
                # Convert mask to polygon
                points = cls._mask_to_polygon(mask)
                
                if len(points) >= 3:
                    class_name = class_names[category_id] if class_names and category_id < len(class_names) else f"class_{category_id}"
                    
                    poly_ann = PolygonAnnotation(
                        class_id=category_id,
                        class_name=class_name,
                        points=points,
                    )
                    annotations.append(poly_ann)
            
            return annotations
            
        except Exception as e:
            log.warning(f"SAM 2 import error: {e}")
            import traceback
            traceback.print_exc()
            return []
    
    @classmethod
    def _rle_to_mask(cls, rle_string: str, height: int, width: int):
        """Decode RLE string to binary mask."""
        import numpy as np
        
        runs = list(map(int, rle_string.split()))
        
        # Create empty mask (flattened, column-major)
        total_pixels = height * width
        pixels = np.zeros(total_pixels, dtype=np.uint8)
        
        # Decode RLE
        pos = 0
        value = 0  # Starts with 0 (background)
        for run_length in runs:
            pixels[pos:pos + run_length] = value
            pos += run_length
            value = 1 - value  # Toggle between 0 and 1
        
        # Reshape to mask (Fortran order)
        mask = pixels.reshape((height, width), order='F')
        return mask
    
    @classmethod
    def _mask_to_polygon(cls, mask) -> List[tuple[float, float]]:
        """Convert binary mask to polygon points using contours."""
        try:
            import cv2
            import numpy as np
            
            # Find contours
            contours, _ = cv2.findContours(
                mask.astype(np.uint8), 
                cv2.RETR_EXTERNAL, 
                cv2.CHAIN_APPROX_SIMPLE
            )
            
            if not contours:
                return []
            
            # Take largest contour
            largest = max(contours, key=cv2.contourArea)
            
            # Simplify and convert to points
            epsilon = 0.5
            approx = cv2.approxPolyDP(largest, epsilon, True)

            # Through pixel centers (pixel i spans [i, i+1) on the canvas)
            points = [(float(p[0][0]) + 0.5, float(p[0][1]) + 0.5) for p in approx]
            return points
            
        except ImportError:
            log.warning("OpenCV required for SAM 2 import")
            return []
    
    @classmethod
    def find_label_file(cls, image_path: str, labels_dir: Optional[str] = None) -> Optional[str]:
        """
        Find corresponding SAM 2 label file for an image: next to it,
        ../labels/, labels/, then the custom labels_dir.
        """
        image_path = Path(image_path)
        stem = image_path.stem

        for candidate in (image_path.with_suffix('.json'),
                          image_path.parent.parent / "labels" / (stem + ".json"),
                          image_path.parent / "labels" / (stem + ".json")):
            if candidate.exists():
                return str(candidate)

        # Check custom labels_dir
        if labels_dir:
            custom_label = Path(labels_dir) / (stem + ".json")
            if custom_label.exists():
                return str(custom_label)
        
        return None
