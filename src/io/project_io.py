"""
Project I/O for saving and loading projects.

File format notes
- Image paths are stored relative to the project file ("path") so a project
  folder can be moved together with its images, plus the absolute path
  ("abs_path") as a fallback when only the project file is moved.
- Version 1.1: shape coordinates are in the EXIF-oriented frame (the image as
  displayed). Version 1.0 files are converted on load.
"""
import hashlib
import json
import logging
import os
import tempfile
from pathlib import Path
from typing import List, Optional

from ..models import (
    Project, ImageEntry, PolygonAnnotation, BBoxAnnotation, OBBAnnotation,
    ClassDefinition, AnnotationSource, LabelStatus,
    Keypoint, KeypointSchema, KeypointAnnotation,
    PolylineAnnotation, PointAnnotation, AttributeDef,
)

log = logging.getLogger(__name__)

FORMAT_VERSION = "1.1"


class ProjectLoadError(Exception):
    """The project file could not be read at all."""


def atomic_write_json(path: Path, data) -> None:
    """Write JSON next to `path` first, then rename over it: a crash never leaves half a file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(suffix=".tmp", prefix=path.name + ".", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _version_tuple(version) -> tuple:
    try:
        return tuple(int(p) for p in str(version).split("."))
    except ValueError:
        return (0,)


class ProjectIO:
    """
    Handles saving and loading projects with atomic writes and crash recovery.
    """

    PROJECT_FILE = "project.json"
    BACKUP_SUFFIX = ".backup"
    AUTOSAVE_SUFFIX = ".autosave"

    # -- saving -----------------------------------------------------------
    @classmethod
    def save(cls, project: Project, file_path: str) -> None:
        """Save to a .json file (atomic, previous version kept as .backup). Raises on failure."""
        fp = Path(file_path)
        fp.parent.mkdir(parents=True, exist_ok=True)
        if fp.exists():
            import shutil
            shutil.copy2(fp, fp.with_suffix(cls.BACKUP_SUFFIX))
        atomic_write_json(fp, cls._serialize_project(project, base_dir=fp.parent))
        for img in project.images:
            img.mark_clean()

    @classmethod
    def save_to_file(cls, project: Project, file_path: str) -> bool:
        """save() that reports failure as False (logged) instead of raising."""
        try:
            cls.save(project, file_path)
            return True
        except Exception:
            log.exception("Error saving project to %s", file_path)
            return False

    @classmethod
    def save_project(cls, project: Project, path: str) -> bool:
        """Save into a folder as project.json."""
        return cls.save_to_file(project, str(Path(path) / cls.PROJECT_FILE))

    # -- autosave ---------------------------------------------------------
    @classmethod
    def autosave_path(cls, project_file: str) -> str:
        return str(project_file) + cls.AUTOSAVE_SUFFIX

    @classmethod
    def write_autosave(cls, project: Project, autosave_file: str) -> None:
        """Write a recovery copy (absolute image paths: it may live elsewhere). Raises on failure."""
        atomic_write_json(Path(autosave_file), cls._serialize_project(project, base_dir=None))

    @classmethod
    def remove_file(cls, path: str) -> None:
        try:
            if path and Path(path).exists():
                Path(path).unlink()
        except OSError:
            log.warning("Could not remove %s", path)

    # -- loading ----------------------------------------------------------
    @classmethod
    def load(cls, file_path: str) -> Project:
        """
        Load a project file. Raises ProjectLoadError when the file can't be read.
        Annotations, classes or images that can't be read are skipped and
        described in project.load_warnings.
        """
        fp = Path(file_path)
        try:
            with open(fp, "r", encoding="utf-8") as f:
                data = json.load(f)
        except FileNotFoundError:
            raise ProjectLoadError(f"File not found: {fp}") from None
        except (OSError, ValueError) as e:
            raise ProjectLoadError(f"Could not read {fp.name}: {e}") from e
        if not isinstance(data, dict):
            raise ProjectLoadError(f"{fp.name} is not a project file")
        project = cls._deserialize_project(data, base_dir=fp.parent)
        project.root_path = str(fp.parent)
        return project

    @classmethod
    def load_from_file(cls, file_path: str) -> Optional[Project]:
        """load() that returns None (logged) instead of raising."""
        try:
            return cls.load(file_path)
        except ProjectLoadError as e:
            log.error("Error loading project: %s", e)
            return None

    @classmethod
    def load_project(cls, path: str) -> Optional[Project]:
        """Load project.json from a folder (or its autosave when project.json is missing)."""
        project_file = Path(path) / cls.PROJECT_FILE
        if not project_file.exists():
            autosave = Path(cls.autosave_path(str(project_file)))
            if not autosave.exists():
                return None
            project_file = autosave
        project = cls.load_from_file(str(project_file))
        if project:
            project.root_path = str(path)
        return project

    @classmethod
    def scan_images(cls, folder: str, extensions: List[str] = None) -> List[str]:
        """Scan a folder for image files."""
        if extensions is None:
            extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp']
        wanted = {e.lower() for e in extensions}
        folder_path = Path(folder)
        # Set: on case-insensitive filesystems (Windows) *.jpg and *.JPG match the same files
        images = {p.resolve() for p in folder_path.iterdir() if p.is_file() and p.suffix.lower() in wanted}
        return sorted(str(p) for p in images)

    @classmethod
    def fingerprint(cls, project: Project) -> str:
        """
        Hash of everything that gets saved, except what changes by just looking
        around (current image, image sizes read when an image is first opened)
        and the project's modification time: equal fingerprints = nothing to save.
        """
        data = cls._serialize_project(project, base_dir=None)
        data.pop("current_image_index", None)
        data.pop("modified_at", None)
        for img in data["images"]:
            img.pop("width", None)
            img.pop("height", None)
        text = json.dumps(data, sort_keys=True, default=str)
        return hashlib.sha1(text.encode("utf-8")).hexdigest()

    # -- serialization ----------------------------------------------------
    @classmethod
    def _serialize_project(cls, project: Project, base_dir: Optional[Path] = None) -> dict:
        return {
            "version": FORMAT_VERSION,
            "name": project.name,
            "created_at": project.created_at,
            "modified_at": project.modified_at,
            "current_image_index": project.current_image_index,
            "classes": [cls._serialize_class(c) for c in project.classes],
            "tag_definitions": list(project.tag_definitions),
            "images": [cls._serialize_image(img, base_dir) for img in project.images],
            "settings": {
                "autosave_enabled": project.autosave_enabled,
                "autosave_interval": project.autosave_interval,
                "sam_checkpoint": project.sam_checkpoint,
                "sam_device": project.sam_device,
                "sam_mask_threshold": project.sam_mask_threshold,
                "sam_min_area": project.sam_min_area,
                "sam_simplification_epsilon": project.sam_simplification_epsilon,
                "sam_max_vertices": project.sam_max_vertices,
                "sam_keep_holes": project.sam_keep_holes,
                "sam_top_k_candidates": project.sam_top_k_candidates,
                "mm_per_pixel": project.mm_per_pixel,
            }
        }

    @classmethod
    def _deserialize_project(cls, data: dict, base_dir: Optional[Path] = None) -> Project:
        project = Project(
            name=data.get("name", "Untitled"),
            created_at=data.get("created_at", 0),
            modified_at=data.get("modified_at", 0),
            current_image_index=data.get("current_image_index", 0),
        )
        warnings = project.load_warnings

        project.classes = []
        for i, c in enumerate(data.get("classes", [])):
            try:
                project.classes.append(cls._deserialize_class(c))
            except Exception as e:
                warnings.append(f"Class #{i + 1} skipped: {type(e).__name__}: {e}")

        project.images = []
        for i, img in enumerate(data.get("images", [])):
            try:
                project.images.append(cls._deserialize_image(img, base_dir, warnings))
            except Exception as e:
                warnings.append(f"Image #{i + 1} skipped: {type(e).__name__}: {e}")
        if not 0 <= project.current_image_index < max(1, len(project.images)):
            project.current_image_index = 0

        settings = data.get("settings", {})
        project.autosave_enabled = settings.get("autosave_enabled", True)
        project.autosave_interval = settings.get("autosave_interval", 60)
        project.sam_checkpoint = settings.get("sam_checkpoint", "")
        project.sam_device = settings.get("sam_device", "cuda")
        project.sam_mask_threshold = settings.get("sam_mask_threshold", 0.5)
        project.sam_min_area = settings.get("sam_min_area", 100)
        project.sam_simplification_epsilon = settings.get("sam_simplification_epsilon", 2.0)
        project.sam_max_vertices = settings.get("sam_max_vertices", 100)
        project.sam_keep_holes = bool(settings.get("sam_keep_holes", True))
        project.sam_top_k_candidates = settings.get("sam_top_k_candidates", 3)
        project.mm_per_pixel = settings.get("mm_per_pixel", 0.0) or 0.0
        project.tag_definitions = [str(t) for t in data.get("tag_definitions", [])]
        # Tags used on images but missing from the list (hand-edited file) are added
        for img in project.images:
            for t in img.tags:
                if t not in project.tag_definitions:
                    project.tag_definitions.append(t)

        if _version_tuple(data.get("version", "1.0")) < (1, 1):
            cls._migrate_exif_orientation(project)
        return project

    @classmethod
    def _migrate_exif_orientation(cls, project: Project):
        """
        Version 1.0 showed images without applying their EXIF orientation, so
        shapes on such images were drawn in the raw pixel frame. Turn them into
        the oriented frame that the canvas, SAM, YOLO and exports now share.
        """
        from .image_io import exif_orientation, raw_size, orientation_matrix
        from .image_transform import transform_annotations
        converted = dropped = 0
        for image in project.images:
            if not Path(image.path).is_file():
                continue
            orientation = exif_orientation(image.path)
            if orientation == 1:
                continue
            try:
                rw, rh = raw_size(image.path)
            except Exception:
                continue
            new_w, new_h = (rh, rw) if orientation in (5, 6, 7, 8) else (rw, rh)
            if image.annotations:
                matrix = orientation_matrix(orientation, rw, rh)
                image.annotations, lost = transform_annotations(image.annotations, matrix, new_w, new_h)
                dropped += lost
                converted += 1
            image.width, image.height = new_w, new_h
        if converted:
            msg = (f"{converted} image(s) carry an EXIF orientation tag (e.g. phone photos). Earlier versions "
                   f"showed them unrotated; their labels were turned to match the image as it is now shown, "
                   f"and as SAM, YOLO and the exports see it. Save the project to keep the conversion.")
            if dropped:
                msg += f" {dropped} shape(s) lying outside the image were dropped."
            project.load_warnings.append(msg)
            project.migrated = True

    @classmethod
    def _serialize_class(cls, class_def: ClassDefinition) -> dict:
        data = {
            "id": class_def.id,
            "name": class_def.name,
            "color": class_def.color,
            "hotkey": class_def.hotkey,
            "description": class_def.description,
        }
        if class_def.keypoints is not None:
            data["keypoints"] = class_def.keypoints.to_dict()
        if class_def.attributes:
            data["attributes"] = [a.to_dict() for a in class_def.attributes]
        return data

    @classmethod
    def _deserialize_class(cls, data: dict) -> ClassDefinition:
        keypoints = data.get("keypoints")
        return ClassDefinition(
            id=data["id"],
            name=data["name"],
            color=data.get("color", ""),
            hotkey=data.get("hotkey"),
            description=data.get("description", ""),
            keypoints=KeypointSchema.from_dict(keypoints) if keypoints else None,
            attributes=[AttributeDef.from_dict(a) for a in data.get("attributes", [])],
        )

    @staticmethod
    def _relative_path(path: str, base_dir: Optional[Path]) -> str:
        if base_dir is None:
            return path
        try:
            return Path(os.path.relpath(path, str(base_dir))).as_posix()
        except ValueError:  # Different drive on Windows
            return path

    @staticmethod
    def _resolve_path(data: dict, base_dir: Optional[Path]) -> str:
        """Absolute image path: the relative one if the file is there, else the stored absolute one."""
        stored = data["path"]
        candidates = []
        if os.path.isabs(stored):
            candidates.append(stored)
        elif base_dir is not None:
            candidates.append(os.path.normpath(str(Path(base_dir) / stored)))
        if data.get("abs_path"):
            candidates.append(data["abs_path"])
        if not candidates:
            candidates.append(os.path.abspath(stored))
        for c in candidates:
            if os.path.exists(c):
                return c
        return candidates[0]

    @classmethod
    def _serialize_image(cls, image: ImageEntry, base_dir: Optional[Path] = None) -> dict:
        return {
            "path": cls._relative_path(image.path, base_dir),
            "abs_path": image.path,
            "filename": image.filename,
            "width": image.width,
            "height": image.height,
            "labeled": image.labeled,
            "reviewed": image.reviewed,
            "reviewed_by": image.reviewed_by,
            "tags": list(image.tags),
            "assigned_to": image.assigned_to,
            "mm_per_pixel": image.mm_per_pixel,
            "annotations": [
                cls._serialize_annotation(ann) for ann in image.annotations
            ],
        }

    @classmethod
    def _deserialize_image(cls, data: dict, base_dir: Optional[Path] = None,
                           warnings: Optional[list] = None) -> ImageEntry:
        image = ImageEntry(
            path=cls._resolve_path(data, base_dir),
            filename=data.get("filename", ""),
            width=data.get("width", 0),
            height=data.get("height", 0),
            labeled=data.get("labeled", False),
            reviewed=data.get("reviewed", False),
            reviewed_by=data.get("reviewed_by", ""),
            tags=[str(t) for t in data.get("tags", [])],
            assigned_to=str(data.get("assigned_to") or ""),
            mm_per_pixel=data.get("mm_per_pixel") or None,
        )
        for i, ann in enumerate(data.get("annotations", [])):
            try:
                image.annotations.append(cls._deserialize_annotation(ann))
            except Exception as e:
                if warnings is not None:
                    warnings.append(f"{image.filename}: annotation #{i + 1} skipped "
                                    f"({type(e).__name__}: {e})")
        return image

    @classmethod
    def _serialize_annotation(cls, ann) -> dict:
        base = {
            "id": ann.id,
            "class_id": ann.class_id,
            "class_name": ann.class_name,
            "color": ann.color,
            "source": ann.source.value,
            "visible": ann.visible,
            "locked": ann.locked,
            "created_at": ann.created_at,
            "modified_at": ann.modified_at,
            "confidence": ann.confidence,
            "notes": ann.notes,
            "mask_area": ann.mask_area,
            "track_id": ann.track_id,
            # Proposals must stay proposals after a reload, or they'd become labels unreviewed
            "label_status": ann.label_status.value,
            "model_name": ann.model_name,
            "weights_hash": ann.weights_hash,
            "inference_settings": ann.inference_settings,
            "attributes": ann.attributes,
            "created_by": ann.created_by,
            "reviewed_by": ann.reviewed_by,
        }

        if isinstance(ann, PolygonAnnotation):
            base["type"] = "polygon"
            base["points"] = ann.points
            if ann.holes:
                base["holes"] = ann.holes
        elif isinstance(ann, PolylineAnnotation):
            base["type"] = "polyline"
            base["points"] = ann.points
        elif isinstance(ann, PointAnnotation):
            base["type"] = "point"
            base["x"] = ann.x
            base["y"] = ann.y
        elif isinstance(ann, OBBAnnotation):
            base["type"] = "obb"
            base["points"] = ann.points
        elif isinstance(ann, KeypointAnnotation):
            # Box fields first: older versions of the app read this as a plain box
            base["type"] = "keypoints"
            base["x"] = ann.x
            base["y"] = ann.y
            base["width"] = ann.width
            base["height"] = ann.height
            base["keypoints"] = [[k.x, k.y, k.visibility] for k in ann.keypoints]
            base["auto_box"] = ann.auto_box
        else:
            base["type"] = "bbox"
            base["x"] = ann.x
            base["y"] = ann.y
            base["width"] = ann.width
            base["height"] = ann.height

        return base

    @classmethod
    def _deserialize_annotation(cls, data: dict):
        common = dict(
            id=data["id"],
            class_id=data["class_id"],
            class_name=data["class_name"],
            color=data.get("color", "#FF0000"),
            source=AnnotationSource(data.get("source", "manual")),
            visible=data.get("visible", True),
            locked=data.get("locked", False),
            created_at=data.get("created_at", 0),
            modified_at=data.get("modified_at", 0),
            confidence=data.get("confidence"),
            notes=data.get("notes", ""),
            mask_area=data.get("mask_area"),
            track_id=data.get("track_id"),
            label_status=LabelStatus(data.get("label_status", "accepted")),
            model_name=data.get("model_name", ""),
            weights_hash=data.get("weights_hash", ""),
            inference_settings=data.get("inference_settings") or {},
            attributes=dict(data.get("attributes") or {}),
            created_by=data.get("created_by", ""),
            reviewed_by=data.get("reviewed_by", ""),
        )
        kind = data.get("type")

        def pts(values):
            return [(float(x), float(y)) for x, y in values]
        if kind == "polygon":
            return PolygonAnnotation(points=pts(data["points"]),
                                     holes=[pts(h) for h in data.get("holes", [])], **common)
        if kind == "polyline":
            return PolylineAnnotation(points=pts(data["points"]), **common)
        if kind == "point":
            return PointAnnotation(x=float(data["x"]), y=float(data["y"]), **common)
        if kind == "obb":
            return OBBAnnotation(points=[(float(x), float(y)) for x, y in data["points"]], **common)
        box = dict(x=float(data["x"]), y=float(data["y"]),
                   width=float(data["width"]), height=float(data["height"]))
        if kind == "keypoints":
            return KeypointAnnotation(
                keypoints=[Keypoint(float(x), float(y), int(v)) for x, y, v in data.get("keypoints", [])],
                auto_box=data.get("auto_box", True),
                **box, **common,
            )
        return BBoxAnnotation(**box, **common)
