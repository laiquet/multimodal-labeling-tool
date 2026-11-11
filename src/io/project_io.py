"""
Project I/O for saving and loading projects.
"""
import json
import os
import tempfile
import shutil
from pathlib import Path
from typing import Optional, List
from datetime import datetime

from ..models import (
    Project, ImageEntry, PolygonAnnotation, BBoxAnnotation, OBBAnnotation,
    ClassDefinition, AnnotationSource, LabelStatus,
    Keypoint, KeypointSchema, KeypointAnnotation,
)


class ProjectIO:
    """
    Handles saving and loading projects with atomic writes and crash recovery.
    """
    
    PROJECT_FILE = "project.json"
    BACKUP_SUFFIX = ".backup"
    AUTOSAVE_SUFFIX = ".autosave"
    
    @classmethod
    def save_project(cls, project: Project, path: str) -> bool:
        """
        Save project to disk with atomic write.
        Uses temp file + rename pattern for crash safety.
        """
        try:
            project_dir = Path(path)
            project_dir.mkdir(parents=True, exist_ok=True)
            
            project_file = project_dir / cls.PROJECT_FILE
            
            # Create backup of existing file
            if project_file.exists():
                backup_file = project_file.with_suffix(cls.BACKUP_SUFFIX)
                shutil.copy2(project_file, backup_file)
            
            # Serialize project
            data = cls._serialize_project(project)
            
            # Write to temp file first
            temp_fd, temp_path = tempfile.mkstemp(
                suffix=".json", 
                dir=str(project_dir)
            )
            try:
                with os.fdopen(temp_fd, 'w') as f:
                    json.dump(data, f, indent=2)
                
                # Atomic rename
                os.replace(temp_path, project_file)
            except:
                os.unlink(temp_path)
                raise
            
            # Mark all images as clean
            for img in project.images:
                img.mark_clean()
            
            return True
            
        except Exception as e:
            print(f"Error saving project: {e}")
            return False
    
    @classmethod
    def save_to_file(cls, project: Project, file_path: str) -> bool:
        """
        Save project to a specific .json file path.
        Uses temp file + rename pattern for crash safety.
        """
        try:
            fp = Path(file_path)
            fp.parent.mkdir(parents=True, exist_ok=True)
            
            # Create backup of existing file
            if fp.exists():
                backup_file = fp.with_suffix(cls.BACKUP_SUFFIX)
                shutil.copy2(fp, backup_file)
            
            # Serialize project
            data = cls._serialize_project(project)
            
            # Write to temp file first
            temp_fd, temp_path = tempfile.mkstemp(
                suffix=".json",
                dir=str(fp.parent)
            )
            try:
                with os.fdopen(temp_fd, 'w') as f:
                    json.dump(data, f, indent=2)
                
                # Atomic rename
                os.replace(temp_path, str(fp))
            except:
                os.unlink(temp_path)
                raise
            
            # Mark all images as clean
            for img in project.images:
                img.mark_clean()
            
            return True
            
        except Exception as e:
            print(f"Error saving project: {e}")
            return False
    
    @classmethod
    def load_from_file(cls, file_path: str) -> Optional[Project]:
        """Load a project from a specific .json file."""
        try:
            fp = Path(file_path)
            if not fp.exists():
                return None
            
            with open(fp, 'r') as f:
                data = json.load(f)
            
            project = cls._deserialize_project(data)
            project.root_path = str(fp.parent)
            
            return project
            
        except Exception as e:
            print(f"Error loading project: {e}")
            return None
    
    @classmethod
    def load_project(cls, path: str) -> Optional[Project]:
        """Load a project from disk."""
        try:
            project_dir = Path(path)
            project_file = project_dir / cls.PROJECT_FILE
            
            if not project_file.exists():
                # Try autosave
                autosave_file = project_file.with_suffix(cls.AUTOSAVE_SUFFIX)
                if autosave_file.exists():
                    project_file = autosave_file
                else:
                    return None
            
            with open(project_file, 'r') as f:
                data = json.load(f)
            
            project = cls._deserialize_project(data)
            project.root_path = str(project_dir)
            
            return project
            
        except Exception as e:
            print(f"Error loading project: {e}")
            return None
    
    @classmethod
    def autosave_project(cls, project: Project) -> bool:
        """Save autosave version of project."""
        if not project.root_path:
            return False
        
        try:
            project_dir = Path(project.root_path)
            autosave_file = project_dir / (cls.PROJECT_FILE + cls.AUTOSAVE_SUFFIX)
            
            data = cls._serialize_project(project)
            
            with open(autosave_file, 'w') as f:
                json.dump(data, f, indent=2)
            
            return True
        except Exception as e:
            print(f"Autosave failed: {e}")
            return False
    
    @classmethod
    def has_autosave(cls, path: str) -> bool:
        """Check if an autosave exists for recovery."""
        project_dir = Path(path)
        autosave_file = project_dir / (cls.PROJECT_FILE + cls.AUTOSAVE_SUFFIX)
        return autosave_file.exists()
    
    @classmethod
    def recover_autosave(cls, path: str) -> Optional[Project]:
        """Recover from autosave."""
        project_dir = Path(path)
        autosave_file = project_dir / (cls.PROJECT_FILE + cls.AUTOSAVE_SUFFIX)
        
        if not autosave_file.exists():
            return None
        
        # Temporarily rename autosave to load it
        with open(autosave_file, 'r') as f:
            data = json.load(f)
        
        project = cls._deserialize_project(data)
        project.root_path = str(project_dir)
        
        return project
    
    @classmethod
    def clear_autosave(cls, path: str):
        """Clear autosave file after successful save."""
        project_dir = Path(path)
        autosave_file = project_dir / (cls.PROJECT_FILE + cls.AUTOSAVE_SUFFIX)
        if autosave_file.exists():
            autosave_file.unlink()
    
    @classmethod
    def scan_images(cls, folder: str, extensions: List[str] = None) -> List[str]:
        """Scan a folder for image files."""
        if extensions is None:
            extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp']
        
        folder_path = Path(folder)
        # Use a set to deduplicate (important for case-insensitive filesystems like Windows)
        images = set()
        
        for ext in extensions:
            for p in folder_path.glob(f"*{ext}"):
                images.add(p.resolve())
            for p in folder_path.glob(f"*{ext.upper()}"):
                images.add(p.resolve())
        
        return sorted([str(p) for p in images])
    
    @classmethod
    def _serialize_project(cls, project: Project) -> dict:
        """Serialize project to dict."""
        return {
            "version": "1.0",
            "name": project.name,
            "created_at": project.created_at,
            "modified_at": project.modified_at,
            "current_image_index": project.current_image_index,
            "classes": [cls._serialize_class(c) for c in project.classes],
            "images": [cls._serialize_image(img) for img in project.images],
            "settings": {
                "autosave_enabled": project.autosave_enabled,
                "autosave_interval": project.autosave_interval,
                "sam_checkpoint": project.sam_checkpoint,
                "sam_device": project.sam_device,
                "sam_mask_threshold": project.sam_mask_threshold,
                "sam_min_area": project.sam_min_area,
                "sam_simplification_epsilon": project.sam_simplification_epsilon,
                "sam_max_vertices": project.sam_max_vertices,
                "sam_top_k_candidates": project.sam_top_k_candidates,
                "mm_per_pixel": project.mm_per_pixel,
            }
        }
    
    @classmethod
    def _deserialize_project(cls, data: dict) -> Project:
        """Deserialize project from dict."""
        project = Project(
            name=data.get("name", "Untitled"),
            created_at=data.get("created_at", 0),
            modified_at=data.get("modified_at", 0),
            current_image_index=data.get("current_image_index", 0),
        )
        
        project.classes = [
            cls._deserialize_class(c) for c in data.get("classes", [])
        ]
        
        project.images = [
            cls._deserialize_image(img) for img in data.get("images", [])
        ]
        
        settings = data.get("settings", {})
        project.autosave_enabled = settings.get("autosave_enabled", True)
        project.autosave_interval = settings.get("autosave_interval", 60)
        project.sam_checkpoint = settings.get("sam_checkpoint", "")
        project.sam_device = settings.get("sam_device", "cuda")
        project.sam_mask_threshold = settings.get("sam_mask_threshold", 0.5)
        project.sam_min_area = settings.get("sam_min_area", 100)
        project.sam_simplification_epsilon = settings.get("sam_simplification_epsilon", 2.0)
        project.sam_max_vertices = settings.get("sam_max_vertices", 100)
        project.sam_top_k_candidates = settings.get("sam_top_k_candidates", 3)
        project.mm_per_pixel = settings.get("mm_per_pixel", 0.0) or 0.0

        return project
    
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
        )
    
    @classmethod
    def _serialize_image(cls, image: ImageEntry) -> dict:
        return {
            "path": image.path,
            "filename": image.filename,
            "width": image.width,
            "height": image.height,
            "labeled": image.labeled,
            "reviewed": image.reviewed,
            "annotations": [
                cls._serialize_annotation(ann) for ann in image.annotations
            ],
        }
    
    @classmethod
    def _deserialize_image(cls, data: dict) -> ImageEntry:
        image = ImageEntry(
            path=data["path"],
            filename=data.get("filename", ""),
            width=data.get("width", 0),
            height=data.get("height", 0),
            labeled=data.get("labeled", False),
            reviewed=data.get("reviewed", False),
        )
        
        image.annotations = [
            cls._deserialize_annotation(ann) for ann in data.get("annotations", [])
        ]
        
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
        }
        
        if isinstance(ann, PolygonAnnotation):
            base["type"] = "polygon"
            base["points"] = ann.points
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
        source = AnnotationSource(data.get("source", "manual"))
        
        if data.get("type") == "polygon":
            return PolygonAnnotation(
                id=data["id"],
                class_id=data["class_id"],
                class_name=data["class_name"],
                color=data["color"],
                source=source,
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
                points=[tuple(p) for p in data["points"]],
            )
        elif data.get("type") == "obb":
            return OBBAnnotation(
                id=data["id"],
                class_id=data["class_id"],
                class_name=data["class_name"],
                color=data["color"],
                source=source,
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
                points=[tuple(p) for p in data["points"]],
            )
        else:
            fields = dict(
                id=data["id"],
                class_id=data["class_id"],
                class_name=data["class_name"],
                color=data["color"],
                source=source,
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
                x=data["x"],
                y=data["y"],
                width=data["width"],
                height=data["height"],
            )
            if data.get("type") == "keypoints":
                return KeypointAnnotation(
                    keypoints=[Keypoint(float(x), float(y), int(v)) for x, y, v in data.get("keypoints", [])],
                    auto_box=data.get("auto_box", True),
                    **fields,
                )
            return BBoxAnnotation(**fields)
