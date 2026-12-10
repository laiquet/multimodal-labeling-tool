"""
Studio workspace: one folder holding the database, immutable dataset versions,
experiment runs, registered models, evaluations and exports.

    <workspace>/studio.db
    <workspace>/blobs/<sha1[:2]>/<sha1><ext>      content-addressed images
    <workspace>/datasets/<version id>/manifest.json
    <workspace>/runs/<experiment id>/             training outputs + logs
    <workspace>/models/<model id>/                registered checkpoints
    <workspace>/evaluations/<evaluation id>/
    <workspace>/exports/<export id>/
    <workspace>/cache/                            materialised datasets, thumbnails

The location defaults to ~/ImageAnnotatorStudio and can be changed with the
ANNOTATOR_STUDIO_HOME environment variable or in Studio Settings.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from .db import StudioDB

ENV_VAR = "ANNOTATOR_STUDIO_HOME"
APP_ROOT = Path(__file__).resolve().parents[2]  # folder containing src/


def default_workspace_dir() -> Path:
    env = os.environ.get(ENV_VAR)
    return Path(env) if env else Path.home() / "ImageAnnotatorStudio"


class Workspace:
    SUBDIRS = ("blobs", "datasets", "runs", "models", "evaluations", "exports", "cache", "templates", "logs")

    def __init__(self, root: Optional[os.PathLike] = None):
        self.root = Path(root) if root else default_workspace_dir()
        self.root.mkdir(parents=True, exist_ok=True)
        for sub in self.SUBDIRS:
            (self.root / sub).mkdir(exist_ok=True)
        self.db = StudioDB(self.root / "studio.db")

    def path(self, *parts: str) -> Path:
        return self.root.joinpath(*parts)

    @property
    def weights_dir(self) -> Path:
        """Pretrained weights live in the app's weights/ folder (shared with the annotation tools)."""
        return APP_ROOT / "weights"

    def __repr__(self):
        return f"Workspace({self.root})"
