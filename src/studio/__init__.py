"""
Training Studio core: datasets, versioning, model adapters, training jobs,
experiments, evaluation, registry, inference, export and active learning.

Everything in this package is Qt-free so it can run inside detached training
workers, the command line and tests. The Qt user interface lives in
src/widgets/studio/.
"""
from .workspace import Workspace, default_workspace_dir

__all__ = ["Workspace", "default_workspace_dir"]
