"""
Datasets and immutable dataset versions.

Creating a version freezes a manifest: every image is copied (or hard-linked
when on the same volume) into the content-addressed blob store under its
SHA-1, and the manifest is written once and never modified. Experiments
reference a version id, so the exact images, labels and splits used to train
a model can always be recovered even after the project changes.
"""
from __future__ import annotations

import os
import shutil
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

from ..db import new_id
from ..safety import sha1_file
from .manifest import DatasetManifest
from .splitting import split_summary


class DatasetStore:
    def __init__(self, workspace):
        self.ws = workspace
        self.db = workspace.db

    # -- datasets ---------------------------------------------------------
    def create_dataset(self, name: str, description: str = "", project_path: str = "") -> Dict:
        row = dict(id=new_id("ds_"), name=name.strip() or "dataset", description=description,
                   project_path=project_path, created_at=time.time())
        self.db.insert("datasets", row)
        return self.db.get("datasets", row["id"])

    def list_datasets(self) -> List[Dict]:
        return self.db.query("SELECT * FROM datasets ORDER BY created_at DESC")

    def get_dataset(self, dataset_id: str) -> Optional[Dict]:
        return self.db.get("datasets", dataset_id)

    def find_by_project(self, project_path: str) -> Optional[Dict]:
        if not project_path:
            return None
        rows = self.db.query("SELECT * FROM datasets WHERE project_path = ? ORDER BY created_at", (project_path,))
        return rows[0] if rows else None

    def rename_dataset(self, dataset_id: str, name: str, description: Optional[str] = None):
        values = {"name": name}
        if description is not None:
            values["description"] = description
        self.db.update("datasets", dataset_id, values)

    def set_project_path(self, dataset_id: str, project_path: str):
        self.db.update("datasets", dataset_id, {"project_path": project_path})

    # -- deletion ---------------------------------------------------------
    def deletion_summary(self, dataset_id: str) -> Dict:
        """What deleting a dataset touches: its versions and what was trained / evaluated on them."""
        vids = [v["id"] for v in self.list_versions(dataset_id)]
        out = {"versions": vids, "experiments": [], "models": [], "evaluations": [], "active_jobs": []}
        if not vids:
            return out
        marks = ",".join("?" * len(vids))
        out["experiments"] = self.db.query(f"SELECT id, name, hpo_study_id FROM experiments "
                                           f"WHERE dataset_version_id IN ({marks})", vids)
        out["models"] = self.db.query(f"SELECT id, name, version FROM models WHERE dataset_version_id IN ({marks})",
                                      vids)
        out["evaluations"] = [r["id"] for r in self.db.query(
            f"SELECT id FROM evaluations WHERE dataset_version_id IN ({marks})", vids)]
        exp_ids = {e["id"] for e in out["experiments"]}
        for j in self.db.query("SELECT * FROM jobs WHERE status IN ('queued','starting','running')"):
            payload = j.get("payload") or {}
            if j.get("experiment_id") in exp_ids or payload.get("version_id") in vids:
                out["active_jobs"].append(j["id"])
        return out

    def delete_dataset(self, dataset_id: str, delete_experiments: bool = False, confirm: bool = False) -> Dict:
        """Delete a dataset with all its versions (manifests, YOLO caches, evaluations run on them) and
        the frozen images no other version uses. Annotation project files are never touched.

        Experiments trained on it are deleted only with delete_experiments; otherwise they are kept as
        records (they can no longer be resumed or relaunched). Registered models always stay (they hold
        their own checkpoint copy). Refused while a job that uses the dataset is queued or running."""
        if not confirm:
            raise PermissionError("Deleting a dataset needs confirmation")
        if self.get_dataset(dataset_id) is None:
            raise KeyError(dataset_id)
        info = self.deletion_summary(dataset_id)
        if info["active_jobs"]:
            raise RuntimeError("Stop the queued or running job(s) that use this dataset first: "
                               + ", ".join(info["active_jobs"]))
        from ..safety import ensure_within
        root = self.ws.root

        def remove(path: Path):
            try:
                p = ensure_within(root, path)
            except Exception:
                return
            if p == root.resolve():
                return
            if p.is_dir():
                shutil.rmtree(p, ignore_errors=True)
            elif p.exists():
                p.unlink(missing_ok=True)

        if delete_experiments:
            from ..jobs.manager import JobManager
            mgr = JobManager(self.ws)
            # parents first: deleting one removes its HPO trials too
            for e in sorted(info["experiments"], key=lambda e: e["hpo_study_id"] is not None):
                if self.db.get("experiments", e["id"]):
                    mgr.delete_experiment(e["id"], confirm=True)
        for m in info["models"]:
            self.db.update("models", m["id"], {"dataset_version_id": None})
        for ev_id in info["evaluations"]:
            self.db.execute("DELETE FROM evaluations WHERE id = ?", (ev_id,))
            remove(root / "evaluations" / ev_id)

        doomed_blobs = set()
        for vid in info["versions"]:
            try:
                doomed_blobs |= {im.blob for im in self.load_manifest(vid).images if im.blob}
            except Exception:
                pass
        for vid in info["versions"]:
            row = self.get_version(vid)
            if row:
                remove((root / row["manifest_path"]).parent)  # datasets/<version id>/
            cache = root / "cache" / "yolo"
            if cache.is_dir():
                for d in cache.glob(f"{vid}_*"):
                    remove(d)
            self.db.execute("DELETE FROM dataset_versions WHERE id = ?", (vid,))
        self.db.execute("DELETE FROM datasets WHERE id = ?", (dataset_id,))

        # Images are content-addressed and shared: keep any still used by another version
        still_used, unsure = set(), False
        for v in self.list_versions():
            try:
                still_used |= {im.blob for im in self.load_manifest(v["id"]).images if im.blob}
            except Exception:
                unsure = True  # an unreadable manifest might use any image: free nothing
        freed = 0
        for rel in (set() if unsure else doomed_blobs - still_used):
            p = root / rel
            if p.exists():
                remove(p)
                freed += 1
        return {"versions": len(info["versions"]), "images_removed": freed,
                "experiments_deleted": len(info["experiments"]) if delete_experiments else 0,
                "experiments_kept": 0 if delete_experiments else len(info["experiments"]),
                "evaluations_deleted": len(info["evaluations"])}

    # -- versions ---------------------------------------------------------
    def list_versions(self, dataset_id: Optional[str] = None) -> List[Dict]:
        if dataset_id:
            return self.db.query("SELECT * FROM dataset_versions WHERE dataset_id = ? ORDER BY version DESC",
                                 (dataset_id,))
        return self.db.query("SELECT v.*, d.name AS dataset_name FROM dataset_versions v "
                             "JOIN datasets d ON d.id = v.dataset_id ORDER BY v.created_at DESC")

    def get_version(self, version_id: str) -> Optional[Dict]:
        return self.db.get("dataset_versions", version_id)

    def load_manifest(self, version_id: str) -> DatasetManifest:
        row = self.get_version(version_id)
        if row is None:
            raise KeyError(f"Unknown dataset version {version_id}")
        return DatasetManifest.load(self.ws.root / row["manifest_path"])

    def latest_version(self, dataset_id: str) -> Optional[Dict]:
        rows = self.list_versions(dataset_id)
        return rows[0] if rows else None

    def _store_blob(self, src: str, image_id: str) -> str:
        """Copy (or hard-link) an image into blobs/; returns the workspace-relative path."""
        ext = Path(src).suffix.lower() or ".img"
        rel = Path("blobs") / image_id[:2] / f"{image_id}{ext}"
        dst = self.ws.root / rel
        if dst.exists():
            return rel.as_posix()
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(dst.suffix + ".part")
        try:
            os.link(src, tmp)
        except OSError:
            shutil.copy2(src, tmp)
        os.replace(tmp, dst)
        return rel.as_posix()

    def create_version(self, dataset_id: str, manifest: DatasetManifest, name: str = "", note: str = "",
                       freeze_images: bool = True,
                       progress: Optional[Callable[[int, int], bool]] = None) -> Dict:
        """Freeze manifest as the next version of dataset_id."""
        if self.get_dataset(dataset_id) is None:
            raise KeyError(f"Unknown dataset {dataset_id}")
        if not manifest.images:
            raise ValueError("The dataset has no images with accepted labels")
        if any(im.split is None for im in manifest.images):
            raise ValueError("Assign train/val/test splits before creating a version")
        total = len(manifest.images)
        if freeze_images:
            for done, im in enumerate(manifest.images):
                if not Path(im.source_path).exists():
                    raise FileNotFoundError(f"Image not found: {im.source_path}")
                actual = sha1_file(im.source_path)
                if actual != im.image_id:
                    # The file changed after the manifest was built: rehash so the id stays truthful
                    im.image_id = actual
                im.blob = self._store_blob(im.source_path, im.image_id)
                if progress and progress(done + 1, total) is False:
                    raise InterruptedError()

        prev = self.latest_version(dataset_id)
        number = (prev["version"] + 1) if prev else 1
        version_id = new_id("dv_")
        rel_manifest = Path("datasets") / version_id / "manifest.json"
        (self.ws.root / rel_manifest).parent.mkdir(parents=True, exist_ok=True)
        manifest.save(self.ws.root / rel_manifest)

        from .analytics import compute_analytics
        stats = compute_analytics(manifest)
        row = dict(
            id=version_id, dataset_id=dataset_id, version=number, name=name or f"v{number}", note=note,
            created_at=time.time(), manifest_path=rel_manifest.as_posix(), content_hash=manifest.content_hash(),
            num_images=len(manifest.images), num_instances=manifest.num_instances(),
            classes_json=[{"index": c.index, "name": c.name, "color": c.color} for c in manifest.classes],
            split_json={"config": manifest.split_config, "summary": split_summary(manifest)},
            stats_json=stats,
        )
        self.db.insert("dataset_versions", row)
        return self.get_version(version_id)

    def frozen_test_ids(self, dataset_id: str) -> Dict[str, str]:
        """image_id -> 'test' for the latest version's test split (to keep the test set isolated)."""
        prev = self.latest_version(dataset_id)
        if not prev:
            return {}
        m = self.load_manifest(prev["id"])
        return {im.image_id: "test" for im in m.images if im.split == "test"}

    def diff_versions(self, a_id: str, b_id: str) -> Dict[str, int]:
        a, b = self.load_manifest(a_id), self.load_manifest(b_id)
        ai = {im.image_id: im for im in a.images}
        bi = {im.image_id: im for im in b.images}
        changed = 0
        for iid in set(ai) & set(bi):
            ka = sorted((i.instance_id, i.class_index, tuple(i.bbox)) for i in ai[iid].instances)
            kb = sorted((i.instance_id, i.class_index, tuple(i.bbox)) for i in bi[iid].instances)
            if ka != kb or ai[iid].split != bi[iid].split:
                changed += 1
        return {"added": len(set(bi) - set(ai)), "removed": len(set(ai) - set(bi)), "changed": changed,
                "instances_before": a.num_instances(), "instances_after": b.num_instances()}
