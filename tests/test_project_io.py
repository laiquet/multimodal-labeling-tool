import json
import shutil

import pytest

from src.io.project_io import ProjectIO, ProjectLoadError
from src.models import (
    Project, ImageEntry, PolygonAnnotation, BBoxAnnotation, OBBAnnotation, LabelStatus,
    KeypointAnnotation, Keypoint,
)


def _project(images):
    return Project(name="p", images=[ImageEntry(path=str(p)) for p in images])


def test_round_trip_keeps_everything(tmp_path, make_image):
    img = make_image("a.png")
    project = _project([img])
    anns = [
        PolygonAnnotation(points=[(1, 1), (5, 1), (5, 5)], class_id=0, class_name="object",
                          label_status=LabelStatus.PROPOSED, weights_hash="abc",
                          inference_settings={"conf": 0.25}),
        BBoxAnnotation(x=1, y=2, width=3, height=4, track_id=7),
        OBBAnnotation(points=[(1, 1), (4, 1), (4, 3), (1, 3)]),
        KeypointAnnotation(x=1, y=1, width=5, height=5, keypoints=[Keypoint(2, 2, 2), Keypoint()]),
    ]
    project.images[0].annotations = list(anns)
    f = tmp_path / "proj.json"
    ProjectIO.save(project, str(f))
    loaded = ProjectIO.load(str(f))
    assert not loaded.load_warnings
    got = loaded.images[0].annotations
    assert [type(a) for a in got] == [type(a) for a in anns]
    assert got[0].is_proposed and got[0].weights_hash == "abc" and got[0].inference_settings == {"conf": 0.25}
    assert got[1].track_id == 7
    assert got[3].keypoints[0].x == 2
    # Saving and loading again changes nothing
    ProjectIO.save(loaded, str(tmp_path / "again.json"))
    assert ProjectIO.fingerprint(ProjectIO.load(str(tmp_path / "again.json"))) == ProjectIO.fingerprint(loaded)


def test_paths_are_relative_so_the_folder_can_move(tmp_path, make_image):
    folder = tmp_path / "work"
    img = make_image("a.png", folder=folder / "images")
    ProjectIO.save(_project([img]), str(folder / "proj.json"))
    data = json.loads((folder / "proj.json").read_text(encoding="utf-8"))
    assert data["images"][0]["path"] == "images/a.png"

    moved = tmp_path / "moved"
    shutil.move(str(folder), str(moved))
    loaded = ProjectIO.load(str(moved / "proj.json"))
    assert loaded.images[0].path == str(moved / "images" / "a.png")


def test_moving_only_the_project_file_falls_back_to_absolute_path(tmp_path, make_image):
    img = make_image("a.png", folder=tmp_path / "images")
    ProjectIO.save(_project([img]), str(tmp_path / "proj.json"))
    (tmp_path / "elsewhere").mkdir()
    shutil.move(str(tmp_path / "proj.json"), str(tmp_path / "elsewhere" / "proj.json"))
    loaded = ProjectIO.load(str(tmp_path / "elsewhere" / "proj.json"))
    assert loaded.images[0].path == str(img)


def test_old_absolute_paths_still_load(tmp_path, make_image):
    img = make_image("a.png")
    data = {"version": "1.1", "images": [{"path": str(img), "annotations": []}], "classes": []}
    (tmp_path / "old.json").write_text(json.dumps(data), encoding="utf-8")
    assert ProjectIO.load(str(tmp_path / "old.json")).images[0].path == str(img)


def test_one_bad_annotation_does_not_block_the_project(tmp_path, make_image):
    img = make_image("a.png")
    project = _project([img])
    project.images[0].annotations = [BBoxAnnotation(x=1, y=1, width=2, height=2)]
    f = tmp_path / "p.json"
    ProjectIO.save(project, str(f))
    data = json.loads(f.read_text(encoding="utf-8"))
    data["images"][0]["annotations"].append({"type": "polygon", "id": "broken"})  # No class, no points
    f.write_text(json.dumps(data), encoding="utf-8")
    loaded = ProjectIO.load(str(f))
    assert len(loaded.images[0].annotations) == 1
    assert len(loaded.load_warnings) == 1 and "annotation #2" in loaded.load_warnings[0]


def test_unreadable_file_raises(tmp_path):
    (tmp_path / "bad.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(ProjectLoadError):
        ProjectIO.load(str(tmp_path / "bad.json"))
    assert ProjectIO.load_from_file(str(tmp_path / "bad.json")) is None


def test_save_failure_raises_and_leaves_old_file(tmp_path, make_image, monkeypatch):
    f = tmp_path / "p.json"
    ProjectIO.save(_project([make_image("a.png")]), str(f))
    before = f.read_text(encoding="utf-8")

    def boom(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr("src.io.project_io.os.replace", boom)
    with pytest.raises(OSError):
        ProjectIO.save(_project([]), str(f))
    assert not ProjectIO.save_to_file(_project([]), str(f))
    assert f.read_text(encoding="utf-8") == before
    assert not [p for p in tmp_path.iterdir() if p.suffix == ".tmp"], "temp file left behind"


def test_autosave_name_and_folder_fallback(tmp_path, make_image):
    project = _project([make_image("a.png")])
    autosave = ProjectIO.autosave_path(str(tmp_path / "project.json"))
    assert autosave.endswith("project.json.autosave")
    ProjectIO.write_autosave(project, autosave)
    # project.json is missing: load_project() falls back to the autosave
    loaded = ProjectIO.load_project(str(tmp_path))
    assert loaded is not None and len(loaded.images) == 1


def test_fingerprint_ignores_navigation_but_not_edits(make_image):
    project = _project([make_image("a.png"), make_image("b.png")])
    fp = ProjectIO.fingerprint(project)
    project.current_image_index = 1
    project.touch()
    assert ProjectIO.fingerprint(project) == fp
    project.classes[0].name = "renamed"
    assert ProjectIO.fingerprint(project) != fp


class TestExifMigration:
    def _old_project_file(self, tmp_path, img, annotations):
        data = {"version": "1.0", "classes": [{"id": 0, "name": "object"}], "images": [{
            "path": str(img), "width": 50, "height": 30,
            "annotations": [ProjectIO._serialize_annotation(a) for a in annotations]}]}
        f = tmp_path / "old.json"
        f.write_text(json.dumps(data), encoding="utf-8")
        return f

    def test_labels_are_turned_with_the_image(self, tmp_path, make_image):
        # Raw 50x30, shown rotated 90° clockwise (orientation 6) as 30x50
        img = make_image("phone.jpg", width=50, height=30, orientation=6)
        box = BBoxAnnotation(x=0, y=0, width=10, height=5)
        loaded = ProjectIO.load(str(self._old_project_file(tmp_path, img, [box])))
        entry = loaded.images[0]
        assert (entry.width, entry.height) == (30, 50)
        b = entry.annotations[0]
        # Raw top-left corner ends up at the top-right after a clockwise turn
        assert (b.x, b.y, b.width, b.height) == pytest.approx((25, 0, 5, 10))
        assert loaded.migrated and loaded.load_warnings

    def test_new_files_are_not_converted_again(self, tmp_path, make_image):
        img = make_image("phone.jpg", width=50, height=30, orientation=6)
        loaded = ProjectIO.load(str(self._old_project_file(
            tmp_path, img, [BBoxAnnotation(x=0, y=0, width=10, height=5)])))
        ProjectIO.save(loaded, str(tmp_path / "new.json"))
        again = ProjectIO.load(str(tmp_path / "new.json"))
        assert not again.migrated
        b = again.images[0].annotations[0]
        assert (b.x, b.y) == pytest.approx((25, 0))

    def test_images_without_tag_are_untouched(self, tmp_path, make_image):
        img = make_image("plain.png", width=50, height=30)
        loaded = ProjectIO.load(str(self._old_project_file(
            tmp_path, img, [BBoxAnnotation(x=1, y=2, width=3, height=4)])))
        b = loaded.images[0].annotations[0]
        assert (b.x, b.y, b.width, b.height) == (1, 2, 3, 4)
        assert not loaded.migrated
