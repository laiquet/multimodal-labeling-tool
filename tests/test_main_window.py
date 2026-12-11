"""
Integration tests on the real main window: undo across images, saving and
discarding, autosave recovery, missing images, EXIF display.
"""
import os

import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QMessageBox

import src.main_window as mw_module
from src.io.project_io import ProjectIO
from src.models import Project, ImageEntry, PolygonAnnotation, ClassDefinition


@pytest.fixture
def window(qtbot, tmp_path, monkeypatch):
    # Keep the user's real settings (last project, recent files) out of the tests
    ini = str(tmp_path / "settings.ini")
    monkeypatch.setattr(mw_module, "QSettings", lambda *a: QSettings(ini, QSettings.IniFormat))
    monkeypatch.setattr(mw_module.MainWindow, "_folder_autosave_path",
                        staticmethod(lambda folder: str(tmp_path / "appdata" / "folder.json.autosave")))
    w = mw_module.MainWindow()
    yield w
    # Close without the unsaved-changes prompt (it is modal and would block the run).
    # Not qtbot.addWidget(): pytest-qt closes its widgets before this finalizer runs.
    w._confirm_discard = lambda: True
    w.close()
    w.deleteLater()


@pytest.fixture
def answer(monkeypatch):
    """answer(button) makes every QMessageBox.question return `button`; collects shown warnings."""
    shown = []
    state = {"button": QMessageBox.Yes}
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: state["button"])
    for name in ("warning", "critical", "information"):
        monkeypatch.setattr(QMessageBox, name, lambda *a, **k: shown.append(a[2] if len(a) > 2 else ""))

    def set_answer(button):
        state["button"] = button
        return shown
    return set_answer


def _two_image_project(make_image):
    return Project(name="t", images=[ImageEntry(path=str(make_image("a.png"))),
                                     ImageEntry(path=str(make_image("b.png")))])


def _polygon():
    return PolygonAnnotation(points=[(5, 5), (30, 5), (30, 30)], class_id=0, class_name="object")


def test_undo_after_switching_image_edits_the_right_image(window, make_image):
    window._set_project(_two_image_project(make_image))
    first, second = window._project.images
    poly = _polygon()
    window._on_polygon_created(poly)
    assert first.annotations == [poly]

    window._go_to_image(1)
    window._undo()
    assert window._project.current_image is first, "undo shows the image it changes"
    assert first.annotations == [] and second.annotations == []

    window._go_to_image(1)
    window._redo()
    assert first.annotations == [poly] and second.annotations == []


def test_opening_another_project_clears_undo(window, make_image):
    window._set_project(_two_image_project(make_image))
    window._on_polygon_created(_polygon())
    assert window._undo_stack.canUndo()
    window._set_project(_two_image_project(make_image))
    assert not window._undo_stack.canUndo()


def test_class_changes_count_as_unsaved(window, make_image, tmp_path):
    window._set_project(_two_image_project(make_image))
    assert not window._has_unsaved_changes()
    window._on_class_added(ClassDefinition(5, "new"))
    assert window._has_unsaved_changes()
    window._project_file_path = str(tmp_path / "p.json")
    assert window._save_project()
    assert not window._has_unsaved_changes()


def test_cancelled_save_does_not_discard(window, make_image, answer, monkeypatch):
    answer(QMessageBox.Save)
    window._set_project(_two_image_project(make_image))
    window._on_polygon_created(_polygon())
    # No file yet -> Save As dialog, which the user cancels
    monkeypatch.setattr(mw_module.QFileDialog, "getSaveFileName", lambda *a, **k: ("", ""))
    assert window._confirm_discard() is False


def test_failed_save_is_reported_and_does_not_discard(window, make_image, answer, monkeypatch, tmp_path):
    shown = answer(QMessageBox.Save)
    window._set_project(_two_image_project(make_image), str(tmp_path / "p.json"))
    window._on_polygon_created(_polygon())

    def boom(*a, **k):
        raise PermissionError("read-only")
    monkeypatch.setattr(ProjectIO, "save", boom)
    assert window._confirm_discard() is False
    assert any("read-only" in str(s) for s in shown)


def test_delete_class_is_undoable(window, make_image, answer):
    answer(QMessageBox.Yes)
    window._set_project(_two_image_project(make_image))
    poly = _polygon()
    window._on_polygon_created(poly)
    window._on_class_removed(0)
    assert window._project.get_class_by_id(0) is None
    assert window._project.images[0].annotations == []
    window._undo()
    assert window._project.get_class_by_id(0) is not None
    assert window._project.images[0].annotations == [poly]


def test_deleting_last_shape_keeps_its_class(window, make_image):
    window._set_project(_two_image_project(make_image))
    window._project.classes.append(ClassDefinition(1, "unused"))
    poly = _polygon()
    window._on_polygon_created(poly)
    window._delete_annotation(poly.id)
    assert {c.name for c in window._project.classes} == {"object", "unused"}


def test_autosave_is_offered_and_cleared(window, make_image, answer, tmp_path):
    f = tmp_path / "p.json"
    ProjectIO.save(_two_image_project(make_image), str(f))
    window._load_project_from_file(str(f))
    window._on_polygon_created(_polygon())
    window._autosave()
    autosave = ProjectIO.autosave_path(str(f))
    assert os.path.exists(autosave)

    # Next session: recover the autosave
    answer(QMessageBox.Yes)
    window._load_project_from_file(str(f))
    assert len(window._project.images[0].annotations) == 1
    assert window._has_unsaved_changes()

    # Saving makes the autosave obsolete
    assert window._save_project()
    assert not os.path.exists(autosave)


def test_stale_autosave_is_not_offered(window, make_image, answer, tmp_path):
    f = tmp_path / "p.json"
    project = _two_image_project(make_image)
    autosave = ProjectIO.autosave_path(str(f))
    ProjectIO.write_autosave(project, autosave)
    ProjectIO.save(project, str(f))
    os.utime(autosave, (1, 1))  # Older than the saved file
    asked = []
    import PySide6.QtWidgets as qw
    original = qw.QMessageBox.question
    qw.QMessageBox.question = lambda *a, **k: asked.append(1) or QMessageBox.Yes
    try:
        window._load_project_from_file(str(f))
    finally:
        qw.QMessageBox.question = original
    assert not asked and not os.path.exists(autosave)


def test_missing_image_clears_the_canvas(window, make_image):
    project = _two_image_project(make_image)
    project.images[0].annotations = [_polygon()]
    project.images[1].path = str(make_image("gone.png"))
    window._set_project(project)
    assert window._scene._polygon_items
    os.remove(project.images[1].path)
    window._go_to_image(1)
    assert not window._scene._polygon_items, "previous image's shapes must not stay on screen"
    assert window._scene.image_size == (0, 0)


def test_canvas_applies_exif_orientation(window, make_image):
    path = make_image("phone.jpg", width=50, height=30, orientation=6)
    window._set_project(Project(images=[ImageEntry(path=str(path))]))
    assert window._scene.image_size == (30, 50)
    assert (window._project.images[0].width, window._project.images[0].height) == (30, 50)
