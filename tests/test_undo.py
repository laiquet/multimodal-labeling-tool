from PySide6.QtGui import QUndoCommand

from src.commands import ImageUndoStack, DeleteClassCommand, MoveVertexCommand
from src.models import Project, ImageEntry, BBoxAnnotation, ClassDefinition


class Noop(QUndoCommand):
    def __init__(self, text="noop", project_wide=False):
        super().__init__(text)
        if project_wide:
            self.project_wide = True


def test_stack_remembers_image_per_command(qapp):
    current = {"img": "A"}
    stack = ImageUndoStack(lambda: current["img"])
    stack.push(Noop())
    current["img"] = "B"
    stack.push(Noop())
    stack.push(Noop(project_wide=True))
    assert stack.image_for_undo() is None
    stack.undo()
    assert stack.image_for_undo() == "B"
    stack.undo()
    assert stack.image_for_undo() == "A"
    assert stack.image_for_redo() == "B"
    stack.undo()
    assert stack.image_for_redo() == "A"


def test_macro_and_truncation(qapp):
    current = {"img": "A"}
    stack = ImageUndoStack(lambda: current["img"])
    stack.beginMacro("m")
    stack.push(Noop())
    stack.push(Noop())
    stack.endMacro()
    assert stack.count() == 1 and stack.image_for_undo() == "A"
    stack.undo()
    current["img"] = "C"
    stack.push(Noop())  # Replaces the undone macro
    assert stack.image_for_undo() == "C"
    stack.clear()
    assert stack.image_for_undo() is None


def test_merged_commands_keep_their_entry(qapp):
    stack = ImageUndoStack(lambda: "A")
    cb = lambda *a: None  # noqa: E731
    stack.push(MoveVertexCommand("x", 0, (0, 0), (1, 1), cb))
    stack.push(MoveVertexCommand("x", 0, (1, 1), (2, 2), cb))  # Merges
    assert stack.count() == 1 and stack.image_for_undo() == "A"


def _class_project():
    classes = [ClassDefinition(0, "cat"), ClassDefinition(1, "dog"), ClassDefinition(2, "bird")]
    images = [ImageEntry(path=f"{i}.png") for i in range(2)]
    images[0].annotations = [BBoxAnnotation(class_id=1, x=1), BBoxAnnotation(class_id=0, x=2),
                             BBoxAnnotation(class_id=1, x=3)]
    images[1].annotations = [BBoxAnnotation(class_id=0, x=4)]
    return Project(classes=classes, images=images)


def test_delete_class_undo_restores_order(qapp):
    project = _class_project()
    before = [list(img.annotations) for img in project.images]
    calls = []
    cmd = DeleteClassCommand(project, 1, lambda: calls.append(1))
    assert cmd.num_annotations == 2
    cmd.redo()
    assert [c.name for c in project.classes] == ["cat", "bird"]
    assert [a.x for a in project.images[0].annotations] == [2]
    cmd.undo()
    assert [c.name for c in project.classes] == ["cat", "dog", "bird"]
    assert [list(img.annotations) for img in project.images] == before
    assert len(calls) == 2


def test_delete_class_undo_after_id_was_reused(qapp):
    project = _class_project()
    cmd = DeleteClassCommand(project, 2, lambda: None)
    cmd.redo()
    project.classes.append(ClassDefinition(2, "fish"))  # New class takes the freed id
    cmd.undo()
    ids = [c.id for c in project.classes]
    assert len(ids) == len(set(ids))
    assert next(c for c in project.classes if c.name == "bird").id == 3
