import json

import numpy as np
import pytest

from src.io.exporters import YOLOExporter, SAM2Exporter, COCOExporter, _coco_file_names
from src.models import Project, ImageEntry, BBoxAnnotation, PolygonAnnotation


def _parse(line):
    parts = line.split()
    return int(parts[0]), [float(v) for v in parts[1:]]


class TestYoloDetectionLine:
    def test_box_inside(self):
        ann = BBoxAnnotation(x=10, y=20, width=30, height=40, class_id=2)
        cls, (cx, cy, w, h) = _parse(YOLOExporter._detection_line(ann, 100, 100))
        assert cls == 2
        assert (cx, cy, w, h) == pytest.approx((0.25, 0.4, 0.3, 0.4))

    def test_box_past_left_edge_is_clipped_not_grown(self):
        # Spans x = -50..50 in a 100 px image: visible part is 0..50
        ann = BBoxAnnotation(x=-50, y=10, width=100, height=20)
        _, (cx, cy, w, h) = _parse(YOLOExporter._detection_line(ann, 100, 100))
        assert (cx, w) == pytest.approx((0.25, 0.5))
        assert (cy, h) == pytest.approx((0.2, 0.2))

    def test_box_past_bottom_right(self):
        ann = BBoxAnnotation(x=80, y=90, width=40, height=40)
        _, (cx, cy, w, h) = _parse(YOLOExporter._detection_line(ann, 100, 100))
        assert (cx, cy, w, h) == pytest.approx((0.9, 0.95, 0.2, 0.1))

    def test_box_fully_outside_is_dropped(self):
        ann = BBoxAnnotation(x=150, y=10, width=20, height=20)
        assert YOLOExporter._detection_line(ann, 100, 100) is None

    def test_polygon_uses_clipped_bounds(self):
        ann = PolygonAnnotation(points=[(-10, -10), (60, -10), (60, 40), (-10, 40)])
        _, (cx, cy, w, h) = _parse(YOLOExporter._detection_line(ann, 100, 100))
        assert (cx, cy, w, h) == pytest.approx((0.3, 0.2, 0.6, 0.4))


class TestRle:
    @pytest.mark.parametrize("corner", [True, False])
    def test_round_trip_small(self, corner):
        mask = np.zeros((4, 5), np.uint8)
        mask[1:3, 2:4] = 1
        if corner:
            mask[0, 0] = 1
        rle = SAM2Exporter._mask_to_rle(mask)
        assert (SAM2Exporter._rle_to_mask(rle, 4, 5) == mask).all()
        runs = list(map(int, rle.split()))
        assert sum(runs) == mask.size
        assert all(r > 0 for r in runs[1:]), "only the first (background) run may be empty"

    def test_round_trip_random(self, rng):
        for _ in range(20):
            h, w = rng.randint(1, 40, size=2)
            mask = (rng.rand(h, w) > 0.5).astype(np.uint8)
            rle = SAM2Exporter._mask_to_rle(mask)
            assert (SAM2Exporter._rle_to_mask(rle, h, w) == mask).all()

    def test_full_and_empty(self):
        for value in (0, 1):
            mask = np.full((3, 3), value, np.uint8)
            assert (SAM2Exporter._rle_to_mask(SAM2Exporter._mask_to_rle(mask), 3, 3) == mask).all()

    def test_matches_pycocotools(self, rng):
        mask_util = pytest.importorskip("pycocotools.mask")
        mask = (rng.rand(13, 17) > 0.6).astype(np.uint8)
        mask[0, 0] = 1
        ours = list(map(int, SAM2Exporter._mask_to_rle(mask).split()))
        ref = mask_util.frPyObjects({"counts": ours, "size": [13, 17]}, 13, 17)
        assert (mask_util.decode(ref) == mask).all()


class TestFileNames:
    def test_unique_names_stay_bare(self, tmp_path):
        images = [ImageEntry(path=str(tmp_path / "a" / "x.jpg")), ImageEntry(path=str(tmp_path / "b" / "y.jpg"))]
        assert _coco_file_names(images) == ["x.jpg", "y.jpg"]

    def test_duplicate_names_become_relative_paths(self, tmp_path):
        images = [ImageEntry(path=str(tmp_path / "a" / "x.jpg")), ImageEntry(path=str(tmp_path / "b" / "x.jpg"))]
        assert _coco_file_names(images) == ["a/x.jpg", "b/x.jpg"]

    def test_flat_yolo_export_refuses_clashing_stems(self, tmp_path):
        project = Project(images=[
            ImageEntry(path=str(tmp_path / "x.jpg"), width=10, height=10,
                       annotations=[BBoxAnnotation(x=1, y=1, width=2, height=2)]),
            ImageEntry(path=str(tmp_path / "x.png"), width=10, height=10,
                       annotations=[BBoxAnnotation(x=1, y=1, width=2, height=2)]),
        ])
        assert not YOLOExporter.export_detection(project, str(tmp_path / "out"))
        assert not (tmp_path / "out" / "labels" / "x.txt").exists()

    def test_coco_export_uses_unique_names(self, tmp_path, make_image):
        a = make_image("x.png", folder=tmp_path / "a")
        b = make_image("x.png", folder=tmp_path / "b")
        project = Project(images=[
            ImageEntry(path=str(a), annotations=[BBoxAnnotation(x=1, y=1, width=5, height=5)]),
            ImageEntry(path=str(b), annotations=[BBoxAnnotation(x=1, y=1, width=5, height=5)]),
        ])
        out = tmp_path / "coco.json"
        assert COCOExporter.export(project, str(out))
        names = [im["file_name"] for im in json.loads(out.read_text(encoding="utf-8"))["images"]]
        assert names == ["a/x.png", "b/x.png"]


def test_flat_export_reads_size_of_unopened_images(tmp_path, make_image):
    path = make_image("never_opened.png", width=200, height=100)
    project = Project(images=[ImageEntry(path=str(path), annotations=[BBoxAnnotation(x=0, y=0, width=100, height=50)])])
    assert YOLOExporter.export_detection(project, str(tmp_path / "out"))
    line = (tmp_path / "out" / "labels" / "never_opened.txt").read_text(encoding="utf-8").strip()
    assert _parse(line)[1] == pytest.approx([0.25, 0.25, 0.5, 0.5])
