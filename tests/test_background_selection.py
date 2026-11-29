"""comprueba el ranking de fondos y la persistencia de la revisión manual"""

import json
import random
import tempfile
import unittest
from pathlib import Path

from parasite_detection.backgrounds import covered_area, load_candidates
from scripts.labeling.select_copy_paste_backgrounds import Selection


class CoveredAreaTests(unittest.TestCase):
    def test_overlapping_nested_and_clipped_boxes(self):
        boxes = [[0, 0, 6, 6], [4, 4, 6, 6], [1, 1, 2, 2], [-5, -5, 6, 6]]
        self.assertEqual(covered_area(boxes, 10, 10), 68)
        self.assertEqual(covered_area([], 10, 10), 0)
        self.assertEqual(covered_area([[-5, -5, 20, 20]], 10, 10), 100)
        self.assertAlmostEqual(covered_area([[0.5, 0.5, 1.5, 1.5]], 10, 10), 2.25)

    def test_union_matches_independent_pixel_coverage(self):
        rng = random.Random(42)
        for _ in range(30):
            boxes = [[rng.randrange(-4, 12), rng.randrange(-4, 12), rng.randrange(1, 12), rng.randrange(1, 12)] for _ in range(8)]
            occupied = {
                (px, py)
                for x, y, width, height in boxes
                for px in range(max(0, x), min(10, x + width))
                for py in range(max(0, y), min(10, y + height))
            }
            self.assertEqual(covered_area(boxes, 10, 10), len(occupied))


class BackgroundSelectionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.data = self.root / "dedup"
        (self.data / "images/train").mkdir(parents=True)
        (self.data / "annotations").mkdir()
        images = [
            {"id": index, "file_name": f"{index:06d}.jpg", "width": 10, "height": 10}
            for index in range(1, 5)
        ]
        for image in images:
            (self.data / "images/train" / image["file_name"]).write_bytes(b"fixture")
        annotations = [
            {"image_id": 1, "category_id": 1, "bbox": [0, 0, 6, 6]},
            {"image_id": 1, "category_id": 2, "bbox": [4, 4, 6, 6]},
        ]
        (self.data / "annotations/instances_train.json").write_text(json.dumps({"images": images, "annotations": annotations}))
        self.labels = self.root / "labels.json"
        self.labels.write_text(json.dumps({"labels": {
            "000001": "microscopy", "000002": "microscopy", "000003": "slide",
            "999999": "microscopy",
        }}))
        self.output = self.root / "results/selection.json"

    def test_candidates_are_train_microscopy_sorted_by_union(self):
        records = load_candidates(self.data, self.labels)
        self.assertEqual([image["id"] for image in records], ["000002", "000001"])
        self.assertEqual(records[0]["free_fraction"], 1)
        self.assertAlmostEqual(records[1]["free_fraction"], 0.32)
        self.assertEqual([box["category_id"] for box in records[1]["boxes"]], [1, 2])

    def test_reviews_survive_reload_and_reset_without_changing_inputs(self):
        before = {path: path.read_bytes() for path in self.data.rglob("*") if path.is_file()}
        labels_before = self.labels.read_bytes()
        selection = Selection(self.data, self.labels, self.output)
        self.assertFalse(self.output.exists())
        selection.update("000002", "accepted")
        selection.update("000001", "rejected")
        payload = json.loads(self.output.read_text())
        self.assertEqual([image["id"] for image in payload["selected"]], ["000002"])
        self.assertEqual(payload["split"], "train")
        reloaded = Selection(self.data, self.labels, self.output)
        self.assertEqual(reloaded.reviews, {"000001": "rejected", "000002": "accepted"})
        reloaded.update("000002", None)
        self.assertEqual(json.loads(self.output.read_text())["selected"], [])
        self.assertEqual(self.labels.read_bytes(), labels_before)
        for path, contents in before.items():
            self.assertEqual(path.read_bytes(), contents)

    def test_rejects_non_candidates_invalid_decisions_and_input_overwrite(self):
        selection = Selection(self.data, self.labels, self.output)
        for image_id, value in [("000003", "accepted"), ("999999", "accepted"), ("000001", "other")]:
            with self.assertRaises(ValueError):
                selection.update(image_id, value)
        self.assertFalse(self.output.exists())
        with self.assertRaises(ValueError):
            Selection(self.data, self.labels, self.labels)
        with self.assertRaises(ValueError):
            Selection(self.data, self.labels, self.data / "annotations/instances_train.json")

    def test_save_failure_does_not_change_review_in_memory(self):
        selection = Selection(self.data, self.labels, self.output)
        self.output.parent.mkdir(parents=True)
        self.output.with_suffix(".json.tmp").mkdir()
        with self.assertRaises(OSError):
            selection.update("000001", "accepted")
        self.assertEqual(selection.reviews, {})


if __name__ == "__main__":
    unittest.main()
