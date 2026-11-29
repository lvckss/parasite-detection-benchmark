"""Check one-to-one error counts and isolation of validation visual labels."""

import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from pycocotools.coco import COCO

from parasite_detection.diagnostics import failure_tables, load_visual_labels
from scripts.labeling import classify_train_images as labeler


class DiagnosticsTests(unittest.TestCase):
    def setUp(self):
        self.coco = COCO()
        self.coco.dataset = {
            "images": [{"id": 1, "file_name": "000001.jpg", "width": 100, "height": 100}],
            "categories": [{"id": 1, "name": "A"}, {"id": 2, "name": "B"}],
            "annotations": [
                {"id": 1, "image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10], "area": 100, "iscrowd": 0},
                {"id": 2, "image_id": 1, "category_id": 2, "bbox": [50, 50, 10, 10], "area": 100, "iscrowd": 0},
            ],
        }
        with redirect_stdout(StringIO()):
            self.coco.createIndex()

    def test_duplicate_wrong_class_and_low_score_do_not_create_extra_hits(self):
        predictions = [
            {"image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10], "score": 0.9},
            {"image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10], "score": 0.8},
            {"image_id": 1, "category_id": 1, "bbox": [50, 50, 10, 10], "score": 0.7},
            {"image_id": 1, "category_id": 2, "bbox": [50, 50, 10, 10], "score": 0.1},
        ]
        images, classes, objects, errors = failure_tables(self.coco, predictions, {}, 0.25)
        self.assertEqual(images.iloc[0][["tp", "fp", "fn"]].tolist(), [1, 2, 1])
        self.assertEqual(images.iloc[0]["type"], "unclassified")
        counts = errors.set_index("error")["count"].to_dict()
        self.assertEqual(counts["Duplicado"], 1)
        self.assertEqual(counts["Clase incorrecta"], 1)
        self.assertEqual(objects.detected.sum(), 1)
        self.assertEqual(classes.set_index("category_id").loc[2, "fn"], 1)

    def test_no_detections_reports_all_objects_as_missed(self):
        images, classes, objects, errors = failure_tables(self.coco, [], {"000001": "collage"}, 0.25)
        self.assertEqual(images.iloc[0][["tp", "fp", "fn"]].tolist(), [0, 0, 2])
        self.assertEqual(images.iloc[0]["type"], "collage")
        self.assertEqual(classes.fn.sum(), 2)

    def test_repeated_image_stem_never_transfers_train_label_to_val(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "labels.json"
            path.write_text(json.dumps({"split": "train", "labels": {"000001": "microscopy"}}))
            with self.assertRaisesRegex(ValueError, "split='val'"):
                load_visual_labels(path, self.coco)
            path.write_text(json.dumps({"split": "val", "labels": {"000001": "slide"}}))
            self.assertEqual(load_visual_labels(path, self.coco), {"000001": "slide"})


class ValidationLabelerTests(unittest.TestCase):
    def test_val_records_and_persistence_do_not_touch_train_labels(self):
        with tempfile.TemporaryDirectory(dir=labeler.ROOT) as temporary:
            root = Path(temporary)
            image_dir = root / "images/val"
            image_dir.mkdir(parents=True)
            (image_dir / "000001.jpg").write_bytes(b"fixture")
            (root / "annotations").mkdir()
            (root / "annotations/instances_val.json").write_text(json.dumps({"images": [{"file_name": "000001.jpg"}]}))
            train_labels = root / "train_labels.json"
            train_labels.write_text('{"split":"train","labels":{"000001":"microscopy"}}')
            before = train_labels.read_bytes()
            val_labels = root / "val_labels.json"
            with patch.multiple(labeler, SPLIT="val", IMAGE_DIR=image_dir, LABEL_FILE=val_labels):
                with patch.object(labeler.Handler, "batches", {}), patch.object(labeler.Handler, "records", []):
                    records = labeler.image_records()
                    self.assertEqual(labeler.Handler.batches, {"Revisión": ["000001"]})
                    labeler.Handler.records = records
                    handler = labeler.Handler.__new__(labeler.Handler)
                    handler.write_labels({"000001": "collage"})
            saved = json.loads(val_labels.read_text())
            self.assertEqual(saved["split"], "val")
            self.assertEqual(saved["labels"], {"000001": "collage"})
            self.assertEqual(train_labels.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
