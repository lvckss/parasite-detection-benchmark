"""comprueba los datasets ampliados y que yolo no descarte sus imágenes"""

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from PIL import Image
from ultralytics.cfg import get_cfg

from parasite_detection import yolo


class YoloDatasetTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.baseline = root / "baseline"
        self.augmented = root / "copy-paste"
        manifest = root / "train.json"
        manifest.write_text(json.dumps({"ordered_ids": ["000001", "000002"]}))
        for name, value in (("DEDUP_DATA", self.baseline), ("TRAIN_MANIFEST", manifest)):
            replacement = patch.object(yolo, name, value)
            replacement.start()
            self.addCleanup(replacement.stop)
        self.categories = [{"id": i, "name": f"class {i}"} for i in range(1, 9)]
        for split, ids in (("train", [1, 2]), ("val", [3]), ("test", [4])):
            (self.baseline / "images" / split).mkdir(parents=True)
            (self.baseline / "labels" / split).mkdir(parents=True)
            coco = {"categories": self.categories, "images": [], "annotations": []}
            for image_id in ids:
                name = f"{image_id:06d}"
                Image.new("RGB", (32, 32), "gray").save(self.baseline / "images" / split / f"{name}.png")
                (self.baseline / "labels" / split / f"{name}.txt").write_text("0 0.5 0.5 0.25 0.25\n")
                coco["images"].append({"id": image_id, "file_name": f"{name}.png", "width": 32, "height": 32})
                coco["annotations"].append({"id": image_id, "image_id": image_id, "category_id": 1,
                                            "bbox": [12, 12, 8, 8], "area": 64, "iscrowd": 0})
            self.write_split(self.baseline, split, coco)
        mapping = [{"yolo_id": c["id"] - 1, "coco_id": c["id"], "torchvision_label": c["id"],
                    "name": c["name"]} for c in self.categories]
        (self.baseline / "class_mapping.json").write_text(json.dumps(mapping))
        shutil.copytree(self.baseline, self.augmented)
        coco = self.read_split(self.augmented, "train")
        coco["images"].append({"id": 5, "file_name": "copy_paste_000001.png", "width": 32, "height": 32,
                               "source_image_id": 1, "augmentation_index": 1,
                               "copy_paste": [{"category_id": 1, "bbox": [12, 12, 8, 8]}]})
        coco["annotations"].append({"id": 5, "image_id": 5, "category_id": 1,
                                    "bbox": [12, 12, 8, 8], "area": 64, "iscrowd": 0})
        self.write_split(self.augmented, "train", coco)
        Image.new("RGB", (32, 32), "white").save(self.augmented / "images/train/copy_paste_000001.png")
        (self.augmented / "labels/train/copy_paste_000001.txt").write_text("0 0.5 0.5 0.25 0.25\n")
        (self.augmented / "copy_paste.json").write_text(json.dumps({
            "settings": {"composition": {"variants_per_destination": 1}},
            "generated_images": 1, "pasted_objects": 1,
        }))

    def read_split(self, directory, split):
        return json.loads((directory / "annotations" / f"instances_{split}.json").read_text())

    def write_split(self, directory, split, coco):
        (directory / "annotations").mkdir(exist_ok=True)
        (directory / "annotations" / f"instances_{split}.json").write_text(json.dumps(coco))

    def build_train(self):
        trainer = yolo.ParasiteTrainer.__new__(yolo.ParasiteTrainer)
        trainer.args = get_cfg(overrides={"task": "detect", "imgsz": 64, "batch": 2, "cache": False})
        trainer.data = yolo._check_dataset(self.augmented)
        trainer.model = SimpleNamespace(stride=torch.tensor([32]))
        return trainer.build_dataset(str(self.augmented / "images/train"), mode="train", batch=2)

    def test_baseline_and_augmented_dataset_load_all_images(self):
        self.assertEqual(yolo._check_dataset(self.baseline)["path"], str(self.baseline))
        dataset = self.build_train()
        self.assertEqual(len(dataset), 3)
        self.assertFalse(dataset.augment)
        sample = dataset[0]
        self.assertEqual(tuple(sample["img"].shape), (3, 64, 64))
        self.assertEqual(len(sample["cls"]), 1)

    def test_augmented_train_cannot_omit_original_images(self):
        coco = self.read_split(self.augmented, "train")
        coco["images"] = coco["images"][1:]
        coco["annotations"] = [a for a in coco["annotations"] if a["image_id"] != 1]
        (self.augmented / "images/train/000001.png").unlink()
        (self.augmented / "labels/train/000001.txt").unlink()
        self.write_split(self.augmented, "train", coco)
        with self.assertRaisesRegex(ValueError, "conservar todas"):
            yolo._check_dataset(self.augmented)

    def test_validation_and_test_annotations_are_preserved(self):
        for split in ("val", "test"):
            with self.subTest(split=split):
                coco = self.read_split(self.augmented, split)
                coco["annotations"][0]["bbox"][0] += 1
                self.write_split(self.augmented, split, coco)
                with self.assertRaisesRegex(ValueError, f"anotaciones de {split}"):
                    yolo._check_dataset(self.augmented)
                self.write_split(self.augmented, split, self.read_split(self.baseline, split))

    def test_validation_pixels_and_test_labels_are_preserved(self):
        image = self.augmented / "images/val/000003.png"
        original = image.read_bytes()
        Image.new("RGB", (32, 32), "red").save(image)
        with self.assertRaisesRegex(ValueError, "imágenes y etiquetas de val"):
            yolo._check_dataset(self.augmented)
        image.write_bytes(original)
        (self.augmented / "labels/test/000004.txt").write_text("")
        with self.assertRaisesRegex(ValueError, "imágenes y etiquetas de test"):
            yolo._check_dataset(self.augmented)

    def test_invalid_generated_label_is_rejected_before_loading(self):
        (self.augmented / "labels/train/copy_paste_000001.txt").write_text("8 0.5 0.5 0.25 0.25\n")
        with self.assertRaisesRegex(ValueError, "Etiqueta fuera de rango"):
            self.build_train()

    def test_coco_and_yolo_validate_copy_paste_sources_and_manifest_totals(self):
        from parasite_detection.dataset_validation import validate_coco_dataset

        validate_coco_dataset(self.augmented, expected_train_stems={"000001", "000002"})
        coco = self.read_split(self.augmented, "train")
        coco["images"][-1]["source_image_id"] = 999
        self.write_split(self.augmented, "train", coco)
        with self.assertRaisesRegex(ValueError, "fuente inexistente"):
            yolo._check_dataset(self.augmented)
        coco["images"][-1]["source_image_id"] = 1
        self.write_split(self.augmented, "train", coco)
        path = self.augmented / "copy_paste.json"
        metadata = json.loads(path.read_text())
        metadata["generated_images"] = 2
        path.write_text(json.dumps(metadata))
        with self.assertRaisesRegex(ValueError, "totales del manifiesto"):
            validate_coco_dataset(self.augmented, expected_train_stems={"000001", "000002"})

    def test_duplicate_images_and_extra_baseline_images_are_rejected(self):
        coco = self.read_split(self.augmented, "train")
        coco["images"].append(coco["images"][0])
        self.write_split(self.augmented, "train", coco)
        with self.assertRaisesRegex(ValueError, "únicos"):
            yolo._check_dataset(self.augmented)
        coco = self.read_split(self.baseline, "train")
        coco["images"].append({"id": 5, "file_name": "extra.png", "width": 32, "height": 32})
        self.write_split(self.baseline, "train", coco)
        with self.assertRaisesRegex(ValueError, "baseline debe coincidir"):
            yolo._check_dataset(self.baseline)


if __name__ == "__main__":
    unittest.main()
