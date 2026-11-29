"""comprueba las máscaras y la exportación sin depender de una gpu"""

import copy
import json
import random
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np
import cv2
from PIL import Image, ImageDraw

from parasite_detection.copy_paste.compose import compose_image, reference_size, transform_cutout
from parasite_detection.copy_paste.blend import background_statistics, degrade_quality, match_color, paste_cutout, quality_profile
from parasite_detection.copy_paste.dataset import generate_dataset, load_bank
from parasite_detection.copy_paste.expand import expand_bank
from parasite_detection.copy_paste.inpaint import BigLama, box_removal_mask, choose_backgrounds, clean_backgrounds, removal_masks
from parasite_detection.copy_paste.review import BackgroundReview, DonorReview
from parasite_detection.copy_paste.quality import match_detail, pixel_grid, reference_detail, sharpness
from parasite_detection.copy_paste.sam import extract_bank, filter_mask
from parasite_detection.copy_paste.sources import ROOT, load_sources, read_json, validate_settings


class EllipsePredictor:
    """permite verificar geometría y reanudación sin simular calidad real de sam"""

    def __init__(self):
        self.images_seen = 0

    def set_image(self, image):
        self.images_seen += 1
        self.shape = (image.height, image.width)

    def predict(self, box):
        x1, y1, x2, y2 = box
        yy, xx = np.indices(self.shape)
        mask = ((xx - (x1 + x2 - 1) / 2) / ((x2 - x1) * 0.4)) ** 2
        mask += ((yy - (y1 + y2 - 1) / 2) / ((y2 - y1) * 0.4)) ** 2
        return mask <= 1, 0.95


class CopyPasteTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.data = self.root / "dataset"
        self.labels = self.root / "labels.json"
        self.selection = self.root / "selection.json"
        self.bank = self.root / "bank"
        self.checkpoint = self.root / "checkpoint.pt"
        self.checkpoint.write_bytes(b"test checkpoint")
        self.settings = read_json(ROOT / "configs/copy_paste.json")
        self.settings["composition"]["scale"] = [1, 1]
        self.settings["composition"]["variants_per_destination"] = 1
        self.settings["composition"]["objects_per_image"] = [2, 2]
        self.settings["composition"]["position_attempts_per_donor"] = 1000
        categories = [{"id": category, "name": f"class {category}"} for category in range(1, 9)]
        train_images = [{"id": index, "file_name": f"{index:06d}.png", "width": 64, "height": 64} for index in range(1, 5)]
        train_annotations = [
            {"id": 10, "image_id": 1, "category_id": 1, "bbox": [8, 8, 16, 16], "area": 256, "iscrowd": 0},
            {"id": 20, "image_id": 2, "category_id": 8, "bbox": [8, 8, 16, 16], "area": 256, "iscrowd": 0},
            {"id": 40, "image_id": 4, "category_id": 3, "bbox": [8, 8, 16, 16], "area": 256, "iscrowd": 0},
        ]
        for split in ("train", "val", "test"):
            images = train_images if split == "train" else [{"id": 5, "file_name": "000005.png", "width": 64, "height": 64}]
            annotations = train_annotations if split == "train" else []
            directory = self.data / "images" / split
            directory.mkdir(parents=True)
            for record in images:
                image = Image.new("RGB", (64, 64), (180, 180, 180))
                draw = ImageDraw.Draw(image)
                draw.rectangle((0, 0, 63, 3), fill="black")
                if record["id"] != 3:
                    draw.ellipse((9, 9, 22, 22), fill=(210, 40, 40))
                image.save(directory / record["file_name"])
            (self.data / "annotations").mkdir(exist_ok=True)
            (self.data / "annotations" / f"instances_{split}.json").write_text(json.dumps({
                "images": images, "annotations": annotations, "categories": categories,
            }))
            (self.data / "labels" / split).mkdir(parents=True)
            if split != "train":
                (self.data / "labels" / split / "000005.txt").write_text("")
        (self.data / "class_mapping.json").write_text(json.dumps([
            {"coco_id": category, "torchvision_label": category, "yolo_id": category - 1}
            for category in range(1, 9)
        ]))
        self.labels.write_text(json.dumps({"labels": {
            "000001": "microscopy", "000002": "microscopy", "000003": "microscopy",
            "000004": "slide", "000005": "microscopy",
        }}))
        self.selection.write_text(json.dumps({
            "source_dataset": "dataset", "source_labels": "labels.json", "split": "train", "manual_label": "microscopy",
            "reviews": {"000001": "accepted", "000002": "rejected", "000003": "accepted"},
            "selected": [{"id": "000001"}, {"id": "000003"}],
        }))
        self.sources = load_sources(self.data, self.labels, self.selection, root=self.root)

    def extract(self, predictor=None):
        return extract_bank(self.sources, self.bank, self.settings["sam"], self.checkpoint,
                            self.settings["seed"], predictor=predictor or EllipsePredictor())

    def test_donors_are_independent_of_destination_selection_and_exclude_other_splits(self):
        self.assertEqual({item["image_id"] for item in self.sources["donors"]}, {1, 2})
        self.assertEqual(self.sources["target_ids"], [1, 3])
        selection = read_json(self.selection)
        selection["reviews"]["000005"] = "accepted"
        selection["selected"].append({"id": "000005"})
        self.selection.write_text(json.dumps(selection))
        with self.assertRaises(ValueError):
            load_sources(self.data, self.labels, self.selection, root=self.root)

    def test_extraction_is_resumable_and_checks_settings(self):
        predictor = EllipsePredictor()
        manifest = self.extract(predictor)
        self.assertEqual(predictor.images_seen, 2)
        self.assertTrue(manifest["complete"])
        self.assertTrue(all(record["status"] == "accepted" for record in manifest["records"]))
        self.extract(predictor)
        self.assertEqual(predictor.images_seen, 2)
        (self.bank / manifest["records"][0]["cutout"]).unlink()
        self.extract(predictor)
        self.assertEqual(predictor.images_seen, 3)
        changed = dict(self.settings["sam"], min_score=0.9)
        with self.assertRaises(ValueError):
            extract_bank(self.sources, self.bank, changed, self.checkpoint, 42, predictor=predictor)

    def test_mask_filters_reject_leaks_and_bad_scores(self):
        annotation = self.sources["donors"][0]
        mask = np.zeros((64, 64), dtype=bool)
        mask[10:22, 10:22] = True
        accepted, reason = filter_mask(mask, 0.95, annotation, [annotation], self.settings["sam"])
        self.assertIsNone(reason)
        self.assertEqual(accepted.sum(), 144)
        self.assertEqual(filter_mask(mask, 0.1, annotation, [annotation], self.settings["sam"])[1], "low_sam_score")
        mask[30:50, 30:50] = True
        self.assertEqual(filter_mask(mask, 0.95, annotation, [annotation], self.settings["sam"])[1], "mask_outside_box")

    def test_composition_preserves_original_objects_and_avoids_black_border(self):
        donors = self.extract()["records"]
        with Image.open(self.data / "images/train/000001.png") as source:
            original = source.convert("RGB")
        args = (original, self.sources["annotations"][1], 1, donors, self.bank, self.settings["composition"])
        composed, pasted, requested = compose_image(*args, random.Random(42), sources=self.sources)
        self.assertEqual(requested, 2)
        self.assertEqual(len(pasted), 1)
        self.assertEqual(pasted[0]["donor_image_id"], 2)
        x, y, width, height = pasted[0]["bbox"]
        self.assertGreaterEqual(y, 8)
        self.assertFalse(x < 28 and y < 28 and x + width > 4 and y + height > 4)
        np.testing.assert_array_equal(np.asarray(original)[8:24, 8:24], np.asarray(composed)[8:24, 8:24])
        replay, second_pastes, _ = compose_image(*args, random.Random(42), sources=self.sources)
        self.assertEqual(pasted, second_pastes)
        np.testing.assert_array_equal(np.asarray(replay), np.asarray(composed))
        black = Image.new("RGB", original.size, "black")
        _, failed, _ = compose_image(black, [], 1, donors, self.bank, self.settings["composition"], random.Random(42), sources=self.sources)
        self.assertEqual(failed, [])

    def test_scale_uses_destination_size_and_limits_upscaling(self):
        settings = dict(self.settings["composition"], rotation_degrees=[0, 0])
        large = Image.new("RGBA", (100, 100), (255, 0, 0, 255))
        transformed, metadata = transform_cutout(large, settings, random.Random(42), reference_area=256)
        self.assertEqual(transformed.size, (16, 16))
        self.assertAlmostEqual(metadata["scale"], 0.16)
        small = Image.new("RGBA", (4, 4), (255, 0, 0, 255))
        self.assertEqual(transform_cutout(small, settings, random.Random(42), reference_area=10000), (None, None))

    def test_arbitrary_rotation_keeps_tight_mask_and_is_reproducible(self):
        cutout = Image.new("RGBA", (40, 20), (180, 80, 30, 0))
        ImageDraw.Draw(cutout).ellipse((2, 2, 37, 17), fill=(180, 80, 30, 255))
        settings = dict(self.settings["composition"], rotation_degrees=[37, 37])
        first, metadata = transform_cutout(cutout, settings, random.Random(42), reference_area=800)
        second, repeated = transform_cutout(cutout, settings, random.Random(42), reference_area=800)
        self.assertEqual(metadata["rotation"], 37)
        self.assertEqual(first.getchannel("A").getbbox(), (0, 0, first.width, first.height))
        self.assertEqual(metadata, repeated)
        np.testing.assert_array_equal(np.asarray(first), np.asarray(second))

    def test_generation_rejects_incomplete_or_outdated_bank(self):
        self.extract()
        manifest = read_json(self.bank / "donors.json")
        manifest["complete"] = False
        (self.bank / "donors.json").write_text(json.dumps(manifest))
        with self.assertRaises(ValueError):
            generate_dataset(self.sources, self.bank, self.root / "incomplete", self.settings)
        manifest["complete"] = True
        manifest["identity"]["fingerprints"]["manual_labels"] = "changed"
        (self.bank / "donors.json").write_text(json.dumps(manifest))
        with self.assertRaises(ValueError):
            generate_dataset(self.sources, self.bank, self.root / "outdated", self.settings)

    def make_review(self):
        records = load_bank(self.sources, self.bank)
        return DonorReview(self.bank, self.root / "donor_selection.json", records, self.sources["coco"]["categories"])

    def test_donor_review_saves_reloads_and_filters_pending_and_rejected(self):
        self.extract()
        before = (self.bank / "donors.json").read_bytes()
        review = self.make_review()
        self.assertFalse(review.output.exists())
        review.update("10", "accepted")
        self.assertEqual([record["annotation_id"] for record in load_bank(self.sources, self.bank, review.output)], [10])
        review.update("20", "rejected")
        self.assertEqual(self.make_review().reviews, {"10": "accepted", "20": "rejected"})
        review.update("10", None)
        self.assertEqual(read_json(review.output)["selected_annotation_ids"], [])
        with self.assertRaises(ValueError):
            load_bank(self.sources, self.bank, review.output)
        self.assertEqual((self.bank / "donors.json").read_bytes(), before)

    def test_donor_review_rejects_unknown_ids_changed_banks_and_failed_writes(self):
        self.extract()
        review = self.make_review()
        with self.assertRaises(ValueError):
            review.update("9999", "accepted")
        with self.assertRaises(ValueError):
            review.update("10", "other")
        review.output.with_suffix(".json.tmp").mkdir()
        with self.assertRaises(OSError):
            review.update("10", "accepted")
        self.assertEqual(review.reviews, {})
        review.output.with_suffix(".json.tmp").rmdir()
        review.update("10", "accepted")
        manifest = read_json(self.bank / "donors.json")
        manifest["extra"] = "changed"
        (self.bank / "donors.json").write_text(json.dumps(manifest))
        with self.assertRaises(ValueError):
            self.make_review()

    def test_generation_uses_only_manually_accepted_donors(self):
        self.extract()
        review = self.make_review()
        output = self.root / "manually_selected"
        with self.assertRaises(FileNotFoundError):
            generate_dataset(self.sources, self.bank, output, self.settings, donor_selection=review.output)
        self.assertFalse(output.exists())
        review.update("20", "accepted")
        review.update("10", "rejected")
        summary = generate_dataset(self.sources, self.bank, output, self.settings, donor_selection=review.output)
        self.assertIsNotNone(summary["donor_selection_sha256"])
        generated = [image for image in read_json(output / "annotations/instances_train.json")["images"] if "copy_paste" in image]
        self.assertTrue(generated)
        self.assertEqual({paste["donor_annotation_id"] for image in generated for paste in image["copy_paste"]}, {20})

    def test_bounded_extraction_stops_at_requested_count_and_repairs_resume(self):
        output = self.root / "bounded"
        predictor = EllipsePredictor()
        args = (self.sources, output, self.settings["sam"], self.checkpoint, 42)
        manifest = extract_bank(*args, predictor=predictor, accepted_limit=1)
        self.assertEqual(sum(record["status"] == "accepted" for record in manifest["records"]), 1)
        self.assertEqual(predictor.images_seen, 1)
        extract_bank(*args, predictor=predictor, accepted_limit=1)
        self.assertEqual(predictor.images_seen, 1)
        (output / manifest["records"][0]["cutout"]).unlink()
        repaired = extract_bank(*args, predictor=predictor, accepted_limit=1)
        self.assertEqual(sum(record["status"] == "accepted" for record in repaired["records"]), 1)
        self.assertTrue((output / repaired["records"][0]["cutout"]).is_file())

    def test_expansion_keeps_decisions_and_adds_only_unseen_class_instances(self):
        self.extract()
        review = self.make_review()
        review.update("10", "accepted")
        review.update("20", "rejected")
        original_bank = (self.bank / "donors.json").read_bytes()
        original_selection = review.output.read_bytes()
        sources = dict(self.sources)
        sources["donors"] = self.sources["donors"] + [{
            "id": 30, "image_id": 1, "category_id": 8, "bbox": [35, 35, 12, 12],
        }]
        output, selection = self.root / "expanded", self.root / "expanded_selection.json"
        manifest = expand_bank(
            sources, self.bank, review.output, output, selection, 8, 1,
            self.settings["sam"], self.checkpoint, 42, predictor=EllipsePredictor(),
        )
        self.assertEqual(manifest["extension"]["added_annotation_ids"], [30])
        records = load_bank(sources, output)
        self.assertEqual({record["annotation_id"] for record in records}, {10, 20, 30})
        self.assertEqual(read_json(selection)["reviews"], {"10": "accepted", "20": "rejected"})
        self.assertEqual([record["annotation_id"] for record in load_bank(sources, output, selection)], [10])
        self.assertEqual((self.bank / "donors.json").read_bytes(), original_bank)
        self.assertEqual(review.output.read_bytes(), original_selection)

    def test_bounded_extraction_limits_each_source_image(self):
        sources = dict(self.sources)
        sources["donors"] = self.sources["donors"] + [{
            "id": 30, "image_id": 1, "category_id": 1, "bbox": [35, 35, 12, 12],
        }]
        manifest = extract_bank(
            sources, self.root / "diverse", self.settings["sam"], self.checkpoint, 42,
            predictor=EllipsePredictor(), accepted_limit=2, max_per_image=1,
        )
        accepted = [record for record in manifest["records"] if record["status"] == "accepted"]
        self.assertEqual(len(accepted), 2)
        self.assertEqual({record["image_id"] for record in accepted}, {1, 2})

    def test_export_keeps_evaluation_bytes_and_correct_class_mapping(self):
        self.extract()
        self.settings["composition"]["quality"]["destinations"] = {"000001": {"enabled": True}}
        before = {path: path.read_bytes() for path in self.data.rglob("*") if path.is_file()}
        output = self.root / "augmented"
        summary = generate_dataset(self.sources, self.bank, output, self.settings)
        self.assertEqual(summary["generated_images"], 2)
        train = read_json(output / "annotations/instances_train.json")
        generated = [image for image in train["images"] if "copy_paste" in image]
        self.assertEqual(len(train["images"]), 6)
        self.assertEqual(len({image["id"] for image in train["images"]}), 6)
        self.assertEqual(len({annotation["id"] for annotation in train["annotations"]}), len(train["annotations"]))
        for image in generated:
            pasted = image["copy_paste"]
            for paste in pasted:
                self.assertEqual(paste["appearance"]["quality"]["applied"], image["source_image_id"] == 1)
            labels = (output / "labels/train" / f"{Path(image['file_name']).stem}.txt").read_text().splitlines()
            original_count = len(self.sources["annotations"][image["source_image_id"]])
            self.assertEqual(len(labels), original_count + len(pasted))
            for line, paste in zip(labels[original_count:], pasted):
                category, cx, cy, width, height = map(float, line.split())
                self.assertEqual(category, paste["category_id"] - 1)
                self.assertAlmostEqual(width * 64, paste["bbox"][2], places=5)
                self.assertAlmostEqual(height * 64, paste["bbox"][3], places=5)
                self.assertAlmostEqual(cx * 64, paste["bbox"][0] + paste["bbox"][2] / 2, places=5)
                self.assertAlmostEqual(cy * 64, paste["bbox"][1] + paste["bbox"][3] / 2, places=5)
        for path, contents in before.items():
            self.assertEqual(path.read_bytes(), contents)
            relative = path.relative_to(self.data)
            if relative.parts[:2] in [("images", "val"), ("images", "test"), ("labels", "val"), ("labels", "test")] or relative.name in ("instances_val.json", "instances_test.json"):
                self.assertEqual((output / relative).read_bytes(), contents)
        with self.assertRaises(FileExistsError):
            generate_dataset(self.sources, self.bank, output, self.settings)

    def test_failed_generation_leaves_no_partial_dataset(self):
        self.extract()
        settings = copy.deepcopy(self.settings)
        settings["composition"]["min_background_gray"] = 255
        output = self.root / "cannot_place"
        with self.assertRaises(ValueError):
            generate_dataset(self.sources, self.bank, output, settings)
        self.assertFalse(output.exists())
        self.assertEqual(list(self.root.glob(".cannot_place-*")), [])

    def test_extension_keeps_existing_images_labels_and_coco_ids(self):
        self.extract()
        output = self.root / "expanded"
        first = generate_dataset(self.sources, self.bank, output, self.settings)
        before = {p.relative_to(output): p.read_bytes() for p in output.rglob("*")
                  if p.is_file() and p.relative_to(output).parts[0] in ("images", "labels")}
        old_coco = read_json(output / "annotations/instances_train.json")
        self.settings["composition"]["variants_per_destination"] = 3
        expanded = generate_dataset(self.sources, self.bank, output, self.settings, extend=True)
        self.assertEqual(expanded["generated_images"], first["generated_images"] * 3)
        for path, contents in before.items():
            self.assertEqual((output / path).read_bytes(), contents)
        coco = read_json(output / "annotations/instances_train.json")
        self.assertEqual(coco["images"][:len(old_coco["images"])], old_coco["images"])
        self.assertEqual(coco["annotations"][:len(old_coco["annotations"])], old_coco["annotations"])
        self.assertEqual(len({a["id"] for a in coco["annotations"]}), len(coco["annotations"]))
        self.assertEqual(len(expanded["attempts"]), 6)
        self.assertFalse(output.with_name(".expanded-before-extension").exists())

    def test_extension_rejects_parameter_changes_and_leaves_failed_attempt_untouched(self):
        self.extract()
        output = self.root / "expanded"
        generate_dataset(self.sources, self.bank, output, self.settings)
        before = {p.relative_to(output): p.read_bytes() for p in output.rglob("*") if p.is_file()}
        with self.assertRaisesRegex(ValueError, "aumenta las variantes"):
            generate_dataset(self.sources, self.bank, output, self.settings, extend=True)
        self.settings["composition"]["variants_per_destination"] = 2
        changed = copy.deepcopy(self.settings)
        changed["seed"] += 1
        with self.assertRaisesRegex(ValueError, "conserva los parámetros"):
            generate_dataset(self.sources, self.bank, output, changed, extend=True)
        with patch("parasite_detection.copy_paste.dataset.compose_image", side_effect=RuntimeError("fallo simulado")):
            with self.assertRaisesRegex(RuntimeError, "fallo simulado"):
                generate_dataset(self.sources, self.bank, output, self.settings, extend=True)
        for path, contents in before.items():
            self.assertEqual((output / path).read_bytes(), contents)
        self.assertEqual(list(self.root.glob(".expanded-*")), [])

    def test_extension_restores_original_dataset_when_publication_fails(self):
        self.extract()
        output = self.root / "expanded"
        generate_dataset(self.sources, self.bank, output, self.settings)
        before = {p.relative_to(output): p.read_bytes() for p in output.rglob("*") if p.is_file()}
        self.settings["composition"]["variants_per_destination"] = 2
        original_rename = Path.rename

        def fail_staging(source, destination):
            if source.name.startswith(".expanded-") and source.name != ".expanded-before-extension":
                raise OSError("fallo al publicar")
            return original_rename(source, destination)

        with patch.object(Path, "rename", autospec=True, side_effect=fail_staging):
            with self.assertRaisesRegex(OSError, "fallo al publicar"):
                generate_dataset(self.sources, self.bank, output, self.settings, extend=True)
        for path, contents in before.items():
            self.assertEqual((output / path).read_bytes(), contents)
        self.assertEqual(list(self.root.glob(".expanded-*")), [])


class CleanBackgroundTests(unittest.TestCase):
    def setUp(self):
        CopyPasteTests.setUp(self)
        self.background_bank = self.root / "backgrounds"
        self.background_selection = self.root / "background_selection.json"

    def generate_backgrounds(self, inpainter=None):
        class FlatInpainter:
            def predict(self, image, mask):
                pixels = np.array(image)
                pixels[mask] = [180, 180, 180]
                return Image.fromarray(pixels)

        return clean_backgrounds(self.sources, self.settings, self.background_bank, self.checkpoint,
                                 inpainter=inpainter or FlatInpainter())

    def test_background_generation_uses_selected_images_and_keeps_originals(self):
        before = {p: p.read_bytes() for p in self.data.rglob("*") if p.is_file()}
        manifest = self.generate_backgrounds()
        self.assertTrue(manifest["complete"])
        self.assertEqual([r["image_id"] for r in manifest["records"]], [1, 3])
        self.assertEqual(manifest["annotated_objects"], 1)
        self.assertEqual(len(list((self.background_bank / "images").glob("*.png"))), 2)
        for record in manifest["records"]:
            original = np.asarray(Image.open(self.data / "images/train" / record["file_name"]))
            result = np.asarray(Image.open(self.background_bank / record["image"]))
            mask = np.asarray(Image.open(self.background_bank / record["mask"])) > 0
            np.testing.assert_array_equal(result[~mask], original[~mask])
        for path, contents in before.items():
            self.assertEqual(path.read_bytes(), contents)

    def test_background_generation_resumes_without_repeating_finished_images(self):
        class FailingInpainter:
            calls = 0

            def predict(self, image, mask):
                self.calls += 1
                if self.calls == 2:
                    raise RuntimeError("interrupción simulada")
                return image.copy()

        inpainter = FailingInpainter()
        with self.assertRaisesRegex(RuntimeError, "interrupción simulada"):
            self.generate_backgrounds(inpainter)
        partial = read_json(self.background_bank / "backgrounds.json")
        self.assertFalse(partial["complete"])
        self.assertEqual(len(partial["records"]), 1)
        manifest = self.generate_backgrounds(inpainter)
        self.assertTrue(manifest["complete"])
        self.assertEqual(inpainter.calls, 3)
        self.generate_backgrounds(inpainter)
        self.assertEqual(inpainter.calls, 3)
        (self.background_bank / manifest["records"][0]["image"]).unlink()
        self.generate_backgrounds(inpainter)
        self.assertEqual(inpainter.calls, 4)
        self.settings["background_inpainting"]["box_margin_pixels"] += 1
        with self.assertRaisesRegex(ValueError, "otros datos o parámetros"):
            self.generate_backgrounds(inpainter)

    def test_background_reviews_reload_reset_and_reject_modified_bank(self):
        self.generate_backgrounds()
        review = BackgroundReview(self.background_bank, self.background_selection, self.sources)
        self.assertFalse(self.background_selection.exists())
        review.update("000001", "accepted")
        review.update("000003", "rejected")
        saved = read_json(self.background_selection)
        self.assertEqual(saved["selected_image_ids"], [1])
        restored = BackgroundReview(self.background_bank, self.background_selection, self.sources)
        self.assertEqual(restored.reviews, review.reviews)
        restored.update("000001", None)
        self.assertEqual(read_json(self.background_selection)["selected_image_ids"], [])
        for identifier, decision in (("000002", "accepted"), ("000001", "other")):
            with self.assertRaises(ValueError):
                restored.update(identifier, decision)
        (self.background_bank / "images/000001.png").write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "modificado"):
            BackgroundReview(self.background_bank, self.background_selection, self.sources)

    def test_background_review_rejects_incomplete_bank_and_preserves_failed_saves(self):
        self.generate_backgrounds()
        manifest = read_json(self.background_bank / "backgrounds.json")
        manifest["complete"] = False
        (self.background_bank / "backgrounds.json").write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "todavía se está generando"):
            BackgroundReview(self.background_bank, self.background_selection, self.sources)
        manifest["complete"] = True
        (self.background_bank / "backgrounds.json").write_text(json.dumps(manifest))
        review = BackgroundReview(self.background_bank, self.background_selection, self.sources)
        self.background_selection.with_suffix(".json.tmp").mkdir()
        with self.assertRaises(OSError):
            review.update("000001", "accepted")
        self.assertEqual(review.reviews, {})


class CleanCompositionTests(unittest.TestCase):
    def setUp(self):
        CopyPasteTests.setUp(self)
        self.background_bank = self.root / "backgrounds"
        self.background_selection = self.root / "background_selection.json"

    def test_clean_export_uses_only_approved_backgrounds_and_labels_only_pasted_objects(self):
        class FlatInpainter:
            def predict(self, image, mask):
                rgb = np.array(image)
                rgb[mask] = 180
                return Image.fromarray(rgb)

        clean_backgrounds(self.sources, self.settings, self.background_bank, self.checkpoint, inpainter=FlatInpainter())
        review = BackgroundReview(self.background_bank, self.background_selection, self.sources)
        review.update("000001", "accepted")
        review.update("000003", "rejected")
        CopyPasteTests.extract(self)
        self.settings["clean_backgrounds"] = {"enabled": True, "bank": str(self.background_bank), "selection": str(self.background_selection)}
        self.settings["composition"]["size_reference"] = "class_calibrated"
        self.settings["composition"]["quality"] = {
            "enabled": True, "mode": "match_reference", "min_downscale_factor": 0.25,
            "tolerance": 0.1, "max_feather_sigma": 0.8,
        }
        output = self.root / "clean_dataset"
        summary = generate_dataset(self.sources, self.bank, output, self.settings)
        self.assertEqual(summary["clean_backgrounds"]["accepted_backgrounds"], 1)
        self.assertEqual(summary["generated_images"], 1)
        train = read_json(output / "annotations/instances_train.json")
        generated = [image for image in train["images"] if image.get("clean_background")]
        self.assertEqual([image["source_image_id"] for image in generated], [1])
        for image in generated:
            annotations = [a for a in train["annotations"] if a["image_id"] == image["id"]]
            self.assertEqual(len(annotations), len(image["copy_paste"]))
            self.assertEqual([a["category_id"] for a in annotations], [8])
            labels = (output / "labels/train" / f"{Path(image['file_name']).stem}.txt").read_text().splitlines()
            self.assertEqual(len(labels), len(annotations))
            self.assertEqual(int(labels[0].split()[0]), 7)
            self.assertEqual(image["copy_paste"][0]["size_reference"]["method"], "class_normalized_original_boxes")
        for split in ("val", "test"):
            for path in (self.data / "images" / split).iterdir():
                self.assertEqual(path.read_bytes(), (output / "images" / split / path.name).read_bytes())

    def test_scale_respects_same_class_and_infers_cross_class_magnification(self):
        donor = {"category_id": 2, "source_bbox": [0, 0, 20, 20]}
        annotations = [{"id": 1, "category_id": 1, "bbox": [0, 0, 100, 100]}]
        sources = {"donors": [{"category_id": 1, "bbox": [0, 0, 50, 50]},
                               {"category_id": 2, "bbox": [0, 0, 20, 20]}]}
        area, metadata = reference_size(donor, annotations, sources)
        self.assertEqual(area, 1600)
        self.assertEqual(metadata["area_magnification"], 4)
        annotations.append({"id": 2, "category_id": 2, "bbox": [0, 0, 24, 40]})
        area, metadata = reference_size(donor, annotations, sources)
        self.assertEqual(area, 960)
        self.assertEqual(metadata["method"], "same_class_original_boxes")

    def test_reference_sampling_only_pastes_classes_present_before_cleaning(self):
        records = CopyPasteTests.extract(self)["records"]
        donor = next(record for record in records if record["image_id"] == 2)
        donors = [{**donor, "category_id": 1}, {**donor, "annotation_id": 999, "category_id": 8}]
        settings = copy.deepcopy(self.settings["composition"])
        settings.update(sampling="reference_classes", size_reference="class_calibrated")
        settings["color_match"]["enabled"] = False
        settings["poisson"]["enabled"] = False
        image = Image.new("RGB", (64, 64), (180, 180, 180))
        _, pasted, _ = compose_image(image, [], 3, donors, self.bank, settings, random.Random(42),
                                     sources=self.sources, reference_annotations=self.sources["annotations"][1])
        self.assertEqual([record["category_id"] for record in pasted], [1])


class DetailMatchingTests(unittest.TestCase):
    def setUp(self):
        self.settings = {"enabled": True, "mode": "match_reference", "min_downscale_factor": 0.25,
                         "tolerance": 0.1, "max_feather_sigma": 0.8}
        yy, xx = np.indices((96, 96))
        gray = (((xx // 5 + yy // 5) % 2) * 160 + 40).astype(np.uint8)
        self.rgb = np.repeat(gray[:, :, None], 3, axis=2)

    def test_detail_matching_approaches_reference_and_preserves_mask_support(self):
        blurred = cv2.GaussianBlur(self.rgb, (0, 0), sigmaX=1.8)
        self.assertLess(sharpness(blurred), sharpness(self.rgb))
        reference = reference_detail(Image.fromarray(blurred), [{"id": 1, "bbox": [0, 0, 96, 96]}])
        cutout = Image.fromarray(self.rgb).convert("RGBA")
        alpha = np.zeros((96, 96), dtype=np.uint8)
        alpha[3:93, 3:93] = 255
        alpha[30:40, 30:40] = 0
        cutout.putalpha(Image.fromarray(alpha))
        result, metadata = match_detail(cutout, {**self.settings, "reference": reference})
        self.assertTrue(metadata["applied"])
        self.assertLess(abs(metadata["result_sharpness"] - reference["sharpness"]),
                        abs(metadata["source_sharpness"] - reference["sharpness"]))
        np.testing.assert_array_equal(np.asarray(result.getchannel("A")) > 0, alpha > 0)

    def test_pixel_grid_distinguishes_nearest_upscaling_from_native_texture(self):
        rgb = np.random.default_rng(42).integers(0, 256, (40, 40, 3), dtype=np.uint8)
        self.assertEqual(pixel_grid(rgb)["pixels"], 1)
        for factor in (2, 3, 4):
            enlarged = cv2.resize(rgb, None, fx=factor, fy=factor, interpolation=cv2.INTER_NEAREST)
            self.assertEqual(pixel_grid(enlarged)["pixels"], factor)

    def test_soft_donors_and_unreliable_references_are_not_degraded(self):
        blurred = cv2.GaussianBlur(self.rgb, (0, 0), sigmaX=2)
        cutout = Image.fromarray(blurred).convert("RGBA")
        reference = {"sharpness": sharpness(self.rgb), "pixel_size": 1}
        result, metadata = match_detail(cutout, {**self.settings, "reference": reference})
        self.assertFalse(metadata["applied"])
        np.testing.assert_array_equal(np.asarray(result), np.asarray(cutout))
        result, metadata = match_detail(cutout, {**self.settings, "reference": None})
        self.assertFalse(metadata["applied"])
        self.assertIsNone(reference_detail(Image.new("RGB", (32, 32), "gray"), [{"id": 2, "bbox": [0, 0, 32, 32]}]))


class InpaintingTests(unittest.TestCase):
    def test_masks_remove_all_instances_fill_holes_and_fall_back_for_bad_sam(self):
        image = Image.new("RGB", (64, 64))
        annotations = [
            {"id": 1, "category_id": 1, "bbox": [4, 4, 20, 20]},
            {"id": 2, "category_id": 2, "bbox": [40, 40, 20, 20]},
        ]

        class RingPredictor:
            def set_image(self, image):
                pass

            def predict(self, box):
                mask = np.zeros((64, 64), dtype=bool)
                mask[6:22, 6:22] = True
                mask[10:18, 10:18] = False
                return mask, 0.95 if box[0] == 4 else 0.2

        settings = read_json(ROOT / "configs/copy_paste.json")["sam"]
        masks, records = removal_masks(image, annotations, settings, RingPredictor(), 2, 3)
        self.assertTrue(masks["sam"][14, 14])
        self.assertTrue(masks["sam"][4, 14])
        self.assertTrue(masks["sam"][37:63, 37:63].all())
        self.assertTrue(masks["box"][1:27, 1:27].all())
        self.assertTrue(masks["box"][37:63, 37:63].all())
        self.assertFalse(masks["sam"][30, 30])
        self.assertIsNone(records[0]["sam_fallback_to_box"])
        self.assertEqual(records[1]["sam_fallback_to_box"], "low_sam_score")

    def test_trial_sampling_covers_classes_and_only_uses_selected_images(self):
        sources = {"target_ids": [1, 2, 3, 4], "annotations": {
            1: [{"category_id": 1}], 2: [{"category_id": 1}],
            3: [{"category_id": 2}], 4: [{"category_id": 3}], 5: [{"category_id": 4}],
        }}
        chosen = choose_backgrounds(sources, 3, 42)
        self.assertEqual({a["category_id"] for i in chosen for a in sources["annotations"][i]}, {1, 2, 3})
        self.assertEqual(chosen, choose_backgrounds(sources, 3, 42))
        self.assertEqual(len(set(chosen)), 3)
        self.assertNotIn(5, chosen)

    def test_inpainting_preserves_outside_pixels_and_pads_odd_dimensions(self):
        import torch

        class WhitePrediction:
            def __call__(self, pixels, mask):
                self.shape = pixels.shape
                return torch.ones_like(pixels)

        inpainter = BigLama.__new__(BigLama)
        inpainter.torch = torch
        inpainter.device = "cpu"
        inpainter.model = WhitePrediction()
        image = Image.fromarray(np.random.default_rng(42).integers(0, 200, (31, 29, 3), dtype=np.uint8))
        mask = np.zeros((31, 29), dtype=bool)
        mask[5:12, 10:18] = True
        result = np.asarray(inpainter.predict(image, mask))
        np.testing.assert_array_equal(result[~mask], np.asarray(image)[~mask])
        self.assertTrue((result[mask] == 255).all())
        self.assertEqual(tuple(inpainter.model.shape), (1, 3, 32, 32))


class BlendingTests(unittest.TestCase):
    def setUp(self):
        self.settings = read_json(ROOT / "configs/copy_paste.json")["composition"]

    def test_background_statistics_exclude_the_object(self):
        image = Image.new("RGB", (40, 40), (80, 140, 190))
        ImageDraw.Draw(image).rectangle((10, 10, 29, 29), fill="red")
        stats = background_statistics(image, [10, 10, 20, 20], np.ones((40, 40), dtype=bool), self.settings["color_match"])
        expected = cv2.cvtColor(np.array([[[80, 140, 190]]], dtype=np.float32) / 255, cv2.COLOR_RGB2LAB)[0, 0]
        np.testing.assert_allclose(stats["mean_lab"], expected, atol=0.001)
        self.assertEqual(stats["reference"], "local_background")

    def test_color_transfer_moves_towards_target_and_preserves_alpha(self):
        pixels = np.zeros((24, 24, 4), dtype=np.uint8)
        pixels[:, :, :3] = [80, 140, 190]
        pixels[2:22, 2:22, 3] = 255
        cutout = Image.fromarray(pixels)
        source_lab = cv2.cvtColor(pixels[:, :, :3].astype(np.float32) / 255, cv2.COLOR_RGB2LAB)[0, 0]
        target_lab = cv2.cvtColor(np.array([[[160, 130, 100]]], dtype=np.float32) / 255, cv2.COLOR_RGB2LAB)[0, 0]
        source = {"mean_lab": source_lab.tolist(), "std_lab": [1, 1, 1]}
        target = {"mean_lab": target_lab.tolist(), "std_lab": [1, 1, 1]}
        matched, metadata = match_color(cutout, source, target, self.settings["color_match"])
        actual = cv2.cvtColor(np.asarray(matched.convert("RGB")).astype(np.float32) / 255, cv2.COLOR_RGB2LAB)[0, 0]
        self.assertLess(np.linalg.norm(actual - target_lab), np.linalg.norm(source_lab - target_lab))
        np.testing.assert_array_equal(np.asarray(matched.getchannel("A")), pixels[:, :, 3])
        self.assertTrue(metadata["applied"])

    def test_poisson_is_aligned_and_preserves_exterior_and_holes(self):
        rng = np.random.default_rng(42)
        destination = rng.integers(60, 160, (80, 80, 3), dtype=np.uint8)
        for width, height in [(15, 18), (16, 17)]:
            pixels = np.zeros((height, width, 4), dtype=np.uint8)
            pixels[:, :, :3] = rng.integers(40, 220, (height, width, 3), dtype=np.uint8)
            pixels[:, :, 3] = 255
            pixels[5:8, 5:8, 3] = 0
            cutout = Image.fromarray(pixels)
            for position in [(0, 0), (23, 31), (80 - width, 80 - height)]:
                settings = {"color_match": {"enabled": False}, "poisson": self.settings["poisson"]}
                result, metadata = paste_cutout(Image.fromarray(destination), cutout, position, settings)
                support = np.zeros((80, 80), dtype=bool)
                x, y = position
                support[y:y + height, x:x + width] = pixels[:, :, 3] > 0
                np.testing.assert_array_equal(np.asarray(result)[~support], destination[~support])
                self.assertGreater(np.count_nonzero(np.asarray(result)[support] != destination[support]), 0)
                self.assertTrue(metadata["poisson"]["applied"])

    def test_quality_degradation_lowers_detail_without_changing_mask(self):
        yy, xx = np.indices((40, 40))
        checker = ((xx // 2 + yy // 2) % 2 * 255).astype(np.uint8)
        cutout = Image.fromarray(np.repeat(checker[:, :, None], 3, axis=2)).convert("RGBA")
        alpha = Image.new("L", cutout.size, 0)
        ImageDraw.Draw(alpha).ellipse((2, 2, 37, 37), fill=255)
        cutout.putalpha(alpha)
        degraded, metadata = degrade_quality(cutout, {"enabled": True, "downscale_factor": 0.5, "blur_sigma": 0.5})
        original_detail = cv2.Laplacian(np.asarray(cutout.convert("L")), cv2.CV_32F).var()
        degraded_detail = cv2.Laplacian(np.asarray(degraded.convert("L")), cv2.CV_32F).var()
        self.assertLess(degraded_detail, original_detail)
        self.assertEqual(degraded.size, cutout.size)
        np.testing.assert_array_equal(np.asarray(degraded.getchannel("A")), np.asarray(alpha))
        self.assertEqual(metadata["reduced_size"], [20, 20])

    def test_quality_profile_only_changes_configured_destinations(self):
        settings = {"quality": {"enabled": False, "downscale_factor": 0.5, "blur_sigma": 0.5,
                                "destinations": {"000028": {"enabled": True}}}}
        self.assertTrue(quality_profile(settings, "000028")["enabled"])
        self.assertFalse(quality_profile(settings, "000014")["enabled"])
        self.assertFalse(settings["quality"]["enabled"])

    def test_invalid_blending_parameters_are_rejected(self):
        settings = read_json(ROOT / "configs/copy_paste.json")
        settings["composition"]["poisson"]["strength"] = 1.2
        with self.assertRaises(ValueError):
            validate_settings(settings)
        settings["composition"]["poisson"]["strength"] = 0.7
        settings["composition"]["quality"]["destinations"] = {"000028": {"enabled": True, "downscale_factor": 0}}
        with self.assertRaises(ValueError):
            validate_settings(settings)


if __name__ == "__main__":
    unittest.main()
