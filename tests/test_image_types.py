"""La caché del ordenador visual debe conservar la correspondencia con COCO."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from parasite_detection import image_types


class EmbeddingCacheTests(unittest.TestCase):
    def check_cache(self, legacy, wrong_image=False):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            annotations = directory / "annotations"
            annotations.mkdir()
            (annotations / "instances_train.json").write_text(json.dumps({
                "images": [{"id": 12, "file_name": "000012.jpg"}, {"id": 3, "file_name": "000003.jpg"}],
            }))
            features = np.array([[1., 0.], [0., 1.]])
            stems = np.array(["000003", "missing" if wrong_image else "000012"])
            data = {"ids": stems, "features": features} if legacy else {
                "ids": np.array([3, 12]), "stems": stems, "features": features,
            }
            cache = directory / "dinov2_train_embeddings.npz"
            np.savez_compressed(cache, **data)
            original = cache.read_bytes()
            with patch.object(image_types, "CACHE", directory), patch.object(image_types, "extract_embeddings") as extract:
                if wrong_image:
                    with self.assertRaisesRegex(ValueError, "no coincide"):
                        image_types.split_embeddings("train", directory)
                else:
                    ids, names, actual = image_types.split_embeddings("train", directory)
                    np.testing.assert_array_equal(ids, [3, 12])
                    np.testing.assert_array_equal(names, stems)
                    np.testing.assert_array_equal(actual, features)
                extract.assert_not_called()
            self.assertEqual(cache.read_bytes(), original)

    def test_visual_order_cache_uses_filenames_without_recomputing(self):
        self.check_cache(legacy=True)

    def test_current_cache_keeps_its_order(self):
        self.check_cache(legacy=False)

    def test_legacy_cache_from_another_dataset_is_rejected(self):
        self.check_cache(legacy=True, wrong_image=True)
