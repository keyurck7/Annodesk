import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image
import torch

from annodesk_detector.data import build_targets, load_manifest, prepare_image
from annodesk_detector.detection import decode, detection_loss
from annodesk_detector.metrics import detection_metrics
from annodesk_detector.model import Detector, STRIDES


class DetectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_nonsquare_image_uses_original_coordinates(self):
        pixels, transform = prepare_image(Image.new("RGB", (200, 80)), 128)
        self.assertEqual(tuple(pixels.shape), (3, 128, 128))
        box = [29.0, 15.0, 140.0, 50.0]
        for expected, actual in zip(box, transform.recover(transform.project(box)), strict=True):
            self.assertAlmostEqual(expected, actual)

    def test_empty_image_has_classification_loss_and_zero_box_loss(self):
        model = Detector(2, width=8)
        outputs = model(torch.zeros(1, 3, 64, 64))
        targets = build_targets([[]], [[]], 2, 64)
        classification, box = detection_loss(outputs, targets)
        self.assertTrue(classification.isfinite())
        self.assertEqual(box.item(), 0)
        (classification + box).backward()
        self.assertIsNotNone(model.stem[0].weight.grad)

    def test_decodes_center_and_box_sizes_and_discards_padding(self):
        import math

        _, transform = prepare_image(Image.new("RGB", (128, 64)), 128)
        outputs = []
        for stride in STRIDES:
            shape = (128 // stride, 128 // stride)
            outputs.append((torch.full((1, 1, *shape), -20.0), torch.zeros(1, 4, *shape)))
        logits, regress = outputs[0]
        logits[0, 0, 4, 7] = 10
        logits[0, 0, 20, 16] = 15
        regress[0, 2, 4, 7] = math.log(8)
        regress[0, 3, 4, 7] = math.log(4)
        [predictions] = decode(outputs, [transform])
        [detection] = predictions
        self.assertEqual(detection["label"], 0)
        for expected, actual in zip([14, 10, 46, 26], detection["bbox"], strict=True):
            self.assertAlmostEqual(expected, actual, places=5)

    def test_group_leakage_is_rejected(self):
        with TemporaryDirectory() as folder:
            manifest = Path(folder) / "manifest.json"
            manifest.write_text(json.dumps({
                "classes": ["bottle"],
                "images": [
                    {"id": split, "split": split, "group": "camera1", "path": split + ".jpg", "boxes": []}
                    for split in ("train", "test")
                ],
            }))
            with self.assertRaisesRegex(ValueError, "more than one split"):
                load_manifest(manifest)

    def test_coco_scoring_includes_confirmed_empty_images(self):
        rows = [
            {"path": "object.jpg", "boxes": [{"class": "bottle", "bbox": [0, 0, 20, 30]}]},
            {"path": "empty.jpg", "boxes": []},
        ]
        perfect = detection_metrics(["bottle"], rows, {
            0: [{"label": 0, "bbox": [0, 0, 20, 30], "score": 0.9}], 1: [],
        })
        self.assertEqual(perfect["AP"], 1.0)
        self.assertEqual(perfect["empty_images"], 1)
        empty = detection_metrics(["bottle"], rows, {0: [], 1: []})
        self.assertEqual(empty["AP"], 0.0)


if __name__ == "__main__":
    unittest.main()
