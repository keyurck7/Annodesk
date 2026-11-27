from types import SimpleNamespace
import unittest

import torch

from annodesk_detector.coco_train import coco_reference, metrics
from annodesk_detector.pyramid import PyramidDetector, decode, flatten, generalized_iou_distances, losses, match


class PyramidTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_loss_respects_crowds_and_padding(self):
        model = PyramidDetector(2, width=16)
        output = model(torch.zeros(1, 3, 64, 64))
        sample = {
            "id": 1, "shape": (48, 64), "scale": (0.5, 0.5),
            "boxes": torch.tensor([[8.0, 8.0, 32.0, 32.0]]),
            "labels": torch.tensor([1]), "crowd": torch.tensor([[32.0, 40.0, 48.0, 64.0]]),
        }
        flat = flatten(output)
        classes, target, valid = match(flat, sample)
        self.assertGreater(int((classes == 1).sum()), 0)
        self.assertTrue((target[classes == 1] > 0).all())
        self.assertFalse(valid[(flat.points == torch.tensor([36, 44])).all(dim=1)][0])
        self.assertFalse(valid[(flat.points == torch.tensor([52, 4])).all(dim=1)][0])
        components = losses(output, [sample])
        self.assertTrue((components > 0).all())
        components.sum().backward()
        self.assertTrue(model.entry[0][0].weight.grad.isfinite().all())
        result = decode(output, [sample], [1, 9], limit=10)
        self.assertTrue(result)
        for record in result:
            x, y, w, h = record["bbox"]
            self.assertTrue(0 <= x < x + w <= 96 and 0 <= y < y + h <= 128)

    def test_generalized_iou_is_one_for_identical_distances(self):
        rectangle = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
        self.assertEqual(float(generalized_iou_distances(rectangle, rectangle)), 1.0)

    def test_official_category_ids_and_area_are_preserved(self):
        dataset = SimpleNamespace(
            categories=[{"id": 17, "name": "cat"}],
            rows=[[14, "photo.jpg", 48, 48, [[4.0, 4.0, 20.0, 20.0, 17, 0, 260.0]]],
                  [15, "empty.jpg", 48, 48, []]],
        )
        reference = coco_reference(dataset)
        self.assertEqual(reference.dataset["annotations"][0]["area"], 260.0)
        result = metrics(reference, [{"image_id": 14, "category_id": 17, "score": 0.9,
                                      "bbox": [4.0, 4.0, 20.0, 20.0]}])
        self.assertEqual(result["AP"], 1.0)
        self.assertEqual(result["AP_by_class"]["cat"], 1.0)


if __name__ == "__main__":
    unittest.main()
