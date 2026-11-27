from dataclasses import asdict
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from PIL import Image

from annodesk_detector.assignment_audit import assigned_counts
from annodesk_detector.coco import camera_augmentation
from annodesk_detector.coco_train import CHECKPOINT_FORMAT, Recipe, coco_reference, load_run_checkpoint
from annodesk_detector.pyramid import P2_LAYOUT, V1_LAYOUT, PyramidDetector, decode, flatten, losses, match
from annodesk_detector.robustness import operating_points


class PreflightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_positive_counts_agree_with_training_for_overlaps_ties_padding_and_thin_boxes(self):
        rng = np.random.default_rng(27)
        starts = rng.uniform(0, 46, (15, 2))
        boxes = np.c_[starts, np.minimum([48, 64], starts + rng.uniform(1, 17, (15, 2)))].astype('float32')
        boxes = np.vstack([boxes, boxes[0], [0, 0, 4, 4]]).astype('float32')
        labels = torch.arange(len(boxes))
        sample = {'id': 1, 'scale': (1., 1.), 'shape': (48, 64), 'boxes': torch.tensor(boxes),
                  'labels': labels, 'crowd': torch.tensor([[4., 4., 28., 44.]])}
        for p2, layout in [(False, V1_LAYOUT), (True, P2_LAYOUT)]:
            model = PyramidDetector(len(boxes), 16, p2=p2)
            out = model(torch.rand(1, 3, 64, 64))
            scores, _, _ = match(flatten(out), sample)
            counts = torch.bincount(scores[scores >= 0], minlength=len(boxes)).numpy()
            actual = assigned_counts(boxes, np.zeros(len(boxes), dtype=int),
                                     np.tile([48, 64], (len(boxes), 1)), 64, layout)
            np.testing.assert_array_equal(counts, actual)
            self.assertEqual(counts[-1] > 0, p2)
            components = losses(out, [sample])
            components.sum().backward()
            if p2:
                self.assertGreater(model.lateral4[0].weight.grad.abs().sum().item(), 0.)
            self.assertTrue(decode(out, [sample], list(range(len(boxes)))))

    def test_loads_old_and_new_checkpoint_with_matching_predictions(self):
        with TemporaryDirectory() as tmp:
            for p2, fine_width in ((False, 0), (True, 0), (True, 8)):
                recipe = asdict(Recipe(36, 640, 16, 32, 0.0003, 27, 2, p2, False, fine_width))
                if not p2:
                    del recipe['p2']
                    del recipe['photo_augment']
                    del recipe['p2_channels']
                net = PyramidDetector(1, 16, p2=p2, p2_channels=fine_width).eval()
                path = Path(tmp) / 'best.pt'
                torch.save({'format': CHECKPOINT_FORMAT, 'recipe': recipe, 'categories': [{'id': 1}],
                            'model': net.state_dict()}, path)
                loaded, _, actual = load_run_checkpoint(path, torch.device('cpu'))
                self.assertEqual(p2, actual.p2)
                pixels = torch.rand(1, 3, 64, 64)
                self.assertTrue(torch.equal(net(pixels)[0][0], loaded(pixels)[0][0]))

    def test_camera_augmentation_handles_color_and_geometry_deterministically(self):
        image = Image.fromarray(np.random.default_rng(27).integers(0, 256, (40, 33, 3), dtype='uint8'))
        outcomes = set()
        for seed in range(60):
            a = camera_augmentation(image, Random(seed))
            b = camera_augmentation(image, Random(seed))
            self.assertEqual((a.size, a.mode), (image.size, image.mode))
            self.assertEqual(a.tobytes(), b.tobytes())
            outcomes.add(a.tobytes() != image.tobytes())
        self.assertEqual(outcomes, {True, False})

    def test_operating_points_count_empty_images_and_ignore_crowds(self):
        data = SimpleNamespace(categories=[{'id': 1, 'name': 'book'}], rows=[
            [1, 'a', 100, 100, [[0, 0, 20, 20, 1, 0, 400], [50, 50, 30, 30, 1, 1, 900]]],
            [2, 'b', 100, 100, []]])
        pred = [{'image_id': image, 'category_id': 1, 'bbox': box, 'score': score}
                for image, box, score in [(1, [0, 0, 20, 20], .75), (1, [50, 50, 30, 30], .95),
                                          (2, [0, 0, 10, 10], .60)]]
        result = operating_points(coco_reference(data), pred)
        self.assertEqual((result[2]['precision'], result[2]['recall']), (.5, 1.))
        self.assertEqual((result[3]['precision'], result[3]['recall']), (1., 1.))
        self.assertEqual((result[2]['nonempty_images'], result[2]['complete_nonempty_images']), (1, 1))
        self.assertEqual(result[-1]['nonempty_with_any_miss'], 1)
        self.assertIsNone(result[-1]['precision'])
        self.assertEqual(operating_points(coco_reference(data), [])[0]['recall'], 0.)


if __name__ == '__main__':
    unittest.main()
