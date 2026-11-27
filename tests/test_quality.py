import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

import torch

from annodesk_detector.coco_train import CHECKPOINT_FORMAT, Recipe, WeightAverage, load_run_checkpoint
from annodesk_detector.pyramid import PyramidDetector, generalized_iou_distances, losses


class QualityTrainingTests(unittest.TestCase):
    def test_context_gradient_ema_checkpoint_and_size_transition(self):
        torch.set_num_threads(2)
        recipe = Recipe(80, 768, 16, 1, .0003, 27, 4, True, True, 8, True, 512, 20, True, 640, 30)
        self.assertEqual([recipe.training_size(e) for e in (1, 30, 31, 60, 61, 80)], [512, 512, 640, 640, 768, 768])
        model = PyramidDetector(2, 16, p2=True, p2_channels=8, quality_recipe=True, semantic_backbone=True)
        avg = WeightAverage(model)
        opt = torch.optim.AdamW(model.parameters(), lr=.001)
        pixels = torch.rand(1, 3, 96, 96)
        sample = {'shape': (96, 64), 'boxes': torch.tensor([[8., 10., 26., 30.]]),
                  'labels': torch.tensor([1]), 'crowd': torch.empty(0, 4)}
        components = losses(model(pixels), [sample], quality_recipe=True)
        self.assertTrue(torch.isfinite(components).all())
        components.sum().backward()
        self.assertGreater(model.context[0][0].weight.grad.abs().sum().item(), 0)
        opt.step()
        avg.update(8)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'last.pt'
            torch.save({'format': CHECKPOINT_FORMAT, 'categories': [{'id': 1}, {'id': 2}],
                        'recipe': asdict(recipe), 'model': model.state_dict(), 'ema': avg.model.state_dict()}, path)
            restored, _, _ = load_run_checkpoint(path, torch.device('cpu'))
            torch.testing.assert_close(restored(pixels)[0][0], avg.model(pixels)[0][0])

    def test_box_quality_matches_intersection_over_union(self):
        giou, iou = generalized_iou_distances(torch.tensor([[1.,1.,1.,1.]]),
                                               torch.tensor([[2.,2.,2.,2.]]), return_iou=True)
        torch.testing.assert_close(iou, torch.tensor([.25]))
        torch.testing.assert_close(giou, iou)
