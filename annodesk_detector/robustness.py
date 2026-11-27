"""Paired image-corruption and threshold checks for Annodesk COCO checkpoints."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext, redirect_stdout
from hashlib import sha256
import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from .coco import CocoDetection, file_hash
from .coco_train import coco_reference, loader, load_run_checkpoint, metrics, pixels_to_device, precision, write_json
from .pyramid import decode


CONDITIONS = ('clean', 'dark', 'blur', 'jpeg')
THRESHOLDS = (0.25, 0.40, 0.55, 0.70, 0.80)


class StressImages(CocoDetection):
    condition = 'clean'

    def open_image(self, name):
        image = super().open_image(name)
        if self.condition == 'dark':
            return ImageEnhance.Brightness(image).enhance(0.45)
        if self.condition == 'blur':
            return image.filter(ImageFilter.GaussianBlur(radius=1.5))
        if self.condition == 'jpeg':
            stream = io.BytesIO()
            image.save(stream, format='JPEG', quality=20)
            stream.seek(0)
            with Image.open(stream) as decoded:
                return decoded.convert('RGB')
        return image


def operating_points(ground, records):
    """Micro precision and recall at IoU .75, respecting crowds and one-to-one matches."""
    with redirect_stdout(io.StringIO()):
        ground.createIndex()
        if records:
            detected = ground.loadRes(records)
        else:
            detected = COCO()
            detected.dataset = {**ground.dataset, 'annotations': []}
            detected.createIndex()
        evaluator = COCOeval(ground, detected, 'bbox')
        evaluator.params.iouThrs = np.array([0.75])
        evaluator.params.areaRng = [evaluator.params.areaRng[0]]
        evaluator.params.areaRngLbl = ['all']
        evaluator.evaluate()
    scores, matched, image_indices = [], [], []
    image_index = {image_id: i for i, image_id in enumerate(evaluator.params.imgIds)}
    ground_count = np.zeros(len(image_index), dtype=int)
    for item in evaluator.evalImgs:
        if item is None:
            continue
        keep = ~np.asarray(item['dtIgnore'][0], dtype=bool)
        scores.extend(np.asarray(item['dtScores'])[keep])
        matched.extend(np.asarray(item['dtMatches'][0], dtype=bool)[keep])
        idx = image_index[item['image_id']]
        image_indices.extend([idx] * int(keep.sum()))
        ground_count[idx] += np.count_nonzero(np.asarray(item['gtIgnore']) == 0)
    scores, matched = np.asarray(scores), np.asarray(matched, dtype=bool)
    image_indices = np.asarray(image_indices, dtype=int)
    nonempty = ground_count > 0
    objects = int(ground_count.sum())
    rows = []
    for threshold in THRESHOLDS:
        selected = scores >= threshold
        count = int(selected.sum())
        true_positives = int((matched & selected).sum())
        predicted_by_image = np.bincount(image_indices[selected], minlength=len(image_index))
        correct_by_image = np.bincount(image_indices[selected & matched], minlength=len(image_index))
        complete = nonempty & (correct_by_image == ground_count) & (predicted_by_image == correct_by_image)
        rows.append({'nonempty_images': int(nonempty.sum()), 'complete_nonempty_images': int(complete.sum()),
                     'nonempty_with_any_miss': int((nonempty & (correct_by_image < ground_count)).sum()),
                     'score_threshold': threshold, 'matched': true_positives, 'evaluated_suggestions': count,
                     'ground_truth': objects, 'precision': true_positives/count if count else None,
                     'recall': true_positives/objects if objects else None})
    return rows


@torch.inference_mode()
def run(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, payload, recipe = load_run_checkpoint(args.checkpoint, device)
    dataset = StressImages(args.data, 'val2017', recipe.size)
    if dataset.categories != payload['categories']:
        raise ValueError('Category mappings differ from the checkpoint')
    if not 1 <= args.images <= len(dataset) or args.batch < 1 or args.workers < 0:
        raise ValueError('Invalid image count, batch size or workers')
    # A stable order gives V1 and V2 the same images for every condition.
    dataset.rows.sort(key=lambda row: sha256(f'annodesk-shift-v1/{row[0]}'.encode()).digest())
    dataset.rows = dataset.rows[:args.images]
    ids = [row['id'] for row in dataset.categories]
    ground = coco_reference(dataset)
    args.output.mkdir(parents=True, exist_ok=True)
    report = {'checkpoint_sha256': file_hash(args.checkpoint), 'epoch': payload['epoch'],
              'size': recipe.size, 'image_ids': [row[0] for row in dataset.rows],
              'geometry': 'original COCO boxes', 'conditions': {}}
    pool_context = ThreadPoolExecutor(args.workers) if args.workers else nullcontext()
    with pool_context as pool:
        for condition in args.conditions:
            dataset.condition = condition
            records = []
            for pixels, samples in loader(dataset, pool, device, args.batch):
                with torch.autocast(device.type, dtype=precision(device), enabled=device.type == 'cuda'):
                    outputs = model(pixels_to_device(pixels, device))
                records.extend(decode(outputs, samples, ids))
            if args.save_predictions:
                write_json(args.output / f'{condition}-predictions.json', records)
            report['conditions'][condition] = {'coco': metrics(ground, records),
                                               'iou75': operating_points(ground, records)}
            write_json(args.output / 'metrics.json', report)
            print(f"{condition} AP {report['conditions'][condition]['coco']['AP']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--images', type=int, default=5000)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--conditions', choices=CONDITIONS, nargs='+', default=CONDITIONS)
    parser.add_argument('--save-predictions', action='store_true')
    run(parser.parse_args())


if __name__ == '__main__':
    main()
