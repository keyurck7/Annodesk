"""Exercise a candidate detector on actual COCO train batches without creating a training run."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import json
import math
from pathlib import Path
from random import Random
from time import perf_counter

import torch

from .coco import CocoDetection
from .coco_train import WeightAverage, loader, pixels_to_device, precision
from .pyramid import PyramidDetector, decode, losses


def check(args):
    if args.batch < 1 or args.steps < 2 or args.workers < 0 or args.size < 320 or args.size % 32:
        raise ValueError('Use a positive batch, at least two steps and a supported input size')
    if not torch.cuda.is_available():
        raise RuntimeError('The GPU preflight requires CUDA')
    torch.set_num_threads(4)
    torch.manual_seed(27)
    device = torch.device('cuda')
    dtype = precision(device)
    data = CocoDetection(args.data, 'train2017', args.size, train=True, photo_augment=args.photo_augment)
    data.augmentation_seed = 28
    full_size = len(data)
    # Worst instance count first, followed by repeatable, ordinary training batches.
    busiest = max(range(full_size), key=lambda i: len(data.rows[i][-1]))
    remaining = [i for i in range(full_size) if i != busiest]
    chosen = [busiest, *Random(27).sample(remaining, args.batch*args.steps - 1)]
    data.rows = [data.rows[i] for i in chosen]
    model = PyramidDetector(len(data.categories), args.width, p2=args.p2,
                            p2_channels=args.p2_channels, quality_recipe=args.quality_recipe,
                            semantic_backbone=args.semantic_backbone).to(device, memory_format=torch.channels_last)
    optim = torch.optim.AdamW(model.parameters(), lr=0.0003, weight_decay=0.0001, fused=True)
    scaler = torch.amp.GradScaler('cuda', enabled=dtype == torch.float16)
    ema = WeightAverage(model) if args.quality_recipe else None
    model.train()
    categories = [item['id'] for item in data.categories]
    torch.cuda.reset_peak_memory_stats()
    times = []
    pool_ctx = ThreadPoolExecutor(args.workers) if args.workers else nullcontext()
    with pool_ctx as pool:
        batches = iter(loader(data, pool, device, args.batch))
        for step in range(1, args.steps + 1):
            started = perf_counter()
            pixels, samples = next(batches)
            optim.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=dtype):
                outputs = model(pixels_to_device(pixels, device).contiguous(memory_format=torch.channels_last))
            parts = losses(outputs, samples, quality_recipe=args.quality_recipe)
            if not torch.isfinite(parts).all():
                raise FloatingPointError('Nonfinite loss')
            scaler.scale(parts.sum()).backward()
            scaler.unscale_(optim)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0, error_if_nonfinite=True)
            scaler.step(optim)
            scaler.update()
            if ema is not None:
                ema.update(step)
            torch.cuda.synchronize()
            times.append(perf_counter()-started)
        model.eval()
        with torch.inference_mode(), torch.autocast('cuda', dtype=dtype):
            outputs = model(pixels_to_device(pixels, device))
            predictions = decode(outputs, samples, categories)
        if not all(math.isfinite(r['score']) and all(math.isfinite(v) for v in r['bbox']) for r in predictions):
            raise FloatingPointError('Nonfinite decoded predictions')
    speed = args.batch * (len(times)-1) / sum(times[1:])
    report = {'gpu': torch.cuda.get_device_name(), 'dtype': str(dtype), 'quality_recipe': args.quality_recipe, 'semantic_backbone': args.semantic_backbone, 'p2': args.p2, 'p2_channels': args.p2_channels, 'width': args.width,
              'batch': args.batch, 'size': args.size, 'photo_augment': args.photo_augment, 'disposable_optimizer_steps': len(times),
              'parameters': sum(p.numel() for p in model.parameters()), 'peak_allocated_gib':
              round(torch.cuda.max_memory_allocated()/1024**3, 2), 'peak_reserved_gib':
              round(torch.cuda.max_memory_reserved()/1024**3, 2), 'step_seconds': times,
              'warm_images_per_second': round(speed, 1), 'estimated_train_only_minutes_per_epoch':
              round(full_size/speed/60, 1), 'decoded_boxes': len(predictions)}
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('--width', type=int, default=48)
    parser.add_argument('--photo-augment', action='store_true')
    parser.add_argument('--p2-channels', type=int, default=0)
    parser.add_argument('--semantic-backbone', action='store_true')
    parser.add_argument('--quality-recipe', action='store_true')
    parser.add_argument('--p2', action='store_true')
    parser.add_argument('--size', type=int, default=640)
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--steps', type=int, default=12)
    parser.add_argument('--workers', type=int, default=12)
    check(parser.parse_args())


if __name__ == '__main__':
    main()
