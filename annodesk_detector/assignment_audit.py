"""Count which labeled instances can supervise the point detector at a fixed input size."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from .coco import file_hash, load_index
from .pyramid import P2_LAYOUT, V1_LAYOUT


def project_rows(rows, size):
    """Use the clean, top-left letterbox geometry and one-pixel training cutoff."""
    boxes, image_ids, areas, shapes = [], [], [], []
    discarded = 0
    for image, (_, _, width, height, annotations) in enumerate(rows):
        factor = size / max(width, height)
        w, h = max(1, round(width * factor)), max(1, round(height * factor))
        for x, y, bw, bh, _, crowd, area in annotations:
            if crowd:  # Crowd annotations do not displace a positive in the matcher.
                continue
            x0, x1 = max(0, x*w/width), min(w, (x+bw)*w/width)
            y0, y1 = max(0, y*h/height), min(h, (y+bh)*h/height)
            if x1-x0 < 1 or y1-y0 < 1:
                discarded += 1
                continue
            boxes.append((x0, y0, x1, y1))
            image_ids.append(image)
            areas.append(area)
            shapes.append((w, h))
    return (np.asarray(boxes, dtype=np.float32).reshape(-1, 4), np.asarray(image_ids, dtype=int),
            np.asarray(areas), np.asarray(shapes, dtype=int).reshape(-1, 2),
            discarded)


def assigned_counts(boxes, image_ids, shapes, size, layout):
    """Enumerate the nearest cells, then resolve overlapping instances by box area."""
    counts = np.zeros(len(boxes), dtype=np.int64)
    if not len(boxes):
        return counts
    centers = (boxes[:, :2] + boxes[:, 2:]) / 2
    box_areas = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
    dx, dy = np.meshgrid(np.arange(-1, 3), np.arange(-1, 3))
    for stride, (low, high) in layout:
        side = math.ceil(size / stride)
        base = np.floor(centers / stride - 0.5).astype(int)
        col = base[:, :1] + dx.ravel()
        row = base[:, 1:] + dy.ravel()
        px, py = ((col+0.5)*stride).astype(np.float32), ((row+0.5)*stride).astype(np.float32)
        left, top = px - boxes[:, 0:1], py - boxes[:, 1:2]
        right, bottom = boxes[:, 2:3] - px, boxes[:, 3:4] - py
        extent = np.maximum(np.maximum(left, right), np.maximum(top, bottom))
        eligible = ((col >= 0) & (row >= 0) & (px < shapes[:, :1]) & (py < shapes[:, 1:])
                    & (abs(px-centers[:, :1]) < 1.5*stride) & (abs(py-centers[:, 1:]) < 1.5*stride)
                    & (left > 0) & (top > 0) & (right > 0) & (bottom > 0)
                    & (extent > low) & (extent <= high))
        obj, slot = np.nonzero(eligible)
        if not len(obj):
            continue
        cell = (image_ids[obj]*side + row[obj, slot])*side + col[obj, slot]
        # torch.min selects the first instance for an exact area tie.
        order = np.lexsort((obj, box_areas[obj], cell))
        first = np.r_[True, np.diff(cell[order]) != 0]
        counts += np.bincount(obj[order[first]], minlength=len(boxes))
    return counts


def audit(document, size):
    summary = {}
    transitions = dict(gained=0, lost=0)
    discarded = 0
    for start in range(0, len(document['images']), 256):
        boxes, ids, areas, shapes, dropped = project_rows(document['images'][start:start+256], size)
        discarded += dropped
        coarse = assigned_counts(boxes, ids, shapes, size, V1_LAYOUT)
        extra = assigned_counts(boxes, ids, shapes, size, P2_LAYOUT[:1])
        matches = {'v1': coarse, 'p2': coarse + extra}
        transitions['gained'] += int(((matches['v1'] == 0) & (matches['p2'] > 0)).sum())
        transitions['lost'] += int(((matches['v1'] > 0) & (matches['p2'] == 0)).sum())
        groups = {'all': np.ones(len(boxes), dtype=bool), 'small': areas < 32**2,
                  'medium': (areas >= 32**2) & (areas < 96**2), 'large': areas >= 96**2}
        for group, mask in groups.items():
            row = summary.setdefault(group, {'instances': 0, 'v1_unassigned': 0, 'p2_unassigned': 0,
                                               'v1_positive_sites': 0, 'p2_positive_sites': 0})
            row['instances'] += int(mask.sum())
            for key, counts in matches.items():
                row[key + '_unassigned'] += int(((counts == 0) & mask).sum())
                row[key + '_positive_sites'] += int(counts[mask].sum())
    return {'images': len(document['images']), 'size': size, 'geometry': 'clean letterbox, no jitter or crop',
            'noncrowd_below_one_resized_pixel_or_outside': discarded,
            'assignment_by_original_annotation_area': summary, 'p2_vs_v1_instances': transitions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('--split', choices=['train2017', 'val2017'], default='train2017')
    parser.add_argument('--size', type=int, default=640)
    args = parser.parse_args()
    report = audit(load_index(args.data, args.split), args.size)
    report['index_sha256'] = file_hash(args.data / f'index-{args.split}.json')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
