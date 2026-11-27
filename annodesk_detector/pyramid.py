"""Annodesk's randomly initialized feature-pyramid detector for full COCO training."""

from dataclasses import dataclass
from functools import partial

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import batched_nms

from .model import conv

conv = partial(conv, eps=0.001)

PYRAMID_STRIDES = (8, 16, 32, 64, 128)
RANGES = ((-1, 64), (64, 128), (128, 256), (256, 512), (512, float("inf")))


V1_LAYOUT = tuple(zip(PYRAMID_STRIDES, RANGES, strict=True))
# Keep V1 targets at every existing level and add finer opportunities for small boxes.
P2_LAYOUT = ((4, (-1, 32)), *V1_LAYOUT)


class Bottleneck(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = channels // 2
        self.layers = nn.Sequential(
            conv(channels, hidden, kernel=1), conv(hidden, hidden),
            nn.Conv2d(hidden, channels, 1, bias=False), nn.GroupNorm(8, channels, eps=0.001),
        )

    def forward(self, features):
        return F.silu(features + self.layers(features))


def stage(in_channels, out_channels, blocks):
    modules = [conv(in_channels, out_channels, stride=2)]
    modules.extend(Bottleneck(out_channels) for _ in range(blocks))
    return nn.Sequential(*modules)


class PyramidDetector(nn.Module):
    def __init__(self, classes, width=48, *, p2=False, p2_channels=0, quality_recipe=False, semantic_backbone=False):
        super().__init__()
        if classes < 1 or width < 16 or width % 16:
            raise ValueError("Use at least one class and a width divisible by 16")
        if p2_channels and (not p2 or p2_channels < 8 or p2_channels % 8):
            raise ValueError("A compact stride-four head requires P2 and a width divisible by eight")
        if semantic_backbone and not quality_recipe:
            raise ValueError("The semantic backbone uses the quality recipe")
        if semantic_backbone:
            # Spend most compute on object-level features while retaining the stride-four grid.
            c4, c8, c16, c32 = max(16, width // 2 // 16 * 16), width, width * 2, width * 6
            channels = width
        else:
            c4, c8, c16, c32 = width, width * 2, width * 3, width * 4
            channels = width * 2
        self.entry = nn.Sequential(conv(3, c4, stride=2, bias=True), stage(c4, c4, 2))
        self.stage8 = stage(c4, c8, 3)
        self.stage16 = stage(c8, c16, 7 if quality_recipe else 4)
        self.stage32 = stage(c16, c32, 6 if quality_recipe else 3)
        self.context = None
        if quality_recipe:
            self.context = nn.Sequential(conv(c32 * 4, c32, kernel=1), Bottleneck(c32))
        self.laterals = nn.ModuleList(conv(c, channels, kernel=1) for c in (c8, c16, c32))
        self.smooth = nn.ModuleList(conv(channels, channels) for _ in range(3))
        self.extra = nn.Sequential(conv(channels, channels, stride=2), conv(channels, channels, stride=2))
        self.cls_tower = nn.Sequential(*(conv(channels, channels) for _ in range(3)))
        self.box_tower = nn.Sequential(*(conv(channels, channels) for _ in range(3)))
        self.classifier = nn.Conv2d(channels, classes, 3, padding=1)
        self.regressor = nn.Conv2d(channels, 4, 3, padding=1)
        self.centerness = nn.Conv2d(channels, 1, 3, padding=1)
        self.p2 = p2
        self.p2_channels = p2_channels
        if p2:
            fine = p2_channels or channels
            self.lateral4 = conv(c4, fine, kernel=1)
            self.project8 = conv(channels, fine, kernel=1) if p2_channels else nn.Identity()
            self.smooth4 = conv(fine, fine)
            if p2_channels:
                self.cls4 = nn.Sequential(conv(fine, fine), nn.Conv2d(fine, classes, 3, padding=1))
                self.box4 = conv(fine, fine)
                self.dist4 = nn.Conv2d(fine, 4, 3, padding=1)
                self.quality4 = nn.Conv2d(fine, 1, 3, padding=1)
                nn.init.normal_(self.cls4[-1].weight, std=0.01)
                nn.init.constant_(self.cls4[-1].bias, -4.59512)
                nn.init.normal_(self.dist4.weight, std=0.01)
                nn.init.zeros_(self.dist4.bias)
        self.distance_scales = nn.Parameter(torch.ones(len(P2_LAYOUT if p2 else V1_LAYOUT)))
        nn.init.normal_(self.classifier.weight, std=0.01)
        nn.init.constant_(self.classifier.bias, -4.59512)
        nn.init.normal_(self.regressor.weight, std=0.01)
        nn.init.zeros_(self.regressor.bias)

    def forward(self, images):
        c4 = self.entry(images)
        c8 = self.stage8(c4)
        c16 = self.stage16(c8)
        c32 = self.stage32(c16)
        if self.context is not None:
            pooled = [c32]
            for _ in range(3):
                pooled.append(F.max_pool2d(pooled[-1], 5, stride=1, padding=2))
            c32 = c32 + self.context(torch.cat(pooled, dim=1))
        l8, l16, p32 = (layer(c) for layer, c in zip(self.laterals, (c8, c16, c32), strict=True))
        p16 = l16 + F.interpolate(p32, size=l16.shape[-2:], mode="nearest")
        p8 = l8 + F.interpolate(p16, size=l8.shape[-2:], mode="nearest")
        if self.p2:
            p4 = self.smooth4(self.lateral4(c4) + F.interpolate(self.project8(p8), size=c4.shape[-2:], mode="nearest"))
        p8, p16, p32 = (layer(p) for layer, p in zip(self.smooth, (p8, p16, p32), strict=True))
        p64 = self.extra[0](p32)
        p128 = self.extra[1](p64)
        outputs = []
        pyramid = [p8, p16, p32, p64, p128]
        if self.p2:
            pyramid.insert(0, p4)
        for level, features in enumerate(pyramid):
            if level == 0 and self.p2_channels:
                fine_boxes = self.box4(features)
                outputs.append((self.cls4(features), self.dist4(fine_boxes) * self.distance_scales[0],
                                self.quality4(fine_boxes)))
                continue
            box_features = self.box_tower(features)
            outputs.append((
                self.classifier(self.cls_tower(features)), self.regressor(box_features) * self.distance_scales[level],
                self.centerness(box_features),
            ))
        return outputs


@dataclass(frozen=True)
class DensePredictions:
    classes: torch.Tensor
    distances: torch.Tensor
    quality: torch.Tensor
    points: torch.Tensor
    strides: torch.Tensor
    ranges: torch.Tensor


def flatten(outputs):
    locations, strides, ranges = [], [], []
    class_maps, distance_maps, quality_maps = [], [], []
    layout = P2_LAYOUT if len(outputs) == len(P2_LAYOUT) else V1_LAYOUT
    for (scores, raw_distances, quality), (stride, scale) in zip(outputs, layout, strict=True):
        n, classes, height, width = scores.shape
        x = (torch.arange(width, device=scores.device, dtype=torch.float32) + 0.5) * stride
        y = (torch.arange(height, device=scores.device, dtype=torch.float32) + 0.5) * stride
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        locations.append(torch.stack((xx.flatten(), yy.flatten()), dim=1))
        strides.append(x.new_full((height * width,), stride))
        ranges.append(x.new_tensor(scale).expand(height * width, 2))
        class_maps.append(scores.permute(0, 2, 3, 1).reshape(n, -1, classes).float())
        distance_maps.append(F.softplus(raw_distances.float().permute(0, 2, 3, 1).reshape(n, -1, 4)))
        quality_maps.append(quality.reshape(n, -1).float())
    return DensePredictions(
        torch.cat(class_maps, dim=1), torch.cat(distance_maps, dim=1),
        torch.cat(quality_maps, dim=1), torch.cat(locations), torch.cat(strides), torch.cat(ranges),
    )


def ltrb(points, boxes):
    left_top = points[:, None] - boxes[None, :, :2]
    right_bottom = boxes[None, :, 2:] - points[:, None]
    return torch.cat((left_top, right_bottom), dim=2)


@torch.no_grad()
def match(predictions, sample):
    points, strides, bounds = predictions.points, predictions.strides, predictions.ranges
    width, height = sample["shape"]
    valid = (points[:, 0] < width) & (points[:, 1] < height)
    category = torch.full((len(points),), -1, dtype=torch.long, device=points.device)
    target = torch.zeros_like(predictions.distances[0])
    positive = torch.zeros_like(valid)
    boxes = sample["boxes"].to(points.device, non_blocking=True)
    if len(boxes):
        offsets = ltrb(points, boxes)
        # Use a small region around each object center to train the center predictions.
        centers = (boxes[:, :2] + boxes[:, 2:]) / 2
        central = ((points[:, None] - centers[None]).abs() < 1.5 * strides[:, None, None]).all(dim=2)
        extent = offsets.amax(dim=2)
        in_range = (extent > bounds[:, :1]) & (extent <= bounds[:, 1:])
        eligible = (offsets.amin(dim=2) > 0) & central & in_range & valid[:, None]
        areas = (boxes[:, 2:] - boxes[:, :2]).prod(dim=1).expand(len(points), -1)
        area, index = areas.masked_fill(~eligible, torch.inf).min(dim=1)
        positive = area.isfinite()
        category[positive] = sample["labels"].to(points.device, non_blocking=True)[index[positive]]
        target[positive] = offsets[positive, index[positive]] / strides[positive, None]
    crowd = sample["crowd"].to(points.device, non_blocking=True)
    if len(crowd):
        in_crowd = (ltrb(points, crowd).amin(dim=2) >= 0).any(dim=1)
        valid = valid & (~in_crowd | positive)
    return category, target, valid


def generalized_iou_distances(predicted, target, *, return_iou=False):
    intersection = (torch.minimum(predicted, target)[:, :2] + torch.minimum(predicted, target)[:, 2:]).prod(dim=1)
    hull = torch.maximum(predicted, target)
    hull_area = (hull[:, :2] + hull[:, 2:]).prod(dim=1)
    area = (predicted[:, :2] + predicted[:, 2:]).prod(dim=1)
    target_area = (target[:, :2] + target[:, 2:]).prod(dim=1)
    union = area + target_area - intersection
    iou = intersection / union.clamp_min(1e-6)
    giou = iou - (hull_area - union) / hull_area.clamp_min(1e-6)
    return (giou, iou) if return_iou else giou


def losses(outputs, samples, *, quality_recipe=False):
    predictions = flatten(outputs)
    cls, reg, valid = (torch.stack(part) for part in zip(*(match(predictions, item) for item in samples), strict=True))
    positive = cls >= 0
    logits = predictions.classes
    prob = logits.sigmoid()
    negatives = 0.75 * prob.square() * F.softplus(logits)
    negative_loss = (negatives * valid.unsqueeze(-1)).sum()
    selected = cls[positive].unsqueeze(1)
    cls_at_objects = logits[positive].gather(1, selected).squeeze(1)
    replaced = negatives[positive].gather(1, selected).sum()
    cls_loss = negative_loss - replaced + (0.25 * (1 - cls_at_objects.sigmoid()).square()
                                           * F.softplus(-cls_at_objects)).sum()
    reference = reg[positive]
    left_top, right_bottom = reference[:, :2], reference[:, 2:]
    centerness = (torch.minimum(left_top, right_bottom) / torch.maximum(left_top, right_bottom).clamp_min(1e-6)).prod(1).sqrt()
    giou, iou = generalized_iou_distances(predictions.distances[positive], reference, return_iou=True)
    box = (1 - giou) * centerness
    # Train the ranking branch to estimate actual localization quality at positive points.
    quality_target = iou.detach().clamp(0, 1) if quality_recipe else centerness
    if quality_recipe:
        box = 2 * box
    quality = F.binary_cross_entropy_with_logits(predictions.quality[positive], quality_target, reduction="sum")
    count = positive.sum().clamp_min(1)
    return torch.stack((cls_loss / count, box.sum() / centerness.sum().clamp_min(1), quality / count))


def decode(outputs, samples, category_ids, limit=100, score_floor=0.001):
    predictions = flatten(outputs)
    ids = torch.as_tensor(category_ids, device=predictions.points.device)
    result = []
    for i, sample in enumerate(samples):
        width, height = sample["shape"]
        scale_x, scale_y = sample["scale"]
        valid = (predictions.points[:, 0] < width) & (predictions.points[:, 1] < height)
        scores = (predictions.classes[i].sigmoid() * predictions.quality[i].sigmoid().unsqueeze(1)).sqrt()
        scores = scores * valid[:, None]
        candidates, indices = scores.flatten().topk(min(20 * limit, scores.numel()))
        visible = candidates >= score_floor
        candidates, indices = candidates[visible], indices[visible]
        point_idx, label = indices // len(ids), indices % len(ids)
        dist = predictions.distances[i, point_idx] * predictions.strides[point_idx, None]
        points = predictions.points[point_idx]
        boxes = torch.cat((points - dist[:, :2], points + dist[:, 2:]), dim=1)
        boxes[:, 0::2] = boxes[:, 0::2].clamp(0, width) / scale_x
        boxes[:, 1::2] = boxes[:, 1::2].clamp(0, height) / scale_y
        keep = batched_nms(boxes, candidates, label, 0.60)[:limit]
        boxes = boxes[keep]
        boxes[:, 2:] -= boxes[:, :2]
        records = [
            {"image_id": sample["id"], "category_id": category, "score": score, "bbox": bbox}
            for category, score, bbox in zip(ids[label[keep]].tolist(), candidates[keep].tolist(), boxes.tolist(),
                                             strict=True)
        ]
        result.extend(records)
    return result
