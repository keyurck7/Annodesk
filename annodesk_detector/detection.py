"""Center heatmap loss, box decoding, and non-maximum suppression."""

import torch
from torch.nn import functional as F
from torchvision.ops import batched_nms

from .model import STRIDES


def detection_loss(outputs, targets):
    class_loss = outputs[0][0].new_zeros((), dtype=torch.float32)
    box_loss = class_loss.clone()
    objects = class_loss.clone()
    for (logits, raw_boxes), (heatmap, regression, occupied) in zip(outputs, targets, strict=True):
        heatmap = heatmap.to(logits.device, non_blocking=True)
        regression = regression.to(logits.device, non_blocking=True)
        occupied = occupied.to(logits.device, non_blocking=True)
        logits = logits.float()
        raw_boxes = raw_boxes.float()

        probability = logits.sigmoid()
        positive = heatmap.eq(1)
        center_loss = -F.logsigmoid(logits) * (1 - probability).square()
        background_loss = -F.logsigmoid(-logits) * probability.square() * (1 - heatmap).pow(4)
        class_loss += torch.where(positive, center_loss, background_loss).sum()

        offsets = raw_boxes[:, :2].sigmoid()
        boxes = torch.cat((offsets, raw_boxes[:, 2:]), dim=1)
        box_error = F.smooth_l1_loss(boxes, regression, reduction="none", beta=0.5)
        box_loss += (box_error * occupied[:, None]).sum()
        objects += occupied.sum()

    count = objects.clamp(min=1)
    return class_loss / count, box_loss / count


def decode(outputs, transforms, score_floor=0.05, max_detections=100):
    candidates = [[] for _ in transforms]
    for (logits, regression), stride in zip(outputs, STRIDES, strict=True):
        probability = logits.float().sigmoid()
        peaks = probability.eq(F.max_pool2d(probability, 3, stride=1, padding=1))
        probability = probability * peaks
        for image_index, transform in enumerate(transforms):
            resized_w, resized_h = transform.resized_size
            _, height, width = probability[image_index].shape
            scores, indices = probability[image_index].flatten().topk(
                min(probability[image_index].numel(), 3 * max_detections)
            )
            keep = scores >= score_floor
            scores, indices = scores[keep], indices[keep]
            labels = indices // (height * width)
            rows = (indices % (height * width)) // width
            columns = indices % width
            raw_box = regression[image_index, :, rows, columns].float()
            center_x = (columns + raw_box[0].sigmoid()) * stride
            center_y = (rows + raw_box[1].sigmoid()) * stride
            box_w, box_h = raw_box[2:].clamp(-6, 6).exp() * stride
            boxes = torch.stack((center_x - box_w / 2, center_y - box_h / 2,
                                 center_x + box_w / 2, center_y + box_h / 2), dim=1)
            boxes[:, 0::2].clamp_(0, resized_w)
            boxes[:, 1::2].clamp_(0, resized_h)
            valid = (center_x < resized_w) & (center_y < resized_h)
            candidates[image_index].append((boxes[valid], scores[valid], labels[valid]))

    results = []
    for image_candidates, transform in zip(candidates, transforms, strict=True):
        boxes, scores, labels = (torch.cat(items) for items in zip(*image_candidates, strict=True))
        keep = batched_nms(boxes, scores, labels, iou_threshold=0.50)[:max_detections]
        results.append([
            {"bbox": transform.recover(box), "score": score, "label": label}
            for box, score, label in zip(
                boxes[keep].cpu().tolist(), scores[keep].cpu().tolist(), labels[keep].cpu().tolist(),
                strict=True,
            )
        ])
    return results
