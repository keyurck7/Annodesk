"""Standard COCO detection metrics from ordinary in-memory predictions."""

from collections import Counter
from contextlib import redirect_stdout
import io

import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from .detection import decode


@torch.inference_mode()
def collect_predictions(model, loader, device):
    model.eval()
    predictions = {}
    for images, _, _, transforms, indices in loader:
        outputs = model(images.to(device, non_blocking=True))
        predictions.update(zip(indices, decode(outputs, transforms, score_floor=0.001), strict=True))
    return predictions


def to_xywh(box):
    x0, y0, x1, y1 = box
    return [x0, y0, x1 - x0, y1 - y0]


def detection_metrics(classes, rows, predictions):
    if set(predictions) != set(range(len(rows))):
        raise ValueError("Predictions must cover every evaluation image")
    category_ids = {label: index for index, label in enumerate(classes, 1)}
    categories = [{"id": identifier, "name": label} for label, identifier in category_ids.items()]
    images = [{"id": index, "file_name": row["path"]} for index, row in enumerate(rows, 1)]
    annotations = []
    predicted = []
    support = Counter()
    for image_index, row in enumerate(rows, 1):
        for annotation in row["boxes"]:
            box = to_xywh(annotation["bbox"])
            category = annotation["class"]
            annotations.append({
                "id": len(annotations) + 1, "image_id": image_index,
                "category_id": category_ids[category], "bbox": box,
                "area": box[2] * box[3], "iscrowd": 0,
            })
            support[category] += 1
        for prediction in predictions[image_index - 1]:
            predicted.append({
                "image_id": image_index, "category_id": prediction["label"] + 1,
                "bbox": to_xywh(prediction["bbox"]), "score": prediction["score"],
            })
    if not annotations:
        raise ValueError("COCO AP requires at least one reference box")

    reference = COCO()
    reference.dataset = {"info": {}, "images": images, "categories": categories, "annotations": annotations}
    with redirect_stdout(io.StringIO()):
        reference.createIndex()
        if predicted:
            detections = reference.loadRes(predicted)
        else:
            detections = COCO()
            detections.dataset = {**reference.dataset, "annotations": []}
            detections.createIndex()
        evaluation = COCOeval(reference, detections, iouType="bbox")
        evaluation.evaluate()
        evaluation.accumulate()
        evaluation.summarize()

    by_class = {}
    for index, category in enumerate(classes):
        values = evaluation.eval["precision"][:, :, index, 0, -1]
        defined = values[values >= 0]
        by_class[category] = {
            "AP": round(float(defined.mean()), 6) if len(defined) else None,
            "reference_boxes": support[category],
        }
    stats = {}
    for name, index in (("AP", 0), ("AP50", 1), ("AP75", 2), ("AR100", 8)):
        value = float(evaluation.stats[index])
        stats[name] = round(value, 6) if value >= 0 else None
    return {
        "images": len(rows), "reference_boxes": len(annotations),
        "empty_images": sum(not row["boxes"] for row in rows),
        "predictions_scored": len(predicted), **stats, "by_class": by_class,
    }
