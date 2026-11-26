"""Image and annotation validation, aspect-ratio preserving input, and training targets."""

from collections import defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path

from PIL import Image, ImageOps
import torch
from torch.utils.data import Dataset
from torchvision.transforms.functional import pil_to_tensor

from .model import STRIDES

SPLITS = {"train", "val", "test"}


@dataclass(frozen=True)
class Transform:
    original_size: tuple[int, int]
    resized_size: tuple[int, int]

    def project(self, box):
        original_w, original_h = self.original_size
        resized_w, resized_h = self.resized_size
        x0, y0, x1, y1 = box
        return [x0 * resized_w / original_w, y0 * resized_h / original_h,
                x1 * resized_w / original_w, y1 * resized_h / original_h]

    def recover(self, box):
        original_w, original_h = self.original_size
        resized_w, resized_h = self.resized_size
        x0, y0, x1, y1 = box
        return [
            max(0, min(x0, resized_w)) * original_w / resized_w,
            max(0, min(y0, resized_h)) * original_h / resized_h,
            max(0, min(x1, resized_w)) * original_w / resized_w,
            max(0, min(y1, resized_h)) * original_h / resized_h,
        ]


def open_image(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def prepare_image(image, size):
    width, height = image.size
    ratio = size / max(width, height)
    resized_size = max(1, round(width * ratio)), max(1, round(height * ratio))
    resized = image.resize(resized_size, Image.Resampling.BILINEAR)
    square = Image.new("RGB", (size, size), (114, 114, 114))
    square.paste(resized)
    pixels = pil_to_tensor(square).float().div_(255.0)
    return pixels, Transform(image.size, resized_size)


def load_manifest(path):
    document = json.loads(path.read_text(encoding="utf-8"))
    categories = document["classes"]
    if (not categories or not all(isinstance(name, str) and name.strip() == name and name
                                  for name in categories) or len(set(categories)) != len(categories)):
        raise ValueError("Manifest classes must be a nonempty list of unique names")
    members = defaultdict(set)
    ids = set()
    image_paths = set()
    hashes = defaultdict(set)
    root = path.parent.resolve()
    for row in document["images"]:
        split = row["split"]
        image_id = row["id"]
        group = row["group"]
        relative = Path(row["path"])
        resolved = (root / relative).resolve()
        if split not in SPLITS or not group or not image_id or image_id in ids:
            raise ValueError(f"Invalid split, group, or duplicate image ID: {image_id}")
        if relative.is_absolute() or not resolved.is_relative_to(root) or resolved in image_paths:
            raise ValueError(f"Invalid or duplicate image path: {relative}")
        ids.add(image_id)
        image_paths.add(resolved)
        members[group].add(split)
        if row.get("sha256"):
            hashes[row["sha256"]].add(split)
        for annotation in row["boxes"]:
            if annotation["class"] not in categories:
                raise ValueError(f"Unknown class in image {image_id}")
    if any(len(splits) > 1 for splits in members.values()):
        raise ValueError("A camera or source group occurs in more than one split")
    if any(len(splits) > 1 for splits in hashes.values()):
        raise ValueError("Identical image bytes occur in more than one split")
    return categories, document["images"]


class ImageDataset(Dataset):
    def __init__(self, manifest, classes, rows, split, size, augment=False):
        self.root = manifest.parent
        self.rows = [row for row in rows if row["split"] == split]
        self.category_index = {label: index for index, label in enumerate(classes)}
        self.size = size
        self.augment = augment
        if not self.rows:
            raise ValueError(f"No images in the {split} split")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image = open_image(self.root / row["path"])
        if row.get("size") and list(image.size) != row["size"]:
            raise ValueError(f"Image dimensions changed: {row['id']}")
        width, height = image.size
        labels = []
        boxes = []
        for annotation in row["boxes"]:
            x0, y0, x1, y1 = annotation["bbox"]
            if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
                raise ValueError(f"Box lies outside image: {row['id']}")
            boxes.append([x0, y0, x1, y1])
            labels.append(self.category_index[annotation["class"]])

        if self.augment and torch.rand(()).item() < 0.5:
            image = ImageOps.mirror(image)
            boxes = [[width - x1, y0, width - x0, y1] for x0, y0, x1, y1 in boxes]
        pixels, transform = prepare_image(image, self.size)
        projected = [transform.project(box) for box in boxes]
        return pixels, projected, labels, transform, index


def collate(samples):
    images, boxes, labels, transforms, indices = zip(*samples, strict=True)
    return torch.stack(images), boxes, labels, transforms, indices


def draw_center(heatmap, column, row, radius):
    height, width = heatmap.shape
    left, right = max(0, column - radius), min(width, column + radius + 1)
    top, bottom = max(0, row - radius), min(height, row + radius + 1)
    x = torch.arange(left, right, dtype=heatmap.dtype) - column
    y = torch.arange(top, bottom, dtype=heatmap.dtype) - row
    sigma = (2 * radius + 1) / 6.0
    gaussian = torch.exp(-(x.square()[None, :] + y.square()[:, None]) / (2 * sigma ** 2))
    patch = heatmap[top:bottom, left:right]
    torch.maximum(patch, gaussian, out=patch)


def build_targets(boxes, labels, classes, size):
    targets = []
    for stride in STRIDES:
        height = width = size // stride
        targets.append((
            torch.zeros(len(boxes), classes, height, width),
            torch.zeros(len(boxes), 4, height, width),
            torch.zeros(len(boxes), height, width, dtype=torch.bool),
        ))
    for image_index, (image_boxes, image_labels) in enumerate(zip(boxes, labels, strict=True)):
        # Small objects get first use of a cell when centers coincide.
        annotations = sorted(zip(image_boxes, image_labels, strict=True),
                             key=lambda item: (item[0][2] - item[0][0]) * (item[0][3] - item[0][1]))
        for (x0, y0, x1, y1), label in annotations:
            w, h = x1 - x0, y1 - y0
            span = math.sqrt(w * h) / size
            preferred = 0 if span < 0.20 else 1 if span < 0.45 else 2
            for level in sorted(range(len(STRIDES)), key=lambda index: abs(index - preferred)):
                stride = STRIDES[level]
                heatmap, regression, occupied = targets[level]
                center_x, center_y = (x0 + x1) / (2 * stride), (y0 + y1) / (2 * stride)
                column, row = int(center_x), int(center_y)
                if occupied[image_index, row, column]:
                    continue
                radius = max(1, min(8, int(min(w, h) / (4 * stride))))
                draw_center(heatmap[image_index, label], column, row, radius)
                regression[image_index, :, row, column] = torch.tensor([
                    center_x - column, center_y - row,
                    math.log(w / stride), math.log(h / stride),
                ])
                occupied[image_index, row, column] = True
                break
    return targets
