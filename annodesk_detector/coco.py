"""Index all official COCO detection annotations and load their corresponding images."""

import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
from pathlib import Path
from random import Random
from threading import local
from zipfile import ZipFile

import ijson
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
import torch
from torch.utils.data import Dataset
from torchvision.transforms.functional import pil_to_tensor

SPLITS = {"train2017": 118287, "val2017": 5000}
ANNOTATIONS = "annotations_trainval2017.zip"
# File names in the official image archives are flat within their split directory.


def file_hash(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def index_split(root, split, archive):
    member = f"annotations/instances_{split}.json"
    with archive.open(member) as source:
        categories = sorted(ijson.items(source, "categories.item", use_float=True), key=lambda item: item["id"])
    with archive.open(member) as source:
        images = {
            item["id"]: [item["file_name"], item["width"], item["height"]]
            for item in ijson.items(source, "images.item", use_float=True)
        }
    if len(categories) != 80 or len(images) != SPLITS[split]:
        raise ValueError(f"Unexpected COCO class or image count for {split}: {len(categories)}, {len(images)}")
    category_ids = {item["id"] for item in categories}
    boxes = defaultdict(list)
    count = Counter()
    with archive.open(member) as source:
        for item in ijson.items(source, "annotations.item", use_float=True):
            key = item["image_id"]
            category = item["category_id"]
            if key not in images or category not in category_ids:
                raise ValueError(f"Unrecognized image or category in {split}: {item['id']}")
            x, y, w, h = item["bbox"]
            if w <= 0 or h <= 0:
                count["nonpositive_boxes"] += 1
                continue
            crowd = int(bool(item["iscrowd"]))
            boxes[key].append([x, y, w, h, category, crowd, item["area"]])
            count["crowd_boxes" if crowd else "individual_boxes"] += 1

    rows = [[key, *images[key], boxes[key]] for key in sorted(images)]
    result = {
        "split": split, "categories": categories, "images": rows,
        "counts": {"images": len(rows), "categories": len(categories), **dict(count),
                   "images_without_valid_boxes": sum(not row[-1] for row in rows)},
    }
    path = root / f"index-{split}.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, separators=(",", ":")) + "\n", encoding="utf-8")
    temporary.replace(path)
    return result["counts"]


def prepare_index(root, index_only):
    path = root / ANNOTATIONS
    with ZipFile(path) as archive:
        counts = {split: index_split(root, split, archive) for split in SPLITS}
    provenance = {"annotation_archive_sha256": file_hash(path), "splits": counts}
    provenance["indices"] = {split: file_hash(root / f"index-{split}.json") for split in SPLITS}
    (root / "index-provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    if not index_only:
        verify_images(root)
    return provenance


def verify_images(root):
    for split in SPLITS:
        document = load_index(root, split)
        expected = {row[1] for row in document["images"]}
        directory = root / split
        if directory.is_dir():
            actual = {path.name for path in directory.iterdir() if path.is_file()}
        else:
            with ZipFile(root / f"{split}.zip") as archive:
                actual = {
                    item.filename.rsplit("/", 1)[-1]
                    for item in archive.infolist()
                    if item.filename.startswith(split + "/") and not item.is_dir()
                }
        missing = expected - actual
        if missing:
            raise ValueError(f"{split}: {len(missing)} missing images, e.g. {sorted(missing)[:3]}")


def load_index(root, split):
    path = root / f"index-{split}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def camera_augmentation(image, rng):
    """Perturb appearance while preserving box geometry and most clean images."""
    chance = rng.random()
    if chance < 0.10:
        return ImageEnhance.Brightness(image).enhance(rng.uniform(0.55, 1.35))
    if chance < 0.20:
        return image.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.35, 1.25)))
    if chance < 0.30:
        encoded = io.BytesIO()
        image.save(encoded, format="JPEG", quality=rng.randint(25, 75))
        encoded.seek(0)
        with Image.open(encoded) as jpeg:
            return jpeg.convert("RGB")
    return image


class CocoDetection(Dataset):
    def __init__(self, root, split, size, train=False, *, photo_augment=False):
        self.root = root
        self.split = split
        self.size = size
        self.train = train
        self.photo_augment = photo_augment
        document = load_index(root, split)
        self.rows = document["images"]
        self.categories = document["categories"]
        self.class_index = {item["id"]: index for index, item in enumerate(self.categories)}
        self.directory = root / split
        self.augmentation_seed = 0
        self.reader = local()
        if not self.directory.is_dir() and not (root / f"{split}.zip").is_file():
            raise FileNotFoundError(f"Provide either {self.directory} or {root / (split + '.zip')}")

    def __len__(self):
        return len(self.rows)

    def open_image(self, name):
        if self.directory.is_dir():
            source = self.directory / name
        else:
            if not hasattr(self.reader, "archive"):
                self.reader.archive = ZipFile(self.root / f"{self.split}.zip")
            source = io.BytesIO(self.reader.archive.read(f"{self.split}/{name}"))
        with Image.open(source) as image:
            return image.convert("RGB")

    def __getitem__(self, index):
        image_id, name, width, height, annotations = self.rows[index]
        photo = self.open_image(name)
        if photo.size != (width, height):
            raise ValueError(f"Unexpected dimensions for {name}: {photo.size}")
        factor = self.size / max(width, height)
        seed = (self.augmentation_seed << 32) ^ image_id
        random = Random(seed)
        if self.train and self.photo_augment:
            photo = camera_augmentation(photo, Random(seed ^ 0xA9110))
        if self.train:
            factor *= random.uniform(0.78, 1.18)
        scaled_w, scaled_h = max(1, round(width * factor)), max(1, round(height * factor))
        photo = photo.resize((scaled_w, scaled_h), Image.Resampling.BILINEAR)
        flip = self.train and random.random() < 0.5
        if flip:
            photo = ImageOps.mirror(photo)

        # Larger training images are cropped at a random offset.
        offset_x = random.randrange(max(1, scaled_w - self.size + 1)) if self.train else 0
        offset_y = random.randrange(max(1, scaled_h - self.size + 1)) if self.train else 0
        visible_w, visible_h = min(self.size, scaled_w), min(self.size, scaled_h)
        canvas = Image.new("RGB", (self.size, self.size), (114, 114, 114))
        canvas.paste(photo.crop((offset_x, offset_y, offset_x + visible_w, offset_y + visible_h)))

        boxes, labels, crowd_boxes = [], [], []
        scale_x, scale_y = scaled_w / width, scaled_h / height
        if self.train:
            for x, y, w, h, category, crowd, _ in annotations:
                x0, x1 = x * scale_x, (x + w) * scale_x
                y0, y1 = y * scale_y, (y + h) * scale_y
                if flip:
                    x0, x1 = scaled_w - x1, scaled_w - x0
                x0, x1 = max(0, x0 - offset_x), min(visible_w, x1 - offset_x)
                y0, y1 = max(0, y0 - offset_y), min(visible_h, y1 - offset_y)
                if x1 - x0 < 1 or y1 - y0 < 1:
                    continue
                box = [x0, y0, x1, y1]
                if crowd:
                    crowd_boxes.append(box)
                else:
                    boxes.append(box)
                    labels.append(self.class_index[category])
        target = {
            "id": image_id, "shape": (visible_w, visible_h), "scale": (scale_x, scale_y),
            "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor(labels, dtype=torch.int64),
            "crowd": torch.tensor(crowd_boxes, dtype=torch.float32).reshape(-1, 4),
        }
        return pil_to_tensor(canvas), target


def collate(samples):
    pixels, records = zip(*samples, strict=True)
    return torch.stack(pixels), records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--index-only", action="store_true", help="Verify and index the annotation archive alone")
    args = parser.parse_args()
    print(json.dumps(prepare_index(args.root, args.index_only), indent=2))


if __name__ == "__main__":
    main()
