"""Build reproducible, balanced camera-disjoint pilot splits."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
from random import Random
from urllib.parse import quote
from urllib.request import urlopen
from zipfile import ZipFile

from PIL import Image

BASE = "https://storage.googleapis.com/public-datasets-lila/channel-islands-camera-traps/"
METADATA_URL = BASE + "channel-islands-camera-traps.json.zip"
CLASSES = ["fox", "bird", "rodent"]
SPLITS = ("train", "val", "test")


def fetch(url):
    with urlopen(url, timeout=15) as response:
        return response.read()


def load_source(metadata_path):
    if not metadata_path.exists():
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        metadata_path.write_bytes(fetch(METADATA_URL))
    with ZipFile(metadata_path) as archive:
        member = next(name for name in archive.namelist() if name.endswith(".json") and not name.startswith("__MACOSX"))
        return json.loads(archive.read(member))


def candidates(source, seed):
    classes = {category["id"]: category["name"] for category in source["categories"]}
    by_image = defaultdict(list)
    for annotation in source["annotations"]:
        by_image[annotation["image_id"]].append(annotation)

    groups = sorted({str(image["location"]) for image in source["images"]})
    rng = Random(seed)
    rng.shuffle(groups)
    first, second = int(len(groups) * 0.65), int(len(groups) * 0.82)
    assigned = {}
    for split, group_list in zip(SPLITS, (groups[:first], groups[first:second], groups[second:]), strict=True):
        assigned.update(dict.fromkeys(group_list, split))

    indexed = defaultdict(list)
    for image in source["images"]:
        annotations = by_image[image["id"]]
        labels = {classes[annotation["category_id"]] for annotation in annotations}
        # Use single-category images for a balanced, readily reproducible pilot.
        if len(labels) != 1:
            continue
        label = next(iter(labels))
        if label not in CLASSES and label != "empty":
            continue
        boxes = []
        if label != "empty":
            for annotation in annotations:
                box = annotation.get("bbox")
                if not box or len(box) != 4:
                    continue
                x, y, w, h = box
                if x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > image["width"] or y + h > image["height"]:
                    continue
                boxes.append({"class": label, "bbox": [x, y, x + w, y + h]})
            if len(boxes) != len(annotations):
                continue
        group = str(image["location"])
        split = assigned[group]
        indexed[split, label].append({
            "id": image["id"], "path": "images/" + image["id"] + ".jpg",
            "source_file": image["file_name"], "group": group,
            "sequence": str(image["seq_id"]), "split": split, "boxes": boxes,
            "size": [image["width"], image["height"]],
        })
    for rows in indexed.values():
        rng.shuffle(rows)
    return indexed


def download_image(root, row):
    destination = root / row["path"]
    try:
        data = destination.read_bytes() if destination.exists() else fetch(
            BASE + "images/" + quote(str(PurePosixPath(row["source_file"])))
        )
        with Image.open(io.BytesIO(data)) as image:
            if image.format != "JPEG" or list(image.size) != row["size"]:
                return None
            # The reference boxes use the original image coordinate system.
            if image.getexif().get(274, 1) != 1:
                return None
            image.verify()
        row["sha256"] = hashlib.sha256(data).hexdigest()
        if not destination.exists():
            destination.write_bytes(data)
        return row
    except (OSError, ValueError):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--counts", type=int, nargs=3, default=[16, 6, 6],
                        metavar=("TRAIN_PER_CLASS", "VAL_PER_CLASS", "TEST_PER_CLASS"))
    parser.add_argument("--seed", type=int, default=27)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if min(args.counts) < 1 or args.workers < 1:
        parser.error("counts and workers must be positive")
    root = args.output
    (root / "images").mkdir(parents=True, exist_ok=True)
    metadata_path = args.metadata or root / "source-metadata.zip"
    indexed = candidates(load_source(metadata_path), args.seed)
    selected = []
    seen_sequences = set()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for split, count in zip(SPLITS, args.counts, strict=True):
            for label in CLASSES + ["empty"]:
                source = iter(indexed[split, label])
                picked = []
                while len(picked) < count:
                    chunk = []
                    while len(chunk) < count - len(picked):
                        row = next(source, None)
                        if row is None:
                            break
                        key = row["group"], row["sequence"]
                        if key not in seen_sequences:
                            seen_sequences.add(key)
                            chunk.append(row)
                    if not chunk:
                        raise SystemExit(f"Insufficient downloadable {split} images for {label}")
                    for row in pool.map(lambda item: download_image(root, item), chunk):
                        if row is not None:
                            picked.append(row)
                selected.extend(picked)
                print(split, label, len(picked), flush=True)

    manifest = {
        "classes": CLASSES, "seed": args.seed, "images": selected,
        "source": {
            "name": "The Nature Conservancy (2021), Channel Islands Camera Traps 1.0",
            "url": "https://lila.science/datasets/channel-islands-camera-traps/",
            "metadata_sha256": hashlib.sha256(metadata_path.read_bytes()).hexdigest(),
        },
    }
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(path, dict(Counter(row["split"] for row in selected)), flush=True)


if __name__ == "__main__":
    main()
