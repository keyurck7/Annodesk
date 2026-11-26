"""Generate an artificial box-detection dataset for learning-pipeline checks."""

import argparse
import json
from pathlib import Path
from random import Random

from PIL import Image, ImageDraw

CLASSES = ["red square", "green ellipse", "blue triangle"]
COLORS = ["#f3463d", "#40e970", "#4187ff"]


def draw_shape(canvas, index, box):
    x0, y0, x1, y1 = box
    color = COLORS[index]
    if index == 0:
        canvas.rectangle((x0, y0, x1 - 1, y1 - 1), fill=color)
    elif index == 1:
        canvas.ellipse((x0, y0, x1 - 1, y1 - 1), fill=color)
    else:
        canvas.polygon(((x0, y1 - 1), ((x0 + x1) // 2, y0), (x1 - 1, y1 - 1)), fill=color)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = args.output
    (root / "images").mkdir(parents=True, exist_ok=True)
    images = []
    for seed, (split, count) in enumerate((("train", 64), ("val", 24), ("test", 24)), 101):
        rng = Random(seed)
        for index in range(count):
            width, height = 112, 96
            photo = Image.new("RGB", (width, height), (rng.randint(24, 80),) * 3)
            canvas = ImageDraw.Draw(photo)
            for _ in range(24):
                canvas.point((rng.randrange(width), rng.randrange(height)), fill=(100, 100, 100))
            annotations = []
            classes = [] if index % 8 == 0 else rng.sample(range(3), 1 + (index % 3 == 0))
            for category, (left, right) in zip(classes, ((3, 49), (60, 108))):
                w, h = rng.randint(17, 36), rng.randint(16, 36)
                x0, y0 = rng.randint(left, right - w), rng.randint(4, height - h - 4)
                box = [x0, y0, x0 + w, y0 + h]
                draw_shape(canvas, category, box)
                annotations.append({"class": CLASSES[category], "bbox": box})
            image_id = f"{split}-{index:03}"
            relative = f"images/{image_id}.png"
            photo.save(root / relative)
            images.append({"id": image_id, "path": relative, "split": split,
                           "group": split, "size": [width, height], "boxes": annotations})
    (root / "manifest.json").write_text(
        json.dumps({"classes": CLASSES, "images": images}, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
