"""Compare native detector thresholds on the supplied independent timing-study image set."""

import argparse
import io
import json
from pathlib import Path
from zipfile import ZipFile
from PIL import Image
from studio.models import LocalModels
from .studio_benchmark import iou


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--output", type=Path, default=Path("operating-points.json"))
    args = parser.parse_args()
    detector = LocalModels(args.models)
    labels = [
        dict(id=i + 1, name=n, description="", coco=[])
        for i, n in enumerate(("bird", "fox", "rodent"))
    ]
    counts = {t: dict(tp=0, fp=0, fn=0, empty_fp=0) for t in (0.30, 0.60)}
    with ZipFile(args.archive) as z:
        data = json.loads(z.read("reference.json"))
        for item in data:
            with Image.open(io.BytesIO(z.read(item["file"]))) as source:
                predictions = detector.propose(
                    source.convert("RGB"), labels, 0.30, 0.25
                )
            for threshold, totals in counts.items():
                targets = list(item["boxes"])
                kept = [
                    p
                    for p in predictions
                    if p["source"] != "Annodesk" or p["score"] >= threshold
                ]
                for p in sorted(kept, key=lambda a: -a["score"]):
                    name = labels[p["label"] - 1]["name"]
                    match, index = max(
                        (
                            (iou(p["bbox"], g["xywh"]), j)
                            for j, g in enumerate(targets)
                            if g["category"] == name
                        ),
                        default=(0, -1),
                    )
                    if match >= 0.5:
                        totals["tp"] += 1
                        targets.pop(index)
                    else:
                        totals["fp"] += 1
                totals["fn"] += len(targets)
                totals["empty_fp"] += int(not item["boxes"] and bool(kept))
    report = dict(
        images=len(data),
        objects=sum(len(i["boxes"]) for i in data),
        negative_images=sum(not i["boxes"] for i in data),
        counts=counts,
    )
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
