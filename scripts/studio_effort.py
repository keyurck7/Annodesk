"""Summarize timed manual and assisted final exports from a single uninterrupted session per image."""

import argparse
import json
from pathlib import Path
from statistics import median
from zipfile import ZipFile
from .studio_benchmark import iou


def score(path, expected, gold):
    with ZipFile(path) as archive:
        audit = json.loads(archive.read("provenance.json"))
    labels = {l["id"]: l["name"] for l in audit["labels"]}
    rows = []
    for image in audit["images"]:
        if not image["included"]:
            continue
        name = image["name"]
        if name not in gold:
            raise ValueError(f"No matching reference for {name}")
        events = [json.loads(e["payload"]) for e in image["events"]]
        if len(events) != 1:
            raise ValueError(
                f"{name} was saved more than once. Use a fresh project, one uninterrupted pass."
            )
        t = events[0]["telemetry"]
        if "elapsed_seconds" not in t or t["used_ai"] != (expected == "assisted"):
            raise ValueError(f"Missing telemetry or wrong study arm for {name}")
        preds = image["annotations"]
        reference = list(gold[name]["boxes"])
        tp = 0
        for pred in preds:
            best, index = max(
                (
                    (iou(pred["bbox"], g["xywh"]), i)
                    for i, g in enumerate(reference)
                    if labels[pred["label"]] == g["category"]
                ),
                default=(0, -1),
            )
            if best >= 0.5:
                tp += 1
                reference.pop(index)
        rows.append(
            dict(
                name=name,
                arm=expected,
                seconds=t["elapsed_seconds"],
                model_wait_s=t["inference_wait_s"],
                actions=t["actions"],
                tp=tp,
                fp=len(preds) - tp,
                fn=len(reference),
            )
        )
    if not rows:
        raise ValueError("Each export must contain finished images.")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manual", type=Path)
    parser.add_argument("assisted", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    gold = {Path(i["file"]).name: i for i in json.loads(args.manifest.read_text())}
    both = score(args.manual, "manual", gold) + score(args.assisted, "assisted", gold)
    names = [r["name"] for r in both]
    if len(set(names)) != len(names):
        raise ValueError("A participant saw the same image twice.")
    result = {}
    for arm in ("manual", "assisted"):
        group = [r for r in both if r["arm"] == arm]
        tp, fp, fn = [sum(r[k] for r in group) for k in ("tp", "fp", "fn")]
        result[arm] = dict(
            images=len(group),
            median_wall_seconds=median(r["seconds"] for r in group),
            median_wait_seconds=median(r["model_wait_s"] for r in group),
            median_edit_actions=median(r["actions"] for r in group),
            tp=tp,
            fp=fp,
            fn=fn,
            final_f1_iou50=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
        )
    baseline = result["manual"]["median_wall_seconds"]
    result["wall_time_saved_percent"] = (
        100 * (1 - result["assisted"]["median_wall_seconds"] / baseline)
        if baseline
        else None
    )
    text = json.dumps({"summary": result, "sessions": both}, indent=2)
    print(text)
    if args.output:
        args.output.write_text(text)


if __name__ == "__main__":
    main()
