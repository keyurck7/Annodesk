"""Score real proposals through the app API on the bundled development examples."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory


def iou(a, b):
    x, y, w, h = a
    X, Y, W, H = b
    overlap = max(0, min(x + w, X + W) - max(x, X)) * max(
        0, min(y + h, Y + H) - max(y, Y)
    )
    return overlap / (w * h + W * H - overlap)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("demo/manifest.json"))
    parser.add_argument("--output", type=Path, default=Path("studio-benchmark.json"))
    args = parser.parse_args()
    from fastapi.testclient import TestClient

    with TemporaryDirectory() as tmp:
        os.environ["ANNODESK_DATA"] = tmp
        from studio.app import app

        client = TestClient(app)

        def call(method, url, **kwargs):
            r = client.request(method, url, **kwargs)
            r.raise_for_status()
            return r.json()

        domains = {}
        rows = []
        for f in json.loads(args.manifest.read_text()):
            domain = f["domain"]
            if domain not in domains:
                pid = call("POST", "/api/projects", json={"name": domain})["id"]
                catalog = {}
                for name in f["labels"]:
                    lid = call(
                        "POST", f"/api/projects/{pid}/labels", json={"name": name}
                    )["id"]
                    catalog[lid] = name
                domains[domain] = (pid, catalog)
            pid, catalog = domains[domain]
            path = args.manifest.parent / f["file"]
            with path.open("rb") as fp:
                aid = call(
                    "POST",
                    f"/api/projects/{pid}/assets",
                    files={"file": (path.name, fp)},
                )["id"]
            output = call("POST", f"/api/assets/{aid}/assist", json={})
            remaining = list(f["boxes"])
            candidates = sorted(output["proposals"], key=lambda p: -p["score"])
            tp = 0
            for p in candidates:
                name = catalog[p["label"]]
                score, index = max(
                    (
                        (iou(p["bbox"], s["xywh"]), i)
                        for i, s in enumerate(remaining)
                        if s["category"] == name
                    ),
                    default=(0, -1),
                )
                if score >= 0.5:
                    remaining.pop(index)
                    tp += 1
            row = {
                "domain": domain,
                "file": f["file"],
                "tp": tp,
                "fp": len(candidates) - tp,
                "fn": len(remaining),
                "negative": not f["boxes"],
                "inference_seconds": output["seconds"],
                "predictions": candidates,
            }
            rows.append(row)
            print(
                path.name,
                tp,
                row["fp"],
                row["fn"],
                round(output["seconds"], 2),
                flush=True,
            )
        summary = {}
        for domain in domains:
            group = [r for r in rows if r["domain"] == domain]
            tp, fp, fn = [sum(r[k] for r in group) for k in ("tp", "fp", "fn")]
            summary[domain] = dict(
                images=len(group),
                tp=tp,
                fp=fp,
                fn=fn,
                precision=tp / (tp + fp) if tp + fp else None,
                recall=tp / (tp + fn) if tp + fn else None,
                negative_images=sum(r["negative"] for r in group),
                negative_images_flagged=sum(
                    r["negative"] and bool(r["predictions"]) for r in group
                ),
                median_seconds=median(r["inference_seconds"] for r in group),
            )
        report = {
            "iou": 0.5,
            "own_threshold": 0.30,
            "text_threshold": 0.25,
            "summary": summary,
            "images": rows,
        }
        args.output.write_text(json.dumps(report, indent=2))
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
