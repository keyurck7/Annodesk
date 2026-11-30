"""Exercise the running CPU studio and add one test project."""

import argparse
import io
import json
from pathlib import Path
from uuid import uuid4
from zipfile import ZipFile

import httpx
from PIL import Image
from pycocotools import mask as masks

from studio.container import CHECKPOINT_SHA256


def exercise(client: httpx.Client) -> int:
    def send(method, path, **kwargs):
        response = client.request(method, path, **kwargs)
        response.raise_for_status()
        return response

    health = send("GET", "/healthz").json()
    assert health == {"status": "ready", "models_loaded": True, "device": "cpu"}, health
    assert "Annodesk" in send("GET", "/").text

    pid = send("POST", "/api/projects", json={"name": f"Smoke {uuid4().hex[:8]}"}).json()["id"]
    project = f"/api/projects/{pid}"
    fox = send("POST", f"{project}/labels", json={"name": "fox"}).json()["id"]
    bird = send("POST", f"{project}/labels", json={"name": "bird"}).json()["id"]

    photo = Path("demo/images/f499be62-69e9-4951-b9da-8d261e822dca.jpg")
    with photo.open("rb") as stream:
        aid = send("POST", f"{project}/assets", files={"file": (photo.name, stream)}).json()["id"]
    asset = f"/api/assets/{aid}"

    first = send("POST", f"{asset}/batch-assist", json={}).json()
    assert first == {"state": "suggested", "processed": True}, first
    again = send("POST", f"{asset}/batch-assist", json={}).json()
    assert again == {"state": "suggested", "processed": False}, again
    draft = send("GET", f"{project}/export", params={"include_suggestions": True})
    with ZipFile(io.BytesIO(draft.content)) as archive:
        audit = json.loads(archive.read("provenance.json"))
        assert audit["images"][0]["state"] == "suggested"
    row = send("GET", asset).json()
    proposals = row["annotations"]
    assert any(
        p["source"] == "Annodesk" and p["label"] == bird and p["revision"] == CHECKPOINT_SHA256
        for p in proposals
    ), proposals
    proposal = max(
        (p for p in proposals if p["source"] == "OWLv2" and p["label"] == fox),
        key=lambda p: p["score"],
    )
    result = send("POST", f"{asset}/segment", json={"box": proposal["bbox"]}).json()
    assert result["area"] > 0
    review = {
        "state": "done",
        "revision": row["revision"],
        "annotations": [
            {
                "label": fox,
                "bbox": result["bbox"],
                "origin": proposal["origin"],
                "mask": result["mask"],
            }
        ],
    }
    send("PUT", asset, json=review)
    assert client.put(asset, json=review).status_code == 409
    bundle = send("GET", f"{project}/export")
    with ZipFile(io.BytesIO(bundle.content)) as archive:
        assert archive.testzip() is None
        coco = json.loads(archive.read("annotations.json"))
        (annotated,) = coco["annotations"]
        (image,) = coco["images"]
        assert annotated["category_id"] == fox
        assert int(masks.area(annotated["segmentation"])) == annotated["area"]
        with Image.open(io.BytesIO(archive.read(image["file_name"]))) as pixels:
            assert pixels.size == (image["width"], image["height"])
    scene = Path("demo/images/eca82af1-621c-48d5-97e3-856c8677a547.jpg")
    with Image.open(scene) as image:
        image.thumbnail((1280, 1280))
        frame = io.BytesIO()
        image.convert("RGB").save(frame, format="JPEG", quality=90)
    files = {"file": ("frame.jpg", frame.getvalue(), "image/jpeg")}
    video = send(
        "POST", "/api/video/detect", files=files,
        data={"clip": uuid4().hex, "video": "smoke.webm", "time_s": 1.25},
    ).json()
    assert any(item["name"] == "bird" and item["source"] == "Annodesk"
               for item in video["detections"]), video["detections"]
    draft_route = f"{project}/video-samples"
    form = {"ticket": video["ticket"]}
    saved = send("POST", draft_route, files=files, data=form).json()
    assert saved["saved"] and saved["state"] == "suggested"
    assert send("POST", draft_route, files=files, data=form).json() == {
        "id": saved["id"], "saved": False,
    }
    assert client.post(draft_route, files=files, data={
        "ticket": video["ticket"] + "x",
    }).status_code == 422
    sample = send("GET", f"/api/assets/{saved['id']}").json()
    assert sample["media"]["video"] == "smoke.webm" and sample["media"]["time_s"] == 1.25
    return pid


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    with httpx.Client(base_url=args.url, timeout=120, trust_env=False) as client:
        pid = exercise(client)
    print(f"Project {pid} passed CPU readiness, both detectors, mask, review, COCO ZIP and video drafts.")


if __name__ == "__main__":
    main()
