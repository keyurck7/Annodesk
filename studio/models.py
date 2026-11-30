"""Local box and mask inference in the coordinate system of the displayed raster."""

from functools import cached_property
from pathlib import Path
from threading import Lock
import hashlib

import numpy as np
from PIL import Image
from pycocotools import mask as masks
import torch
from torchvision.ops import batched_nms, box_convert, nms
from transformers import (
    AutoModelForZeroShotObjectDetection,
    AutoProcessor,
    Sam2Model,
    Sam2Processor,
)

from annodesk_detector.coco_train import load_run_checkpoint
from annodesk_detector.data import prepare_image
from annodesk_detector.pyramid import decode

OWL_REV = "cfd3195ba4ea9592eec887ded089f4c08eff231d"
SAM_REV = "de431c4043854a71d8101e17995dfe596bf101a5"


class LocalModels:
    def __init__(self, root):
        self.root = Path(root)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.lock = Lock()

    @property
    def loaded(self) -> bool:
        return all(name in vars(self) for name in ("detector", "owl", "sam"))

    def preload(self) -> None:
        with self.lock:
            for name in ("detector", "owl", "sam"):
                getattr(self, name)

    @cached_property
    def detector(self):
        path = self.root / "annodesk" / "best.pt"
        model, payload, recipe = load_run_checkpoint(path, self.device)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        return model, payload["categories"], recipe.size, digest

    def pretrained(self, folder, model_type, processor_type):
        path = self.root / folder
        processor = processor_type.from_pretrained(
            path, local_files_only=True, use_fast=False
        )
        model = (
            model_type.from_pretrained(
                path, local_files_only=True, use_safetensors=True
            )
            .to(self.device)
            .eval()
        )
        return processor, model

    @cached_property
    def owl(self):
        return self.pretrained(
            "owlv2", AutoModelForZeroShotObjectDetection, AutoProcessor
        )

    @cached_property
    def sam(self):
        return self.pretrained("sam2", Sam2Model, Sam2Processor)

    @torch.inference_mode()
    def propose(self, image, labels, own_threshold, text_threshold, *, native_size=None, text_size=None):
        # A label with a custom description follows the prompt route unless the project
        # explicitly supplies a set of equivalent checkpoint categories.
        model, categories, size, digest = self.detector
        names = {c["name"].casefold(): c["id"] for c in categories}
        mapped, novel = {}, []
        for label in labels:
            aliases = label.get("coco", [])
            if (
                not aliases
                and not label.get("description")
                and label["name"].casefold() in names
            ):
                aliases = [label["name"].casefold()]
            if not aliases:
                novel.append(label)
            for alias in aliases:
                key = alias.casefold()
                if key not in names:
                    raise ValueError(f"Unknown Annodesk checkpoint category: {alias}")
                if names[key] in mapped:
                    raise ValueError(
                        f"Two labels claim the same checkpoint category: {alias}"
                    )
                mapped[names[key]] = label["id"]
        proposals = []
        if mapped:
            size = native_size or size
            pixels, geometry = prepare_image(image, size)
            w, h = geometry.resized_size
            sample = {
                "id": 0,
                "shape": (w, h),
                "scale": (w / image.width, h / image.height),
            }
            rows = decode(
                model(pixels[None].to(self.device)),
                [sample],
                [c["id"] for c in categories],
                score_floor=own_threshold,
            )
            for row in rows:
                if row["category_id"] in mapped:
                    proposals.append(
                        dict(
                            label=mapped[row["category_id"]],
                            bbox=row["bbox"],
                            score=row["score"],
                            source="Annodesk",
                            revision=digest,
                        )
                    )
        if novel:
            processor, owl = self.owl
            for start in range(0, len(novel), 16):
                group = novel[start : start + 16]
                prompts = [
                    label["description"] or f"a photo of a {label['name']}"
                    for label in group
                ]
                options = (
                    {"images_kwargs": {"size": {"height": text_size, "width": text_size}}}
                    if text_size else {}
                )
                inputs = processor(
                    images=image, text=[prompts], return_tensors="pt", **options,
                ).to(self.device)
                raw = processor.post_process_grounded_object_detection(
                    owl(**inputs, interpolate_pos_encoding=bool(text_size)),
                    threshold=text_threshold,
                    target_sizes=[(image.height, image.width)],
                )[0]
                boxes = raw["boxes"].clone()
                boxes[:, 0::2].clamp_(0, image.width)
                boxes[:, 1::2].clamp_(0, image.height)
                valid = (boxes[:, 2:] > boxes[:, :2]).all(dim=1)
                b, s, c = boxes[valid], raw["scores"][valid], raw["labels"][valid]
                keep = batched_nms(b, s, c, 0.55)[:100]
                for box, score, index in zip(
                    box_convert(b[keep], "xyxy", "xywh").tolist(),
                    s[keep].tolist(),
                    c[keep].tolist(),
                ):
                    proposals.append(
                        dict(
                            label=group[index]["id"],
                            bbox=box,
                            score=score,
                            source="OWLv2",
                            revision=OWL_REV,
                        )
                    )
        return proposals

    @torch.inference_mode()
    def video_candidates(self, image, prompts):
        _, categories, size, _ = self.detector
        known = {item["name"].casefold(): item["name"] for item in categories}
        names = prompts or list(known.values())
        labels = [
            {
                "id": index,
                "name": name,
                "coco": [known[name.casefold()]] if name.casefold() in known else [],
                "description": "" if name.casefold() in known else name,
            }
            for index, name in enumerate(names)
        ]
        native_threshold = 0.32 if prompts else 0.38
        text_threshold = 0.25
        rows = sorted(
            self.propose(
                image, labels, native_threshold, text_threshold,
                native_size=min(size, 512), text_size=512,
            ),
            key=lambda row: row["score"],
            reverse=True,
        )
        rows = [row for row in rows if min(row["bbox"][2:]) > 0]
        if not prompts and rows:
            boxes = box_convert(torch.tensor([row["bbox"] for row in rows]), "xywh", "xyxy")
            kept = nms(boxes, torch.tensor([row["score"] for row in rows]), 0.78)
            rows = [rows[i] for i in kept.tolist()]
        return [
            {
                **row,
                "name": labels[row["label"]]["name"],
                "description": labels[row["label"]]["description"],
                "threshold": native_threshold if row["source"] == "Annodesk" else text_threshold,
            }
            for row in rows[:24]
        ]

    @torch.inference_mode()
    def segment(self, image, box=None, point=None):
        processor, sam = self.sam
        if box is not None:
            x, y, w, h = box
            prompts = {"input_boxes": [[[x, y, x + w, y + h]]]}
        else:
            prompts = {"input_points": [[[list(point)]]], "input_labels": [[[1]]]}
        inputs = processor(images=image, return_tensors="pt", **prompts).to(self.device)
        out = sam(**inputs, multimask_output=box is None)
        index = out.iou_scores[0, 0].argmax().item()
        mask = processor.post_process_masks(
            out.pred_masks.cpu(), inputs["original_sizes"].cpu()
        )[0][0, index]
        binary = np.asfortranarray(mask.numpy().astype(np.uint8))
        encoded = masks.encode(binary)
        if not binary.any():
            raise ValueError(
                "The prompt produced an empty mask. Try a different point or box."
            )
        return {
            "segmentation": {
                "size": encoded["size"],
                "counts": encoded["counts"].decode("ascii"),
            },
            "bbox": masks.toBbox(encoded).tolist(),
            "area": int(masks.area(encoded)),
            "mask_revision": SAM_REV,
        }, Image.fromarray(binary * 255)
