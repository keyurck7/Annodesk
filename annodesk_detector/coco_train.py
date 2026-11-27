"""Run full-dataset COCO training with restartable epoch checkpoints."""

import argparse
from collections import deque
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext, redirect_stdout
from dataclasses import asdict, dataclass
import io
import json
import math
from pathlib import Path
from time import perf_counter

import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from .coco import CocoDetection, collate, file_hash, load_index, verify_images
from .data import open_image, prepare_image
from .pyramid import PyramidDetector, decode, losses

CHECKPOINT_FORMAT = "annodesk-pyramid-v1"


@dataclass(frozen=True)
class Recipe:
    epochs: int
    size: int
    width: int
    batch: int
    lr: float
    seed: int
    validate_every: int
    p2: bool = False
    photo_augment: bool = False
    p2_channels: int = 0
    quality_recipe: bool = False
    initial_size: int = 0
    final_epochs: int = 0
    semantic_backbone: bool = False
    middle_size: int = 0
    middle_epochs: int = 0

    def training_size(self, epoch):
        if self.middle_size and self.epochs - self.final_epochs - self.middle_epochs < epoch <= self.epochs - self.final_epochs:
            return self.middle_size
        if self.initial_size and epoch <= self.epochs - self.final_epochs:
            return self.initial_size
        return self.size


class WeightAverage:
    """Maintain a float32 EMA of this GroupNorm detector after successful updates."""

    def __init__(self, model):
        self.model = deepcopy(model).eval().requires_grad_(False)
        self.averages = list(self.model.parameters())
        self.live = list(model.parameters())

    @torch.no_grad()
    def update(self, step):
        if step % 8 == 0:
            decay = min(0.9998, step / (step + 64))
            torch._foreach_lerp_(self.averages, self.live, 1 - decay**8)


def write_json(path, content):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def save_state(path, state):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def pixels_to_device(pixels, device):
    return pixels.to(device, non_blocking=True).float().div_(255)


def loader(data, pool, device, batch, training=False):
    indices = torch.randperm(len(data)).tolist() if training else range(len(data))
    chunks = (indices[offset:offset + batch] for offset in range(0, len(indices), batch))
    if pool is None:
        for chunk in chunks:
            pixels, samples = collate([data[index] for index in chunk])
            yield pixels.pin_memory() if device.type == "cuda" else pixels, samples
        return

    # Prefetch two batches without relying on multiprocessing shared memory.
    pending = deque()
    for chunk in chunks:
        pending.append([pool.submit(data.__getitem__, index) for index in chunk])
        if len(pending) < 2:
            continue
        pixels, samples = collate([future.result() for future in pending.popleft()])
        yield pixels.pin_memory() if device.type == "cuda" else pixels, samples
    for group in pending:
        pixels, samples = collate([future.result() for future in group])
        yield pixels.pin_memory() if device.type == "cuda" else pixels, samples


def coco_reference(dataset):
    ground = COCO()
    annotations = []
    images = []
    for image_id, name, width, height, boxes in dataset.rows:
        images.append({"id": image_id, "file_name": name, "width": width, "height": height})
        for x, y, w, h, category, crowd, area in boxes:
            annotations.append({
                "id": len(annotations) + 1, "image_id": image_id, "bbox": [x, y, w, h],
                "category_id": category, "iscrowd": crowd, "area": area,
            })
    ground.dataset = {"info": {}, "images": images, "annotations": annotations, "categories": dataset.categories}
    return ground


def metrics(ground, records):
    with redirect_stdout(io.StringIO()):
        ground.createIndex()
        if records:
            detected = ground.loadRes(records)
        else:
            detected = COCO()
            detected.dataset = {**ground.dataset, "annotations": []}
            detected.createIndex()
        score = COCOeval(ground, detected, "bbox")
        score.evaluate()
        score.accumulate()
        score.summarize()

    evaluation = {}
    for name, number in (
        ("AP", 0), ("AP50", 1), ("AP75", 2), ("AP_small", 3), ("AP_medium", 4),
        ("AP_large", 5), ("AR100", 8),
    ):
        value = float(score.stats[number])
        evaluation[name] = round(value, 6) if value >= 0 else None
    per_class = {}
    for position, category_id in enumerate(sorted(ground.cats)):
        precision = score.eval["precision"][:, :, position, 0, -1]
        defined = precision[precision >= 0]
        per_class[ground.cats[category_id]["name"]] = round(float(defined.mean()), 6) if defined.size else None
    return {**evaluation, "AP_by_class": per_class}


@torch.inference_mode()
def evaluate(model, validation, device, dtype, recipe, pool):
    model.eval()
    ids = [item["id"] for item in validation.categories]
    records = []
    for pixels, samples in loader(validation, pool, device, recipe.batch):
        with torch.autocast(device.type, dtype=dtype, enabled=device.type == "cuda"):
            outputs = model(pixels_to_device(pixels, device))
        records.extend(decode(outputs, samples, ids))
    return metrics(coco_reference(validation), records)


def precision(device):
    return torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16


def train(args):
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU is visible. Start a GPU node before launching full COCO training.")
    if args.size < 320 or args.size % 32:
        raise ValueError("Set --size to a multiple of 32 and at least 320")
    if min(args.epochs, args.batch, args.validate_every, args.log_every) < 1 or args.lr <= 0 or args.workers < 0:
        raise ValueError("Use positive epochs, batch, learning rate and intervals, with nonnegative workers")
    recipe = Recipe(args.epochs, args.size, args.width, args.batch, args.lr, args.seed, args.validate_every,
                    args.p2, args.photo_augment, args.p2_channels, args.quality_recipe, args.initial_size, args.final_epochs,
                    args.semantic_backbone, args.middle_size, args.middle_epochs)
    if recipe.initial_size or recipe.final_epochs:
        if not (320 <= recipe.initial_size <= recipe.size and recipe.initial_size % 32 == 0
                and 0 < recipe.final_epochs < recipe.epochs):
            raise ValueError("Progressive resizing requires a valid initial size and final epoch count")
    if recipe.middle_size or recipe.middle_epochs:
        if not (0 < recipe.initial_size <= recipe.middle_size <= recipe.size and recipe.middle_size % 32 == 0
                and 0 < recipe.middle_epochs < recipe.epochs - recipe.final_epochs and recipe.final_epochs > 0):
            raise ValueError("Intermediate resolution must fit between the initial and final stages")
    verify_images(args.data)
    hashes = {split: file_hash(args.data / f"index-{split}.json") for split in ("train2017", "val2017")}
    training = CocoDetection(args.data, "train2017", args.size, train=True, photo_augment=recipe.photo_augment)
    validation = CocoDetection(args.data, "val2017", args.size)
    if len(training) != 118287 or len(validation) != 5000:
        raise ValueError("This recipe expects the complete official train and validation splits")
    if training.categories != validation.categories:
        raise ValueError("Training and validation category mappings differ")
    device = torch.device("cuda")
    dtype = precision(device)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    model = PyramidDetector(len(training.categories), args.width, p2=recipe.p2,
                            p2_channels=recipe.p2_channels, quality_recipe=recipe.quality_recipe,
                            semantic_backbone=recipe.semantic_backbone).to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0001, fused=True)
    ema = WeightAverage(model) if recipe.quality_recipe else None
    num_steps = math.ceil(len(training) / args.batch)
    warmup = min(1000, num_steps)
    total_steps = num_steps * args.epochs

    def rate(step):
        if step < warmup:
            return 0.05 + 0.95 * step / warmup
        phase = min(1.0, (step - warmup) / max(1, total_steps - warmup))
        return 0.05 + 0.95 * (1 + math.cos(math.pi * phase)) / 2

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, rate)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)

    args.output.mkdir(parents=True, exist_ok=True)
    last = args.output / "last.pt"
    first_epoch, best, history = 1, -1.0, []
    identity = {
        "format": CHECKPOINT_FORMAT, "recipe": asdict(recipe), "dataset_sha256": hashes,
        "categories": training.categories, "initialization": "random",
    }
    if args.resume:
        payload = torch.load(last, map_location=device, weights_only=True)
        if "recipe" in payload:
            payload["recipe"] = asdict(Recipe(**payload["recipe"]))
        if any(payload.get(key) != value for key, value in identity.items()):
            raise ValueError("The saved recipe or dataset differs. Use the same arguments and indexes to resume.")
        model.load_state_dict(payload["model"])
        optimizer.load_state_dict(payload["optimizer"])
        scheduler.load_state_dict(payload["scheduler"])
        scaler.load_state_dict(payload["scaler"])
        if ema is not None:
            ema.model.load_state_dict(payload["ema"])
        first_epoch, best, history = payload["epoch"] + 1, payload["best_AP"], payload["history"]
        del payload
    elif last.exists() or (args.output / "best.pt").exists():
        raise ValueError("Use --resume for an existing run or choose a new output directory")

    print(json.dumps({
        "device": torch.cuda.get_device_name(device), "precision": str(dtype), "torch": str(torch.__version__),
        "parameters": sum(p.numel() for p in model.parameters()), "train_images": len(training),
        "val_images": len(validation), "steps_per_epoch": num_steps, **identity,
    }), flush=True)
    threads = ThreadPoolExecutor(max_workers=args.workers) if args.workers else nullcontext()
    with threads as pool:
        for epoch in range(first_epoch, args.epochs + 1):
            # Recreate the epoch order and per-image augmentations after a restart.
            torch.manual_seed(args.seed + epoch)
            training.augmentation_seed = args.seed + epoch
            training.size = recipe.training_size(epoch)
            model.train()
            started = perf_counter()
            running = torch.zeros(3, device=device)
            torch.cuda.reset_peak_memory_stats()
            for step, (pixels, samples) in enumerate(loader(training, pool, device, args.batch, training=True), 1):
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=dtype):
                    outputs = model(pixels_to_device(pixels, device).contiguous(memory_format=torch.channels_last))
                components = losses(outputs, samples, quality_recipe=recipe.quality_recipe)
                total = components.sum()
                scaler.scale(total).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0, error_if_nonfinite=dtype == torch.bfloat16)
                current_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= current_scale:
                    scheduler.step()
                    if ema is not None:
                        ema.update(scheduler.last_epoch)
                running += components.detach()
                if step == 1 or step % args.log_every == 0 or step == num_steps:
                    mean = (running / step).tolist()
                    if not all(math.isfinite(value) for value in mean):
                        raise FloatingPointError(f"Non-finite loss at epoch {epoch}, step {step}")
                    seconds = perf_counter() - started
                    print(json.dumps({
                        "epoch": epoch, "size": training.size, "step": step, "steps": num_steps, "loss": mean,
                        "images_per_second": round(min(step * args.batch, len(training)) / seconds, 1),
                        "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 2),
                    }), flush=True)

            summary = {"epoch": epoch, "seconds_train": round(perf_counter() - started, 2),
                       "loss": (running / num_steps).tolist(), "lr": scheduler.get_last_lr()[0]}
            if epoch % args.validate_every == 0 or epoch == args.epochs or (recipe.quality_recipe and epoch == 1):
                inference_model = ema.model if ema is not None else model
                result = evaluate(inference_model, validation, device, dtype, recipe, pool)
                summary["validation"] = result
                if result["AP"] > best:
                    best = result["AP"]
                    save_state(args.output / "best.pt", {
                        **identity, "epoch": epoch, "model": inference_model.state_dict(), "validation": result,
                    })
            history.append(summary)
            save_state(last, {
                **identity, "epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "best_AP": best,
                "history": history, **({"ema": ema.model.state_dict()} if ema is not None else {}),
            })
            write_json(args.output / "history.json", history)
            print(json.dumps(summary), flush=True)
    print(f"Full training run complete. Best validation AP: {best:.4f}", flush=True)


def verify(args):
    # Forward and backward against real annotations; deliberately no optimizer step.
    torch.set_num_threads(4)
    document = load_index(args.data, "val2017")
    dataset = CocoDetection(args.data, "val2017", 192)
    # Use the training reader to prepare boxes from validation images only for this diagnostic.
    dataset.train = True
    torch.manual_seed(27)
    indices = [index for index, row in enumerate(document["images"]) if any(not box[5] for box in row[-1])][:4]
    pixels, samples = collate([dataset[index] for index in indices])
    model = PyramidDetector(len(dataset.categories), args.width)
    outputs = model(pixels.float().div_(255))
    components = losses(outputs, samples)
    assert torch.isfinite(components).all() and components[1] > 0
    components.sum().backward()
    assert model.entry[0][0].weight.grad.abs().sum() > 0
    samples = [{**sample, "scale": (1.0, 1.0)} for sample in samples]
    detections = decode(outputs, samples, [item["id"] for item in dataset.categories])
    print(json.dumps({
        "real_images": len(indices), "parameters": sum(p.numel() for p in model.parameters()),
        "loss": components.detach().tolist(), "predictions": len(detections),
        "optimizer_steps": 0,
    }), flush=True)


def load_run_checkpoint(path, device):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("format") != CHECKPOINT_FORMAT:
        raise ValueError("Unsupported COCO detector checkpoint")
    recipe = Recipe(**payload["recipe"])
    model = PyramidDetector(len(payload["categories"]), recipe.width, p2=recipe.p2,
                            p2_channels=recipe.p2_channels, quality_recipe=recipe.quality_recipe, semantic_backbone=recipe.semantic_backbone)
    model.load_state_dict(payload.get("ema", payload["model"]))
    return model.to(device).eval(), payload, recipe


def evaluate_checkpoint(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, payload, recipe = load_run_checkpoint(args.checkpoint, device)
    validation = CocoDetection(args.data, "val2017", recipe.size)
    if validation.categories != payload["categories"]:
        raise ValueError("Validation category IDs differ from the saved checkpoint")
    threads = ThreadPoolExecutor(max_workers=args.workers) if args.workers else nullcontext()
    with threads as pool:
        result = {
            "epoch": payload["epoch"],
            "checkpoint_sha256": file_hash(args.checkpoint),
            "validation_index_sha256": file_hash(args.data / "index-val2017.json"),
            **evaluate(model, validation, device, precision(device), recipe, pool),
        }
    if args.output:
        write_json(args.output, result)
    print(json.dumps(result, indent=2))


@torch.inference_mode()
def predict(args):
    if not 0 < args.threshold <= 1:
        raise ValueError("Use a score threshold in (0, 1]")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, payload, recipe = load_run_checkpoint(args.checkpoint, device)
    if args.image.is_dir():
        images = sorted(path for path in args.image.iterdir()
                        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
    else:
        images = [args.image]
    if not images:
        raise ValueError("No image inputs were found")
    categories = {item["id"]: item["name"] for item in payload["categories"]}
    results = []
    for path in images:
        photo = open_image(path)
        pixels, transform = prepare_image(photo, recipe.size)
        width, height = transform.original_size
        scaled_w, scaled_h = transform.resized_size
        sample = {"id": 0, "shape": (scaled_w, scaled_h), "scale": (scaled_w / width, scaled_h / height)}
        outputs = model(pixels.unsqueeze(0).to(device))
        records = decode(outputs, [sample], list(categories), score_floor=args.threshold)
        boxes = [
            {"category": categories[row["category_id"]], "score": row["score"], "bbox": row["bbox"]}
            for row in records
        ]
        results.append({"image": path.name, "size": [width, height], "boxes": boxes})
    result = {
        "coordinate_format": "absolute pixel xywh", "checkpoint_epoch": payload["epoch"],
        "checkpoint_sha256": file_hash(args.checkpoint), "images": results,
    }
    if args.output:
        write_json(args.output, result)
    else:
        print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    fit = commands.add_parser("train")
    fit.add_argument("data", type=Path)
    fit.add_argument("output", type=Path)
    fit.add_argument("--semantic-backbone", action="store_true", help="Increase deep-stage capacity relative to early stages")
    fit.add_argument("--middle-size", type=int, default=0)
    fit.add_argument("--middle-epochs", type=int, default=0)
    fit.add_argument("--quality-recipe", action="store_true",
                     help="Deeper context backbone, localization-quality scores, weighted box loss and EMA")
    fit.add_argument("--initial-size", type=int, default=0, help="First-stage resolution for progressive training")
    fit.add_argument("--final-epochs", type=int, default=0, help="Last epochs trained at evaluation resolution")
    fit.add_argument("--epochs", type=int, default=36)
    fit.add_argument("--photo-augment", action="store_true", help="Add mild camera degradations to training images")
    fit.add_argument("--batch", type=int, default=16)
    fit.add_argument("--size", type=int, default=640)
    fit.add_argument("--width", type=int, default=48)
    fit.add_argument("--p2-channels", type=int, default=0, help="Compact fine head width, zero shares the coarse heads")
    fit.add_argument("--p2", action="store_true", help="Add a stride-four head for small objects")
    fit.add_argument("--workers", type=int, default=8, help="Image-loading threads; set 0 for serial loading")
    fit.add_argument("--lr", type=float, default=0.0003)
    fit.add_argument("--seed", type=int, default=27)
    fit.add_argument("--validate-every", type=int, default=2)
    fit.add_argument("--log-every", type=int, default=100)
    fit.add_argument("--resume", action="store_true")
    fit.set_defaults(action=train)
    check = commands.add_parser("verify")
    check.add_argument("data", type=Path)
    check.add_argument("--width", type=int, default=48)
    check.set_defaults(action=verify)
    score = commands.add_parser("evaluate")
    score.add_argument("data", type=Path)
    score.add_argument("checkpoint", type=Path)
    score.add_argument("--output", type=Path)
    score.add_argument("--workers", type=int, default=4)
    score.set_defaults(action=evaluate_checkpoint)
    use = commands.add_parser("predict")
    use.add_argument("checkpoint", type=Path)
    use.add_argument("image", type=Path)
    use.add_argument("--threshold", type=float, default=0.25)
    use.add_argument("--output", type=Path)
    use.set_defaults(action=predict)
    args = parser.parse_args()
    args.action(args)


if __name__ == "__main__":
    main()
