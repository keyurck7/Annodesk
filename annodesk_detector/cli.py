"""Train, evaluate, and run the Annodesk detector."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch
from torch.utils.data import DataLoader

from .data import ImageDataset, build_targets, collate, load_manifest, open_image, prepare_image
from .detection import decode, detection_loss
from .metrics import collect_predictions, detection_metrics
from .model import Detector


def resolve_device(requested):
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested and is unavailable")
    return torch.device(requested)


def validate_options(args):
    if args.threads < 1:
        raise ValueError("threads must be positive")
    torch.set_num_threads(args.threads)
    if getattr(args, "workers", 0) < 0 or getattr(args, "batch", 1) < 1:
        raise ValueError("workers must be nonnegative and batch must be positive")


def make_loader(dataset, args, device, generator=None):
    return DataLoader(
        dataset, batch_size=args.batch, shuffle=generator is not None,
        generator=generator, num_workers=args.workers, collate_fn=collate,
        pin_memory=device.type == "cuda", persistent_workers=args.workers > 0,
    )


def load_checkpoint(path, device):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("version") != 1:
        raise ValueError("Unsupported Annodesk checkpoint format")
    model = Detector(len(payload["classes"]), payload["width"])
    model.load_state_dict(payload["model"])
    return model.to(device).eval(), payload


def save_checkpoint(directory, name, payload):
    destination = directory / name
    temp = directory / f".{name}.tmp"
    torch.save(payload, temp)
    temp.replace(destination)


def train(args):
    if args.size < 64 or args.size % 16 or args.epochs < 1 or args.lr <= 0:
        raise ValueError("size must be a multiple of 16 and at least 64, with positive epochs and learning rate")
    device = resolve_device(args.device)
    classes, rows = load_manifest(args.manifest)
    uncovered = set(classes) - {
        item["class"] for row in rows if row["split"] == "train" for item in row["boxes"]
    }
    if uncovered:
        raise ValueError("Training boxes are missing for: " + ", ".join(sorted(uncovered)))
    torch.manual_seed(args.seed)
    train_data = ImageDataset(args.manifest, classes, rows, "train", args.size, augment=True)
    val_data = ImageDataset(args.manifest, classes, rows, "val", args.size)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = make_loader(train_data, args, device, generator)
    val_loader = make_loader(val_data, args, device)

    model = Detector(len(classes), args.width).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr / 10)
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "model.pt").exists():
        raise ValueError("Choose a new output directory for a fresh training run")

    manifest_digest = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    history = []
    best_ap = -1.0
    print(json.dumps({
        "device": str(device), "weights": "random", "classes": classes,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "splits": dict(Counter(row["split"] for row in rows)), "manifest_sha256": manifest_digest,
    }), flush=True)
    for epoch in range(1, args.epochs + 1):
        start = perf_counter()
        model.train()
        loss_totals = torch.zeros(2, device=device)
        for images, boxes, labels, _, _ in train_loader:
            targets = build_targets(boxes, labels, len(classes), args.size)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                outputs = model(images.to(device, non_blocking=True))
            cls, reg = detection_loss(outputs, targets)
            loss = cls + 2.0 * reg
            if not loss.isfinite():
                raise RuntimeError(f"Non-finite detection loss at epoch {epoch}")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            scaler.step(optimizer)
            scaler.update()
            loss_totals += torch.stack((cls.detach(), reg.detach()))

        scheduler.step()
        cls_mean, reg_mean = (loss_totals / len(train_loader)).cpu().tolist()
        val_predictions = collect_predictions(model, val_loader, device)
        val = detection_metrics(classes, val_data.rows, val_predictions)
        update = {
            "epoch": epoch, "classification_loss": round(cls_mean, 6),
            "box_loss": round(reg_mean, 6), "val_AP": val["AP"], "val_AP50": val["AP50"],
            "seconds": round(perf_counter() - start, 2),
        }
        history.append(update)
        print(json.dumps(update), flush=True)
        if val["AP"] > best_ap:
            best_ap = val["AP"]
            save_checkpoint(args.output, "model.pt", {
                "version": 1, "model": model.state_dict(), "classes": classes,
                "size": args.size, "width": args.width, "best_epoch": epoch,
                "manifest_sha256": manifest_digest, "seed": args.seed,
                "initialization": "random",
            })
    report = {
        "version": 1, "torch": str(torch.__version__), "device": str(device), "history": history,
        "configuration": {key: getattr(args, key) for key in ("epochs", "batch", "size", "width", "seed", "lr")},
    }
    (args.output / "training.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def evaluate(args):
    device = resolve_device(args.device)
    model, checkpoint = load_checkpoint(args.checkpoint, device)
    classes, rows = load_manifest(args.manifest)
    if classes != checkpoint["classes"]:
        raise ValueError("Evaluation classes and their ordering must match the checkpoint")
    dataset = ImageDataset(args.manifest, classes, rows, args.split, checkpoint["size"])
    predictions = collect_predictions(model, make_loader(dataset, args, device), device)
    results = detection_metrics(classes, dataset.rows, predictions)
    result = {
        "split": args.split, "checkpoint_epoch": checkpoint["best_epoch"],
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        **results,
    }
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


@torch.inference_mode()
def predict(args):
    if not 0 < args.threshold <= 1:
        raise ValueError("threshold must be in (0, 1]")
    device = resolve_device(args.device)
    model, checkpoint = load_checkpoint(args.checkpoint, device)
    if args.image.is_dir():
        files = sorted(
            path for path in args.image.iterdir()
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
        )
        if not files:
            raise ValueError("No supported images in the given directory")
    else:
        files = [args.image]

    images = []
    for path in files:
        start = perf_counter()
        image = open_image(path)
        pixels, transform = prepare_image(image, checkpoint["size"])
        predictions = decode(
            model(pixels.unsqueeze(0).to(device)), [transform], score_floor=args.threshold,
        )[0]
        for item in predictions:
            item["category"] = checkpoint["classes"][item.pop("label")]
        images.append({
            "image": path.name, "size": list(image.size), "boxes": predictions,
            "elapsed_ms": round((perf_counter() - start) * 1000),
        })
    result = {
        "coordinate_format": "absolute pixel xyxy", "checkpoint_epoch": checkpoint["best_epoch"],
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "score_threshold": args.threshold, "images": images,
    }
    contents = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.write_text(contents, encoding="utf-8")
    else:
        print(contents, end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    fit = commands.add_parser("train")
    fit.add_argument("manifest", type=Path)
    fit.add_argument("output", type=Path)
    fit.add_argument("--epochs", type=int, default=30)
    fit.add_argument("--seed", type=int, default=27)
    fit.add_argument("--size", type=int, default=320)
    fit.add_argument("--width", type=int, default=24)
    fit.add_argument("--lr", type=float, default=0.001)
    fit.set_defaults(action=train)
    check = commands.add_parser("evaluate")
    check.add_argument("manifest", type=Path)
    check.add_argument("checkpoint", type=Path)
    check.add_argument("--split", choices=("val", "test"), default="test")
    check.add_argument("--output", type=Path)
    check.set_defaults(action=evaluate)
    use = commands.add_parser("predict")
    use.add_argument("checkpoint", type=Path)
    use.add_argument("image", type=Path, help="One image or a directory of images")
    use.add_argument("--output", type=Path)
    use.add_argument("--threshold", type=float, default=0.25)
    use.set_defaults(action=predict)
    for command in (fit, check, use):
        command.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
        command.add_argument("--threads", type=int, default=4)
        if command != use:
            command.add_argument("--batch", type=int, default=8)
            command.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    validate_options(args)
    args.action(args)


if __name__ == "__main__":
    main()
