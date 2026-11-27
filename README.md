# Annodesk

Annodesk is an image annotation workbench in development. It is designed to turn a project’s label vocabulary into editable bounding-box proposals using vision models that run on the project’s own hardware.

## First milestone

1. Create a project and define its object classes.
2. Upload images and annotate boxes in an original browser editor.
3. Generate draft boxes with a locally run open-vocabulary detector.
4. Review the proposed boxes and explicitly mark images with no target objects.
5. Reopen saved work and export the reviewed dataset in COCO format.

## Benchmark

Use the same editor to compare manual labeling, raw Annodesk detector suggestions with ordinary review, and suggestions with a quality-prioritized review queue. Evaluate on everyday scenes and wildlife camera traps. Record detector AP, final annotation quality, active review time, and inference cost. Keep benchmark splits, class mappings, model revisions, and configuration reproducible.

The labeling engine is a locally trained Annodesk detector with randomly initialized weights. The workbench will use its predictions as editable proposals.

## Research references

- [Karim et al., Transforming Data Annotation with AI Agents](https://doi.org/10.3390/fi17080353)
- [COCO detection evaluation](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py)

## Full COCO training on Data Lab

Annodesk's first large training run uses the complete [COCO 2017 detection dataset](https://cocodataset.org/#download). The human-labeled data covers 80 everyday object categories. The verified indexes contain 118,287 training images and 849,947 valid individual training boxes, plus all 5,000 validation images. Crowd labels keep their official semantics. Validation images are scored and do not update weights.

The new Annodesk model starts with fresh weights. It uses an original convolutional backbone with a five-scale feature pyramid, center sampling, focal classification loss, centerness, and generalized IoU box loss. The dense prediction method draws on [FCOS](https://arxiv.org/abs/1904.01355). The previous compact detector and its checkpoints remain usable through the pilot CLI.

### Launch

Open a terminal on a Data Lab CUDA node such as an A6000. Run from a checkout on persistent storage with at least 24 GB free. Downloading the data takes about 20.4 GB, and the loader reads directly from the verified ZIP archives so the images need no separate extraction. The download command resumes partial transfers and verifies archive checksums. If a completed archive fails checksum verification, move it aside before retrying. Keep model checkpoints and the checkout on the same persistent storage.

```bash
git clone https://github.com/keyurck7/Annodesk.git
cd Annodesk
python -m pip install ijson==3.4.0.post0 pycocotools==2.0.11 'Pillow>=11,<14'
python -c "import torch, torchvision; assert torch.cuda.is_available(); print(torch.__version__, torchvision.__version__, torch.cuda.get_device_name())"
bash scripts/run_coco_gpu.sh data/coco2017 runs/coco2017-scratch
```

The CUDA preflight expects a working, compatible PyTorch and TorchVision pair. The dependencies tested on CPU are PyTorch 2.8.0 and TorchVision 0.23.0. Use the GPU image's compatible pair when available. You can download and index the same data on a CPU node first with `bash scripts/fetch_coco2017.sh data/coco2017`.

The default large training recipe covers all 118,287 images for 36 epochs at 640 px with batch size 16. Image loading uses threads and prefetching, so it works on Data Lab containers with small shared-memory mounts. It logs images per second, peak GPU memory and loss from the main run. Estimate training hours from sustained images per second as `118287 × 36 ÷ images_per_second ÷ 3600`, with additional time for validation. On a smaller card, lower the batch size before the first run using `--batch 8`. Resume with the same training settings.

```bash
bash scripts/run_coco_gpu.sh data/coco2017 runs/coco2017-scratch --resume
```

`last.pt` saves the model, optimizer, scheduler, precision state and recipe at the end of each epoch. `best.pt` keeps the checkpoint with the highest validation AP. `history.json` and `train.log` record loss and validation metrics. The evaluator reports COCO box AP, AP50, AP75, size-specific AP and per-class AP.

```bash
python -m annodesk_detector.coco_train evaluate data/coco2017 runs/coco2017-scratch/best.pt
python -m annodesk_detector.coco_train predict runs/coco2017-scratch/best.pt /path/to/images --output predictions.json
```

The dataset index, validation archive, training archive's image directory, and an end-to-end CPU forward/backward check using real images were verified. The full CUDA job and its accuracy are pending. The 80-category model covers the fixed COCO vocabulary. A cross-domain accuracy claim requires separately labeled held-out data.

## Compact detector pilot

The detector uses an Annodesk convolutional backbone, a three-scale feature pyramid and two heads for object centers and box geometry. Every trainable parameter starts from its initializer. The center heatmap approach is inspired by [Objects as Points](https://arxiv.org/abs/1904.07850).

The pilot recognizes foxes, birds and rodents. The model takes its category list from the training manifest. A new category list requires suitable labeled training data and a newly trained checkpoint. The same training code can consume images from other domains through the manifest format below.

### Quick start

Use Python 3.11 or 3.12. For a CPU-only environment, install the matched CPU wheels first using the PyTorch CPU index. For a GPU environment, select the matching PyTorch and TorchVision CUDA wheels for your driver before installing the requirements.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/prepare_wildlife.py data/wildlife
python -m annodesk_detector.cli train data/wildlife/manifest.json runs/wildlife-pilot --epochs 24 --size 192 --width 16 --batch 8
python -m annodesk_detector.cli evaluate data/wildlife/manifest.json runs/wildlife-pilot/model.pt --output runs/wildlife-pilot/test.json
python -m annodesk_detector.cli predict runs/wildlife-pilot/model.pt data/wildlife/images --output runs/wildlife-pilot/predictions.json
```

The default device is CUDA when available and CPU otherwise. Use `--device cuda` to require a GPU. Training saves the validation-best checkpoint and epoch metrics. Evaluation reports COCO box AP, AP50, AP75, average recall and per-class support, including confirmed-empty images when scoring false detections. Batch inference loads one checkpoint and produces editable scored boxes in original image pixels with checkpoint provenance. Choose a fresh output directory for each training run.

### Training data contract

The manifest lists ordered class names and image rows. Each row has a unique ID, a path relative to the manifest, a split and a source group such as a camera or capture session. Coordinates use pixel corners `[x_min, y_min, x_max, y_max]` on the EXIF-normalized image. Use `boxes: []` for a verified negative. Group membership and duplicate hashes, when present, are checked across splits.

```json
{
  "classes": ["bird"],
  "images": [
    {
      "id": "one",
      "path": "images/one.jpg",
      "group": "camera-01",
      "split": "train",
      "size": [640, 480],
      "boxes": [{"class": "bird", "bbox": [110, 105, 235, 280]}]
    }
  ]
}
```

The included preparation script uses the [Channel Islands Camera Traps 1.0 dataset](https://lila.science/datasets/channel-islands-camera-traps/) from The Nature Conservancy. It balances the pilot by category and confirmed-empty status, keeps cameras disjoint between training, validation and test, and limits each sequence to one frame. Dataset images and weights are excluded from the repository. Increase `--counts` with three per-category values for training, validation and test to prepare a larger experiment. Keep that experiment’s test split frozen when selecting training settings.

### Current build status

The detector, trainer, batch inference and evaluator are implemented. The web annotation editor and a timed annotation study are separate milestones. The balanced wildlife pilot exercises the pipeline and provides a first within-domain measurement. Validation across a second domain requires its own labeled train and test data.

### Verified CPU runs

Both 99,719-parameter checkpoints were trained with random initialization and selected by validation AP. Each run used 64 training, 24 validation and 24 held-out images.

| Dataset | Input | Test AP .50:.95 | Test AP50 |
| --- | ---: | ---: | ---: |
| Channel Islands Camera Traps | 192 px | 0.01% | 0.03% |
| Generated geometric shapes | 128 px | 51.80% | 98.35% |

The wildlife checkpoint is an engineering pilot with very weak accuracy on unseen cameras. The shapes run verifies learning and localization on a separate artificial dataset. Its numbers describe that fixture. The pilot metrics do not establish deployment readiness or annotation time savings.

To reproduce the learning check, generate the artificial data and run the same trainer and evaluator.

```bash
python scripts/prepare_smoke.py data/smoke
python -m annodesk_detector.cli train data/smoke/manifest.json runs/smoke --epochs 28 --size 128 --width 16 --batch 8
python -m annodesk_detector.cli evaluate data/smoke/manifest.json runs/smoke/model.pt
```
