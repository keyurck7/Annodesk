# Annodesk COCO quality run

The 27 November 2026 run uses the original Annodesk detector with random initialization. The model has 21,646,464 trainable parameters. It trains on all 118,287 COCO 2017 training images across 80 categories. Each scheduled validation uses all 5,000 validation images at 768 pixels.

| Epochs | Training resolution | Purpose |
| --- | ---: | --- |
| 1–48 | 512 | Learn class and shape features across the complete dataset |
| 49–112 | 640 | Train on finer spatial detail across 64 complete passes |
| 113–144 | 768 | Refine boxes at the resolution used for evaluation |

The deep backbone combines broad spatial context with the stride-four through stride-128 feature pyramid. The quality branch uses the overlap of each predicted box with the corresponding ground-truth box as a training target. The regression component uses twice the original loss weight. Horizontal flips, geometric scale jitter, crops and occasional brightness, JPEG or blur transforms augment the original images. The seed is 27, the batch size is 48 and the optimizer is AdamW with a base learning rate of 0.00045, warmup and cosine decay. An exponential moving average of the weights supplies the model for validation. See the [GFL paper](https://arxiv.org/abs/2006.04388) for background on scoring localization quality and [Rethinking ImageNet Pre-training](https://arxiv.org/abs/1811.08883) for scratch-training schedules.

## Reproduce or resume

In the Data Lab checkout, the pinned training code is commit `80f154d2585638203696288d7e3c66e46e9dda76`. The following command reproduces the launch. Add `--resume` at the end after a server interruption when the output directory contains `last.pt`.

```bash
cd ~/vault/Annodesk-quality
ANNODESK_PYTHON=../Annodesk-Coco/.venv/bin/python OMP_NUM_THREADS=4 \
  bash scripts/run_quality_coco.sh ../Annodesk-Coco/data/coco2017 runs/coco-quality 144 64 32
```

The live job uses the workflow in the background. `runs/coco-quality/train.log` holds batch and epoch progress. `history.json`, `last.pt` and the best validation checkpoint `best.pt` appear as their respective checkpoints are reached. The last checkpoint includes optimizer, learning rate, EMA and scaler state. The first validation is after epoch 1, then validation runs every fourth epoch and at the end. A server interruption can require replaying the current epoch.

After successful training, the launcher runs the selected checkpoint against the same 5,000 images in each of four conditions: original, darkened, blurred and JPEG-compressed. `runs/coco-quality/robustness/metrics.json` records COCO box AP, AP by class and object size, recall, and precision and whole-image completeness at fixed score thresholds with class-correct IoU of at least 0.75. Results on external image sources and the timed human annotation study require separate evaluation.

## Measured compute

On Madrid's NVIDIA H200 NVL with bf16, each stage passed a 32-step disposable optimizer check on real COCO training batches. The median difficulty of future batches and server load can change elapsed time. The 14 repository tests passed.

| Resolution | Warm images/s | Estimated training minutes per epoch | Peak allocated GiB |
| --- | ---: | ---: | ---: |
| 512 | 208.1 | 9.5 | 17.00 |
| 640 | 160.6 | 12.3 | 26.41 |
| 768 | 122.0 | 16.2 | 37.82 |

Multiplying by the scheduled epoch counts gives 29.36 training hours. At 15 credits/hour this is approximately 440 credits before validation, setup, interruptions or idle server time. The balance displayed before starting the server was 552.8 credits. These are preflight estimates.
