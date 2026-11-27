# Annodesk detector V2 readiness review

The next full run should train the Annodesk detector from random initialization on all 118,287 COCO 2017 training images. Its intended use is to propose editable boxes on the supported categories. The full V2 run is pending. The measurements below come from the V1 checkpoint, full annotation indexes and disposable GPU tests.

## What changed the design

At 640 pixels, 39 of the 849,947 non-crowd training boxes fall below the one-pixel cutoff or outside the visible image after clipping. The remaining 849,908 were evaluated using V1's center sampling, scale ranges, valid-image bounds and smallest-area conflict resolution. The “small” group in this audit uses original COCO annotation area below 1,024 pixels squared. Counts refer to a clean resize. Random crops and jitter change the exact points seen in individual epochs.

| Clean training geometry | Unassigned instances | Unassigned small instances | Previously assigned instances lost |
| --- | ---: | ---: | ---: |
| V1, finest stride 8 | 24,189 | 20,494 | — |
| Add stride 4, split the ranges at 32 | 7,221 | 3,738 | 1,095 |
| Add stride 4 up to distance 16 and preserve all V1 ranges | 8,372 | 4,677 | 0 |
| Add stride 4 up to distance 32 and preserve all V1 ranges | **6,428** | **2,811** | **0** |

The scale range is the maximum distance from a candidate point to a box edge in resized pixels. With the selected layout, 17,761 additional instances can provide training signals. The same rules recover 783 validation instances in a geometry-only check. Small objects account for 45.9% of positive training locations with the new layout and 28.7% with V1. This is a reason to track medium and large objects throughout training. Most small objects already received at least one V1 target, so improved assignment alone leaves recognition, box placement and ranking open.

The training and validation indexes have disjoint image IDs and filenames. They span 80 classes. Training instances range from 257,252 people to 198 hair driers and 225 toasters. Counts alone do not establish the cause of a weak class. Check per-class precision, recall and number of examples before adjusting sampling. Preserve crowd and partial-label semantics. Independent image sources also need exact and near-duplicate checks and a split by camera, sequence or acquisition site.

## V1 stress test

Each row used the same 5,000 images, original boxes, saved V1 weights, and the official COCO box evaluator. The three transformed conditions are deterministic Annodesk tests applied to the original RGB image before resizing. They are a limited simulation of camera degradation. The clean replay used a different batch order from training validation. Its overall AP agrees to two decimals, and small-object AP differs by 0.02 points. Precision and recall are pooled over classes and require a correct class with IoU of at least 0.75.

| Input condition | COCO box AP | Small AP | Precision at score 0.70 | Recall at score 0.70 |
| --- | ---: | ---: | ---: | ---: |
| Original | 23.55 | 11.22 | 91.27% | 9.84% |
| Brightness multiplied by 0.45 | 22.65 | 10.47 | 91.54% | 9.11% |
| Gaussian blur, radius 1.5 | 20.55 | 8.52 | 91.19% | 8.26% |
| JPEG quality 20 | 19.33 | 8.49 | 90.05% | 7.30% |

On clean images, score 0.70 produced 3,917 evaluated suggestions, 3,575 of which met the strict box criterion. Of 4,952 images with at least one non-crowd object, 203 were completely correct with no extra counted box, and 4,748 had at least one missed object. Lowering the score threshold to 0.55 yielded 501 complete images, 63.71% box precision and 25.52% recall. Empty images are excluded from these completeness counts. Crowds are handled by the official evaluator. These results make whole-image completeness a separate release metric.

JPEG is the largest measured loss among these settings. The candidate keeps approximately 70% of training photos unchanged in appearance. It independently applies one mild brightness, blur or JPEG change to the rest with equal probabilities. Flips, scale jitter and crops remain in the existing geometric path. The training ranges differ from the stress severities. A future external test should include real capture noise, difficult lighting, occlusion, crowded scenes and unusual viewpoints.

## Capacity, runtime and run recipe

All three candidates used a random initialization, batch 32, 640 input, bf16, 80 classes and actual COCO training images on one RTX PRO 6000 Blackwell Server Edition. The first batch included the training image with the most annotation records. Each test checked the loss, gradient norm, optimizer step and box decoding. Throughput excludes the first step. These short tests measure feasibility and compare cost. They produce no trained V2 checkpoint.

| Detector | Parameters | Optimizer steps | Peak allocated GPU memory | Images/s | Projected training minutes/epoch |
| --- | ---: | ---: | ---: | ---: | ---: |
| Width 48, full shared fine head | 2,295,835 | 32 | 16.65 GiB | 138.7 | 14.2 |
| Width 64, full shared fine head | 4,043,611 | 32 | 21.21 GiB | 111.1 | 17.7 |
| Width 64, compact 32-channel fine head, camera augmentation | **3,946,128** | **64** | **14.17 GiB** | **163.7** | **12.0** |

Select the third candidate. Use 60 epochs as a planned budget, AdamW with initial base learning rate 0.0003, built-in warmup and cosine schedule, seed 27 and validation every two epochs. The wider backbone and longer schedule are a bet on representation capacity. The narrower fine head reduces the cost of the extra 25,600 spatial locations at 640. This is a combined product candidate. A difference in AP will measure the whole recipe.

At the measured throughput, training for 60 epochs projects to 12 GPU-hours plus validation, checkpoints, startup and downtime. At a displayed rate of 12 credits/hour, the training-only estimate is 144 credits. Use measured full-epoch timing to update the budget. The launch script locks the output directory. It saves an atomic end-of-epoch restart checkpoint, a best-AP checkpoint and history. An interruption can require replaying the current epoch. Resume in the same output directory with exactly the same recipe and an added `--resume`. The V1 checkpoints have their own directory.

From the separate V2 checkout next to the original Data Lab checkout, the reproducible commands are below. The last command starts the full run.

```bash
PY=../Annodesk-Coco/.venv/bin/python
DATA=../Annodesk-Coco/data/coco2017
"$PY" -m unittest discover -s tests
"$PY" -m annodesk_detector.assignment_audit "$DATA"
"$PY" -m annodesk_detector.preflight "$DATA" --width 64 --p2 --p2-channels 32 --photo-augment --steps 64
ANNODESK_PYTHON="$PY" bash scripts/run_coco_gpu.sh "$DATA" runs/coco2017-v2 --width 64 --p2 --p2-channels 32 --photo-augment --size 640 --batch 32 --workers 12 --epochs 60 --seed 27 --validate-every 2
```

## Decisions after training starts

Inspect finite gradients, checkpoint writes, resumability and elapsed time first. At epochs 12, 24 and 36, examine validation AP, small/medium/large AP, AP75, per-class curves and recall at a usable precision. Track score drift and epoch time. Investigate regression across several validations or empty predictions. A single early score under V1 with a different schedule is insufficient to decide the run has failed. Re-run the paired stress test for the selected checkpoint and retain the predictions for error analysis.

```bash
"$PY" -m annodesk_detector.robustness "$DATA" runs/coco2017-v2/best.pt runs/v2-stress --images 5000 --batch 32 --workers 12 --save-predictions
```

| Evidence | Proposed decision |
| --- | --- |
| Wrong class, poor localization, duplicate, background and missed-object errors | Use saved predictions for an error decomposition. If many boxes find the right object but score poorly, prioritize an overlap-aware scoring target and task-aligned assignment. If candidates disappear before suppression in crowded scenes, compare per-level candidate budgets and suppression thresholds on saved outputs or checkpoint replay. |
| Low recall on genuinely rare classes | Sample by class with a cap, or acquire verified instances. Compare class-wise and overall AP and false positives. Separate classes seen during training from novel requested categories. |
| Tiny high-resolution objects | Consider overlapping tiles with global duplicate removal as an optional mode for high-resolution uploads. Measure total time per image and false positives at tile boundaries. The earlier 960-pixel V1 replay improved small-object AP but reduced overall AP on its 1,000-image diagnostic. |
| Training plateaus or overfits | Inspect clean, shifted and per-class curves first. A later experiment can test EMA or a stronger backbone. Keep the existing weights as a reproducible checkpoint. A transformer, ensembling, distillation or training a foundation model needs a measured failure it addresses and an inference budget. |
| New domains or categories | Build a source-held-out, rights-reviewed set for project-relevant categories. Map synonyms, box conventions, verified positives and verified negatives. Open Images has 600 boxed categories and partial labels that need explicit handling. Later, project-specific heads or a text-conditioned detector can support additional vocabulary. |
| Commercial readiness | Version the taxonomy, weights, data rights, calibration, and export format together. Measure p50/p95 end-to-end suggestion latency, failures and throughput on the intended hardware. Keep image coordinates consistent through orientation, resize and export. Allow model rollback and retain an audit of automated labels and user corrections. |

## What earns a release

Use the official COCO validation set to compare models during development. It was consulted throughout V1. Reserve separate camera- or source-disjoint calibration and final evaluation sets for release claims. Freeze thresholds on calibration, report class- and size-specific support, and calculate uncertainty by resampling whole images or camera groups. Previously unmeasured classes, novel domains and sparse slices remain suggestion-only until evidence supports automation.

Proposed engineering milestones are 30 clean COCO AP, 15 small AP, improved JPEG and blur AP, and at least twice V1's clean recall at a comparable 90% strict-box precision. These are chosen targets. Use full precision–recall curves and report the selected thresholds. A higher model score is useful only if the labeler spends less time obtaining a complete, accurate export.

Use two modes in the annotation study, manual and assisted. Counterbalance mode order across annotators and use disjoint, difficulty-matched image groups per person. Include time spent waiting, adding missing objects, editing, deleting and exporting. Score the final labels against an independently verified reference. A proposed commercial pilot milestone is 30% lower median active time per completed image with final completeness and strict-box quality within a predeclared tolerance, for example two percentage points. Publish uncertainty, sample sizes and differences by domain. Routine users should only see exceptions and sampled audits. Require an independently measured lower confidence bound of at least 99% precision for unattended box export in each enabled domain/class policy, and a separately agreed completeness target before declaring an entire image finished.

Published lightweight results give reference points. YOLOX-Nano reports 25.8 COCO AP and YOLOX-Tiny 32.8 at 416 pixels, with different capacities and recipes. To make a leadership claim, evaluate credible current alternatives on the same hardware, latency budget, label vocabulary, image set and human effort task. This comparison belongs to evaluation and does not require importing their models into Annodesk.

### Sources

- [FCOS](https://openaccess.thecvf.com/content_ICCV_2019/papers/Tian_FCOS_Fully_Convolutional_One-Stage_Object_Detection_ICCV_2019_paper.pdf)
- [Rethinking ImageNet Pre-training](https://arxiv.org/abs/1811.08883)
- [TIDE error analysis](https://dbolya.com/tide/)
- [Benchmarking Robustness in Object Detection](https://arxiv.org/abs/1907.07484)
- [Generalized Focal Loss](https://arxiv.org/abs/2006.04388)
- [Task-aligned One-stage Object Detection](https://arxiv.org/abs/2108.07755)
- [Multivariate Confidence Calibration for Object Detection](https://arxiv.org/abs/2004.13546)
- [Open Images V7](https://storage.googleapis.com/openimages/web/factsfigures_v7.html)
- [YOLOX model zoo](https://github.com/Megvii-BaseDetection/YOLOX)
