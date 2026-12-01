# Annodesk COCO detector

Annodesk is a custom 21.65-million-parameter multiscale PyTorch detector trained from random initialization on the 118,287-image COCO 2017 training split. The release includes the epoch-56 exponential-moving-average checkpoint in `models/annodesk/best.pt`. It proposes class-labeled boxes for 80 COCO categories.

| COCO val2017, 5,000 images | Value |
| --- | ---: |
| AP averaged at IoU 0.50 to 0.95 | 32.22 |
| AP50 | 48.12 |
| AP75 | 34.30 |
| AP small | 17.02 |
| AP medium | 34.65 |
| AP large | 42.51 |
| AR100 | 52.20 |

Scores are on a 0–100 scale. The best observed epoch was 56. Training was saved through epoch 132 of 144. The planned corruption evaluation is incomplete.

## Use

Use the [Annodesk source and launch instructions](https://github.com/keyurck7/Annodesk/tree/submission/local-workbench). The studio loads the checkpoint with its matching architecture, category map and preprocessing. To use the Docker package, keep `best.pt` at `models/annodesk/best.pt`. For reproducibility, see the [training recipe](https://github.com/keyurck7/Annodesk/blob/submission/local-workbench/QUALITY_RUN.md) and [validation record](https://github.com/keyurck7/Annodesk/blob/submission/local-workbench/demo/training-status.json).

```text
SHA-256  c81f7538a7e4e7e8578b108c6c0238d4eeec335ac26f38c386b1603d5aa98d32
```

The detector proposes labels that users can review before export. Its reported scores describe COCO validation. Out-of-domain objects and small objects can be missed or mislabeled. The studio routes open-vocabulary requests to OWLv2 and box or point mask prompts to SAM 2.1 using separate checkpoints. [COCO dataset](https://cocodataset.org/)
