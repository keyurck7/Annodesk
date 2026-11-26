# Annodesk

Annodesk is an image annotation workbench in development. It is designed to turn a project’s label vocabulary into editable bounding-box proposals using vision models that run on the project’s own hardware.

## First milestone

1. Create a project and define its object classes.
2. Upload images and annotate boxes in an original browser editor.
3. Generate draft boxes with a locally run open-vocabulary detector.
4. Review the proposed boxes and explicitly mark images with no target objects.
5. Reopen saved work and export the reviewed dataset in COCO format.

## Benchmark

Use the same editor to compare manual labeling, raw detector suggestions with ordinary review, and suggestions with a quality-prioritized review queue. Evaluate on everyday scenes and wildlife camera traps. Record detector AP, final annotation quality, active review time, and inference cost. Keep benchmark splits, class mappings, model revisions, and configuration reproducible.

The initial model candidate is [Grounding DINO Tiny](https://huggingface.co/IDEA-Research/grounding-dino-tiny). A second local detector and a small model that predicts which images need editing are candidates for controlled experiments.

## Status

This commit establishes the project scope and evaluation approach. Implementation and benchmark results are pending.

## Research references

- [Karim et al., Transforming Data Annotation with AI Agents](https://doi.org/10.3390/fi17080353)
- [Liu et al., Grounding DINO](https://arxiv.org/abs/2303.05499)
- [COCO detection evaluation](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py)
