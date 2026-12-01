# Annodesk annotated example

[Download the COCO ZIP](Annodesk_Example_COCO.zip?raw=1). It contains two Channel Islands camera-trap images, one reviewed fox bounding box and segmentation mask, and one confirmed negative image. This is a sample export for reviewing format and provenance. The training and evaluation datasets are documented separately in [the project README](../../README.md).

The archive retains the geometry and provenance from the Annodesk export. The included source JPEGs decode to the same RGB pixels as the PNGs in the original export. `annotations.json` contains the COCO polygon or mask fields and image-relative box coordinates. `provenance.json` records the review states and the model proposals.

The Nature Conservancy (2021), *Channel Islands Camera Traps 1.0*, supplied the images under CDLA-Permissive-1.0. The archive includes the source notice and full license. [Dataset source](https://lila.science/datasets/channel-islands-camera-traps/)
