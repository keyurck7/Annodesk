# Submission architecture and evidence

Due Monday, 30 November 2026 at 23:59 in Heidelberg. The deliverables in the course slides are a Moodle report, a source repository with one-command startup and reproducible evaluation, a Moodle demo video, and a standard-format exported dataset with its images.

## Product decisions

| User problem | Implemented choice | Evidence or boundary |
|---|---|---|
| The vocabulary changes with each project | Stable database IDs, editable names and descriptions, optional explicit category sets | A transit project names the COCO bus class “passenger transport”. A document project creates “QR code”. Renaming preserves annotation references. |
| Familiar objects should be inexpensive to pre-label | Use the best-validation Annodesk checkpoint, run once per image for all mapped categories, and return project IDs | Original 21.65M-parameter detector. On COCO validation image 570539 the highest scoring mapped bus box reached 0.688 IoU. Device latency is measured separately from AP. |
| A label can be broad or context dependent | Route unmapped concepts and descriptive prompts to local OWLv2. A project can deliberately restrict or group native classes | “Vehicle” can mean car, truck and bus. A bicycle project could include bicycles. A nearest-neighbour text score cannot resolve this scope. A suggested synonym could be offered as an editable project setting in a later release. |
| Domain experts need geometry for an unfamiliar object | Select a project class and click the object, or refine a box with local SAM 2.1 | The editor stores a COCO RLE mask, pixel area and enclosing box. Clicks supply the object identity through the user's chosen class. The model does not infer the custom class from a click. |
| Manual approval can erase the benefit of automation | Batch processing saves proposals individually. An explicit AI-draft export is available immediately | The ordinary reviewed export retains its meaning. No detections and verified empty images have distinct states. A failed batch can resume. |
| Users need reusable data and an explanation of its origin | SQLite transactions, raster-normalized pixel coordinates, revision control, project category IDs and ZIP export | Reopened the edited mask, rejected a stale update and decoded the exported mask against the corresponding PNG. A real browser verified prompt-free video boxes, custom focus, seeking, timed draft export and exact-frame editing. |
| Future projects could justify their own detector | Keep accepted geometry, source proposals and labels. Future training starts from reviewed project snapshots | Mode D is follow-on work. Freeze a project train/validation split by source, replace the classification head for the project vocabulary, evaluate quality and editing cost, and promote only an improved checkpoint. Active selection adds diverse uncertain examples and measures gain against random selection. |

A platform-wide score threshold such as 0.80 can silently map narrow and broad classes together. For a “missing screw”, a project may define the visible region as an empty mounting hole and write that visual description. Some defects require a reference assembly or domain expertise. An empty result triggers a prompt or manual fallback. A medical raster is a valid input format. Diagnostic performance has not been evaluated.

## How the evidence changed the model choice

On eight Channel Islands camera-trap development images, the earlier OWLv2 text-only pilot at a 0.25 score threshold matched three of six objects, with zero extra boxes. Grounding DINO Tiny in the tested multi-prompt configuration matched three, with 17 extra boxes, including nine unmapped outputs. Some false positives came from phrase parsing. This pilot compares complete tested configurations. A different DINO checkpoint or phrase decoder could change it. Both models ran locally. OWLv2's label index maps directly to a project ID. The team can ship the already exercised checkpoint, then compare alternatives on new data.

The released hybrid routes the plain “bird” label to Annodesk and “fox” and “rodent” to OWLv2. At the launch thresholds of 0.30 and 0.25, eight wildlife images produced 3 true positives, 13 false positives and 3 misses. One of two empty frames was flagged. The custom model produced the extra bird detections on this slice. Use the project's description override or a validated project threshold if that operating point causes more edits. On two same-template synthetic inspection sheets the QR code was found and the blank control had no prediction. Those sheets exercise the workflow. Broad document or industrial performance requires independent real samples.

Detector boxes and mask boundaries answer different questions. The AP50/AP gap cannot isolate boundary errors. On the demonstrated fox the original box reached 0.953 IoU against the reference box. The box enclosing the SAM mask reached 0.933. The reference has no pixel mask, so mask accuracy is unmeasured. A camera-trap rodent missed by both box routes needs a point, a corrective box or an independently validated model.

## Training evidence

COCO 2017, 118,287 training images and 5,000 validation images. Annodesk initialized its detector randomly. Each validation uses 768-pixel input. Through the saved epoch 132, the strongest evaluated epoch is 56. Checkpoint fields, SHA-256 and validation history agree. AP is on a 0–100 scale here.

| AP | AP50 | AP75 | AP small | AP medium | AP large | AR100 |
|---:|---:|---:|---:|---:|---:|---:|
| 32.22 | 48.12 | 34.30 | 17.02 | 34.65 | 42.51 | 52.20 |

The last completed validation, at epoch 132, recorded 29.08 AP. The university GPU session stopped during epoch 133. Epoch 144 and the scheduled corruption evaluations are incomplete. Release testing reads a separate checksum-pinned copy of the best weights.

## Reproducing the submission

The studio groups import and thumbnails on the left, editing tools on the canvas, and contextual object controls on the right. The synthetic inspection example exercises a project-defined label without requiring the reviewer to find images. Zoom, pan, shortcuts and review filters support manual correction. Lucide and Floating UI are bundled locally, and the original canvas continues to store annotations in source-image coordinates.

The Docker submission archive includes the source and the SHA-256-verified epoch-56 checkpoint. Open a terminal in the extracted project, run `docker compose up`, then open `http://127.0.0.1:8000`. Inference runs inside one CPU container. First startup downloads and verifies the two pinned assistant checkpoints before reporting readiness. The project database and model cache persist in separate Docker volumes. See the [README](README.md) for benchmark commands and the Git checkout path.

## Evaluation and demonstration

1. Keep raw proposals, human-finished output and automatic draft exports distinct. Compare raw proposals with hidden reference boxes using class-aware one-to-one matching. Report false positives on negatives, misses and per-domain counts. Full COCO AP uses its standard evaluator. Report mask IoU or Dice only on an independently labeled mask dataset.
2. The supplied human study uses 16 new camera-trap images, eight per arm. Both arms contain two foxes, two birds, two rodents and two empty frames. Cameras used in the eight-image development pilot are excluded. Alternate blocks, reverse assignment for a second reviewer, keep ground truth hidden and log actual wall time including inference. Report edit actions, model wait and final F1 alongside seconds per image. Aggregate human time savings remain pending until someone performs the study.
3. The video shows automatic boxes during playback, an optional QR code focus prompt, and the path from a saved frame to review and COCO export. For the still-image workflow it shows project setup, local suggestions, correction and mask refinement. The example dataset includes its two normalized images and source attribution.
4. The attached enterprise diagram contributed the editor, model routing, quality status and data provenance. The coursework release uses a single local service and database. Multi-tenant identity, 3D sensor fusion, 50MP/60fps rendering, foundation-model distillation and cluster serving are unmeasured future engineering. Roboflow's annotation UI is a feature reference. A superiority claim would require a same-images, same-reviewers head-to-head comparison.
5. After submission the own-model path is to reuse the multiscale visual features and class-independent box regression, project candidate regions and local label-description embeddings into a shared space, and train on grounded region–phrase pairs with hard negatives. Hold out entire classes and image sources, and compare seen/novel AP, latency and annotation effort before replacing the first-release router. Images and decoded video frames share that path. The current release samples video frames. Temporal propagation and persistent object identities require a separate track-quality evaluation.

## Sources

[Annodesk quality training branch](https://github.com/keyurck7/Annodesk/tree/detector/quality-training) · [COCO](https://cocodataset.org/) · [COCO evaluator](https://github.com/cocodataset/cocoapi) · [OWLv2 model and revision](https://huggingface.co/google/owlv2-base-patch16-ensemble/tree/cfd3195ba4ea9592eec887ded089f4c08eff231d) · [Grounding DINO](https://huggingface.co/IDEA-Research/grounding-dino-tiny) · [Florence-2](https://huggingface.co/microsoft/Florence-2-large) · [SAM 2 implementation](https://github.com/facebookresearch/sam2) · [SAM 2.1 Tiny revision](https://huggingface.co/facebook/sam2.1-hiera-tiny/tree/de431c4043854a71d8101e17995dfe596bf101a5) · [Channel Islands Camera Traps](https://lila.science/datasets/channel-islands-camera-traps/) · [Roboflow Annotate](https://roboflow.com/annotate) · [Karim et al., annotation survey](https://doi.org/10.3390/fi17080353).

The survey's Figures 1 and 4 informed proposal generation, QA and explicit completion. Figures 2 and 5 informed recording decisions and keeping services distinct. Figure 3 describes the review's study selection. Figure 6 illustrates a healthcare-specific architecture. The survey supplies design references. Annodesk's results come from the actual runs described above. The supplied YouTube clip at 00:46 could not be independently verified.

## Independent camera-trap operating-point check

Sixteen additional camera-trap images contained 12 reference objects and four verified negatives. Camera groups from the original development panel were excluded. We selected operating points 0.30 and 0.60 for Annodesk after inspecting the development panel and kept the OWLv2 threshold fixed at 0.25. At 0.30, this second panel yielded 6 true positives, 26 false positives and 6 misses. All four empty images were flagged. At 0.60 it yielded 5 true positives, 5 false positives and 7 misses, with no flagged empty images. The higher threshold removes 21 extra boxes at the cost of one correct detection. Use it as a candidate for camera-trap projects that prioritize fewer edits. Test generalization and calibration again on new cameras. For a fresh human timing test, lock the thresholds before starting and record them in the report.

Reproduce with `python -m scripts.studio_operating_points Annodesk_Timing_Study.zip --models models --output operating-points.json`. The script matches each output to at most one same-class reference at IoU 0.50. These operating-point counts do not measure human effort or performance on COCO as a whole.

### Annotation effort estimate

At the same class and IoU 0.50 acceptance rule, drawing from an empty canvas requires 12 box draws for the 16-image panel. With AI drafts, one box per missed target must be drawn and each unmatched proposal must be removed if the reviewer keeps every matched proposal.

| Workflow | Draw boxes | Remove boxes | Geometry actions |
|---|---:|---:|---:|
| Manual starting from empty | 12 | 0 | 12 |
| Assisted at native threshold 0.30 | 6 | 26 | 32 |
| Assisted at native threshold 0.60 | 7 | 5 | 12 |

This deterministic estimate uses the recorded holdout counts. Relabeling or moving an existing box may combine a miss and a false positive into one correction. Reviewing matches, waiting for inference and correcting individual matched boxes can add effort. The panel shows a change in edit mix at 0.60, with no demonstrated action-count reduction under these rules. A human timing session is required for an elapsed-time claim.
