# Annodesk

A local annotation workbench for teams building their own image datasets. Create a project with its own labels, import images or capture video frames, request editable boxes, optionally refine an object into a mask, and export images and COCO annotations together. The custom Annodesk model was trained from random weights. Two locally downloaded models provide text-conditioned boxes and promptable masks.

## Start

Use Python 3.11 or 3.12. Check out the branch `submission/local-workbench`. Unzip the separately supplied `Annodesk_Epoch56.zip` into the repository root so it contains `models/annodesk/best.pt`. The release checkpoint SHA-256 is `c81f7538a7e4e7e8578b108c6c0238d4eeec335ac26f38c386b1603d5aa98d32`.

```sh
python start_studio.py
```

Open http://127.0.0.1:8000. First launch creates a virtual environment, installs dependencies and downloads the pinned OWLv2 and SAM 2.1 snapshots. Allow time and disk for PyTorch and the model files. A subsequent launch uses the installed files. Inference runs on the same machine as the service. CPU works, CUDA is selected when available. Start one service process. Projects persist in `studio-data/studio.db`. Set `ANNODESK_DATA` and `ANNODESK_MODELS` to use other directories. For an existing PyTorch environment, install `studio/requirements.txt`, provision the weights once with `python -m studio.fetch_weights models`, then start `python -m uvicorn studio.app:app --host 127.0.0.1`. The standalone launcher verifies the release checkpoint. The direct command also supports other compatible Annodesk checkpoints.

## First project

1. Create a project, then add its labels. A plain label such as `bus` uses the checkpoint category with the same name. To name a project class differently, enter an equivalent COCO category or an explicit set such as `car, bus, truck`. Define `vehicle` according to what this project counts. An optional visual description sends a label through text detection when its explicit mapping is blank. Use a description for a more restrictive definition such as a person walking on a street. Category names come from the checkpoint.
2. Import raster images. For a video, open the clip, seek to a frame and choose **Import current frame**. Annodesk records the video filename and time. Each imported frame goes through the same model and editor as a still image. Frames persist as PNGs.
3. Use **Auto-label** on an empty canvas or **Auto-label batch** for all pending images. The batch stores each image's result as it finishes. Rerunning resumes from pending images. Project thresholds control proposals separately for each detector. A frame with no proposals stays identifiable.
4. Draw or move a box, drag its lower-right corner to resize, relabel it or remove it. **Refine box to mask** uses the selected box. **Point to mask** uses the active class and a click on the object. Undo restores the previous geometry. Moving a mask-derived box converts it into an editable box.
5. **Finish image** saves all visible annotations together. An empty canvas prompts for a confirmed negative. **Export reviewed** includes finished images and confirmed negatives. **Export with AI drafts** also includes unreviewed batch proposals. The provenance file records their states. Pending images and unresolved zero-prediction images are excluded from both datasets and listed in the audit. Save drafts to revisit work. Edits from a stale tab receive a conflict response.

## Evaluation

From the environment containing the studio dependencies, set `ANNODESK_MODELS` to the model directory when using a custom location.

```sh
python -m scripts.studio_benchmark --manifest demo/manifest.json --output studio-benchmark.json
python -m scripts.studio_effort manual.zip assisted.zip reference.json --output timing.json
```

The first command uses a temporary database and calls the same endpoints as the editor. It reads eight attributed camera-trap images plus two synthetic document fixtures and reports class-correct one-to-one matches at IoU 0.50, negatives and latency. The second consumes real completed study exports and the matching reference manifest. The separate timing study kit contains 16 counterbalanced-by-class images, instructions and references. Use one uninterrupted pass per image. Record the participant count, study order and interruptions. See [submission design and evidence](SUBMISSION.md), [development benchmark results](demo/benchmark.json) and [dataset credits](demo/ATTRIBUTION.md).

For full COCO metrics, use the detector's `evaluate` command with the indexed val2017 dataset and `best.pt`. See `python -m annodesk_detector.coco_train evaluate --help`, [quality recipe](QUALITY_RUN.md), [earlier training notes](TRAINING_NOTES.md) and the supplied copy of the validation history. Training is independent of serving.

## Layout

| Path | Responsibility |
|---|---|
| `annodesk_detector/` | Original detector, data pipeline, decoding, COCO evaluation and training |
| `studio/models.py` | Checkpoint load, label routing, local box and mask inference |
| `studio/app.py` | Project schema, media and revisions, validated edits, COCO ZIP and provenance |
| `studio/static/` | Original browser editor, frame capture, batch controls and timing |
| `scripts/studio_*.py` | Development benchmark and human-effort analysis |

The current deployment serves one trusted local workspace. For shared hosting, project isolation, authentication and load tests are separate release work. Refer to the dataset licenses before redistributing exported images. Package references include [PyTorch](https://pytorch.org/), [torchvision](https://pytorch.org/vision/stable/), [Transformers](https://huggingface.co/docs/transformers/), [FastAPI](https://fastapi.tiangolo.com/), [Uvicorn](https://www.uvicorn.org/), [Pydantic](https://docs.pydantic.dev/), [Pillow](https://python-pillow.org/), [NumPy](https://numpy.org/), [SQLite](https://sqlite.org/) and [the COCO evaluator](https://github.com/cocodataset/cocoapi). The training dependencies and model credits appear in the linked recipe and submission notes.

To reproduce the separate 16-image camera-trap operating-point comparison, run `python -m scripts.studio_operating_points Annodesk_Timing_Study.zip --models models --output operating-points.json`. The release records the [observed counts](demo/operating-points.json) and [browser/inference checks](demo/integration.json).
