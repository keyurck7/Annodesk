# Annodesk

A local annotation workbench for teams building their own image datasets. Create a project with its own labels, import images or capture video frames, request editable boxes, optionally refine an object into a mask, and export images and COCO annotations together. The custom Annodesk model was trained from random weights. Two locally downloaded models provide text-conditioned boxes and promptable masks.

## Start

Install Docker Desktop or Docker Engine with the Compose v2 plugin. Extract `Annodesk_Docker_Submission.zip`. From the extracted `Annodesk` folder, run:

```sh
docker compose up
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) when the terminal says all three local models are ready. On the first start, Docker builds the CPU image and downloads about 776 MB of pinned OWLv2 and SAM 2.1 weights from Hugging Face. Allow several minutes, 6 GB of free disk space and 6 GB of RAM available to Docker. Subsequent starts reuse cached weights and saved projects. Image inference runs locally. One service listens on the host's loopback address. Set `ANNODESK_PORT` in a local `.env` to choose a different host port.

The archive includes the original Annodesk weights at `models/annodesk/best.pt`. For a Git checkout, use the `submission/local-workbench` branch and extract the supplied `Annodesk_Epoch56.zip` into its root before the first build. If the image was built before the checkpoint was added, run `docker compose up --build`. The release checkpoint SHA-256 is `c81f7538a7e4e7e8578b108c6c0238d4eeec335ac26f38c386b1603d5aa98d32`. Compose uses separate named volumes for projects and model weights. `docker compose down` preserves both volumes. Use `docker compose logs annodesk` for startup diagnostics.

To run the same server directly on a host with Python 3.11 or 3.12, place the same checkpoint in `models/annodesk/best.pt` and run `python start_studio.py`. The standalone launcher installs dependencies in a virtual environment and selects CUDA when the installed PyTorch build supports it. For an existing environment, install `studio/requirements.txt`, run `python -m studio.fetch_weights models`, then use `python -m uvicorn studio.app:app --host 127.0.0.1`. The direct Uvicorn path also supports other compatible Annodesk checkpoints. Set `ANNODESK_DATA` and `ANNODESK_MODELS` to override the standalone data and model directories.

## First project

1. Create a project, then add its labels. A plain label such as `bus` uses the checkpoint category with the same name. To name a project class differently, enter an equivalent COCO category or an explicit set such as `car, bus, truck`. Define `vehicle` according to what this project counts. An optional visual description sends a label through text detection when its explicit mapping is blank. Use a description for a more restrictive definition such as a person walking on a street. Category names come from the checkpoint.
2. Import raster images. For a video, open the clip, seek to a frame and choose **Import current frame**. Annodesk records the video filename and time. Each imported frame goes through the same model and editor as a still image. Frames persist as PNGs.
3. Use **Auto-label** on an empty canvas or **Auto-label batch** for all pending images. The batch stores each image's result as it finishes. Rerunning resumes from pending images. Project thresholds control proposals separately for each detector. A frame with no proposals stays identifiable.
4. Draw or move a box, drag its lower-right corner to resize, relabel it or remove it. **Refine box to mask** uses the selected box. **Point to mask** uses the active class and a click on the object. Undo restores the previous geometry. Moving a mask-derived box converts it into an editable box.
5. **Finish image** saves all visible annotations together. An empty canvas prompts for a confirmed negative. **Export reviewed** includes finished images and confirmed negatives. **Export with AI drafts** also includes unreviewed batch proposals. The provenance file records their states. Pending images and unresolved zero-prediction images are excluded from both datasets and listed in the audit. Save drafts to revisit work. Edits from a stale tab receive a conflict response.

## Evaluation

With the Compose service running, reproduce the included cross-domain development benchmark:

```sh
docker compose exec -T annodesk python -m scripts.studio_benchmark --manifest demo/manifest.json --output /tmp/studio-benchmark.json
docker compose cp annodesk:/tmp/studio-benchmark.json ./studio-benchmark.json
```

This command runs a separate inference process. Allow extra memory or stop the web service and run the benchmark with `docker compose run --rm annodesk python -m scripts.studio_benchmark --manifest demo/manifest.json --output /dev/stdout`.

To verify the running Docker service with the supplied demo image, run `docker compose exec -T annodesk python -m scripts.studio_smoke`. This creates a separate smoke project and checks both box models, mask refinement, batch retries, revision conflicts and COCO export.

To verify the running Docker service with the supplied demo image, run `docker compose exec -T annodesk python -m scripts.studio_smoke`. This creates a separate smoke project and checks both box models, mask refinement, batch retries, revision conflicts and COCO export.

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
| `compose.yaml`, `Dockerfile` | CPU deployment, ready check and persistent projects |
| `annodesk_detector/` | Original detector, data pipeline, decoding, COCO evaluation and training |
| `studio/models.py` | Checkpoint load, label routing, local box and mask inference |
| `studio/app.py` | Project schema, media and revisions, validated edits, COCO ZIP and provenance |
| `studio/static/` | Original browser editor, frame capture, batch controls and timing |
| `scripts/studio_*.py` | Development benchmark and human-effort analysis |

The current deployment serves one trusted local workspace. For shared hosting, project isolation, authentication and load tests are separate release work. Refer to the dataset licenses before redistributing exported images. Package references include [PyTorch](https://pytorch.org/), [torchvision](https://pytorch.org/vision/stable/), [Transformers](https://huggingface.co/docs/transformers/), [FastAPI](https://fastapi.tiangolo.com/), [Uvicorn](https://www.uvicorn.org/), [Pydantic](https://docs.pydantic.dev/), [Pillow](https://python-pillow.org/), [NumPy](https://numpy.org/), [SQLite](https://sqlite.org/) and [the COCO evaluator](https://github.com/cocodataset/cocoapi). The training dependencies and model credits appear in the linked recipe and submission notes.

To reproduce the separate 16-image camera-trap operating-point comparison, run `python -m scripts.studio_operating_points Annodesk_Timing_Study.zip --models models --output operating-points.json`. The release records the [observed counts](demo/operating-points.json) and [browser/inference checks](demo/integration.json).
