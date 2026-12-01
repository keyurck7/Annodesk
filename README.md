# Annodesk

**A local annotation studio for images and video.** Review AI-generated boxes, refine objects into masks, and export an annotated dataset as COCO. Annodesk runs on a laptop or workstation with Docker. The review package includes the original detector trained for this project.

## Start with Docker

1. Install and start [Docker Desktop](https://docs.docker.com/get-started/get-docker/), or use Docker Engine with Compose v2 on Linux.
2. Extract **Annodesk_Docker_Submission.zip**. Open a terminal in the extracted **Annodesk** folder, where you can see `compose.yaml`.
3. Run this one command:

   ```sh
   docker compose up
   ```

4. When the terminal prints **All three local models are ready**, open [http://127.0.0.1:8000](http://127.0.0.1:8000).

The first start builds the CPU image and downloads about 776 MB of pinned OWLv2 and SAM 2.1 weights. Allow several minutes, at least 6 GB of free disk space, and about 6 GB of memory available to Docker. The package already contains the Annodesk checkpoint. A GPU is optional for the standalone Python launcher. Subsequent Docker starts reuse the model cache and saved projects. Inference and project storage stay on the host.

| What you want to do | Command or action |
| --- | --- |
| Confirm the service is ready | `docker compose ps` or open [the health endpoint](http://127.0.0.1:8000/healthz) and check `models_loaded: true` |
| Read startup or model download logs | `docker compose logs -f annodesk` |
| Rebuild after a source or model change | `docker compose up --build` |
| Stop the studio and retain projects and weights | `docker compose down` |
| Use a different host port | Set `ANNODESK_PORT=8001` in a `.env` next to `compose.yaml` and open [http://127.0.0.1:8001](http://127.0.0.1:8001) |

### Start from GitHub source

```sh
git clone --branch submission/local-workbench https://github.com/keyurck7/Annodesk.git
cd Annodesk
```

Copy `models/annodesk/best.pt` from the review package into the cloned repository at the same path. The studio validates the file's SHA-256 before booting. Then run `docker compose up`. When replacing a previously built image, use `docker compose up --build`.

```text
c81f7538a7e4e7e8578b108c6c0238d4eeec335ac26f38c386b1603d5aa98d32  models/annodesk/best.pt
```

## Review the system

| Workflow | How to try it |
| --- | --- |
| **First image** | Select **Try an example** on the welcome screen. Click **Suggest labels** on the QR inspection sheet. Select the predicted object in the sidebar and use **Refine mask** to refine its outline. |
| **Your own images** | Create a project, import images and add project labels. An exact native label such as `bus` uses Annodesk. Add a visual description for an open-vocabulary label, or explicitly map a broad label to known detector classes. Request suggestions for one image or use **Auto-label pending images** for a batch. |
| **Video** | Choose **Open video** and press **Play**. The two clips in `submission-evidence/video-samples/` demonstrate common-object boxes and optional focus. Enter `QR code` on the inspection-sheet clip and apply it once. **Save AI drafts** retains recent detected samples. **Edit current frame** pauses playback and opens the exact frame for editing. |
| **Dataset export** | Correct or remove proposals and select **Mark reviewed**. Use **Export** for reviewed images, or include AI drafts. The ZIP contains images, COCO annotations and provenance. The provenance records model revisions, review decisions and sampled video timestamps. |

**Video playback uses sampled frames.** The timestamp identifies the image that produced each set of boxes. Motion can make boxes lag, and saved results are frame annotations.

## Submission evidence

| Item | Location |
| --- | --- |
| Source and setup | [GitHub submission branch](https://github.com/keyurck7/Annodesk/tree/submission/local-workbench) |
| Reviewed example dataset | [Download the COCO ZIP](demo/dataset/Annodesk_Example_COCO.zip?raw=1) · [format and attribution](demo/dataset/README.md) |
| Trained Annodesk checkpoint | `models/annodesk/best.pt` in the Docker review package · [training recipe](QUALITY_RUN.md) · [validation record](demo/training-status.json) |
| Text-conditioned boxes | [OWLv2 model card and pinned revision](https://huggingface.co/google/owlv2-base-patch16-ensemble/tree/cfd3195ba4ea9592eec887ded089f4c08eff231d) |
| Promptable masks | [SAM 2.1 Tiny model card and pinned revision](https://huggingface.co/facebook/sam2.1-hiera-tiny/tree/de431c4043854a71d8101e17995dfe596bf101a5) |
| Demo video | [Watch the 58-second walkthrough](demo/review/Annodesk_Demo.mp4?raw=1) |
| Report and additional benchmark material | `submission-evidence/` in the Docker review package |

The original detector achieved **32.22 COCO AP**, **48.12 AP50**, and **34.30 AP75** at epoch 56 on 5,000 COCO val2017 images. The release uses that checkpoint. The latest saved training epoch is 132 of 144. The scheduled corruption evaluation and participant timing study are incomplete. [Evaluation design, results, and limitations](SUBMISSION.md)

### Reproduce the checks

Run the smoke test against the running Compose service. It creates a separate project and checks local box and mask inference, timed video drafts, review, and COCO export.

```sh
docker compose exec -T annodesk python -m scripts.studio_smoke
```

To reproduce the included development benchmark, run the following commands. The benchmark loads a separate copy of the models and needs additional memory.

```sh
docker compose exec -T annodesk python -m scripts.studio_benchmark --manifest demo/manifest.json --output /tmp/studio-benchmark.json
docker compose cp annodesk:/tmp/studio-benchmark.json ./studio-benchmark.json
```

The benchmark uses eight attributed wildlife images and two synthetic inspection sheets. It reports class-correct, one-to-one matches at IoU 0.50, negative outcomes and latency. [Observed results](demo/benchmark.json) · [Image attribution](demo/ATTRIBUTION.md)

For full COCO metrics, see `python -m annodesk_detector.coco_train evaluate --help` and the [training recipe](QUALITY_RUN.md). For the human-effort study, use the included timing kit and score completed exports with `python -m scripts.studio_effort manual.zip assisted.zip reference.json --output timing.json`. Score the separate operating-point comparison with `python -m scripts.studio_operating_points Annodesk_Timing_Study.zip --models models --output operating-points.json`. [Operating-point results](demo/operating-points.json) · [Integration checks](demo/integration.json)

## Architecture and development

| Component | Responsibility |
| --- | --- |
| `annodesk_detector/` | Custom detector, COCO data processing, evaluation and training |
| `studio/models.py` | Native checkpoint loading, label routing, OWLv2 boxes and SAM masks |
| `studio/app.py`, `studio/video.py` | FastAPI endpoints, SQLite projects and revisions, frame provenance, and COCO export |
| `studio/static/`, `frontend/` | Canvas editor, playback controls, tooltips, and review queues |
| `compose.yaml`, `Dockerfile` | Local CPU service, health check, and named volumes for projects and weights |

Annodesk is a single trusted local workspace served on loopback. The standalone launcher supports Python 3.11 and 3.12. With the checkpoint in place, run `python start_studio.py`. The launcher installs dependencies in a virtual environment and uses CUDA when available. `ANNODESK_DATA` and `ANNODESK_MODELS` override the standalone storage locations. For manual setup, install `studio/requirements.txt`, run `python -m studio.fetch_weights models`, then use `python -m uvicorn studio.app:app --host 127.0.0.1`.

To rebuild the bundled UI assets, run `npm ci --prefix frontend` and `npm run build --prefix frontend`. Compose serves those assets directly. The principal libraries are [PyTorch](https://pytorch.org/), [torchvision](https://pytorch.org/vision/stable/), [Transformers](https://huggingface.co/docs/transformers/), [FastAPI](https://fastapi.tiangolo.com/), [Uvicorn](https://www.uvicorn.org/), [Pydantic](https://docs.pydantic.dev/), [Pillow](https://python-pillow.org/), [NumPy](https://numpy.org/), [SQLite](https://sqlite.org/), [Lucide](https://lucide.dev/), [Floating UI](https://floating-ui.com/), [Inter](https://rsms.me/inter/), and [the COCO evaluator](https://github.com/cocodataset/cocoapi). See [submission notes](SUBMISSION.md) for the full provenance and scope.
