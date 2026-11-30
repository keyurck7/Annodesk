"""Single-user local annotation workspace and COCO export."""

from contextlib import asynccontextmanager, contextmanager
import io
import json
import math
import os
import sqlite3
from pathlib import Path
from time import perf_counter
from uuid import uuid4
from zipfile import ZipFile, ZIP_DEFLATED

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field

from .models import LocalModels
from .video import focus_prompts, issue_ticket, read_frame, verify_ticket

ROOT = Path(os.environ.get("ANNODESK_DATA", "studio-data"))
ROOT.mkdir(parents=True, exist_ok=True)
STATIC = Path(__file__).parent / "static"
models = LocalModels(os.environ.get("ANNODESK_MODELS", "models"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    if os.getenv("ANNODESK_PRELOAD_MODELS") == "1":
        print(f"Loading Annodesk, OWLv2 and SAM 2.1 on {models.device}.", flush=True)
        models.preload()
        print("All three local models are ready.", flush=True)
    yield


app = FastAPI(title="Annodesk", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@contextmanager
def db():
    conn = sqlite3.connect(ROOT / "studio.db", timeout=20)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    try:
        with conn:
            yield conn
    finally:
        conn.close()


with db() as c:
    c.executescript("""
    CREATE TABLE IF NOT EXISTS project(id INTEGER PRIMARY KEY, name TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS label(id INTEGER PRIMARY KEY, project INTEGER REFERENCES project, name TEXT COLLATE NOCASE,
      description TEXT, coco TEXT, UNIQUE(project,name));
    CREATE TABLE IF NOT EXISTS settings(project INTEGER PRIMARY KEY REFERENCES project, own REAL, text REAL);
    CREATE TABLE IF NOT EXISTS asset(id INTEGER PRIMARY KEY, project INTEGER REFERENCES project, name TEXT, pixels BLOB, width INTEGER,
      height INTEGER, media TEXT, annotations TEXT DEFAULT '[]', state TEXT DEFAULT 'pending', revision INTEGER DEFAULT 0);
    CREATE TABLE IF NOT EXISTS proposal(id TEXT PRIMARY KEY, asset INTEGER REFERENCES asset, kind TEXT, payload TEXT);
    CREATE TABLE IF NOT EXISTS event(asset INTEGER REFERENCES asset, ts TEXT DEFAULT CURRENT_TIMESTAMP, payload TEXT);
    CREATE TABLE IF NOT EXISTS video_sample(project INTEGER REFERENCES project, clip TEXT, time_ms INTEGER,
      asset INTEGER REFERENCES asset, PRIMARY KEY(project,clip,time_ms));
    """)


class Project(BaseModel):
    name: str = Field(min_length=1, max_length=150)


class Label(Project):
    description: str = Field(default="", max_length=200)
    coco: list[str] = Field(default_factory=list, max_length=80)


class Assist(BaseModel):
    own_threshold: float = Field(default=0.30, gt=0, lt=1)
    text_threshold: float = Field(default=0.25, gt=0, lt=1)


class Prompt(BaseModel):
    box: tuple[float, float, float, float] | None = None
    point: tuple[float, float] | None = None


class Shape(BaseModel):
    label: int
    bbox: tuple[float, float, float, float]
    origin: str | None = None
    mask: str | None = None


class Save(BaseModel):
    revision: int
    annotations: list[Shape] = Field(max_length=5000)
    state: str = Field(pattern="^(draft|done|empty)$")
    log: dict = Field(default_factory=dict)


def one(c, query, args):
    row = c.execute(query, args).fetchone()
    if row is None:
        raise HTTPException(404, "Record unavailable")
    return dict(row)


def labels(c, pid):
    rows = c.execute("SELECT * FROM label WHERE project=? ORDER BY id", (pid,))
    return [{**dict(row), "coco": json.loads(row["coco"])} for row in rows]


def metadata(c, aid):
    return one(
        c,
        "SELECT id,project,name,width,height,media,annotations,state,revision FROM asset WHERE id=?",
        (aid,),
    )


def image(c, aid):
    raw = one(c, "SELECT pixels FROM asset WHERE id=?", (aid,))["pixels"]
    return Image.open(io.BytesIO(raw)).convert("RGB")


def checked_box(box, row):
    x, y, w, h = box
    if (
        not all(map(math.isfinite, box))
        or min(w, h) <= 0
        or min(x, y) < 0
        or x + w > row["width"] + 0.001
        or y + h > row["height"] + 0.001
    ):
        raise HTTPException(422, "Geometry falls outside the image")
    return list(box)


def record(c, aid, kind, value):
    key = str(uuid4())
    c.execute(
        "INSERT INTO proposal VALUES(?,?,?,?)",
        (key, aid, kind, json.dumps(value, allow_nan=False)),
    )
    return key


def annotation_record(c, aid, kind, key):
    return json.loads(
        one(
            c,
            "SELECT payload FROM proposal WHERE asset=? AND kind=? AND id=?",
            (aid, kind, key),
        )["payload"]
    )


@app.get("/")
def home():
    return FileResponse(STATIC / "index.html")


@app.get("/healthz", include_in_schema=False)
def health():
    with db() as c:
        c.execute("SELECT 1 FROM project LIMIT 1").fetchone()
    return {"status": "ready", "models_loaded": models.loaded, "device": str(models.device)}


@app.get("/api/projects")
def projects():
    with db() as c:
        return [dict(r) for r in c.execute("SELECT * FROM project ORDER BY id")]


@app.post("/api/projects")
def project(p: Project):
    if not p.name.strip():
        raise HTTPException(422, "Enter a project name")
    with db() as c:
        return {
            "id": c.execute(
                "INSERT INTO project(name) VALUES(?)", (p.name.strip(),)
            ).lastrowid
        }


@app.post("/api/examples/inspection", status_code=201)
def inspection_example():
    fixtures = Path(__file__).resolve().parent.parent / "demo" / "images"
    assets = []
    for name, fixture in (
        ("Inspection sheet with QR code.png", "inspection-0.png"),
        ("Blank inspection sheet.png", "inspection-1.png"),
    ):
        try:
            pixels = (fixtures / fixture).read_bytes()
            with Image.open(io.BytesIO(pixels)) as photo:
                assets.append((name, pixels, *photo.size))
        except OSError as error:
            raise HTTPException(503, "The example images are missing.") from error
    with db() as c:
        pid = c.execute(
            "INSERT INTO project(name) VALUES(?)", ("Inspection example",)
        ).lastrowid
        c.execute(
            "INSERT INTO label(project,name,description,coco) VALUES(?,?,?,?)",
            (pid, "QR code", "", "[]"),
        )
        c.executemany(
            "INSERT INTO asset(project,name,pixels,width,height,media) VALUES(?,?,?,?,?,?)",
            [(pid, *asset, '{"fixture":"inspection"}') for asset in assets],
        )
    return {"id": pid}


@app.get("/api/projects/{pid}")
def overview(pid: int):
    with db() as c:
        p = one(c, "SELECT * FROM project WHERE id=?", (pid,))
        assets = [
            dict(r)
            for r in c.execute(
                "SELECT id,name,state FROM asset WHERE project=? ORDER BY id", (pid,)
            )
        ]
        thresholds = c.execute(
            "SELECT own AS own_threshold,text AS text_threshold FROM settings WHERE project=?",
            (pid,),
        ).fetchone()
        return {
            **p,
            "labels": labels(c, pid),
            "assets": assets,
            "thresholds": dict(thresholds) if thresholds else Assist().model_dump(),
        }


@app.put("/api/projects/{pid}/thresholds")
def update_thresholds(pid: int, values: Assist):
    with db() as c:
        one(c, "SELECT id FROM project WHERE id=?", (pid,))
        c.execute(
            "INSERT INTO settings VALUES(?,?,?) ON CONFLICT(project) DO UPDATE SET own=excluded.own,text=excluded.text",
            (pid, values.own_threshold, values.text_threshold),
        )
        return values


@app.post("/api/projects/{pid}/labels")
@app.put("/api/projects/{pid}/labels/{lid}")
def set_label(pid: int, p: Label, lid: int | None = None):
    if not p.name.strip():
        raise HTTPException(422, "Enter a label name")
    aliases = list(dict.fromkeys(s.strip().casefold() for s in p.coco if s.strip()))
    values = (p.name.strip(), p.description.strip(), json.dumps(aliases))
    with db() as c:
        one(c, "SELECT id FROM project WHERE id=?", (pid,))
        try:
            if lid is None:
                lid = c.execute(
                    "INSERT INTO label(name,description,coco,project) VALUES(?,?,?,?)",
                    (*values, pid),
                ).lastrowid
            else:
                one(c, "SELECT id FROM label WHERE id=? AND project=?", (lid, pid))
                c.execute(
                    "UPDATE label SET name=?,description=?,coco=? WHERE id=?",
                    (*values, lid),
                )
        except sqlite3.IntegrityError:
            raise HTTPException(409, "This project already has that label")
        return {"id": lid}


@app.post("/api/projects/{pid}/assets")
def upload(
    pid: int, file: UploadFile = File(), video: str = Form(""), time_s: float = Form(0)
):
    raw = file.file.read(32 * 1024 * 1024 + 1)
    if len(raw) > 32 * 1024 * 1024:
        raise HTTPException(413, "Maximum upload size is 32 MiB per image")
    try:
        with Image.open(io.BytesIO(raw)) as source:
            if source.width * source.height > 32_000_000:
                raise HTTPException(413, "Maximum raster size is 32 megapixels")
            normalized = ImageOps.exif_transpose(source).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise HTTPException(422, "Choose a readable raster image")
    if not math.isfinite(time_s) or time_s < 0:
        raise HTTPException(422, "Invalid frame time")
    encoded = io.BytesIO()
    normalized.save(encoded, format="PNG")
    media = {"video": Path(video).name, "time_s": time_s} if video else {}
    with db() as c:
        one(c, "SELECT id FROM project WHERE id=?", (pid,))
        aid = c.execute(
            "INSERT INTO asset(project,name,pixels,width,height,media) VALUES(?,?,?,?,?,?)",
            (
                pid,
                Path(file.filename or "image").name,
                encoded.getvalue(),
                *normalized.size,
                json.dumps(media),
            ),
        ).lastrowid
        return {"id": aid}


@app.post("/api/video/detect")
def detect_video(
    file: UploadFile = File(),
    clip: str = Form(pattern=r"^[a-f0-9]{32}$"),
    video: str = Form(min_length=1, max_length=255),
    time_s: float = Form(ge=0, le=10_000_000),
    focus: str = Form("", max_length=500),
):
    photo, digest = read_frame(file)
    prompts = focus_prompts(focus)
    if not models.lock.acquire(blocking=False):
        raise HTTPException(429, "Local models are busy. Playback will retry.")
    try:
        started = perf_counter()
        detections = models.video_candidates(photo, prompts)
        seconds = perf_counter() - started
    except (FileNotFoundError, OSError) as error:
        raise HTTPException(503, "The local video detector is unavailable.") from error
    finally:
        models.lock.release()
    filename = video.replace("\\", "/").rsplit("/", 1)[-1] or "Video"
    media = {
        "clip": clip,
        "video": filename,
        "time_s": time_s,
        "focus": prompts,
    }
    return {
        "size": list(photo.size),
        "time_s": time_s,
        "detections": detections,
        "seconds": round(seconds, 3),
        "ticket": issue_ticket({"digest": digest, "media": media, "detections": detections}),
    }


@app.post("/api/projects/{pid}/video-samples")
def save_video_sample(
    pid: int, file: UploadFile = File(), ticket: str = Form(max_length=60_000)
):
    photo, digest = read_frame(file)
    payload = verify_ticket(ticket, digest)
    clip, time_s = payload["media"]["clip"], payload["media"]["time_s"]
    time_ms = round(time_s * 1000)
    media = {**payload["media"], "sampled_by": "Annodesk video preview"}
    width, height = photo.size
    buffer = io.BytesIO()
    photo.save(buffer, format="PNG")
    with db() as c:
        c.execute("BEGIN IMMEDIATE")
        one(c, "SELECT id FROM project WHERE id=?", (pid,))
        existing = c.execute(
            "SELECT asset FROM video_sample WHERE project=? AND clip=? AND time_ms=?",
            (pid, clip, time_ms),
        ).fetchone()
        if existing:
            return {"id": existing["asset"], "saved": False}
        aid = c.execute(
            "INSERT INTO asset(project,name,pixels,width,height,media) VALUES(?,?,?,?,?,?)",
            (
                pid, f"{media['video']} · {time_s:.3f}s.png",
                buffer.getvalue(), width, height, json.dumps(media),
            ),
        ).lastrowid
        schema = {label["name"].casefold(): label for label in labels(c, pid)}
        shapes = []
        for detection in payload["detections"]:
            name = detection["name"]
            key = name.casefold()
            if key not in schema:
                lid = c.execute(
                    "INSERT INTO label(project,name,description,coco) VALUES(?,?,?,?)",
                    (pid, name, detection["description"], "[]"),
                ).lastrowid
                schema[key] = {"id": lid, "name": name, "description": detection["description"], "coco": []}
            label = schema[key]
            proposal = {
                **detection, "label": label["id"],
                "bbox": checked_box(detection["bbox"], {"width": width, "height": height}),
                "project_label": {key: label[key] for key in ("name", "description", "coco")},
                "video_time_s": time_s,
            }
            origin = record(c, aid, "box", proposal)
            shapes.append({**proposal, "origin": origin, "mask": None, "proposal": proposal})
        state = "suggested" if shapes else "pending"
        c.execute("UPDATE asset SET annotations=?,state=? WHERE id=?", (json.dumps(shapes), state, aid))
        c.execute("INSERT INTO video_sample VALUES(?,?,?,?)", (pid, clip, time_ms, aid))
        return {"id": aid, "saved": True, "state": state}


@app.get("/api/assets/{aid}")
def asset(aid: int):
    with db() as c:
        row = metadata(c, aid)
        shapes = json.loads(row["annotations"])
        for shape in shapes:
            if shape.get("mask"):
                shape["segmentation"] = annotation_record(
                    c, aid, "mask", shape["mask"]
                )["segmentation"]
        return {**row, "media": json.loads(row["media"]), "annotations": shapes}


@app.get("/api/assets/{aid}/pixels")
def pixels(aid: int):
    with db() as c:
        return Response(
            one(c, "SELECT pixels FROM asset WHERE id=?", (aid,))["pixels"],
            media_type="image/png",
        )


@app.get("/api/assets/{aid}/thumbnail")
def thumbnail(aid: int):
    with db() as c:
        photo = image(c, aid)
    photo.thumbnail((144, 108))
    buffer = io.BytesIO()
    photo.save(buffer, format="JPEG", quality=80)
    return Response(
        buffer.getvalue(),
        media_type="image/jpeg",
        headers={"Cache-Control": "private, max-age=3600"},
    )


@app.post("/api/assets/{aid}/assist")
def assist(aid: int, options: Assist):
    with db() as c:
        row = metadata(c, aid)
        schema = labels(c, row["project"])
        photo = image(c, aid)
    if not schema:
        raise HTTPException(422, "Add a project label first")
    try:
        with models.lock:
            start = perf_counter()
            proposals = models.propose(
                photo, schema, options.own_threshold, options.text_threshold
            )
            elapsed = perf_counter() - start
    except (FileNotFoundError, OSError) as e:
        raise HTTPException(503, f"Local model is unavailable: {e}")
    except ValueError as e:
        raise HTTPException(422, str(e))
    with db() as c:
        for p in proposals:
            p["threshold"] = (
                options.own_threshold
                if p["source"] == "Annodesk"
                else options.text_threshold
            )
            label = next(l for l in schema if l["id"] == p["label"])
            p["project_label"] = {k: label[k] for k in ("name", "description", "coco")}
            p["origin"] = record(c, aid, "box", p)
        return {"proposals": proposals, "seconds": elapsed}


@app.post("/api/assets/{aid}/batch-assist")
def batch_assist(aid: int, options: Assist):
    with db() as c:
        before = metadata(c, aid)
        if before["state"] != "pending":
            return {"state": before["state"], "processed": False}
    result = assist(aid, options)
    shapes = [
        {**p, "mask": None, "proposal": {k: v for k, v in p.items() if k != "origin"}}
        for p in result["proposals"]
    ]
    state = "suggested" if shapes else "no suggestions"
    with db() as c:
        changed = c.execute(
            "UPDATE asset SET annotations=?,state=?,revision=revision+1 WHERE id=? AND revision=? AND state='pending'",
            (json.dumps(shapes), state, aid, before["revision"]),
        ).rowcount
        if changed:
            c.execute(
                "INSERT INTO event(asset,payload) VALUES(?,?)",
                (
                    aid,
                    json.dumps(
                        {
                            "state": state,
                            "seconds": result["seconds"],
                            "automated": True,
                        }
                    ),
                ),
            )
        return {"state": metadata(c, aid)["state"], "processed": bool(changed)}


@app.post("/api/assets/{aid}/segment")
def segment(aid: int, p: Prompt):
    with db() as c:
        row = metadata(c, aid)
        photo = image(c, aid)
    if (p.point is None) == (p.box is None):
        raise HTTPException(422, "Choose one point or box")
    if p.box:
        checked_box(p.box, row)
    if p.point and not (
        0 <= p.point[0] < photo.width and 0 <= p.point[1] < photo.height
    ):
        raise HTTPException(422, "Point outside image")
    try:
        with models.lock:
            result, _ = models.segment(photo, p.box, p.point)
    except (FileNotFoundError, OSError) as e:
        raise HTTPException(503, f"Local mask model is unavailable: {e}")
    except ValueError as e:
        raise HTTPException(422, str(e))
    with db() as c:
        return {**result, "mask": record(c, aid, "mask", result)}


@app.put("/api/assets/{aid}")
def save(aid: int, request: Save):
    with db() as c:
        c.execute("BEGIN IMMEDIATE")
        row = metadata(c, aid)
        if row["revision"] != request.revision:
            raise HTTPException(409, "Image changed. Reopen it before saving.")
        schema = {v["id"] for v in labels(c, row["project"])}
        if (
            request.state == "empty"
            and request.annotations
            or request.state == "done"
            and not request.annotations
        ):
            raise HTTPException(
                422, "Choose the correct completion state for this image"
            )
        shapes = []
        for item in request.annotations:
            if item.label not in schema:
                raise HTTPException(422, "Unknown project label")
            box = checked_box(item.bbox, row)
            shape = dict(label=item.label, bbox=box, origin=item.origin, mask=item.mask)
            if item.origin:
                shape["proposal"] = annotation_record(c, aid, "box", item.origin)
            if item.mask:
                mask = annotation_record(c, aid, "mask", item.mask)
                if any(abs(a - b) > 0.001 for a, b in zip(box, mask["bbox"])):
                    raise HTTPException(
                        422, "Remove the old mask before changing its box"
                    )
            shapes.append(shape)
        c.execute(
            "UPDATE asset SET annotations=?,state=?,revision=revision+1 WHERE id=?",
            (json.dumps(shapes), request.state, aid),
        )
        c.execute(
            "INSERT INTO event(asset,payload) VALUES(?,?)",
            (aid, json.dumps({"state": request.state, **{"telemetry": request.log}})),
        )
        return {"revision": request.revision + 1}


@app.get("/api/projects/{pid}/export")
def export(pid: int, include_suggestions: bool = False):
    stream = io.BytesIO()
    with db() as c, ZipFile(stream, "w", ZIP_DEFLATED) as out:
        c.execute("BEGIN")
        project = one(c, "SELECT name FROM project WHERE id=?", (pid,))
        schema = labels(c, pid)
        coco = {
            "info": {"description": project["name"]},
            "images": [],
            "annotations": [],
            "categories": [{"id": l["id"], "name": l["name"]} for l in schema],
        }
        audit = {
            "labels": schema,
            "includes_unreviewed_suggestions": include_suggestions,
            "images": [],
        }
        for r in c.execute(
            "SELECT id,name,state,media,width,height,annotations FROM asset WHERE project=? ORDER BY id",
            (pid,),
        ):
            included = r["state"] in ("done", "empty") or (
                include_suggestions and r["state"] == "suggested"
            )
            entry = {
                "id": r["id"],
                "name": r["name"],
                "state": r["state"],
                "media": json.loads(r["media"]),
                "included": included,
                "events": [
                    dict(t)
                    for t in c.execute(
                        "SELECT ts,payload FROM event WHERE asset=?", (r["id"],)
                    )
                ],
            }
            audit["images"].append(entry)
            if not included:
                continue
            filename = f"images/{r['id']:06}.png"
            out.writestr(
                filename,
                one(c, "SELECT pixels FROM asset WHERE id=?", (r["id"],))["pixels"],
            )
            coco["images"].append(
                {
                    "id": r["id"],
                    "width": r["width"],
                    "height": r["height"],
                    "file_name": filename,
                }
            )
            shapes = json.loads(r["annotations"])
            entry["annotations"] = shapes
            for s in shapes:
                annotation = {
                    "id": len(coco["annotations"]) + 1,
                    "image_id": r["id"],
                    "category_id": s["label"],
                    "bbox": s["bbox"],
                    "area": s["bbox"][2] * s["bbox"][3],
                    "iscrowd": 0,
                }
                if s.get("mask"):
                    mask = annotation_record(c, r["id"], "mask", s["mask"])
                    annotation.update(
                        area=mask["area"], segmentation=mask["segmentation"]
                    )
                    s["mask_revision"] = mask["mask_revision"]
                coco["annotations"].append(annotation)
        if not coco["images"]:
            raise HTTPException(
                409, "Finish an image or confirm an empty image before exporting"
            )
        out.writestr("annotations.json", json.dumps(coco))
        out.writestr("provenance.json", json.dumps(audit))
    return Response(
        stream.getvalue(),
        media_type="application/zip",
        headers={
            "Content-Disposition": f'attachment; filename="annodesk-project-{pid}.zip"'
        },
    )
