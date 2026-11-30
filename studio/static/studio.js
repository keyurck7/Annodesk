"use strict";
const $ = (id) => document.getElementById(id),
  canvas = $("canvas"),
  ctx = canvas.getContext("2d");
let project,
  asset,
  photo,
  shapes = [],
  selected = -1,
  tool = "draw",
  drag = null,
  dirty = false,
  undo = [],
  busy = false;
let videoName = "",
  formAction,
  imageGeneration = 0,
  began = 0,
  actions = 0,
  usedAI = false,
  modelWait = 0;
const maskCache = new Map(),
  palette = ["#7ef3a8", "#ffd071", "#66daff", "#e9a0ff", "#ff9899"];
function status(s) {
  $("status").textContent = s;
}
async function api(path, method = "GET", body) {
  const multipart = body instanceof FormData;
  const res = await fetch(path, {
    method,
    headers: body && !multipart ? { "Content-Type": "application/json" } : {},
    body: body ? (multipart ? body : JSON.stringify(body)) : undefined,
  });
  if (!res.ok) {
    const e = await res.json().catch(() => ({}));
    throw Error(typeof e.detail === "string" ? e.detail : res.statusText);
  }
  return res.json();
}
function bind(id, fn) {
  $(id).addEventListener("click", () => run(fn));
}
async function run(fn) {
  if (busy) return;
  busy = true;
  $("frame").disabled = true;
  try {
    await fn();
  } catch (e) {
    status(e.message);
  } finally {
    busy = false;
    $("frame").disabled = false;
  }
}
const activeLabel = () => Number($("labels").value);
const labelName = (id) => project?.labels.find((l) => l.id === id)?.name || "";
function itemButton(container, text, chosen, fn, cls) {
  const b = document.createElement("button");
  b.textContent = text;
  b.className = cls + (chosen ? " active" : "");
  b.onclick = () => run(fn);
  container.append(b);
}
function schema() {
  if (!project) throw Error("Create a project first.");
  if (!activeLabel()) throw Error("Add a project label first.");
}
function requireImage() {
  if (!asset || !photo) throw Error("Import or select an image first.");
}
function requireSelection() {
  requireImage();
  if (!shapes[selected]) throw Error("Select an annotation first.");
}
async function save(state = "draft") {
  requireImage();
  const payload = {
    annotations: shapes.map(({ label, bbox, origin, mask }) => ({
      label,
      bbox,
      origin,
      mask,
    })),
    revision: asset.revision,
    state,
    log: {
      elapsed_seconds: (performance.now() - began) / 1000,
      actions,
      used_ai: usedAI,
      inference_wait_s: modelWait,
    },
  };
  const r = await api("/api/assets/" + asset.id, "PUT", payload);
  asset.revision = r.revision;
  asset.state = state;
  dirty = false;
  await loadProject(project.id);
  $("assetState").textContent = state;
  status("Saved · " + state);
}
async function leave() {
  if (dirty) await save("draft");
}
async function allProjects(pid) {
  let p = await api("/api/projects");
  $("projects").replaceChildren(...p.map((i) => new Option(i.name, i.id)));
  if (p.length) await switchProject(pid || p[0].id);
}
async function loadProject(id) {
  const old = activeLabel();
  project = await api("/api/projects/" + id);
  $("projects").value = id;
  $("ownThreshold").value = project.thresholds.own_threshold;
  $("textThreshold").value = project.thresholds.text_threshold;
  $("labels").replaceChildren(
    ...project.labels.map((l) => new Option(l.name, l.id)),
  );
  if (project.labels.some((l) => l.id === old)) $("labels").value = old;
  $("assets").replaceChildren();
  for (const a of project.assets)
    itemButton(
      $("assets"),
      a.name + " · " + a.state,
      a.id === asset?.id,
      () => openAsset(a.id),
      "asset",
    );
  $("export").href = "/api/projects/" + id + "/export";
}
async function switchProject(id) {
  await leave();
  asset = null;
  photo = null;
  shapes = [];
  undo = [];
  selected = -1;
  dirty = false;
  maskCache.clear();
  await loadProject(id);
  $("title").textContent = project.name;
  $("assetState").textContent = "Workspace";
  render();
  if (project.assets.length) await openAsset(project.assets[0].id);
}
async function openAsset(id) {
  await leave();
  const next = await api("/api/assets/" + id);
  const img = new Image();
  img.src = "/api/assets/" + id + "/pixels";
  await img.decode();
  asset = next;
  photo = img;
  imageGeneration++;
  shapes = asset.annotations;
  selected = -1;
  undo = [];
  dirty = false;
  maskCache.clear();
  began = performance.now();
  actions = 0;
  usedAI = false;
  modelWait = 0;
  $("title").textContent = asset.name;
  $("assetState").textContent = asset.state;
  canvas.width = asset.width;
  canvas.height = asset.height;
  await loadProject(project.id);
  render();
  status("Ready");
}
function remember() {
  undo.push(structuredClone(shapes));
  if (undo.length > 25) undo.shift();
  dirty = true;
  actions++;
}
function updateObjects() {
  $("objects").replaceChildren();
  shapes.forEach((s, i) =>
    itemButton(
      $("objects"),
      labelName(s.label) +
        " · " +
        (s.mask ? "mask" : s.source || s.proposal?.source || "box"),
      i === selected,
      () => {
        selected = i;
        render();
      },
      "obj",
    ),
  );
  $("count").textContent = shapes.length;
}
function getMask(shape) {
  if (maskCache.has(shape.mask)) return maskCache.get(shape.mask);
  const {
    counts,
    size: [h, w],
  } = shape.segmentation;
  const layer = document.createElement("canvas");
  layer.width = w;
  layer.height = h;
  const lc = layer.getContext("2d"),
    im = lc.createImageData(w, h);
  let pos = 0,
    off = 0;
  const lengths = [];
  while (off < counts.length) {
    let v = 0,
      b,
      shift = 0;
    do {
      b = counts.charCodeAt(off++) - 48;
      v |= (b & 31) << shift;
      shift += 5;
    } while (b & 32);
    if (b & 16) v |= -1 << shift;
    if (lengths.length > 2) v += lengths[lengths.length - 2];
    lengths.push(v);
    if (lengths.length % 2 === 0)
      for (let i = pos; i < pos + v; i++) {
        const k = ((i % h) * w + Math.floor(i / h)) * 4;
        im.data[k] = 65;
        im.data[k + 1] = 230;
        im.data[k + 2] = 155;
        im.data[k + 3] = 95;
      }
    pos += v;
  }
  lc.putImageData(im, 0, 0);
  if (maskCache.size >= 12) maskCache.delete(maskCache.keys().next().value);
  maskCache.set(shape.mask, layer);
  return layer;
}
function paint() {
  if (!photo) return;
  ctx.drawImage(photo, 0, 0);
  const unit = canvas.width / (canvas.clientWidth || canvas.width);
  for (const [i, s] of shapes.entries()) {
    const [x, y, w, h] = s.bbox;
    ctx.strokeStyle = palette[s.label % palette.length];
    ctx.lineWidth = (i === selected ? 3 : 2) * unit;
    if (s.segmentation) ctx.drawImage(getMask(s), 0, 0);
    ctx.strokeRect(x, y, w, h);
    if (i === selected) {
      ctx.fillStyle = ctx.strokeStyle;
      ctx.fillRect(x + w - 5 * unit, y + h - 5 * unit, 10 * unit, 10 * unit);
    }
    ctx.font = "bold " + Math.round(12 * unit) + "px sans-serif";
    const name = labelName(s.label),
      by = Math.max(0, y - 18 * unit);
    ctx.fillStyle = ctx.strokeStyle;
    ctx.fillRect(x, by, ctx.measureText(name).width + 8 * unit, 18 * unit);
    ctx.fillStyle = "#102732";
    ctx.fillText(name, x + 4 * unit, by + 13 * unit);
  }
  if (drag && tool === "draw") {
    ctx.strokeStyle = "#fff";
    ctx.lineWidth = 2 * unit;
    ctx.strokeRect(drag.x, drag.y, drag.dx || 0, drag.dy || 0);
  }
}
function render() {
  canvas.hidden = !photo;
  $("empty").hidden = !!photo;
  updateObjects();
  paint();
}
function coords(e) {
  const r = canvas.getBoundingClientRect();
  return [
    Math.max(
      0,
      Math.min(canvas.width, ((e.clientX - r.left) * canvas.width) / r.width),
    ),
    Math.max(
      0,
      Math.min(canvas.height, ((e.clientY - r.top) * canvas.height) / r.height),
    ),
  ];
}
for (const id of ["draw", "edit", "point"])
  bind(id, () => {
    tool = id;
    for (const k of ["draw", "edit", "point"])
      $(k).setAttribute("aria-pressed", k === id);
    status(
      id === "edit"
        ? "Drag a box to move it, or its lower-right handle to resize."
        : id === "point"
          ? "Click inside an object for the active label."
          : "Drag to draw a box.",
    );
  });
async function segment(prompt, index) {
  requireImage();
  schema();
  status("Computing mask locally…");
  const start = performance.now(),
    generation = imageGeneration;
  const r = await api("/api/assets/" + asset.id + "/segment", "POST", prompt);
  if (generation !== imageGeneration) return;
  modelWait += (performance.now() - start) / 1000;
  usedAI = true;
  remember();
  if (index < 0) {
    shapes.push({ label: activeLabel(), ...r });
    selected = shapes.length - 1;
  } else {
    Object.assign(shapes[index], r);
    selected = index;
  }
  render();
  status("Mask ready · undo to restore");
}
canvas.onpointerdown = (e) => {
  if (busy || !photo) return;
  try {
    schema();
  } catch (err) {
    status(err.message);
    return;
  }
  const [x, y] = coords(e);
  if (tool === "point") {
    run(() =>
      segment(
        {
          point: [
            Math.min(x, canvas.width - 1),
            Math.min(y, canvas.height - 1),
          ],
        },
        -1,
      ),
    );
    return;
  }
  canvas.setPointerCapture(e.pointerId);
  drag = { x, y };
  if (tool === "edit") {
    const hit = shapes.findLastIndex((s) => {
      const [a, b, w, h] = s.bbox;
      return x >= a && y >= b && x <= a + w && y <= b + h;
    });
    if (hit < 0) {
      drag = null;
      return;
    }
    selected = hit;
    const b = shapes[hit].bbox;
    const tol = (12 * canvas.width) / canvas.clientWidth;
    drag.base = [...b];
    drag.resize =
      Math.abs(x - b[0] - b[2]) <= tol && Math.abs(y - b[1] - b[3]) <= tol;
    render();
  }
};
canvas.onpointermove = (e) => {
  if (!drag) return;
  const [x, y] = coords(e);
  drag.dx = x - drag.x;
  drag.dy = y - drag.y;
  if (tool === "edit" && Math.abs(drag.dx) + Math.abs(drag.dy) > 0.1) {
    if (!drag.changed) {
      remember();
      drag.changed = true;
    }
    const [a, b, w, h] = drag.base;
    const s = shapes[selected];
    s.bbox = drag.resize
      ? [
          a,
          b,
          Math.max(1, Math.min(canvas.width - a, w + drag.dx)),
          Math.max(1, Math.min(canvas.height - b, h + drag.dy)),
        ]
      : [
          Math.max(0, Math.min(canvas.width - w, a + drag.dx)),
          Math.max(0, Math.min(canvas.height - h, b + drag.dy)),
          w,
          h,
        ];
    delete s.mask;
    delete s.segmentation;
  }
  paint();
};
canvas.onpointerup = (e) => {
  if (!drag) return;
  const [x, y] = coords(e);
  if (
    tool === "draw" &&
    Math.abs(x - drag.x) >= 1 &&
    Math.abs(y - drag.y) >= 1
  ) {
    remember();
    shapes.push({
      label: activeLabel(),
      bbox: [
        Math.min(x, drag.x),
        Math.min(y, drag.y),
        Math.abs(x - drag.x),
        Math.abs(y - drag.y),
      ],
    });
    selected = shapes.length - 1;
  }
  drag = null;
  render();
};
canvas.onpointercancel = () => {
  drag = null;
  render();
};
bind("auto", async () => {
  requireImage();
  schema();
  if (shapes.length) {
    status(
      "Auto-label starts on an empty image. Save or edit the current annotations.",
    );
    return;
  }
  status("Finding objects locally…");
  const start = performance.now();
  const r = await api("/api/assets/" + asset.id + "/assist", "POST", {
    own_threshold: Number($("ownThreshold").value),
    text_threshold: Number($("textThreshold").value),
  });
  usedAI = true;
  modelWait += (performance.now() - start) / 1000;
  remember();
  shapes = r.proposals;
  selected = shapes.length ? 0 : -1;
  render();
  status(shapes.length + " suggestions · " + r.seconds.toFixed(1) + " s");
});
bind("refine", () => {
  requireSelection();
  return segment({ box: shapes[selected].bbox }, selected);
});
bind("relabel", () => {
  requireSelection();
  schema();
  remember();
  shapes[selected].label = activeLabel();
  render();
});
bind("remove", () => {
  requireSelection();
  remember();
  shapes.splice(selected, 1);
  selected = -1;
  render();
});
bind("undo", () => {
  if (!undo.length) return;
  shapes = undo.pop();
  dirty = true;
  actions++;
  selected = -1;
  render();
});
bind("draft", () => save("draft"));
bind("finish", () => {
  requireImage();
  if (
    !shapes.length &&
    !confirm("Confirm that this image contains none of the project labels?")
  )
    return;
  return save(shapes.length ? "done" : "empty");
});
async function exportZip(withDrafts) {
  if (!project) return;
  await leave();
  const r = await fetch(
    "/api/projects/" +
      project.id +
      "/export" +
      (withDrafts ? "?include_suggestions=true" : ""),
  );
  if (!r.ok) throw Error((await r.json()).detail);
  const link = document.createElement("a");
  link.href = URL.createObjectURL(await r.blob());
  link.download = "annodesk-project-" + project.id + ".zip";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 10000);
  status(
    withDrafts
      ? "Exported with unreviewed AI drafts."
      : "Exported finished images and annotations.",
  );
}
$("export").onclick = (e) => {
  e.preventDefault();
  run(() => exportZip(false));
};
bind("exportAI", () => exportZip(true));
function form(mode) {
  if (mode !== "project" && !project) throw Error("Create a project first.");
  if (mode === "edit" && !activeLabel()) throw Error("Add a label first.");
  formAction = mode;
  const l =
    mode === "edit" ? project.labels.find((l) => l.id === activeLabel()) : {};
  $("formTitle").textContent = {
    project: "New project",
    add: "Add label",
    edit: "Edit label",
  }[mode];
  $("fieldName").value = l.name || "";
  $("description").value = l.description || "";
  $("aliases").value = (l.coco || []).join(", ");
  $("labelFields").hidden = mode === "project";
  $("settings").showModal();
  $("fieldName").focus();
}
bind("newProject", () => form("project"));
bind("addLabel", () => form("add"));
bind("editLabel", () => form("edit"));
bind("cancel", () => $("settings").close());
$("config").onsubmit = (e) => {
  e.preventDefault();
  run(async () => {
    const name = $("fieldName").value.trim();
    if (formAction === "project") {
      await leave();
      const p = await api("/api/projects", "POST", { name });
      await allProjects(p.id);
    } else {
      const edit = formAction === "edit";
      const l = await api(
        "/api/projects/" +
          project.id +
          "/labels" +
          (edit ? "/" + activeLabel() : ""),
        edit ? "PUT" : "POST",
        {
          name,
          description: $("description").value.trim(),
          coco: $("aliases")
            .value.split(",")
            .map((s) => s.trim())
            .filter(Boolean),
        },
      );
      await loadProject(project.id);
      $("labels").value = l.id;
      render();
    }
    $("settings").close();
    status("Saved");
  });
};
$("projects").onchange = (e) =>
  run(() => switchProject(Number(e.target.value)));
async function upload(file, video = "", time = 0) {
  if (!project) throw Error("Create a project first.");
  const form = new FormData();
  form.append("file", file, file.name);
  form.append("video", video);
  form.append("time_s", String(time));
  return api("/api/projects/" + project.id + "/assets", "POST", form);
}
$("upload").onchange = (e) =>
  run(async () => {
    const files = [...e.target.files];
    let first;
    for (const f of files) {
      const r = await upload(f);
      first ??= r.id;
    }
    e.target.value = "";
    if (first) await openAsset(first);
  });
$("videoFile").onchange = (e) => {
  const f = e.target.files[0];
  if (!f) return;
  if ($("video").src) URL.revokeObjectURL($("video").src);
  videoName = f.name;
  $("video").src = URL.createObjectURL(f);
  $("video").hidden = false;
  $("frame").hidden = false;
};
bind("frame", async () => {
  const v = $("video");
  if (v.readyState < 2) throw Error("Wait until the frame is visible.");
  v.pause();
  const t = v.currentTime,
    c = document.createElement("canvas");
  c.width = v.videoWidth;
  c.height = v.videoHeight;
  c.getContext("2d").drawImage(v, 0, 0);
  const blob = await new Promise((ok) => c.toBlob(ok, "image/png"));
  const r = await upload(
    new File([blob], videoName + "-" + t.toFixed(3) + ".png"),
    videoName,
    t,
  );
  await openAsset(r.id);
});
window.addEventListener("beforeunload", (e) => {
  if (dirty) {
    e.preventDefault();
    e.returnValue = "";
  }
});
window.addEventListener("resize", paint);
run(() => allProjects());

bind("batch", async () => {
  schema();
  await leave();
  const pending = project.assets.filter((a) => a.state === "pending");
  if (!pending.length) {
    status("No pending images in this project.");
    return;
  }
  const open = asset?.id;
  let count = 0;
  try {
    for (const a of pending) {
      status(
        "Auto-labeling " +
          (count + 1) +
          " of " +
          pending.length +
          " · " +
          a.name,
      );
      await api("/api/assets/" + a.id + "/batch-assist", "POST", {
        own_threshold: Number($("ownThreshold").value),
        text_threshold: Number($("textThreshold").value),
      });
      count++;
    }
  } finally {
    await loadProject(project.id);
    if (open) await openAsset(open);
  }
  status(
    count + " images processed · export AI drafts or review selected images.",
  );
});

for (const id of ["ownThreshold", "textThreshold"])
  $(id).onchange = () =>
    run(async () => {
      if (!project) return;
      await api("/api/projects/" + project.id + "/thresholds", "PUT", {
        own_threshold: Number($("ownThreshold").value),
        text_threshold: Number($("textThreshold").value),
      });
      status("Project thresholds saved.");
    });
