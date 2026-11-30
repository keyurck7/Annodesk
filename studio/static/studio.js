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
const surface = $("surface");
const view = { scale: 1, x: 0, y: 0 };
let spacePan = false, panDrag = null;
const reviewed = (state) => state === "done" || state === "empty";
const stateNames = {
  pending: "To annotate",
  draft: "Draft",
  suggested: "AI draft",
  "no suggestions": "Needs review",
  done: "Reviewed",
  empty: "Reviewed · empty",
};
const maskCache = new Map(),
  palette = ["#7ef3a8", "#ffd071", "#66daff", "#e9a0ff", "#ff9899"];
function status(s, kind = "") {
  $("status").textContent = s;
  $("status").dataset.kind = kind;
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
  refreshControls();
  try {
    await fn();
  } catch (e) {
    if ($("settings").open) {
      $("formError").textContent = e.message;
      $("formError").hidden = false;
    } else if ($("modelSettings").open) {
      $("thresholdError").textContent = e.message;
      $("thresholdError").hidden = false;
    }
    status(e.message, "error");
  } finally {
    busy = false;
    refreshControls();
  }
}
const activeLabel = () => Number($("labels").value);
const labelName = (id) => project?.labels.find((l) => l.id === id)?.name || "";
function span(className, text) {
  const node = document.createElement("span");
  node.className = className;
  if (text) node.textContent = text;
  return node;
}
function swatch(id) {
  const dot = span("swatch");
  dot.style.setProperty("--swatch", color(id));
  return dot;
}
function color(id) {
  return palette[id % palette.length];
}
function button(className, fn) {
  const node = document.createElement("button");
  node.type = "button";
  node.className = className;
  node.onclick = () => run(fn);
  return node;
}
function visibleAssets() {
  const filter = $("assetFilter").value;
  return (project?.assets || []).filter((a) =>
    filter === "all" || (filter === "reviewed") === reviewed(a.state),
  );
}
function drawFiles() {
  const list = visibleAssets();
  $("assets").replaceChildren();
  for (const a of list) {
    const selected = a.id === asset?.id;
    const row = button(selected ? "file-card active" : "file-card", () => openAsset(a.id));
    row.title = a.name;
    if (selected) row.setAttribute("aria-current", "true");
    const thumb = document.createElement("img");
    thumb.src = "/api/assets/" + a.id + "/thumbnail";
    thumb.alt = "";
    thumb.loading = "lazy";
    const info = span("file-info");
    const state = span("file-status", stateNames[a.state] || a.state);
    state.dataset.state = a.state;
    info.append(span("file-name", a.name), state);
    row.append(thumb, info);
    $("assets").append(row);
  }
  const total = project?.assets.length || 0;
  const complete = project?.assets.filter((a) => reviewed(a.state)).length || 0;
  $("fileEmpty").hidden = list.length > 0;
  $("fileEmpty").querySelector("span").textContent = total ? "No matching images" : "No images yet";
  $("fileControls").hidden = !total;
  $("imageCount").textContent = total;
  $("projectProgress").hidden = !total;
  $("reviewCount").textContent = complete + " / " + total;
  $("reviewProgress").max = total || 1;
  $("reviewProgress").value = complete;
  updatePagination();
}
function drawLabels() {
  const current = activeLabel();
  $("labelSwatch").style.setProperty("--swatch", current ? color(current) : "");
}
function updatePagination() {
  const list = project?.assets || [];
  const at = list.findIndex((a) => a.id === asset?.id);
  $("pagination").hidden = at < 0;
  $("imageIndex").textContent = (at + 1) + " / " + list.length;
  $("previousImage").disabled = busy || at < 1;
  $("nextImage").disabled = busy || at < 0 || at >= list.length - 1;
}
function refreshControls() {
  const hasImage = !!photo, hasLabels = !!project?.labels.length;
  const canDraw = hasImage && hasLabels;
  $("stageActions").hidden = !hasImage;
  $("toolRail").hidden = !hasImage;
  $("zoomBar").hidden = !hasImage;
  $("projects").disabled = busy || !$("projects").options.length || !$("projects").options[0].value;
  $("preferences").disabled = busy || !project;
  $("addLabel").disabled = busy || !project;
  $("labels").disabled = busy || !hasLabels;
  $("editLabel").disabled = busy || !hasLabels;
  $("auto").disabled = busy || !canDraw || shapes.length > 0;
  $("draft").disabled = busy || !hasImage;
  $("finish").disabled = busy || !hasImage;
  $("batch").disabled = busy || !hasLabels || !project.assets.some((a) => a.state === "pending");
  $("frame").disabled = busy || $("video").readyState < 2;
  $("undo").disabled = busy || !undo.length;
  $("draw").disabled = busy || !canDraw;
  $("point").disabled = busy || !canDraw;
  $("selectionTools").hidden = !hasImage || selected < 0 || selected >= shapes.length;
  $("objectsEmpty").hidden = shapes.length > 0;
  $("objectsEmpty").textContent = !hasImage
    ? "Open an image to see its objects."
    : !hasLabels
      ? "Add a label to start annotating."
      : "Draw a box or suggest labels to add an object.";
  updatePagination();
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
  showImageState(state);
  status("Saved · " + state);
}
async function leave() {
  if (dirty) await save("draft");
}
async function allProjects(pid) {
  const list = await api("/api/projects");
  $("projects").replaceChildren(
    ...(list.length ? list.map((i) => new Option(i.name, i.id)) : [new Option("No project", "")]),
  );
  if (list.length) await switchProject(pid || list[0].id);
  else render();
}
async function loadProject(id) {
  const active = activeLabel();
  project = await api("/api/projects/" + id);
  $("projects").value = id;
  $("ownThreshold").value = project.thresholds.own_threshold;
  $("textThreshold").value = project.thresholds.text_threshold;
  $("labels").replaceChildren(
    ...(project.labels.length ? project.labels.map((l) => new Option(l.name, l.id)) : [new Option("Add your first label", "")]),
  );
  if (project.labels.some((l) => l.id === active)) $("labels").value = active;
  drawLabels();
  drawFiles();
}
function showImageState(state) {
  $("assetState").dataset.state = state;
  $("assetState").textContent = stateNames[state] || "Workspace";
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
  $("imageSize").textContent = "";
  showImageState("");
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
  $("imageSize").textContent = asset.width + " × " + asset.height;
  showImageState(asset.state);
  canvas.width = asset.width;
  canvas.height = asset.height;
  resetViewport();
  await loadProject(project.id);
  render();
  status(project.labels.length ? "Ready" : "Add a label in the inspector to start annotating.");
}
function remember() {
  undo.push(structuredClone(shapes));
  if (undo.length > 25) undo.shift();
  dirty = true;
  actions++;
}
function updateObjects() {
  $("objects").replaceChildren();
  shapes.forEach((shape, index) => {
    const row = button(index === selected ? "obj active" : "obj", () => {
      selected = index;
      setTool("edit", false);
      render();
    });
    row.setAttribute("aria-pressed", index === selected);
    const source = shape.source || shape.proposal?.source;
    const confidence = Number.isFinite(shape.score) ? Math.round(shape.score * 100) + "%" : "AI";
    row.append(
      swatch(shape.label),
      span("obj-name", labelName(shape.label)),
      span("obj-type", shape.mask ? "Mask" : source ? confidence : "Box"),
    );
    if (source) row.title = "Suggested by " + source;
    $("objects").append(row);
  });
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
  const unit = canvas.width / (canvas.getBoundingClientRect().width || canvas.width);
  for (const [i, s] of shapes.entries()) {
    const [x, y, w, h] = s.bbox;
    ctx.strokeStyle = color(s.label);
    ctx.lineWidth = (i === selected ? 3 : 2) * unit;
    if (s.segmentation) ctx.drawImage(getMask(s), 0, 0);
    ctx.strokeRect(x, y, w, h);
    if (i === selected) {
      ctx.fillStyle = ctx.strokeStyle;
      for (const [cx, cy] of corners(s.bbox)) {
        ctx.fillRect(cx - 4 * unit, cy - 4 * unit, 8 * unit, 8 * unit);
      }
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
  if (!photo) {
    $("emptyTitle").textContent = project ? "Add your first image" : "Create a project to start";
    $("emptyHint").textContent = project
      ? "Drop images here, or choose files to annotate."
      : "Projects keep your images, labels, and annotations together.";
    $("emptyAction").textContent = project ? "Upload images" : "New project";
    if (!project) drawFiles();
  }
  refreshControls();
  updateObjects();
  paint();
}
function applyViewport() {
  if (!photo) return;
  const width = surface.clientWidth, height = surface.clientHeight;
  if (!width || !height) return;
  const marginX = width > 440 ? 118 : 70;
  const fitScale = Math.min(
    Math.max(1, width - marginX) / canvas.width,
    Math.max(1, height - 105) / canvas.height,
  );
  const fitWidth = canvas.width * fitScale;
  const fitHeight = canvas.height * fitScale;
  const limitX = Math.max(0, (fitWidth * view.scale + width) / 2 - 56);
  const limitY = Math.max(0, (fitHeight * view.scale + height) / 2 - 56);
  view.x = Math.max(-limitX, Math.min(limitX, view.x));
  view.y = Math.max(-limitY, Math.min(limitY, view.y));
  canvas.style.width = fitWidth + "px";
  canvas.style.setProperty("--pan-x", view.x + "px");
  canvas.style.setProperty("--pan-y", view.y + "px");
  canvas.style.setProperty("--scale", view.scale);
  $("zoomValue").textContent = Math.round(view.scale * 100) + "%";
  paint();
}
function resetViewport() {
  Object.assign(view, { scale: 1, x: 0, y: 0 });
  applyViewport();
}
function zoom(factor, anchor) {
  if (!photo) return;
  const before = view.scale;
  view.scale = Math.min(8, Math.max(.25, before * factor));
  if (anchor) {
    const rect = surface.getBoundingClientRect();
    const dx = anchor.clientX - rect.left - rect.width / 2;
    const dy = anchor.clientY - rect.top - rect.height / 2 + 8;
    view.x = dx - (dx - view.x) * view.scale / before;
    view.y = dy - (dy - view.y) * view.scale / before;
  }
  applyViewport();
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
const tools = ["draw", "edit", "point", "pan"];
function setTool(id, announce = true) {
  tool = id;
  surface.dataset.tool = id;
  for (const name of tools) $(name).setAttribute("aria-pressed", name === id);
  const hints = {
    edit: "Drag a box to move it. Drag any corner to resize.",
    point: "Click inside an object to create its mask.",
    draw: "Drag to draw a box with the active label.",
    pan: "Drag the canvas to pan. Scroll to zoom.",
  };
  if (announce) status(hints[id]);
}
for (const id of tools) bind(id, () => setTool(id));
setTool(tool, false);
async function segment(prompt, index) {
  requireImage();
  schema();
  status("Finding the object boundary…", "progress");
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
function corners([x, y, w, h]) {
  return [[x, y], [x + w, y], [x, y + h], [x + w, y + h]];
}
function getCorner(box, x, y) {
  const tolerance = (10 * canvas.width) / canvas.getBoundingClientRect().width;
  return corners(box).findIndex(([px, py]) =>
    Math.abs(x - px) <= tolerance && Math.abs(y - py) <= tolerance,
  );
}
function resizeBox([left, top, width, height], corner, dx, dy) {
  const right = left + width, bottom = top + height;
  const x1 = corner % 2 === 0 ? Math.max(0, Math.min(right - 1, left + dx)) : left;
  const y1 = corner < 2 ? Math.max(0, Math.min(bottom - 1, top + dy)) : top;
  const x2 = corner % 2 === 1 ? Math.max(left + 1, Math.min(canvas.width, right + dx)) : right;
  const y2 = corner >= 2 ? Math.max(top + 1, Math.min(canvas.height, bottom + dy)) : bottom;
  return [x1, y1, x2 - x1, y2 - y1];
}
canvas.onpointerdown = (e) => {
  if (busy || !photo || spacePan || tool === "pan" || e.button !== 0) return;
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
    const onSelectedCorner = shapes[selected] && getCorner(shapes[selected].bbox, x, y) !== -1;
    const hit = onSelectedCorner ? selected : shapes.findLastIndex((s) => {
      const [a, b, w, h] = s.bbox;
      return x >= a && y >= b && x <= a + w && y <= b + h;
    });
    if (hit < 0) {
      drag = null;
      return;
    }
    selected = hit;
    const b = shapes[hit].bbox;
    drag.base = [...b];
    drag.corner = getCorner(b, x, y);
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
    s.bbox = drag.corner !== -1
      ? resizeBox(drag.base, drag.corner, drag.dx, drag.dy)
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
  status("Finding objects locally…", "progress");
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
  if (shapes.length) setTool("edit", false);
  render();
  status(shapes.length
    ? shapes.length + " suggestions · " + r.seconds.toFixed(1) + " s · review before exporting"
    : "No suggestions. Try a more descriptive label or draw a box.");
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
  if (!project) throw Error("Create a project and review images before exporting.");
  $("exportMenu").open = false;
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
  $("formError").hidden = true;
  $("labelFields").querySelector("details").open = !!l.coco?.length;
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
      drawLabels();
      render();
    }
    $("settings").close();
    status(formAction === "project" ? "Project created · import images to start" : "Label saved");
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
async function importFiles(files) {
  if (!project) throw Error("Create a project before uploading images.");
  if (!files.length) return;
  await leave();
  let first;
  try {
    for (const [i, file] of files.entries()) {
      status("Importing " + (i + 1) + " of " + files.length, "progress");
      const added = await upload(file);
      first ??= added.id;
    }
  } finally {
    if (first) {
      $("assetFilter").value = "all";
      await openAsset(first);
    }
  }
}
$("upload").onchange = (e) => {
  const files = [...e.target.files];
  e.target.value = "";
  run(() => importFiles(files));
};
function chooseFile(id) {
  $("importMenu").open = false;
  if (!project) throw Error("Create a project before importing files.");
  $(id).click();
}
bind("importImages", () => chooseFile("upload"));
bind("importVideo", () => chooseFile("videoFile"));
bind("chooseVideo", () => chooseFile("videoFile"));
bind("emptyAction", () => project ? chooseFile("upload") : form("project"));
$("assetFilter").onchange = drawFiles;
$("labels").onchange = drawLabels;

async function exampleProject() {
  $("importMenu").open = false;
  await leave();
  status("Loading the inspection example…", "progress");
  const sample = await api("/api/examples/inspection", "POST");
  await allProjects(sample.id);
  status("Example ready · suggest labels to find the QR code.");
}
bind("emptyExample", exampleProject);
bind("importExamples", exampleProject);

$("videoFile").onchange = (e) => {
  const file = e.target.files[0];
  if (!file) return;
  e.target.value = "";
  const video = $("video");
  if (video.src) URL.revokeObjectURL(video.src);
  videoName = file.name;
  video.src = URL.createObjectURL(file);
  if (!$("videoDialog").open) $("videoDialog").showModal();
  refreshControls();
};
for (const event of ["loadeddata", "emptied", "error"]) {
  $("video").addEventListener(event, refreshControls);
}
$("videoDialog").addEventListener("close", () => $("video").pause());
bind("frame", async () => {
  const video = $("video");
  if (video.readyState < 2) throw Error("Wait until the frame is visible.");
  await leave();
  video.pause();
  const time = video.currentTime, frame = document.createElement("canvas");
  frame.width = video.videoWidth;
  frame.height = video.videoHeight;
  frame.getContext("2d").drawImage(video, 0, 0);
  const blob = await new Promise((done) => frame.toBlob(done, "image/png"));
  if (!blob) throw Error("This frame could not be captured.");
  const added = await upload(new File([blob], videoName + "-" + time.toFixed(3) + ".png"), videoName, time);
  $("videoDialog").close();
  $("assetFilter").value = "all";
  await openAsset(added.id);
});
window.addEventListener("beforeunload", (e) => {
  if (dirty) {
    e.preventDefault();
    e.returnValue = "";
  }
});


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
        "progress",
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

bind("preferences", () => {
  $("thresholdError").hidden = true;
  $("ownThreshold").value = project.thresholds.own_threshold;
  $("textThreshold").value = project.thresholds.text_threshold;
  $("modelSettings").showModal();
});
bind("saveThresholds", async () => {
  const own = $("ownThreshold"), text = $("textThreshold");
  if (!own.reportValidity() || !text.reportValidity()) return;
  project.thresholds = await api("/api/projects/" + project.id + "/thresholds", "PUT", {
    own_threshold: Number(own.value),
    text_threshold: Number(text.value),
  });
  $("modelSettings").close();
  status("Project thresholds saved.");
});
bind("shortcuts", () => $("shortcutDialog").showModal());
for (const close of document.querySelectorAll("[data-close]")) {
  close.addEventListener("click", () => $(close.dataset.close).close());
}
for (const menu of document.querySelectorAll(".popup")) {
  menu.addEventListener("toggle", () => {
    if (menu.open) {
      for (const other of document.querySelectorAll(".popup[open]")) {
        if (other !== menu) other.open = false;
      }
    }
  });
}
document.addEventListener("pointerdown", (event) => {
  for (const menu of document.querySelectorAll(".popup[open]")) {
    if (!menu.contains(event.target)) menu.open = false;
  }
});
bind("zoomIn", () => zoom(1.25));
bind("zoomOut", () => zoom(.8));
bind("fit", resetViewport);
new ResizeObserver(applyViewport).observe(surface);
surface.addEventListener("wheel", (event) => {
  if (!photo) return;
  event.preventDefault();
  zoom(Math.exp(-Math.sign(event.deltaY) * .14), event);
}, { passive: false });
surface.addEventListener("pointerdown", (event) => {
  if (!photo || event.target.closest("button") ||
      !(tool === "pan" || spacePan || event.button === 1)) return;
  event.preventDefault();
  surface.setPointerCapture(event.pointerId);
  panDrag = { id: event.pointerId, x: event.clientX - view.x, y: event.clientY - view.y };
  surface.classList.add("is-panning");
});
surface.addEventListener("pointermove", (event) => {
  if (panDrag?.id !== event.pointerId) return;
  view.x = event.clientX - panDrag.x;
  view.y = event.clientY - panDrag.y;
  applyViewport();
});
for (const name of ["pointerup", "pointercancel", "lostpointercapture"]) {
  surface.addEventListener(name, (event) => {
    if (panDrag?.id === event.pointerId) {
      panDrag = null;
      surface.classList.remove("is-panning");
    }
  });
}
function adjacent(direction) {
  const at = project.assets.findIndex((a) => a.id === asset?.id);
  const next = project.assets[at + direction];
  if (at >= 0 && next) return openAsset(next.id);
}
bind("previousImage", () => adjacent(-1));
bind("nextImage", () => adjacent(1));

function releaseSpace() {
  spacePan = false;
  surface.classList.remove("space-pan");
}
window.addEventListener("blur", releaseSpace);
document.addEventListener("keyup", (event) => {
  if (event.code === "Space") releaseSpace();
});
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape") {
    for (const menu of document.querySelectorAll(".popup[open]")) menu.open = false;
    return;
  }
  if (event.defaultPrevented || event.target.closest("input, select, textarea, [contenteditable]") ||
      document.querySelector("dialog[open]")) return;
  const target = event.key.toLowerCase(), mod = event.ctrlKey || event.metaKey;
  const keys = { v: "edit", b: "draw", m: "point", h: "pan", "+": "zoomIn",
    "=": "zoomIn", "-": "zoomOut", "0": "fit", arrowleft: "previousImage",
    arrowright: "nextImage", delete: "remove", "?": "shortcuts" };
  const id = mod ? { z: "undo", s: "draft" }[target] : keys[target];
  if (event.code === "Space" && photo && !mod && !event.target.closest("button, summary, a")) {
    event.preventDefault();
    spacePan = true;
    surface.classList.add("space-pan");
  } else if (id && (photo || id === "shortcuts")) {
    event.preventDefault();
    if (id !== "remove" || selected >= 0) $(id).click();
  }
});
for (const name of ["dragenter", "dragover"]) {
  surface.addEventListener(name, (event) => {
    if (!event.dataTransfer.types.includes("Files")) return;
    event.preventDefault();
    surface.classList.add("drop-target");
  });
}
surface.addEventListener("dragleave", (event) => {
  if (!surface.contains(event.relatedTarget)) surface.classList.remove("drop-target");
});
surface.addEventListener("drop", (event) => {
  event.preventDefault();
  surface.classList.remove("drop-target");
  const files = [...event.dataTransfer.files];
  run(() => importFiles(files));
});
run(() => allProjects());
