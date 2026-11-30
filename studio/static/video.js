"use strict";

const clip = $("video");
const overlay = $("videoOverlay");
const ink = overlay.getContext("2d");
const sampleBuffer = new Map();
const savedSamples = new Map();
const MAX_SAMPLES = 100;
let clipName = "", clipId = "", clipUrl = "", videoFocus = "";
let scanGeneration = 0, scanning = null, latest = null, selection = -1;
let lastRequested = -Infinity, retryAfter = 0, needPausedSample = false;
let frameCallback = null, usingVideoCallback = false, shown = null;
let videoStatusText = "", showBoxes = true;
const sceneColors = ["#18c6a1", "#ffbc49", "#86aaff", "#fa8bc3", "#c5a6ff", "#7edb65"];

function liveStatus(message) {
  if (message === videoStatusText) return;
  videoStatusText = message;
  $("videoStatus").textContent = message;
}
function formattedTime(seconds) {
  const whole = Math.floor(Number.isFinite(seconds) ? seconds : 0);
  return Math.floor(whole / 60) + ":" + String(whole % 60).padStart(2, "0");
}
function displayTimestamp(seconds) {
  return formattedTime(seconds) + "." + String(Math.floor(seconds * 10) % 10);
}
function objectColor(name) {
  const index = [...name].reduce((total, letter) => (total + letter.charCodeAt(0)) % sceneColors.length, 0);
  return sceneColors[index];
}
function sampleKey(time) {
  return Math.round(time * 1000);
}
function pendingSamples(pid = project?.id) {
  const saved = savedSamples.get(pid) || new Set();
  return [...sampleBuffer.values()].filter((result) => !saved.has(sampleKey(result.time_s)));
}
function refreshVideoControls() {
  const running = !clip.paused && !clip.ended;
  const duration = Number.isFinite(clip.duration) ? clip.duration : 0;
  $("videoPlay").setAttribute("aria-label", running ? "Pause video" : "Play video");
  $("playIcon").hidden = running;
  $("pauseIcon").hidden = !running;
  $("mutedIcon").hidden = !clip.muted;
  $("unmutedIcon").hidden = clip.muted;
  $("videoMute").setAttribute("aria-label", clip.muted ? "Unmute video" : "Mute video");
  $("videoTimeline").max = duration || 1;
  $("videoTimeline").value = clip.currentTime;
  $("videoCurrent").textContent = formattedTime(clip.currentTime);
  $("videoDuration").textContent = formattedTime(duration);
  $("frame").disabled = busy || clip.readyState < 2;
  const count = pendingSamples().length;
  $("saveVideoDrafts").disabled = busy || count === 0;
  $("draftCount").textContent = count ? "Save " + count + " AI draft" + (count === 1 ? "" : "s") : "Save AI drafts";
  $("reopenVideo").hidden = !clipUrl || videoMode;
}

function showVideoObjects(result) {
  if (shown === result) return;
  shown = result;
  const rows = result?.detections || [];
  $("liveCount").textContent = rows.length;
  $("liveEmpty").hidden = rows.length > 0;
  $("liveEmpty").textContent = result
    ? "No objects met the confidence threshold on this sample."
    : "Waiting for a detection on this part of the clip.";
  $("liveObjects").replaceChildren();
  rows.forEach((item, index) => {
    const row = document.createElement("button");
    row.type = "button";
    row.className = "live-row";
    row.setAttribute("aria-pressed", String(index === selection));
    const dot = span("swatch");
    dot.style.setProperty("--swatch", objectColor(item.name));
    row.append(dot, span("live-name", item.name), span("live-score", Math.round(item.score * 100) + "%"));
    row.title = item.source + " · highlight bounding box";
    row.onclick = () => {
      selection = selection === index ? -1 : index;
      for (const [i, button] of [...$("liveObjects").children].entries()) {
        button.setAttribute("aria-pressed", String(i === selection));
      }
      drawVideoOverlay();
    };
    $("liveObjects").append(row);
  });
}

function drawVideoOverlay() {
  if (!videoMode) return;
  const { width, height } = overlay.getBoundingClientRect();
  const ratio = Math.min(window.devicePixelRatio || 1, 2);
  const dw = Math.round(width * ratio), dh = Math.round(height * ratio);
  if (overlay.width !== dw) overlay.width = dw;
  if (overlay.height !== dh) overlay.height = dh;
  ink.setTransform(ratio, 0, 0, ratio, 0, 0);
  ink.clearRect(0, 0, width, height);
  const age = latest && clip.currentTime - latest.time_s;
  const limit = latest && Math.min(6, Math.max(1.5, latest.seconds * 1.8 + .5));
  const result = latest && age >= -.12 && age <= limit && !clip.seeking ? latest : null;
  showVideoObjects(result);
  $("videoFrameBadge").hidden = !result;
  if (!result) return;
  $("videoFrameBadge").textContent = "Sample " + displayTimestamp(result.time_s);
  if (!clip.videoWidth || !showBoxes) return;
  const fitted = Math.min(width / clip.videoWidth, height / clip.videoHeight);
  const pictureWidth = clip.videoWidth * fitted, pictureHeight = clip.videoHeight * fitted;
  const sx = pictureWidth / result.size[0], sy = pictureHeight / result.size[1];
  const left = (width - pictureWidth) / 2, top = (height - pictureHeight) / 2;
  ink.font = '650 12px "Inter Variable", sans-serif';
  ink.textBaseline = "middle";
  for (const [index, item] of result.detections.entries()) {
    const [boxX, boxY, boxW, boxH] = item.bbox;
    const x = left + boxX * sx, y = top + boxY * sy, w = boxW * sx, h = boxH * sy;
    const color = objectColor(item.name);
    const tag = item.name + "  " + Math.round(item.score * 100) + "%";
    const tabY = y - top > 20 ? y - 19 : y;
    ink.globalAlpha = selection < 0 || selection === index ? 1 : .27;
    ink.strokeStyle = color;
    ink.lineWidth = selection === index ? 3 : 2;
    ink.strokeRect(x, y, w, h);
    ink.fillStyle = color;
    ink.fillRect(x, tabY, ink.measureText(tag).width + 12, 19);
    ink.fillStyle = "#102333";
    ink.fillText(tag, x + 6, tabY + 10);
  }
  ink.globalAlpha = 1;
}

function snapshot() {
  const image = document.createElement("canvas");
  const scale = Math.min(1, 1280 / Math.max(clip.videoWidth, clip.videoHeight));
  image.width = Math.max(1, Math.round(clip.videoWidth * scale));
  image.height = Math.max(1, Math.round(clip.videoHeight * scale));
  image.getContext("2d").drawImage(clip, 0, 0, image.width, image.height);
  return new Promise((resolve, reject) => image.toBlob(
    (blob) => blob ? resolve(blob) : reject(Error("This frame could not be captured.")),
    "image/jpeg", .9,
  ));
}
async function detectSample(time) {
  const id = clipId, name = clipName, focus = videoFocus;
  const blob = await snapshot();
  const data = new FormData();
  data.append("file", blob, "frame.jpg");
  data.append("clip", id);
  data.append("video", name.slice(0, 255));
  data.append("time_s", String(time));
  data.append("focus", focus);
  const response = await fetch("/api/video/detect", { method: "POST", body: data });
  if (response.status === 429) return null;
  const result = await response.json();
  if (!response.ok) {
    throw Error(typeof result.detail === "string" ? result.detail : "The frame could not be analyzed.");
  }
  return { ...result, blob };
}
function retainSample(result) {
  if (!result.detections.length) return;
  const key = sampleKey(result.time_s);
  sampleBuffer.delete(key);
  sampleBuffer.set(key, result);
  while (sampleBuffer.size > MAX_SAMPLES) sampleBuffer.delete(sampleBuffer.keys().next().value);
}
function startScan(time, force = false) {
  if (force) needPausedSample = true;
  if (!videoMode || busy || scanning || clip.seeking || clip.readyState < 2 || performance.now() < retryAfter) return;
  if (!needPausedSample && time - lastRequested < .45) return;
  const generation = scanGeneration;
  const wasPaused = needPausedSample;
  needPausedSample = false;
  lastRequested = time;
  if (!latest) liveStatus("Analyzing a frame locally…");
  scanning = detectSample(time)
    .then((result) => {
      if (generation !== scanGeneration) return;
      if (!result) {
        retryAfter = performance.now() + 400;
        lastRequested = -Infinity;
        liveStatus("Local detector busy. Retrying…");
        if (wasPaused) setTimeout(() => {
          if (videoMode && clip.paused && generation === scanGeneration) startScan(clip.currentTime, true);
        }, 430);
        return;
      }
      latest = result;
      selection = -1;
      retainSample(result);
      liveStatus(
        (result.detections.length ? result.detections.length + " detections" : "No detections") +
        " · " + result.seconds.toFixed(2) + " s per sample",
      );
      drawVideoOverlay();
      refreshVideoControls();
    })
    .catch((error) => {
      if (generation === scanGeneration) {
        liveStatus(error.message);
        retryAfter = performance.now() + 1200;
      }
    })
    .finally(() => {
      scanning = null;
      if (needPausedSample && videoMode && clip.paused) startScan(clip.currentTime);
    });
}
function scheduleFrame() {
  if (!videoMode || clip.paused || clip.ended || frameCallback !== null) return;
  usingVideoCallback = typeof clip.requestVideoFrameCallback === "function";
  const callback = (_, info) => {
    frameCallback = null;
    if (!videoMode || clip.paused || clip.ended) return;
    startScan(info?.mediaTime ?? clip.currentTime);
    drawVideoOverlay();
    scheduleFrame();
  };
  frameCallback = usingVideoCallback ? clip.requestVideoFrameCallback(callback) : requestAnimationFrame(callback);
}
function cancelFrame() {
  if (frameCallback === null) return;
  if (usingVideoCallback) clip.cancelVideoFrameCallback(frameCallback);
  else cancelAnimationFrame(frameCallback);
  frameCallback = null;
}
function invalidateScan() {
  scanGeneration++;
  lastRequested = -Infinity;
  retryAfter = 0;
  needPausedSample = false;
  latest = null;
  selection = -1;
  drawVideoOverlay();
}
function enterVideo() {
  videoMode = true;
  document.body.classList.add("video-mode");
  $("videoDesk").hidden = false;
  $("videoInspector").hidden = false;
  $("videoTitle").textContent = clipName;
  refreshVideoControls();
  drawVideoOverlay();
}
function leaveVideo() {
  videoMode = false;
  clip.pause();
  cancelFrame();
  invalidateScan();
  document.body.classList.remove("video-mode");
  $("videoDesk").hidden = true;
  $("videoInspector").hidden = true;
  refreshVideoControls();
}
async function openClip(file) {
  await leave();
  clip.pause();
  if (clipUrl) URL.revokeObjectURL(clipUrl);
  clipUrl = URL.createObjectURL(file);
  clipName = file.name;
  clipId = crypto.randomUUID().replaceAll("-", "");
  sampleBuffer.clear();
  savedSamples.clear();
  videoFocus = "";
  $("videoFocus").value = "";
  $("focusError").hidden = true;
  $("videoModeLabel").lastChild.textContent = " All objects";
  $("clearVideoFocus").hidden = true;
  $("sampleHint").textContent = "Save up to the latest 100 detected frames for review or export.";
  invalidateScan();
  enterVideo();
  liveStatus("Opening video…");
  clip.src = clipUrl;
}
$("videoFile").onchange = async (event) => {
  const file = event.target.files[0];
  event.target.value = "";
  if (file) {
    await projectStartup;
    run(() => openClip(file)).finally(() => {
      refreshVideoControls();
      if (videoMode && clip.readyState >= 2) startScan(clip.currentTime, clip.paused);
    });
  }
};

function togglePlay() {
  if (!videoMode || busy || !clipUrl) return;
  if (clip.paused || clip.ended) {
    clip.play().catch(() => liveStatus("This clip could not play. Try a browser-supported MP4 or WebM."));
  } else clip.pause();
}
$("videoPlay").onclick = togglePlay;
clip.addEventListener("click", togglePlay);
$("videoBack").onclick = () => skip(-5);
$("videoForward").onclick = () => skip(5);
function skip(seconds) {
  const duration = clip.duration;
  if (Number.isFinite(duration)) clip.currentTime = Math.min(duration, Math.max(0, clip.currentTime + seconds));
}
$("videoMute").onclick = () => {
  clip.muted = !clip.muted;
  refreshVideoControls();
};
$("videoTimeline").oninput = (event) => {
  if (Number.isFinite(clip.duration)) clip.currentTime = Number(event.target.value);
};
$("backToImages").onclick = () => {
  leaveVideo();
  render();
};
$("reopenVideo").onclick = () => {
  enterVideo();
  startScan(clip.currentTime, true);
};
clip.addEventListener("loadeddata", () => {
  liveStatus("Ready. Detection runs as the clip plays.");
  refreshVideoControls();
  startScan(clip.currentTime, true);
});
clip.addEventListener("error", () => {
  liveStatus("This clip could not be decoded. Try a browser-supported MP4 or WebM.");
  refreshVideoControls();
});
clip.addEventListener("play", () => {
  refreshVideoControls();
  scheduleFrame();
});
for (const event of ["pause", "ended"]) {
  clip.addEventListener(event, () => {
    cancelFrame();
    refreshVideoControls();
    drawVideoOverlay();
  });
}
clip.addEventListener("seeking", invalidateScan);
clip.addEventListener("seeked", () => {
  refreshVideoControls();
  startScan(clip.currentTime, true);
  scheduleFrame();
});
for (const event of ["timeupdate", "loadedmetadata"]) {
  clip.addEventListener(event, refreshVideoControls);
}
new ResizeObserver(drawVideoOverlay).observe(overlay);
$("toggleBoxes").onclick = () => {
  showBoxes = !showBoxes;
  $("toggleBoxes").setAttribute("aria-pressed", String(showBoxes));
  drawVideoOverlay();
};
$("fullscreenVideo").onclick = async () => {
  try {
    if (document.fullscreenElement) await document.exitFullscreen();
    else await clip.parentElement.requestFullscreen();
  } catch {
    liveStatus("Full screen is unavailable in this browser.");
  }
};
$("videoFocusForm").onsubmit = (event) => {
  event.preventDefault();
  if (!videoMode || busy) return;
  const prompts = $("videoFocus").value.split(",").map((value) => value.trim()).filter(Boolean);
  const field = $("focusError");
  field.hidden = true;
  if (prompts.length > 6 || prompts.some((phrase) => phrase.length > 80)) {
    field.textContent = "Use up to six phrases of 80 characters each.";
    field.hidden = false;
    return;
  }
  videoFocus = prompts.join(", ");
  $("videoModeLabel").lastChild.textContent = videoFocus ? " Focus active" : " All objects";
  $("clearVideoFocus").hidden = !videoFocus;
  invalidateScan();
  refreshVideoControls();
  startScan(clip.currentTime, true);
};

$("clearVideoFocus").onclick = () => {
  $("videoFocus").value = "";
  $("videoFocusForm").requestSubmit();
};

async function videoProject() {
  if (!project) {
    const name = clipName.replace(/\.[^.]+$/, "").slice(0, 146).trim() || "Video frames";
    const created = await api("/api/projects", "POST", { name });
    $("projects").replaceChildren(new Option(name, created.id));
    await loadProject(created.id);
  }
  return project.id;
}
async function storeSample(pid, result) {
  const data = new FormData();
  data.append("file", result.blob, "frame.jpg");
  data.append("ticket", result.ticket);
  const row = await api("/api/projects/" + pid + "/video-samples", "POST", data);
  if (!savedSamples.has(pid)) savedSamples.set(pid, new Set());
  savedSamples.get(pid).add(sampleKey(result.time_s));
  return row;
}
$("saveVideoDrafts").onclick = () => {
  run(async () => {
    const pid = await videoProject();
    const frames = pendingSamples(pid).sort((a, b) => a.time_s - b.time_s);
    let saved = 0;
    try {
      for (const [index, result] of frames.entries()) {
        liveStatus("Saving draft " + (index + 1) + " of " + frames.length + "…");
        saved += Number((await storeSample(pid, result)).saved);
      }
    } finally {
      await loadProject(pid);
    }
    liveStatus(saved + " new AI drafts saved. Review them in Images.");
    $("sampleHint").textContent = "Open saved images to edit them, or export with AI drafts.";
  }).finally(refreshVideoControls);
};
$("frame").onclick = () => {
  run(async () => {
    clip.pause();
    const time = clip.currentTime;
    if (scanning) await scanning;
    let result = latest && sampleKey(latest.time_s) === sampleKey(time) ? latest : null;
    if (!result) {
      liveStatus("Analyzing the current frame for editing…");
      result = await detectSample(time);
    }
    if (!result) throw Error("The detector is busy. Try to capture the frame again.");
    const pid = await videoProject();
    const asset = await storeSample(pid, result);
    await openAsset(asset.id);
  }).finally(refreshVideoControls);
};
document.addEventListener("keydown", (event) => {
  if (!videoMode || event.target.closest("input, textarea, select") || document.querySelector("dialog[open]")) return;
  if (event.code === "Space" && !event.target.closest("button, a, summary")) {
    event.preventDefault();
    togglePlay();
  } else if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
    event.preventDefault();
    skip(event.key === "ArrowLeft" ? -5 : 5);
  }
});
