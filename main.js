// main.js
// YOLOv8 (ONNX Runtime WebGPU) + ByteTrackLite + draw to canvas + send tracks[] EVERY frame over WebSocket.
//
// Files needed in same folder:
// - index.html (loads this file)
// - tracker.js (exports ByteTrackLite)
// - yolov8n.onnx (model)
//
// Run:
//   python3 -m http.server 8000
// Open:
//   http://localhost:8000
//
// WebSocket server default:
//   ws://localhost:8080

import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web/dist/ort.min.mjs";

import { ByteTrackLite } from "./tracker.js";

// --------- Config ----------
const MODEL_URL = "./yolov8n.onnx"; // put your model file here
const INPUT_SIZE = 640;

// YOLO postprocess thresholds:
const CONF_THRESH = 0.8;
const NMS_IOU = 0.45;

// Only keep class 0 = person for COCO YOLOv8
const PERSON_CLASS = 0;

// Tracker
const tracker = new ByteTrackLite({
  highThresh: 0.35,
  lowThresh: 0.1,
  iouThresh: 0.15,
  maxLost: 300,
});

// ReID (ONNX, offline model file)
const REID_ENABLED = true;
const REID_MODEL_URL = "./reid.onnx";
const REID_INPUT_W = 224;
const REID_INPUT_H = 224;
const REID_MEAN = [0.485, 0.456, 0.406];
const REID_STD = [0.229, 0.224, 0.225];
const REID_MATCH_THRESHOLD = 0.8;
const REID_UPDATE_EVERY_FRAMES = 10;
const REID_GALLERY_TTL_MS = 20000;

// Face-based grouping (FaceNet, offline model file)
const FACE_REID_ENABLED = true;
const FACE_MODEL_URL = "./faceNet.onnx";
const FACE_INPUT_W = 160;
const FACE_INPUT_H = 160;
const FACE_MATCH_THRESHOLD = 0.55;
const FACE_UPDATE_EVERY_FRAMES = 4;
const FACE_GALLERY_TTL_MS = 30000;

console.log("main.js loaded ✅");

// WebSocket (enabled; server.js supports WS)
const ENABLE_WS = true;
const WS_URL = "ws://127.0.0.1:8081";

// --------- DOM ----------
const video = document.getElementById("video");
const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d", { alpha: false, willReadFrequently: true });

const startBtn = document.getElementById("startBtn");
const stopBtn = document.getElementById("stopBtn");
const fileInput = document.getElementById("fileInput");
const fpsSelect = document.getElementById("fpsSelect");
const statusEl = document.getElementById("status");

// --------- WebSocket State ----------
let ws = null;
let frameId = 0;
let currentVideoUrl = null;

// --------- ReID State ----------
let reidSession = null;
let reidEnabled = REID_ENABLED;
const reidCanvas = document.createElement("canvas");
reidCanvas.width = REID_INPUT_W;
reidCanvas.height = REID_INPUT_H;
const reidCtx = reidCanvas.getContext("2d", { willReadFrequently: true });
const reidIdByTrackId = new Map();
const reidGallery = new Map(); // reidId -> { vec, lastSeen }
const trackIdLastEmbedFrame = new Map();
let nextReidId = 1;

// --------- Face ReID State ----------
let faceSession = null;
let faceEnabled = FACE_REID_ENABLED;
const faceCanvas = document.createElement("canvas");
faceCanvas.width = FACE_INPUT_W;
faceCanvas.height = FACE_INPUT_H;
const faceCtx = faceCanvas.getContext("2d", { willReadFrequently: true });
const faceIdByTrackId = new Map();
const faceGallery = new Map(); // faceId -> { vec, lastSeen }
const trackIdLastFaceFrame = new Map();
let nextFaceId = 1;

function connectWS(url = WS_URL) {
  if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) {
    return;
  }
  ws = new WebSocket(url);

  ws.onopen = () => {
    console.log("WS connected ✅");
    ws.send(JSON.stringify({ type: "hello", ts: Date.now() }));
  };
  ws.onerror = (e) => console.error("WS error:", e);
  ws.onclose = () => console.log("WS closed");
}

function closeWS() {
  if (ws) {
    try { ws.close(); } catch {}
  }
  ws = null;
}

function normalizeVec(v) {
  let sum = 0;
  for (let i = 0; i < v.length; i++) sum += v[i] * v[i];
  if (sum <= 0) return v;
  const inv = 1 / Math.sqrt(sum);
  for (let i = 0; i < v.length; i++) v[i] *= inv;
  return v;
}

function cosineSim(a, b) {
  let dot = 0;
  for (let i = 0; i < a.length; i++) dot += a[i] * b[i];
  return dot;
}

async function initReid() {
  try {
    reidSession = await ort.InferenceSession.create(REID_MODEL_URL, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });
    console.log("ReID model loaded ✅");
  } catch (e) {
    console.warn("ReID model load failed, disabling ReID", e);
    reidEnabled = false;
  }
}

async function initFace() {
  try {
    faceSession = await ort.InferenceSession.create(FACE_MODEL_URL, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });
    console.log("Face model loaded ✅");
  } catch (e) {
    console.warn("Face model load failed, disabling face ReID", e);
    faceEnabled = false;
  }
}

function imageDataToReidTensor(imageData) {
  const { data, width: W, height: H } = imageData;
  const float = new Float32Array(1 * 3 * H * W);
  let p = 0;
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const i = (y * W + x) * 4;
      const r = data[i] / 255;
      const g = data[i + 1] / 255;
      const b = data[i + 2] / 255;
      float[p + 0 * H * W] = (r - REID_MEAN[0]) / REID_STD[0];
      float[p + 1 * H * W] = (g - REID_MEAN[1]) / REID_STD[1];
      float[p + 2 * H * W] = (b - REID_MEAN[2]) / REID_STD[2];
      p++;
    }
  }
  return new ort.Tensor("float32", float, [1, 3, H, W]);
}

function imageDataToFaceTensor(imageData) {
  const { data, width: W, height: H } = imageData;
  const float = new Float32Array(1 * H * W * 3);
  let p = 0;
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const i = (y * W + x) * 4;
      const r = data[i] / 255;
      const g = data[i + 1] / 255;
      const b = data[i + 2] / 255;
      float[p++] = (r - 0.5) / 0.5;
      float[p++] = (g - 0.5) / 0.5;
      float[p++] = (b - 0.5) / 0.5;
    }
  }
  return new ort.Tensor("float32", float, [1, H, W, 3]);
}

async function getReidEmbedding(bbox) {
  if (!reidSession || !reidEnabled) return null;
  if (!video.videoWidth || !video.videoHeight) return null;
  const [x1, y1, x2, y2] = bbox;
  const sx = Math.max(0, Math.floor(x1));
  const sy = Math.max(0, Math.floor(y1));
  const sw = Math.max(1, Math.floor(x2 - x1));
  const sh = Math.max(1, Math.floor(y2 - y1));
  const w = Math.min(sw, video.videoWidth - sx);
  const h = Math.min(sh, video.videoHeight - sy);
  if (w <= 0 || h <= 0) return null;

  reidCtx.drawImage(video, sx, sy, w, h, 0, 0, REID_INPUT_W, REID_INPUT_H);
  const imageData = reidCtx.getImageData(0, 0, REID_INPUT_W, REID_INPUT_H);
  const input = imageDataToReidTensor(imageData);
  const feeds = { [reidSession.inputNames[0]]: input };
  const results = await reidSession.run(feeds);
  const outTensor = results[reidSession.outputNames[0]];
  return normalizeVec(new Float32Array(outTensor.data));
}

function getFaceCrop(bbox) {
  const [x1, y1, x2, y2] = bbox;
  const w = x2 - x1;
  const h = y2 - y1;
  const fx1 = x1 + w * 0.1;
  const fx2 = x2 - w * 0.1;
  const fy1 = y1 + h * 0.0;
  const fy2 = y1 + h * 0.6;
  return [fx1, fy1, fx2, fy2];
}

async function getFaceEmbedding(bbox) {
  if (!faceSession || !faceEnabled) return null;
  if (!video.videoWidth || !video.videoHeight) return null;
  const [x1, y1, x2, y2] = getFaceCrop(bbox);
  const sx = Math.max(0, Math.floor(x1));
  const sy = Math.max(0, Math.floor(y1));
  const sw = Math.max(1, Math.floor(x2 - x1));
  const sh = Math.max(1, Math.floor(y2 - y1));
  const w = Math.min(sw, video.videoWidth - sx);
  const h = Math.min(sh, video.videoHeight - sy);
  if (w <= 0 || h <= 0) return null;

  faceCtx.drawImage(video, sx, sy, w, h, 0, 0, FACE_INPUT_W, FACE_INPUT_H);
  const imageData = faceCtx.getImageData(0, 0, FACE_INPUT_W, FACE_INPUT_H);
  const input = imageDataToFaceTensor(imageData);
  const feeds = { [faceSession.inputNames[0]]: input };
  const results = await faceSession.run(feeds);
  const outTensor = results[faceSession.outputNames[0]];
  return normalizeVec(new Float32Array(outTensor.data));
}

function updateGallery(reidId, vec, now) {
  const existing = reidGallery.get(reidId);
  if (!existing) {
    reidGallery.set(reidId, { vec, lastSeen: now });
    return;
  }
  const mixed = new Float32Array(vec.length);
  for (let i = 0; i < vec.length; i++) {
    mixed[i] = existing.vec[i] * 0.8 + vec[i] * 0.2;
  }
  reidGallery.set(reidId, { vec: normalizeVec(mixed), lastSeen: now });
}

function findBestReid(vec) {
  let bestId = null;
  let bestScore = -1;
  for (const [id, info] of reidGallery) {
    const score = cosineSim(vec, info.vec);
    if (score > bestScore) {
      bestScore = score;
      bestId = id;
    }
  }
  return bestScore >= REID_MATCH_THRESHOLD ? bestId : null;
}

function pruneReidGallery(now) {
  for (const [id, info] of reidGallery) {
    if (now - info.lastSeen > REID_GALLERY_TTL_MS) {
      reidGallery.delete(id);
    }
  }
}

function updateFaceGallery(faceId, vec, now) {
  const existing = faceGallery.get(faceId);
  if (!existing) {
    faceGallery.set(faceId, { vec, lastSeen: now });
    return;
  }
  const mixed = new Float32Array(vec.length);
  for (let i = 0; i < vec.length; i++) {
    mixed[i] = existing.vec[i] * 0.8 + vec[i] * 0.2;
  }
  faceGallery.set(faceId, { vec: normalizeVec(mixed), lastSeen: now });
}

function findBestFace(vec) {
  let bestId = null;
  let bestScore = -1;
  for (const [id, info] of faceGallery) {
    const score = cosineSim(vec, info.vec);
    if (score > bestScore) {
      bestScore = score;
      bestId = id;
    }
  }
  return bestScore >= FACE_MATCH_THRESHOLD ? bestId : null;
}

function pruneFaceGallery(now) {
  for (const [id, info] of faceGallery) {
    if (now - info.lastSeen > FACE_GALLERY_TTL_MS) {
      faceGallery.delete(id);
    }
  }
}

async function assignReidIds(tracks, curFrameId) {
  if (!reidEnabled || !reidSession) return tracks;
  const now = Date.now();
  for (const t of tracks) {
    let reidId = reidIdByTrackId.get(t.id);
    const lastFrame = trackIdLastEmbedFrame.get(t.id) ?? -Infinity;
    const shouldUpdate = !reidId || (curFrameId - lastFrame) >= REID_UPDATE_EVERY_FRAMES;
    if (shouldUpdate) {
      const vec = await getReidEmbedding(t.bbox);
      if (vec) {
        if (!reidId) {
          const match = findBestReid(vec);
          reidId = match ?? nextReidId++;
          reidIdByTrackId.set(t.id, reidId);
        }
        updateGallery(reidId, vec, now);
        trackIdLastEmbedFrame.set(t.id, curFrameId);
      } else if (!reidId) {
        reidId = nextReidId++;
        reidIdByTrackId.set(t.id, reidId);
      }
    }
    t.displayId = reidId ?? t.id;
  }
  pruneReidGallery(now);
  return tracks;
}

async function assignFaceIds(tracks, curFrameId) {
  if (!faceEnabled || !faceSession) return tracks;
  const now = Date.now();
  for (const t of tracks) {
    let faceId = faceIdByTrackId.get(t.id);
    const lastFrame = trackIdLastFaceFrame.get(t.id) ?? -Infinity;
    const shouldUpdate = !faceId || (curFrameId - lastFrame) >= FACE_UPDATE_EVERY_FRAMES;
    if (shouldUpdate) {
      const vec = await getFaceEmbedding(t.bbox);
      if (vec) {
        if (!faceId) {
          const match = findBestFace(vec);
          faceId = match ?? nextFaceId++;
          faceIdByTrackId.set(t.id, faceId);
        }
        updateFaceGallery(faceId, vec, now);
        trackIdLastFaceFrame.set(t.id, curFrameId);
      } else if (!faceId) {
        faceId = nextFaceId++;
        faceIdByTrackId.set(t.id, faceId);
      }
    }
    t.displayId = faceId ?? t.displayId ?? t.id;
  }
  pruneFaceGallery(now);
  return tracks;
}

async function sendTracks(tracks, id) {
  const trackPayloads = tracks.map(t => ({
    id: t.displayId ?? t.id,
    bbox: t.bbox,
    score: t.score,
    cls: t.cls,
    image: cropTrackImage(video, t.bbox),
  }));

  const payload = {
    type: "tracks",
    ts: Date.now(),
    frame_id: id,
    tracks: trackPayloads
  };

  try {
    if (ENABLE_WS && ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify(payload));
      return;
    }
    await fetch("http://127.0.0.1:8080/tracks", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  } catch (e) {
    console.error("send error", e);
  }
}

function cropTrackImage(videoEl, bbox) {
  const [x1, y1, x2, y2] = bbox;
  const sx = Math.max(0, Math.floor(x1));
  const sy = Math.max(0, Math.floor(y1));
  const sw = Math.max(1, Math.floor(x2 - x1));
  const sh = Math.max(1, Math.floor(y2 - y1));
  if (!videoEl.videoWidth || !videoEl.videoHeight) return null;
  const w = Math.min(sw, videoEl.videoWidth - sx);
  const h = Math.min(sh, videoEl.videoHeight - sy);
  if (w <= 0 || h <= 0) return null;

  const off = document.createElement("canvas");
  off.width = w;
  off.height = h;
  const octx = off.getContext("2d");
  octx.drawImage(videoEl, sx, sy, w, h, 0, 0, w, h);
  octx.lineWidth = 2;
  octx.strokeStyle = "lime";
  octx.strokeRect(0, 0, w, h);
  return off.toDataURL("image/jpeg", 0.6);
}

// --------- Utils ----------
function setStatus(s) { statusEl.textContent = s; }

function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }

function iou(a, b) {
  const x1 = Math.max(a[0], b[0]);
  const y1 = Math.max(a[1], b[1]);
  const x2 = Math.min(a[2], b[2]);
  const y2 = Math.min(a[3], b[3]);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const areaA = Math.max(0, a[2] - a[0]) * Math.max(0, a[3] - a[1]);
  const areaB = Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]);
  const union = areaA + areaB - inter;
  return union <= 0 ? 0 : inter / union;
}

function nms(boxes, scores, iouThresh) {
  // Greedy NMS
  const idxs = scores
    .map((s, i) => [s, i])
    .sort((a, b) => b[0] - a[0])
    .map(x => x[1]);

  const keep = [];
  while (idxs.length) {
    const cur = idxs.shift();
    keep.push(cur);
    const rest = [];
    for (const j of idxs) {
      if (iou(boxes[cur], boxes[j]) < iouThresh) rest.push(j);
    }
    idxs.splice(0, idxs.length, ...rest);
  }
  return keep;
}

// Letterbox resize to square input (YOLOv8 expects e.g. 640x640)
function letterboxToSquare(imageData, targetSize = 640) {
  const srcW = imageData.width;
  const srcH = imageData.height;
  const scale = Math.min(targetSize / srcW, targetSize / srcH);
  const newW = Math.round(srcW * scale);
  const newH = Math.round(srcH * scale);

  const off = document.createElement("canvas");
  off.width = targetSize;
  off.height = targetSize;
  const octx = off.getContext("2d");

  // fill with gray (YOLO letterbox style)
  octx.fillStyle = "#808080";
  octx.fillRect(0, 0, targetSize, targetSize);

  const dx = Math.floor((targetSize - newW) / 2);
  const dy = Math.floor((targetSize - newH) / 2);

  // put original into tmp canvas so drawImage scales correctly
  const tmp = document.createElement("canvas");
  tmp.width = srcW;
  tmp.height = srcH;
  tmp.getContext("2d").putImageData(imageData, 0, 0);

  octx.drawImage(tmp, 0, 0, srcW, srcH, dx, dy, newW, newH);

  const boxed = octx.getImageData(0, 0, targetSize, targetSize);
  return { boxed, scale, dx, dy, targetSize, srcW, srcH, newW, newH };
}

function imageDataToTensor(boxedImageData) {
  // RGBA Uint8ClampedArray -> Float32 [1,3,H,W] normalized 0..1
  const { data, width: W, height: H } = boxedImageData;
  const float = new Float32Array(1 * 3 * H * W);

  // Fill CHW
  let p = 0;
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const i = (y * W + x) * 4;
      const r = data[i] / 255;
      const g = data[i + 1] / 255;
      const b = data[i + 2] / 255;

      float[p + 0 * H * W] = r;
      float[p + 1 * H * W] = g;
      float[p + 2 * H * W] = b;
      p++;
    }
  }

  return new ort.Tensor("float32", float, [1, 3, H, W]);
}

// YOLOv8 output decoder (supports common output layouts)
function decodeYolo(outputTensor, meta, confThresh) {
  // Common YOLOv8 ONNX output:
  //  - [1, 84, 8400] (cx,cy,w,h + 80 class scores)
  //  - OR [1, 8400, 84]
  const data = outputTensor.data;
  const dims = outputTensor.dims;

  let num, stride, transposed = false;

  if (dims.length === 3 && dims[1] < dims[2]) {
    // [1, 84, 8400]
    stride = dims[1];
    num = dims[2];
    transposed = false;
  } else if (dims.length === 3 && dims[1] > dims[2]) {
    // [1, 8400, 84]
    num = dims[1];
    stride = dims[2];
    transposed = true;
  } else {
    throw new Error(`Unsupported YOLO output shape: ${dims.join("x")}`);
  }

  const dets = [];

  for (let i = 0; i < num; i++) {
    const get = (k) => {
      if (!transposed) return data[k * num + i];
      return data[i * stride + k];
    };

    let cx = get(0);
    let cy = get(1);
    let w = get(2);
    let h = get(3);

    // Some exports output normalized box coords in 0..1.
    const looksNormalized = Math.max(cx, cy, w, h) <= 2;
    if (looksNormalized) {
      const s = meta.targetSize;
      cx *= s;
      cy *= s;
      w *= s;
      h *= s;
    }

    let bestCls = -1;
    let bestScore = 0;
    for (let c = 4; c < stride; c++) {
      const s = get(c);
      if (s > bestScore) {
        bestScore = s;
        bestCls = c - 4;
      }
    }

    if (bestScore < confThresh) continue;

    // model coords -> letterbox coords
    const x1 = cx - w / 2;
    const y1 = cy - h / 2;
    const x2 = cx + w / 2;
    const y2 = cy + h / 2;

    // Undo letterbox: (x - dx)/scale
    const ox1 = (x1 - meta.dx) / meta.scale;
    const oy1 = (y1 - meta.dy) / meta.scale;
    const ox2 = (x2 - meta.dx) / meta.scale;
    const oy2 = (y2 - meta.dy) / meta.scale;

    // Clamp to frame size
    const bx1 = clamp(ox1, 0, meta.srcW);
    const by1 = clamp(oy1, 0, meta.srcH);
    const bx2 = clamp(ox2, 0, meta.srcW);
    const by2 = clamp(oy2, 0, meta.srcH);

    dets.push({
      bbox: [bx1, by1, bx2, by2],
      score: bestScore,
      cls: bestCls,
    });
  }

  return dets;
}

// --------- Main ----------
let session = null;
let running = false;
let lastFrameTs = 0;

async function initOrt() {
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.simd = true;

  setStatus("loading model...");
  try {
    session = await ort.InferenceSession.create(MODEL_URL, {
      executionProviders: ["webgpu"],
      graphOptimizationLevel: "all",
    });
    setStatus("model loaded (WebGPU) ✅");
  } catch (e) {
    console.warn("WebGPU init failed, falling back to WASM", e);
    session = await ort.InferenceSession.create(MODEL_URL, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });
    setStatus("model loaded (WASM) ✅");
  }
}

async function startCamera() {
  const fps = Number(fpsSelect.value);

  const stream = await navigator.mediaDevices.getUserMedia({
    audio: false,
    video: {
      width: { ideal: 1280 },
      height: { ideal: 720 },
      frameRate: { ideal: fps, max: fps }
    }
  });

  video.srcObject = stream;
  await new Promise(r => (video.onloadedmetadata = () => r()));
  await video.play();

  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
}

async function startVideoFile(file) {
  if (currentVideoUrl) {
    URL.revokeObjectURL(currentVideoUrl);
    currentVideoUrl = null;
  }

  currentVideoUrl = URL.createObjectURL(file);
  video.srcObject = null;
  video.src = currentVideoUrl;
  video.loop = true;
  await new Promise(r => (video.onloadedmetadata = () => r()));
  await video.play();

  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
}

function stopCamera() {
  const s = video.srcObject;
  if (s) {
    for (const t of s.getTracks()) t.stop();
  }
  video.srcObject = null;
  if (currentVideoUrl) {
    URL.revokeObjectURL(currentVideoUrl);
    currentVideoUrl = null;
  }
  video.pause();
  video.removeAttribute("src");
}

function drawTracks(tracks) {
  ctx.lineWidth = 2;
  ctx.font = "16px system-ui";

  for (const t of tracks) {
    const [x1, y1, x2, y2] = t.bbox;

    const isLost = t.state === "lost";
    ctx.strokeStyle = "lime";
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

    const now = Date.now();
    if (t.firstSeenTs == null) t.firstSeenTs = now;
    t.lastSeenTs = now;
    const seconds = Math.max(0, Math.floor((t.lastSeenTs - t.firstSeenTs) / 1000));
    const displayId = t.displayId ?? t.id;
    const label = `ID ${displayId} ${seconds}s ${(t.score * 100).toFixed(0)}%`;
    const tw = ctx.measureText(label).width;

    ctx.fillStyle = "rgba(0,0,0,0.6)";
    ctx.fillRect(x1, Math.max(0, y1 - 22), tw + 8, 22);

    ctx.fillStyle = "white";
    ctx.fillText(label, x1 + 4, Math.max(16, y1 - 6));
  }
}


async function loop() {
  if (!running) return;

  const curFrameId = frameId++;

  // FPS throttle
  const targetFps = Number(fpsSelect.value);
  const now = performance.now();
  const minDt = 1000 / targetFps;
  if (now - lastFrameTs < minDt) {
    requestAnimationFrame(loop);
    return;
  }
  lastFrameTs = now;

  // Draw current video frame
  ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

  // Get pixels
  const frame = ctx.getImageData(0, 0, canvas.width, canvas.height);

  // Preprocess
  const meta = letterboxToSquare(frame, INPUT_SIZE);
  const inputTensor = imageDataToTensor(meta.boxed);

  // Inference
  const feeds = { [session.inputNames[0]]: inputTensor };
  const results = await session.run(feeds);
  const outTensor = results[session.outputNames[0]];

  // Decode
  let dets = decodeYolo(outTensor, meta, CONF_THRESH);

  // Only persons
  dets = dets.filter(d => d.cls === PERSON_CLASS);

  // Filter tiny boxes to reduce false positives
  const minArea = meta.srcW * meta.srcH * 0.01;
  dets = dets.filter(d => {
    const [x1, y1, x2, y2] = d.bbox;
    return (x2 - x1) * (y2 - y1) >= minArea;
  });

  // NMS
  const boxes = dets.map(d => d.bbox);
  const scores = dets.map(d => d.score);
  const keepIdx = nms(boxes, scores, NMS_IOU);
  const finalDets = keepIdx.map(i => dets[i]);

  // Track
  let tracks = tracker.update(finalDets);
  tracks = await assignReidIds(tracks, curFrameId);
  tracks = await assignFaceIds(tracks, curFrameId);

  // Draw overlays
  drawTracks(tracks);

  // Send tracks EVERY frame
  if (curFrameId % 3 === 0) sendTracks(tracks, curFrameId);

  requestAnimationFrame(loop);
}

// --------- UI handlers ----------
startBtn.onclick = async () => {
  try {
    startBtn.disabled = true;
    stopBtn.disabled = false;
    running = true;
    frameId = 0;

    // Connect WebSocket (non-blocking)
    if (ENABLE_WS) connectWS(WS_URL);

    if (!session) await initOrt();
    if (reidEnabled && !reidSession) await initReid();
    if (faceEnabled && !faceSession) await initFace();
    if (fileInput?.files?.length) {
      await startVideoFile(fileInput.files[0]);
    } else {
      await startCamera();
    }

    setStatus("running...");
    requestAnimationFrame(loop);
  } catch (e) {
    console.error(e);
    setStatus("error: " + e.message);
    running = false;
    startBtn.disabled = false;
    stopBtn.disabled = true;
    stopCamera();
    closeWS();
  }
};

stopBtn.onclick = () => {
  running = false;
  startBtn.disabled = false;
  stopBtn.disabled = true;
  setStatus("stopped");
  stopCamera();
  closeWS();
};
