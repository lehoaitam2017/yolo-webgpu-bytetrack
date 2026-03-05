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
const CONF_THRESH = 0.25;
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
const fpsSelect = document.getElementById("fpsSelect");
const statusEl = document.getElementById("status");

// --------- WebSocket State ----------
let ws = null;
let frameId = 0;
const HOLD_SECONDS = 5;
const SMOOTH_ALPHA = 0.7;
const MATCH_IOU = 0.5;
const boxCache = new Map();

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

async function sendTracks(tracks, id) {
  const payload = {
    type: "tracks",
    ts: Date.now(),
    frame_id: id,
    tracks: tracks.map(t => ({
      id: t.id,
      bbox: t.bbox,
      score: t.score,
      cls: t.cls
    }))
  };

  try {
    if (tracks.length > 0) {
      payload.image = canvas.toDataURL("image/jpeg", 0.6);
    }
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

function stopCamera() {
  const s = video.srcObject;
  if (s) {
    for (const t of s.getTracks()) t.stop();
  }
  video.srcObject = null;
}

function drawTracks(tracks) {
  ctx.lineWidth = 2;
  ctx.font = "16px system-ui";

  for (const t of tracks) {
    const [x1, y1, x2, y2] = t.bbox;

    const isLost = t.state === "lost";
    ctx.strokeStyle = "lime";
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

    const first = t.firstSeenTs ?? Date.now();
    const last = t.lastSeenTs ?? Date.now();
    const seconds = Math.max(0, Math.floor((last - first) / 1000));
    const label = `ID ${t.id} ${seconds}s ${(t.score * 100).toFixed(0)}%`;
    const tw = ctx.measureText(label).width;

    ctx.fillStyle = "rgba(0,0,0,0.6)";
    ctx.fillRect(x1, Math.max(0, y1 - 22), tw + 8, 22);

    ctx.fillStyle = "white";
    ctx.fillText(label, x1 + 4, Math.max(16, y1 - 6));
  }
}

function smoothBbox(prev, next, alpha) {
  const out = [];
  for (let i = 0; i < 4; i++) {
    out[i] = prev[i] * alpha + next[i] * (1 - alpha);
  }
  return out;
}

function findBestCacheMatch(bbox, usedIds) {
  let bestId = null;
  let bestIou = 0;
  for (const [id, info] of boxCache) {
    if (usedIds.has(id)) continue;
    const v = iou(info.bbox, bbox);
    if (v > bestIou) {
      bestIou = v;
      bestId = id;
    }
  }
  return bestIou >= MATCH_IOU ? bestId : null;
}

function updateBoxCache(tracks, curFrameId, holdFrames) {
  const usedIds = new Set();
  for (const t of tracks) {
    const matchId = findBestCacheMatch(t.bbox, usedIds);
    const id = matchId ?? t.id;
    usedIds.add(id);

    const existing = boxCache.get(id);
    const now = Date.now();
    const firstSeenTs = existing?.firstSeenTs ?? now;
    const lastSeenTs = now;
    const bbox = existing ? smoothBbox(existing.bbox, t.bbox, SMOOTH_ALPHA) : t.bbox;

    boxCache.set(id, {
      id,
      bbox,
      score: t.score,
      cls: t.cls,
      state: t.state,
      firstSeenTs,
      lastSeenTs,
      lastSeenFrame: curFrameId,
    });
  }

  for (const [id, info] of boxCache) {
    if (curFrameId - info.lastSeenFrame > holdFrames) {
      boxCache.delete(id);
    }
  }
}

function getHeldTracks(curFrameId, holdFrames) {
  const held = [];
  for (const info of boxCache.values()) {
    if (curFrameId - info.lastSeenFrame <= holdFrames) {
      held.push(info);
    }
  }
  return held;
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

  // NMS
  const boxes = dets.map(d => d.bbox);
  const scores = dets.map(d => d.score);
  const keepIdx = nms(boxes, scores, NMS_IOU);
  const finalDets = keepIdx.map(i => dets[i]);

  // Track
  const tracks = tracker.update(finalDets);
  const holdFrames = Math.max(1, Math.round(HOLD_SECONDS * targetFps));
  updateBoxCache(tracks, curFrameId, holdFrames);
  const heldTracks = getHeldTracks(curFrameId, holdFrames);

  // Draw overlays
  drawTracks(heldTracks);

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
    await startCamera();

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
