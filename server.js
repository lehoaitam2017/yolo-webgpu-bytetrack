const http = require("http");
const express = require("express");
const WebSocket = require("ws");
const fs = require("fs");
const path = require("path");

const app = express();

app.use(express.json({ limit: "10mb" }));

app.use((req, res, next) => {
  res.setHeader("Access-Control-Allow-Origin", "http://localhost:8000");
  res.setHeader("Access-Control-Allow-Methods", "POST, OPTIONS");
  res.setHeader("Access-Control-Allow-Headers", "Content-Type");
  if (req.method === "OPTIONS") return res.sendStatus(204);
  next();
});

app.post("/tracks", (req, res) => {
  const msg = req.body;
  handleTracksMessage(msg);
  res.sendStatus(200);
});

const ACTIVE_TIMEOUT_MS = 5000;
const SNAPSHOT_BASE_DIR = path.join(__dirname, "snapshots");
fs.mkdirSync(SNAPSHOT_BASE_DIR, { recursive: true });
const tracksById = new Map();

function formatTs(ts) {
  return new Date(ts).toISOString().replace("T", " ").replace("Z", "");
}

function formatDuration(ms) {
  const total = Math.max(0, Math.floor(ms / 1000));
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  const pad = (n) => String(n).padStart(2, "0");
  return `${pad(h)}:${pad(m)}:${pad(s)}`;
}

function getDailySessionDir(ts) {
  const d = new Date(ts);
  const yyyy = d.getFullYear();
  const mm = String(d.getMonth() + 1).padStart(2, "0");
  const dd = String(d.getDate()).padStart(2, "0");
  const dir = path.join(SNAPSHOT_BASE_DIR, `${yyyy}-${mm}-${dd}`);
  fs.mkdirSync(dir, { recursive: true });
  return dir;
}

function saveSnapshot(id, tag, ts, dataUrl) {
  if (!dataUrl || typeof dataUrl !== "string") return;
  const m = dataUrl.match(/^data:image\/jpeg;base64,(.+)$/);
  if (!m) return;
  const buf = Buffer.from(m[1], "base64");
  const safeId = String(id).replace(/[^a-zA-Z0-9_-]/g, "_");
  const sessionDir = getDailySessionDir(ts);
  const file = path.join(sessionDir, `${safeId}_${tag}_${ts}.jpg`);
  fs.writeFile(file, buf, (err) => {
    if (err) console.warn("snapshot write failed", err.message);
  });
}

function handleTracksMessage(msg) {
  if (!msg || !Array.isArray(msg.tracks)) return;
  const now = Date.now();
  for (const t of msg.tracks) {
    if (t?.id == null) continue;
    const id = String(t.id);
    const existing = tracksById.get(id);
    if (existing) {
      existing.lastSeen = now;
      if (t.image) existing.lastImage = t.image;
    } else {
      tracksById.set(id, { firstSeen: now, lastSeen: now, lastImage: t.image });
      saveSnapshot(id, "start", now, t.image);
    }
  }
}

function flushInactive(now = Date.now()) {
  for (const [id, info] of tracksById) {
    if (now - info.lastSeen > ACTIVE_TIMEOUT_MS) {
      const start = formatTs(info.firstSeen);
      const end = formatTs(info.lastSeen);
      const durationMs = info.lastSeen - info.firstSeen;
      if (durationMs >= 1000) {
        const duration = formatDuration(durationMs);
        console.log(`ID ${id} from ${start} to ${end} duration ${duration}`);
        saveSnapshot(id, "end", info.lastSeen, info.lastImage);
      }
      tracksById.delete(id);
    }
  }
}

setInterval(() => flushInactive(), 1000).unref();

const server = http.createServer(app);
const wss = new WebSocket.Server({
  port: 8081,
  perMessageDeflate: true,
});

wss.on("connection", (socket) => {
  console.log("WS client connected");

  socket.on("message", (data) => {
    try {
      const msg = JSON.parse(data.toString());
      if (msg?.type === "tracks") {
        handleTracksMessage(msg);
      } else if (msg?.type === "hello") {
        console.log("WS hello");
      }
    } catch (e) {
      console.warn("WS message parse error", e.message);
    }
  });

  socket.on("error", (err) => {
    console.warn("WS client error", err.message);
  });

  socket.on("close", () => console.log("WS client disconnected"));
});

wss.on("error", (err) => {
  console.warn("WS server error", err.message);
});

server.listen(8080, () => console.log("HTTP server listening on http://127.0.0.1:8080"));
console.log("WS server listening on ws://127.0.0.1:8081");
