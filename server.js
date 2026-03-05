const http = require("http");
const express = require("express");
const WebSocket = require("ws");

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
  console.log("frame", msg.frame_id, "tracks:", msg.tracks?.length ?? 0);
  res.sendStatus(200);
});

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
        console.log("frame", msg.frame_id, "tracks:", msg.tracks?.length ?? 0);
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
