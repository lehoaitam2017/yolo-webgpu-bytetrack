const WebSocket = require("ws");

const wss = new WebSocket.Server({
  port: 8080,
  perMessageDeflate: false,
});

wss.on("connection", (ws) => {
  console.log("Client connected");

  ws.on("message", (data) => {
    const msg = JSON.parse(data.toString());
    console.log("frame", msg.frame_id, "tracks:", msg.tracks.length);
  });

  ws.on("error", (err) => {
    console.error("Socket error:", err);
  });
});

console.log("WS listening on ws://localhost:8080");