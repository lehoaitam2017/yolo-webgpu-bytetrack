// server.js
const WebSocket = require("ws");

const wss = new WebSocket.Server({
  port: 8080,
  perMessageDeflate: true, // IMPORTANT: correct option name
});

wss.on("headers", (headers) => {
  // If server negotiates compression, this will show it.
  const ext = headers.filter(h => h.toLowerCase().startsWith("sec-websocket-extensions"));
  console.log("Handshake response extensions:", ext);
});

wss.on("connection", (ws, req) => {
  console.log("Client connected");
  console.log("Client requested extensions:", req.headers["sec-websocket-extensions"]);
  console.log("Negotiated ws.extensions =", ws.extensions); // should be "" if compression disabled

  ws.on("message", (data) => {
    // If you stream every frame, this will be a lot; keep it light:
    try {
      const msg = JSON.parse(data.toString("utf8"));
      console.log("frame", msg.frame_id, "tracks", msg.tracks.length);
    } catch {
      console.log("raw msg len", data.length);
    }
  });

  ws.on("error", (err) => console.error("Socket error:", err));
});

wss.on("error", (err) => console.error("WSS error:", err));

console.log("WS listening on ws://localhost:8080");