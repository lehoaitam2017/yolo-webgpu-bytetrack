const express = require("express");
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

app.listen(8080, () => console.log("HTTP server listening on http://127.0.0.1:8080"));