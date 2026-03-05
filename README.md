# YOLO WebGPU + ByteTrack

## Prerequisites
- Node.js 18+ (for `server.js`)
- Python 3 (for the static file server)
- Chrome or Chromium with WebGPU enabled

## Start the system
1. Start the backend (tracks + WebSocket + snapshots):
   ```bash
   node server.js
   ```
   - HTTP tracks endpoint: `http://127.0.0.1:8080/tracks`
   - WebSocket endpoint: `ws://127.0.0.1:8081`
   - Snapshots are saved under `./snapshots/YYYY-MM-DD/`

2. Serve the UI from the project folder:
   ```bash
   python3 -m http.server 8000
   ```

3. Open the UI in a browser:
   ```text
   http://localhost:8000
   ```

4. Click "Start camera" and allow camera access.

## Inspect ONNX models
Run the helper script to print model input/output specs:
```bash
python3 model-inspect.py path/to/model.onnx
```

## Notes
- The UI sends tracking data over WebSocket when connected and falls back to HTTP.
- `Target FPS` controls how many frames per second are processed (lower = less CPU/GPU).
