// tracker.js
// A lightweight ByteTrack-style tracker:
// - High-confidence detections associate first
// - Low-confidence detections can recover lost tracks
// - IoU-based matching + track lifecycle
//
// This is not a full Kalman ByteTrack, but it's a solid starter for stable IDs.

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

function greedyMatch(tracks, dets, iouThresh) {
  // returns: [ [trackIndex, detIndex], ... ], unmatchedTrackIdx[], unmatchedDetIdx[]
  const pairs = [];
  const usedT = new Set();
  const usedD = new Set();

  // compute all candidate pairs
  const candidates = [];
  for (let ti = 0; ti < tracks.length; ti++) {
    for (let di = 0; di < dets.length; di++) {
      const v = iou(tracks[ti].bbox, dets[di].bbox);
      if (v >= iouThresh) candidates.push([v, ti, di]);
    }
  }
  candidates.sort((a, b) => b[0] - a[0]);

  for (const [v, ti, di] of candidates) {
    if (usedT.has(ti) || usedD.has(di)) continue;
    usedT.add(ti);
    usedD.add(di);
    pairs.push([ti, di]);
  }

  const unmatchedT = [];
  const unmatchedD = [];
  for (let ti = 0; ti < tracks.length; ti++) if (!usedT.has(ti)) unmatchedT.push(ti);
  for (let di = 0; di < dets.length; di++) if (!usedD.has(di)) unmatchedD.push(di);

  return { pairs, unmatchedT, unmatchedD };
}

export class ByteTrackLite {
  constructor({
    highThresh = 0.35,
    lowThresh = 0.1,
    iouThresh = 0.15,
    maxLost = 300, // frames to keep "lost" tracks before deleting
  } = {}) {
    this.highThresh = highThresh;
    this.lowThresh = lowThresh;
    this.iouThresh = iouThresh;
    this.maxLost = maxLost;

    this.nextId = 1;
    this.tracks = []; // active + lost
  }

  update(detections) {
    // detections: [{bbox:[x1,y1,x2,y2], score, cls}]
    const high = detections.filter(d => d.score >= this.highThresh);
    const low = detections.filter(d => d.score >= this.lowThresh && d.score < this.highThresh);

    // split current tracks into active vs lost
    const active = this.tracks.filter(t => t.state === "active");
    const lost = this.tracks.filter(t => t.state === "lost");

    // 1) match HIGH dets to ACTIVE tracks
    const m1 = greedyMatch(active, high, this.iouThresh);
    for (const [ti, di] of m1.pairs) {
      const t = active[ti];
      const d = high[di];
      t.bbox = d.bbox;
      t.score = d.score;
      t.cls = d.cls;
      t.lostFrames = 0;
      t.hits += 1;
      t.state = "active";
    }

    // unmatched active tracks become lost
    for (const ti of m1.unmatchedT) {
      const t = active[ti];
      t.lostFrames += 1;
      t.state = "lost";
    }

    // unmatched high dets -> create new tracks
    for (const di of m1.unmatchedD) {
      const d = high[di];
      this.tracks.push({
        id: this.nextId++,
        bbox: d.bbox,
        score: d.score,
        cls: d.cls,
        hits: 1,
        lostFrames: 0,
        state: "active",
      });
    }

    // 2) match LOW dets to LOST tracks (re-activate)
    const stillLost = this.tracks.filter(t => t.state === "lost");
    const m2 = greedyMatch(stillLost, low, this.iouThresh);

    for (const [ti, di] of m2.pairs) {
      const t = stillLost[ti];
      const d = low[di];
      t.bbox = d.bbox;
      t.score = d.score;
      t.cls = d.cls;
      t.lostFrames = 0;
      t.hits += 1;
      t.state = "active";
    }

    // increment lost frames for those not recovered
    for (const ti of m2.unmatchedT) {
      const t = stillLost[ti];
      t.lostFrames += 1;
    }

    // 3) prune tracks lost too long
    this.tracks = this.tracks.filter(t => t.lostFrames <= this.maxLost);

    // return all tracks (active + lost) so UI can decide how to render
    return this.tracks.slice();
  }
}
