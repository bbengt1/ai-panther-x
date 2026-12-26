from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..models import RobotPose
from ..perception import Detection, Obstacle, Target
from .navigator import VelocityCommand


@dataclass(frozen=True, slots=True)
class VisualizerSnapshot:
    """2D top-down and live-camera state rendered on the local operator dashboard."""

    pose: RobotPose = field(default_factory=RobotPose)
    obstacles: tuple[Obstacle, ...] = ()
    targets: tuple[Target, ...] = ()
    planned_path: tuple[RobotPose, ...] = ()
    velocity: VelocityCommand = field(default_factory=VelocityCommand)
    detections: tuple[Detection, ...] = ()
    status: str = "idle"
    active_target: str | None = None
    last_command: str | None = None
    last_spoken: str | None = None
    gait_state: str = "sitting"
    collision_detected: bool = False
    active_emote: str | None = None
    companion_mode: str = "off"
    companion_mood: str = "calm"
    camera_available: bool = False
    frame_width: int = 0
    frame_height: int = 0


def snapshot_to_dict(snapshot: VisualizerSnapshot) -> dict[str, Any]:
    """Serialize a VisualizerSnapshot into a plain JSON-safe dictionary."""
    return {
        "pose": {
            "x": round(snapshot.pose.x, 4),
            "y": round(snapshot.pose.y, 4),
            "heading_deg": round(snapshot.pose.heading_deg, 2),
        },
        "velocity": {
            "linear_mps": round(snapshot.velocity.linear_mps, 4),
            "angular_dps": round(snapshot.velocity.angular_dps, 2),
        },
        "obstacles": [
            {
                "x": round(obs.x, 4),
                "y": round(obs.y, 4),
                "radius": round(obs.radius, 4),
                "label": obs.label,
            }
            for obs in snapshot.obstacles
        ],
        "targets": [
            {
                "name": target.name,
                "x": round(target.x, 4),
                "y": round(target.y, 4),
            }
            for target in snapshot.targets
        ],
        "planned_path": [
            {
                "x": round(wp.x, 4),
                "y": round(wp.y, 4),
                "heading_deg": round(wp.heading_deg, 2),
            }
            for wp in snapshot.planned_path
        ],
        "detections": [
            {
                "label": det.label,
                "confidence": round(det.confidence, 3),
                "bearing": det.bearing.value,
                "proximity": det.proximity.value,
                "bbox": {
                    "x1": round(det.bbox.x1, 4),
                    "y1": round(det.bbox.y1, 4),
                    "x2": round(det.bbox.x2, 4),
                    "y2": round(det.bbox.y2, 4),
                },
            }
            for det in snapshot.detections
        ],
        "status": snapshot.status,
        "active_target": snapshot.active_target,
        "last_command": snapshot.last_command,
        "last_spoken": snapshot.last_spoken,
        "gait_state": snapshot.gait_state,
        "collision_detected": snapshot.collision_detected,
        "active_emote": snapshot.active_emote,
        "companion_mode": snapshot.companion_mode,
        "companion_mood": snapshot.companion_mood,
        "camera_available": snapshot.camera_available,
        "frame_width": snapshot.frame_width,
        "frame_height": snapshot.frame_height,
    }


def render_visualizer_html() -> str:
    """Return a self-contained HTML5 Canvas 2D + Live Camera visualizer page (zero external deps)."""
    return """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Panther X 2D Top-Down Visualizer</title>
  <style>
    :root {
      --bg: #f4efe6;
      --panel: #fffaf2;
      --ink: #1f2430;
      --accent: #0f766e;
      --danger: #b91c1c;
      --warn: #d97706;
      --muted: #6b7280;
      --line: #d6c8af;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: Georgia, "Iowan Old Style", serif;
      background: radial-gradient(circle at top, #fff7e8 0%, var(--bg) 45%, #e7dcc8 100%);
      color: var(--ink);
    }
    main {
      max-width: 1320px;
      margin: 24px auto;
      background: rgba(255, 250, 242, 0.94);
      border: 1px solid var(--line);
      border-radius: 22px;
      box-shadow: 0 20px 60px rgba(31, 36, 48, 0.12);
      padding: 24px;
    }
    header {
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      flex-wrap: wrap;
      gap: 12px;
      margin-bottom: 18px;
    }
    h1 { margin: 0; font-size: 1.9rem; }
    a.nav-link {
      color: var(--accent);
      text-decoration: none;
      font-weight: 700;
      border: 1px solid var(--accent);
      padding: 6px 12px;
      border-radius: 999px;
      font-size: 0.9rem;
    }
    .layout {
      display: grid;
      grid-template-columns: minmax(360px, 1.85fr) minmax(260px, 1fr);
      gap: 20px;
      align-items: start;
    }
    @media (max-width: 960px) {
      .layout { grid-template-columns: 1fr; }
    }
    .visuals {
      display: flex;
      flex-direction: column;
      gap: 16px;
    }
    .canvas-wrap {
      background: #141923;
      border-radius: 16px;
      padding: 12px;
      border: 1px solid #2b3446;
    }
    .panel-bar {
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 10px;
      margin-bottom: 8px;
      color: #e2e8f0;
      font-size: 0.85rem;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    }
    .panel-title {
      font-weight: 700;
      letter-spacing: 0.04em;
      text-transform: uppercase;
    }
    .controls {
      display: flex;
      align-items: center;
      gap: 12px;
      flex-wrap: wrap;
    }
    .controls label {
      display: inline-flex;
      align-items: center;
      gap: 5px;
      cursor: pointer;
      user-select: none;
    }
    canvas {
      display: block;
      width: 100%;
      height: auto;
      border-radius: 10px;
      background: #0f141d;
    }
    .legend {
      display: flex;
      flex-wrap: wrap;
      gap: 12px;
      margin-top: 10px;
      color: #cbd5e1;
      font-size: 0.82rem;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    }
    .dot {
      display: inline-block;
      width: 10px;
      height: 10px;
      border-radius: 50%;
      margin-right: 5px;
      vertical-align: middle;
    }
    .hud {
      display: flex;
      flex-direction: column;
      gap: 12px;
    }
    .card {
      background: rgba(255, 255, 255, 0.78);
      border: 1px solid var(--line);
      border-radius: 14px;
      padding: 14px;
    }
    .label {
      color: var(--muted);
      font-size: 0.78rem;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      margin-bottom: 4px;
    }
    .value {
      font-size: 1.05rem;
      font-weight: 700;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      word-break: break-word;
    }
    .badge {
      display: inline-block;
      padding: 3px 9px;
      border-radius: 999px;
      font-size: 0.8rem;
      font-weight: 700;
      text-transform: uppercase;
      background: #e2e8f0;
      color: #1e293b;
    }
    .badge.navigating, .badge.patrolling, .badge.live { background: #ccfbf1; color: #0f766e; }
    .badge.arrived { background: #dcfce7; color: #166534; }
    .badge.blocked, .badge.stopped { background: #fee2e2; color: #991b1b; }
    .badge.happy { background: #dcfce7; color: #166534; }
    .badge.curious { background: #e0f2fe; color: #0369a1; }
    .badge.resting, .badge.paused, .badge.sim { background: #f1f5f9; color: #475569; }
    .badge.calm { background: #ccfbf1; color: #0f766e; }
    .badge.alert { background: #fef3c7; color: #92400e; }
    ul.det-list {
      margin: 6px 0 0 0;
      padding-left: 18px;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 0.86rem;
    }
  </style>
</head>
<body>
  <main>
    <header>
      <div>
        <h1>Panther X 2D Top-Down Visualizer</h1>
        <div style="color: var(--muted); font-size: 0.92rem;">Live camera feed with YOLO11n overlay, pose, obstacles, targets, planned path, and velocity commands</div>
      </div>
      <a class="nav-link" href="/">Back to Dashboard</a>
    </header>
    <div class="layout">
      <div class="visuals">
        <div class="canvas-wrap">
          <div class="panel-bar">
            <div><span class="panel-title">Live Camera + YOLO11n Overlay</span> <span id="camera-status" class="badge">waiting</span></div>
            <div class="controls">
              <label><input id="toggle-boxes" type="checkbox" checked> Show Boxes</label>
              <label><input id="toggle-feed" type="checkbox" checked> Live Feed</label>
            </div>
          </div>
          <canvas id="camera" width="640" height="360"></canvas>
          <div class="legend">
            <span><span class="dot" style="background:#ef4444"></span>Near</span>
            <span><span class="dot" style="background:#f59e0b"></span>Medium</span>
            <span><span class="dot" style="background:#22c55e"></span>Far</span>
          </div>
        </div>
        <div class="canvas-wrap">
          <div class="panel-bar">
            <span class="panel-title">2D Top-Down Map</span>
          </div>
          <canvas id="map" width="640" height="480"></canvas>
          <div class="legend">
            <span><span class="dot" style="background:#38bdf8"></span>Robot + Heading</span>
            <span><span class="dot" style="background:#ef4444"></span>Obstacle</span>
            <span><span class="dot" style="background:#14b8a6"></span>Target</span>
            <span><span class="dot" style="background:#facc15"></span>Planned Path</span>
          </div>
        </div>
      </div>
      <aside class="hud">
        <div class="card">
          <div class="label">Navigation Status</div>
          <div class="value"><span id="status-badge" class="badge">idle</span> <span id="gait-text" style="font-size:0.85rem;color:var(--muted)"></span></div>
        </div>
        <div class="card">
          <div class="label">Pose (x, y, heading)</div>
          <div id="pose-val" class="value">0.00 m, 0.00 m, 0.0 deg</div>
        </div>
        <div class="card">
          <div class="label">Velocity Command</div>
          <div id="vel-val" class="value">0.00 m/s, 0.0 deg/s</div>
        </div>
        <div class="card">
          <div class="label">Active Target</div>
          <div id="target-val" class="value">none</div>
        </div>
        <div class="card">
          <div class="label">Companion &amp; Emote</div>
          <div><span id="mood-badge" class="badge calm">calm</span> <span id="companion-mode-text" style="margin-left:8px;color:var(--muted)">mode: off</span></div>
          <div id="emote-val" style="margin-top:6px;font-size:0.92rem;color:var(--muted)">emote: none</div>
        </div>
        <div class="card">
          <div class="label">Last Command / Spoken</div>
          <div id="cmd-val" class="value">none</div>
          <div id="spoken-val" style="margin-top:6px;font-size:0.92rem;color:var(--muted)">—</div>
        </div>
        <div class="card">
          <div class="label">Detected Objects</div>
          <ul id="det-list" class="det-list"><li>none</li></ul>
        </div>
      </aside>
    </div>
  </main>
  <script>
    const canvas = document.getElementById("map");
    const ctx = canvas.getContext("2d");
    const camCanvas = document.getElementById("camera");
    const camCtx = camCanvas.getContext("2d");
    const toggleBoxes = document.getElementById("toggle-boxes");
    const toggleFeed = document.getElementById("toggle-feed");
    const camStatus = document.getElementById("camera-status");

    let latestSnap = null;
    let latestImg = null;
    let latestObjUrl = null;
    let snapInFlight = false;
    let frameInFlight = false;

    function boxColor(proximity) {
      if (proximity === "near") return "#ef4444";
      if (proximity === "medium") return "#f59e0b";
      return "#22c55e";
    }

    function setCameraStatus(text, cls) {
      if (!camStatus) return;
      camStatus.textContent = text;
      camStatus.className = "badge " + (cls || "");
    }

    function drawCamera(snap) {
      const w = camCanvas.width;
      const h = camCanvas.height;
      camCtx.clearRect(0, 0, w, h);
      if (latestImg) {
        camCtx.drawImage(latestImg, 0, 0, w, h);
      } else {
        camCtx.fillStyle = "#0f141d";
        camCtx.fillRect(0, 0, w, h);
        camCtx.fillStyle = "#94a3b8";
        camCtx.font = "14px ui-monospace, SFMono-Regular, Menlo, monospace";
        camCtx.textAlign = "center";
        const msg = snap && snap.camera_available
          ? "Simulated or non-JPEG camera feed (overlay active)"
          : "Waiting for live camera frame...";
        camCtx.fillText(msg, w / 2, h / 2);
        camCtx.textAlign = "left";
      }

      if (!toggleBoxes || !toggleBoxes.checked) return;
      const dets = (snap && snap.detections) ? snap.detections : [];
      camCtx.font = "bold 12px ui-monospace, SFMono-Regular, Menlo, monospace";
      for (const d of dets) {
        if (!d.bbox) continue;
        const x1 = Math.max(0, Math.min(1, d.bbox.x1)) * w;
        const y1 = Math.max(0, Math.min(1, d.bbox.y1)) * h;
        const x2 = Math.max(0, Math.min(1, d.bbox.x2)) * w;
        const y2 = Math.max(0, Math.min(1, d.bbox.y2)) * h;
        const bw = Math.max(2, x2 - x1);
        const bh = Math.max(2, y2 - y1);
        const color = boxColor(d.proximity);

        camCtx.strokeStyle = color;
        camCtx.lineWidth = 2.5;
        camCtx.strokeRect(x1, y1, bw, bh);

        const caption = d.label + " " + Math.round((d.confidence || 0) * 100) + "% · " + d.proximity + " · " + d.bearing;
        const textW = camCtx.measureText(caption).width;
        const pillH = 20;
        const pillY = y1 >= pillH + 2 ? y1 - pillH - 2 : y1 + 2;
        camCtx.fillStyle = "rgba(15, 20, 29, 0.82)";
        camCtx.fillRect(x1, pillY, textW + 10, pillH);
        camCtx.fillStyle = color;
        camCtx.fillRect(x1, pillY, 3, pillH);
        camCtx.fillStyle = "#f8fafc";
        camCtx.fillText(caption, x1 + 6, pillY + 14);
      }
    }

    function worldBounds(snap) {
      let xs = [-2, 4, snap.pose.x];
      let ys = [-2, 4, snap.pose.y];
      for (const o of snap.obstacles || []) { xs.push(o.x - o.radius - 0.5, o.x + o.radius + 0.5); ys.push(o.y - o.radius - 0.5, o.y + o.radius + 0.5); }
      for (const t of snap.targets || []) { xs.push(t.x - 0.5, t.x + 0.5); ys.push(t.y - 0.5, t.y + 0.5); }
      for (const p of snap.planned_path || []) { xs.push(p.x - 0.5, p.x + 0.5); ys.push(p.y - 0.5, p.y + 0.5); }
      const minX = Math.min(...xs), maxX = Math.max(...xs);
      const minY = Math.min(...ys), maxY = Math.max(...ys);
      return { minX, maxX, minY, maxY };
    }

    function draw(snap) {
      const w = canvas.width, h = canvas.height, pad = 36;
      ctx.clearRect(0, 0, w, h);
      const b = worldBounds(snap);
      const spanX = Math.max(2, b.maxX - b.minX);
      const spanY = Math.max(2, b.maxY - b.minY);
      const scale = Math.min((w - 2 * pad) / spanX, (h - 2 * pad) / spanY);
      const cx = (b.minX + b.maxX) / 2;
      const cy = (b.minY + b.maxY) / 2;
      const toX = (x) => w / 2 + (x - cx) * scale;
      const toY = (y) => h / 2 - (y - cy) * scale;

      ctx.strokeStyle = "#1e293b";
      ctx.lineWidth = 1;
      for (let gx = Math.floor(b.minX); gx <= Math.ceil(b.maxX); gx++) {
        ctx.beginPath(); ctx.moveTo(toX(gx), 0); ctx.lineTo(toX(gx), h); ctx.stroke();
      }
      for (let gy = Math.floor(b.minY); gy <= Math.ceil(b.maxY); gy++) {
        ctx.beginPath(); ctx.moveTo(0, toY(gy)); ctx.lineTo(w, toY(gy)); ctx.stroke();
      }

      ctx.strokeStyle = "#334155";
      ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.moveTo(toX(0), 0); ctx.lineTo(toX(0), h); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(0, toY(0)); ctx.lineTo(w, toY(0)); ctx.stroke();

      const path = snap.planned_path || [];
      if (path.length > 0) {
        ctx.save();
        ctx.strokeStyle = "#facc15";
        ctx.lineWidth = 2.5;
        ctx.setLineDash([6, 5]);
        ctx.beginPath();
        ctx.moveTo(toX(snap.pose.x), toY(snap.pose.y));
        for (const wp of path) { ctx.lineTo(toX(wp.x), toY(wp.y)); }
        ctx.stroke();
        ctx.restore();
        for (const wp of path) {
          ctx.fillStyle = "#facc15";
          ctx.beginPath(); ctx.arc(toX(wp.x), toY(wp.y), 4, 0, Math.PI * 2); ctx.fill();
        }
      }

      for (const obs of snap.obstacles || []) {
        const ox = toX(obs.x), oy = toY(obs.y), r = Math.max(8, obs.radius * scale);
        ctx.fillStyle = "rgba(239, 68, 68, 0.32)";
        ctx.strokeStyle = "#ef4444";
        ctx.lineWidth = 2;
        ctx.beginPath(); ctx.arc(ox, oy, r, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
        ctx.fillStyle = "#fca5a5";
        ctx.font = "11px ui-monospace, monospace";
        ctx.fillText(obs.label || "obstacle", ox - 18, oy - r - 4);
      }

      for (const t of snap.targets || []) {
        const tx = toX(t.x), ty = toY(t.y);
        ctx.fillStyle = "#14b8a6";
        ctx.beginPath();
        ctx.moveTo(tx, ty - 8); ctx.lineTo(tx + 8, ty); ctx.lineTo(tx, ty + 8); ctx.lineTo(tx - 8, ty);
        ctx.closePath(); ctx.fill();
        ctx.fillStyle = "#99f6e4";
        ctx.font = "12px ui-monospace, monospace";
        ctx.fillText(t.name, tx + 10, ty + 4);
      }

      const rx = toX(snap.pose.x), ry = toY(snap.pose.y);
      const rad = (snap.pose.heading_deg * Math.PI) / 180;
      const bodyR = Math.max(10, 0.25 * scale);
      ctx.fillStyle = snap.collision_detected ? "#f97316" : "#38bdf8";
      ctx.strokeStyle = "#e0f2fe";
      ctx.lineWidth = 2;
      ctx.beginPath(); ctx.arc(rx, ry, bodyR, 0, Math.PI * 2); ctx.fill(); ctx.stroke();

      const arrowLen = bodyR + 14;
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.moveTo(rx, ry);
      ctx.lineTo(rx + Math.cos(rad) * arrowLen, ry - Math.sin(rad) * arrowLen);
      ctx.stroke();
    }

    function updateHud(snap) {
      const badge = document.getElementById("status-badge");
      badge.textContent = snap.status || "idle";
      badge.className = "badge " + (snap.status || "idle");
      document.getElementById("gait-text").textContent = "gait: " + (snap.gait_state || "unknown") + (snap.collision_detected ? " [COLLISION]" : "");
      document.getElementById("pose-val").textContent =
        snap.pose.x.toFixed(2) + " m, " + snap.pose.y.toFixed(2) + " m, " + snap.pose.heading_deg.toFixed(1) + " deg";
      document.getElementById("vel-val").textContent =
        snap.velocity.linear_mps.toFixed(2) + " m/s, " + snap.velocity.angular_dps.toFixed(1) + " deg/s";
      document.getElementById("target-val").textContent = snap.active_target || "none";
      const moodBadge = document.getElementById("mood-badge");
      if (moodBadge) {
        const mood = snap.companion_mood || "calm";
        moodBadge.textContent = mood;
        moodBadge.className = "badge " + mood;
      }
      const compMode = document.getElementById("companion-mode-text");
      if (compMode) {
        compMode.textContent = "mode: " + (snap.companion_mode || "off");
      }
      const emoteVal = document.getElementById("emote-val");
      if (emoteVal) {
        emoteVal.textContent = "emote: " + (snap.active_emote || "none");
      }
      document.getElementById("cmd-val").textContent = snap.last_command || "none";
      document.getElementById("spoken-val").textContent = snap.last_spoken || "—";

      const list = document.getElementById("det-list");
      const dets = snap.detections || [];
      if (dets.length === 0) {
        list.innerHTML = "<li>none</li>";
      } else {
        list.innerHTML = "";
        for (const d of dets) {
          const li = document.createElement("li");
          li.textContent = d.label + " (" + d.bearing + ", " + d.proximity + ", " + Math.round(d.confidence * 100) + "%)";
          list.appendChild(li);
        }
      }
    }

    async function poll() {
      if (snapInFlight) return;
      snapInFlight = true;
      try {
        const res = await fetch("/api/visualizer", { cache: "no-store" });
        if (res.ok) {
          const snap = await res.json();
          latestSnap = snap;
          draw(snap);
          drawCamera(snap);
          updateHud(snap);
        }
      } catch (_err) {
        // Retry on next tick
      } finally {
        snapInFlight = false;
      }
    }

    async function pollCameraFrame() {
      if (frameInFlight || document.hidden) return;
      if (toggleFeed && !toggleFeed.checked) {
        setCameraStatus("paused", "paused");
        return;
      }
      frameInFlight = true;
      try {
        const res = await fetch("/api/camera/frame.jpg?t=" + Date.now(), { cache: "no-store" });
        if (res.status === 200) {
          const blob = await res.blob();
          const url = URL.createObjectURL(blob);
          const img = new Image();
          img.onload = () => {
            if (latestObjUrl) URL.revokeObjectURL(latestObjUrl);
            latestObjUrl = url;
            latestImg = img;
            if (img.naturalWidth > 0 && img.naturalHeight > 0) {
              const targetW = 640;
              const targetH = Math.max(180, Math.round((img.naturalHeight / img.naturalWidth) * targetW));
              if (camCanvas.width !== targetW || camCanvas.height !== targetH) {
                camCanvas.width = targetW;
                camCanvas.height = targetH;
              }
            }
            setCameraStatus("live", "live");
            drawCamera(latestSnap);
          };
          img.onerror = () => {
            URL.revokeObjectURL(url);
          };
          img.src = url;
        } else if (res.status === 204) {
          latestImg = null;
          setCameraStatus(latestSnap && latestSnap.camera_available ? "sim" : "waiting", "sim");
          drawCamera(latestSnap);
        }
      } catch (_err) {
        // Retry on next tick
      } finally {
        frameInFlight = false;
      }
    }

    if (toggleBoxes) {
      toggleBoxes.addEventListener("change", () => drawCamera(latestSnap));
    }
    if (toggleFeed) {
      toggleFeed.addEventListener("change", () => {
        if (toggleFeed.checked) {
          pollCameraFrame();
        } else {
          setCameraStatus("paused", "paused");
        }
      });
    }

    poll();
    pollCameraFrame();
    setInterval(poll, 250);
    setInterval(pollCameraFrame, 200);
  </script>
</body>
</html>
"""
