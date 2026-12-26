from __future__ import annotations

import html
import json
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlsplit

from .brain import BrainService
from .navigation.visualizer import render_visualizer_html, snapshot_to_dict
from .vision.camera import encode_frame_jpeg


def make_handler(brain: BrainService) -> type[BaseHTTPRequestHandler]:
    class DashboardHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            path = urlsplit(self.path).path
            if path == "/api/state":
                latest_state = brain.memory.latest_event("state")
                state = json.loads(latest_state["payload"]) if latest_state else asdict(brain.get_state())
                if "pose" not in state:
                    state["pose"] = asdict(brain.get_state().pose)
                self._send_json(
                    {
                        "state": state,
                        "events": brain.memory.recent_events(limit=10),
                    }
                )
                return
            if path == "/api/visualizer":
                self._send_json(snapshot_to_dict(brain.visualizer_snapshot()))
                return
            if path == "/api/camera/frame.jpg":
                jpeg = encode_frame_jpeg(brain.latest_camera_frame(), max_width=640, quality=75)
                if jpeg is None:
                    self.send_response(204)
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpeg)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(jpeg)
                return
            if path == "/visualizer":
                body = render_visualizer_html()
                self._send_html(body)
                return
            if path == "/":
                latest_state = brain.memory.latest_event("state")
                state = json.loads(latest_state["payload"]) if latest_state else asdict(brain.get_state())
                events = brain.memory.recent_events(limit=10)
                body = self._render_index(state, events)
                self._send_html(body)
                return
            self.send_response(404)
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            return

        def _send_html(self, body: str) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(body.encode("utf-8"))

        def _render_index(self, state: dict[str, Any], events: list[dict[str, str]]) -> str:
            event_rows = "".join(
                f"<tr><td>{html.escape(e['created_at'])}</td><td>{html.escape(e['category'])}</td><td>{html.escape(e['payload'])}</td></tr>"
                for e in events
            )
            pose = state.get("pose")
            if isinstance(pose, dict):
                pose_text = f"({float(pose.get('x', 0.0)):.2f}, {float(pose.get('y', 0.0)):.2f}) @ {float(pose.get('heading_deg', 0.0)):.1f} deg"
            else:
                cur = brain.get_state().pose
                pose_text = f"({cur.x:.2f}, {cur.y:.2f}) @ {cur.heading_deg:.1f} deg"
            return f"""
<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Panther X Brain Dashboard</title>
  <style>
    :root {{
      --bg: #f4efe6;
      --panel: #fffaf2;
      --ink: #1f2430;
      --accent: #0f766e;
      --muted: #6b7280;
      --line: #d6c8af;
    }}
    body {{
      margin: 0;
      font-family: Georgia, "Iowan Old Style", serif;
      background: radial-gradient(circle at top, #fff7e8 0%, var(--bg) 45%, #e7dcc8 100%);
      color: var(--ink);
    }}
    main {{
      max-width: 980px;
      margin: 40px auto;
      background: color-mix(in srgb, var(--panel) 92%, white);
      border: 1px solid var(--line);
      border-radius: 22px;
      box-shadow: 0 20px 60px rgba(31, 36, 48, 0.12);
      padding: 28px;
    }}
    header {{
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      flex-wrap: wrap;
      gap: 12px;
    }}
    h1 {{
      margin-top: 0;
      font-size: 2.4rem;
      letter-spacing: 0.02em;
    }}
    a.viz-link {{
      color: var(--accent);
      text-decoration: none;
      font-weight: 700;
      border: 1px solid var(--accent);
      padding: 8px 14px;
      border-radius: 999px;
      font-size: 0.95rem;
    }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 16px;
      margin-bottom: 24px;
    }}
    .card {{
      background: rgba(255,255,255,0.72);
      border: 1px solid var(--line);
      border-radius: 16px;
      padding: 16px;
    }}
    .label {{
      color: var(--muted);
      font-size: 0.85rem;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      margin-bottom: 6px;
    }}
    .value {{
      font-size: 1.25rem;
      font-weight: 700;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
    }}
    th, td {{
      text-align: left;
      padding: 10px 8px;
      border-bottom: 1px solid var(--line);
      vertical-align: top;
    }}
    .hint {{
      color: var(--muted);
    }}
  </style>
</head>
<body>
  <main>
    <header>
      <div>
        <h1>Panther X Brain MVP</h1>
        <p class="hint">Minimal local operator dashboard for the simulation-first brain scaffold.</p>
      </div>
      <a class="viz-link" href="/visualizer">Open 2D Top-Down Visualizer</a>
    </header>
    <section class="grid">
      <div class="card"><div class="label">Mode</div><div class="value">{html.escape(state['mode'])}</div></div>
      <div class="card"><div class="label">Battery</div><div class="value">{state['battery_percent']:.1f}%</div></div>
      <div class="card"><div class="label">Pose</div><div class="value">{html.escape(pose_text)}</div></div>
      <div class="card"><div class="label">Last Command</div><div class="value">{html.escape(state.get('last_command') or "none")}</div></div>
      <div class="card"><div class="label">Fault</div><div class="value">{html.escape(state.get('fault_state') or "none")}</div></div>
    </section>
    <section class="card">
      <div class="label">Recent Events</div>
      <table>
        <thead><tr><th>Time</th><th>Category</th><th>Payload</th></tr></thead>
        <tbody>{event_rows}</tbody>
      </table>
    </section>
  </main>
</body>
</html>
"""

        def _send_json(self, payload: dict[str, Any]) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.end_headers()
            self.wfile.write(json.dumps(payload, default=str).encode("utf-8"))

    return DashboardHandler


def run_dashboard(brain: BrainService, host: str, port: int) -> None:
    server = ThreadingHTTPServer((host, port), make_handler(brain))
    print(f"Dashboard listening on http://{host}:{port}")
    print(f"2D Visualizer available at http://{host}:{port}/visualizer")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
