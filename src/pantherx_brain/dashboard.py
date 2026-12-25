from __future__ import annotations

import html
import json
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from .brain import BrainService


def make_handler(brain: BrainService) -> type[BaseHTTPRequestHandler]:
    class DashboardHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/api/state":
                latest_state = brain.memory.latest_event("state")
                self._send_json(
                    {
                        "state": json.loads(latest_state["payload"]) if latest_state else asdict(brain.get_state()),
                        "events": brain.memory.recent_events(limit=10),
                    }
                )
                return
            if self.path == "/":
                latest_state = brain.memory.latest_event("state")
                state = json.loads(latest_state["payload"]) if latest_state else asdict(brain.get_state())
                events = brain.memory.recent_events(limit=10)
                body = self._render_index(state, events)
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(body.encode("utf-8"))
                return
            self.send_response(404)
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None:  # noqa: A003
            return

        def _render_index(self, state: dict[str, Any], events: list[dict[str, str]]) -> str:
            event_rows = "".join(
                f"<tr><td>{html.escape(e['created_at'])}</td><td>{html.escape(e['category'])}</td><td>{html.escape(e['payload'])}</td></tr>"
                for e in events
            )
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
    h1 {{
      margin-top: 0;
      font-size: 2.4rem;
      letter-spacing: 0.02em;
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
    <h1>Panther X Brain MVP</h1>
    <p class="hint">Minimal local operator dashboard for the simulation-first brain scaffold.</p>
    <section class="grid">
      <div class="card"><div class="label">Mode</div><div class="value">{html.escape(state['mode'])}</div></div>
      <div class="card"><div class="label">Battery</div><div class="value">{state['battery_percent']:.1f}%</div></div>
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
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
