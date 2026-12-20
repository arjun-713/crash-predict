"""Host the read-only local dashboard and its event feed."""

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from urllib.parse import urlsplit

from .telemetry import read_events

ASSETS = {
    "/": ("index.html", "text/html"),
    "/dashboard.css": ("dashboard.css", "text/css"),
    "/dashboard.js": ("dashboard.js", "text/javascript"),
}


def request_handler(events_path: Path) -> type[BaseHTTPRequestHandler]:
    assets = files("dashcam_anticipation").joinpath("dashboard_ui")

    class DashboardHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            path = urlsplit(self.path).path
            if path == "/api/events":
                try:
                    events = read_events(events_path)
                except (OSError, ValueError) as error:
                    self.reply(
                        HTTPStatus.INTERNAL_SERVER_ERROR, "application/json", {"error": str(error)}
                    )
                    return
                self.reply(HTTPStatus.OK, "application/json", {"events": events})
            elif path in ASSETS:
                filename, kind = ASSETS[path]
                self.reply(HTTPStatus.OK, kind, assets.joinpath(filename).read_bytes())
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

        def reply(self, status: HTTPStatus, kind: str, payload: bytes | dict) -> None:
            body = json.dumps(payload).encode("utf-8") if isinstance(payload, dict) else payload
            self.send_response(status)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Security-Policy", "default-src 'self'; object-src 'none'")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args) -> None:
            # Polling requests should not crowd out the startup URL.
            return

    return DashboardHandler


def serve(args) -> None:
    try:
        with ThreadingHTTPServer(("127.0.0.1", args.port), request_handler(args.events)) as server:
            print(f"Training dashboard · http://127.0.0.1:{server.server_port}", flush=True)
            print(f"Reading events from {args.events}", flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        pass
