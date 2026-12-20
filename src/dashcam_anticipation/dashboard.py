"""Local training monitor with incremental telemetry and local clip playback."""

import json
import re
from functools import lru_cache
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .studio import Studio

ASSETS = {
    "/replay": ("replay.html", "text/html"),
    "/replay.css": ("replay.css", "text/css"),
    "/replay.js": ("replay.js", "text/javascript"),
    "/": ("index.html", "text/html"),
    "/dashboard.css": ("dashboard.css", "text/css"),
    "/dashboard.js": ("dashboard.js", "text/javascript"),
    "/review.js": ("review.js", "text/javascript"),
}


def event_page(path, cursor):
    """Only advance past newline-terminated events. Reset after log replacement or truncation."""
    if not path.exists():
        return {"events": [], "cursor": "0-0", "reset": bool(cursor)}
    stat = path.stat()
    prefix = f"{stat.st_ino}-"
    offset = int(cursor.removeprefix(prefix)) if cursor.startswith(prefix) else 0
    if not 0 <= offset <= stat.st_size:
        offset = 0
    with path.open("rb") as handle:
        handle.seek(offset)
        complete = handle.read().rpartition(b"\n")
    data = complete[0] + complete[1]
    return {
        "events": [json.loads(line) for line in data.splitlines() if line.strip()],
        "cursor": prefix + str(offset + len(data)),
        "reset": not offset,
    }


def byte_range(header, size):
    if not header:
        return 0, size - 1
    match = re.fullmatch(r"bytes=(\d*)-(\d*)", header)
    if not match or not any(match.groups()):
        raise ValueError("Invalid byte range")
    start, end = match.groups()
    if not start:
        return max(0, size - int(end)), size - 1
    return int(start), min(int(end), size - 1) if end else size - 1


def request_handler(
    events_path: Path, data=None, review=None, device="auto"
) -> type[BaseHTTPRequestHandler]:
    studio = Studio(events_path.parent, device)
    assets = files("dashcam_anticipation").joinpath("dashboard_ui")
    review = review or events_path.with_name("review.json")
    videos = (data / "train").resolve() if data else None

    @lru_cache(maxsize=1)
    def sources(version):
        return {row[0] for row in json.loads(review.read_bytes())["rows"]}

    class DashboardHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            host = self.headers.get("Host")
            if (
                self.path != "/api/analyze"
                or host
                not in {
                    f"127.0.0.1:{self.server.server_port}",
                    f"localhost:{self.server.server_port}",
                }
                or self.headers.get("Origin") != "http://" + host
                or self.headers.get("Content-Type") != "application/octet-stream"
            ):
                return self.send_error(403)
            try:
                self.connection.settimeout(60)
                token = studio.submit(
                    self.rfile,
                    int(self.headers.get("Content-Length", "0")),
                    self.headers.get("X-Dashcam-Model", "dino_ensemble"),
                )
                self.reply(202, "application/json", {"job": token})
            except (ValueError, OSError, RuntimeError) as exc:
                self.reply(
                    409 if isinstance(exc, RuntimeError) else 400,
                    "application/json",
                    {"error": str(exc)},
                )

        def do_GET(self) -> None:
            url = urlsplit(self.path)
            try:
                if url.path == "/api/samples":
                    self.reply(200, "application/json", studio.samples())
                elif match := re.fullmatch(r"/api/sample/([a-zA-Z0-9_-]+)", url.path):
                    if match[1] not in {r["id"] for r in studio.samples()["rows"]}:
                        return self.send_error(404)
                    self.reply(
                        200,
                        "application/json",
                        (studio.root / "alerts" / f"{match[1]}.json").read_bytes(),
                    )
                elif match := re.fullmatch(r"/api/jobs/([a-f0-9]{32})", url.path):
                    token, state = studio.current
                    if match[1] != token:
                        return self.send_error(404)
                    self.reply(200, "application/json", state)
                elif url.path == "/api/events":
                    cursor = parse_qs(url.query).get("cursor", [""])[0]
                    page = event_page(events_path, cursor)
                    page["review"] = str(review.stat().st_mtime_ns) if review.exists() else ""
                    self.reply(200, "application/json", page)
                elif url.path == "/api/review" and review.exists():
                    self.reply(200, "application/json", review.read_bytes())
                elif match := re.fullmatch(r"/video/([a-zA-Z0-9_-]+)\.mp4", url.path):
                    self.video(match[1])
                elif url.path in ASSETS:
                    filename, kind = ASSETS[url.path]
                    self.reply(200, kind, assets.joinpath(filename).read_bytes())
                else:
                    self.send_error(HTTPStatus.NOT_FOUND)
            except (BrokenPipeError, ConnectionResetError):
                return
            except (OSError, ValueError, KeyError, IndexError) as error:
                self.reply(500, "application/json", {"error": str(error)})

        def video(self, source):
            if not videos or not (
                (review.exists() and source in sources(review.stat().st_mtime_ns))
                or source in {row["id"] for row in studio.samples()["rows"]}
            ):
                return self.send_error(404)
            path = (videos / f"{source}.mp4").resolve()
            if path.parent != videos or not path.is_file():
                return self.send_error(404)
            size = path.stat().st_size
            header = self.headers.get("Range")
            try:
                start, end = byte_range(header, size)
                if not 0 <= start <= end < size:
                    raise ValueError("Out of range")
            except ValueError:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
            self.send_response(206 if header else 200)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            if header:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            remaining = end - start + 1
            self.send_header("Content-Length", str(remaining))
            self.end_headers()
            with path.open("rb") as handle:
                handle.seek(start)
                while remaining:
                    chunk = handle.read(min(remaining, 128 * 1024))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)

        def reply(self, status: int, kind: str, payload: bytes | dict) -> None:
            body = json.dumps(payload).encode("utf-8") if isinstance(payload, dict) else payload
            self.send_response(status)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; media-src 'self' blob:; object-src 'none'; frame-ancestors 'none'",
            )
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args) -> None:
            return

    return DashboardHandler


def serve(args) -> None:
    handler = request_handler(args.events, args.data, args.review, args.device)
    try:
        with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
            print(f"Training dashboard · http://127.0.0.1:{server.server_port}", flush=True)
            print(f"Reading events from {args.events}", flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        pass
